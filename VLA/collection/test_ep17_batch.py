"""EP17 migrated CLI tests; raw episodes are synthetic and the recorder is never invoked."""
import contextlib
import copy
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from VLA.collection import ep17_batch as batch
from VLA.collection import handover_v2
from VLA.collection.record_config import JOINT_FIELDS
from VLA.collection.test_handover_v2 import fixture


class BatchCommands(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.configs = {}
        for snack in ("mahua", "pumpkin-seed-crisp"):
            for partition in ("train-01", "dev-01"):
                name = f"{snack}-{partition}"
                path = self.root / (name + ".json")
                cameras = {key: {"type":"opencv","width":640,"height":480,"fps":30,"fourcc":"MJPG",
                                 "rotation":rotation,"index_or_path":i}
                           for i,(key,rotation) in enumerate((("top",0),("wrist",180)))}
                tasks = {row["id"]:row["instruction"] for row in handover_v2.PROTOCOL["snacks"]}
                config = {"robot":{"type":"so101_follower","use_degrees":True,"cameras":cameras},
                          "teleop":{"type":"so101_leader","use_degrees":True},
                          "dataset":{"repo_id":"local/handover-v2-"+name,"root":str(self.root / name),
                                     "single_task":tasks[snack],"push_to_hub":False,"no_stamp":True,
                                     "fps":30,"num_episodes":5}}
                path.write_text(json.dumps(config), encoding="utf-8")
                self.configs[name] = (path,config)

    def execute(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = batch.main(list(map(str,args)))
        return code, out.getvalue(), err.getvalue()

    def make_data(self, name, count):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        import numpy as np
        _, config = self.configs[name]
        source = config["dataset"]
        features = {key:dict(dtype="float32",shape=(6,),names=JOINT_FIELDS)
                    for key in ("action","observation.state")}
        for camera in ("top","wrist"):
            features["observation.images."+camera] = dict(dtype="image",shape=(480,640,3),
                                                          names=["height","width","channels"])
        ds = LeRobotDataset.create(source["repo_id"], fps=30, features=features,
                                   root=Path(source["root"]), robot_type="so_follower", use_videos=False)
        image = np.zeros((480,640,3),dtype=np.uint8)
        for i in range(count):
            for frame in range(2):
                joints = np.full(6, i+0.01*frame,dtype=np.float32)
                ds.add_frame({"task":source["single_task"],"observation.state":joints,"action":joints.copy(),
                              "observation.images.top":image,"observation.images.wrist":image})
            ds.save_episode()
        ds.finalize()

    def test_first_five_and_rejected_third_append_six(self):
        name = "mahua-train-01"
        path, _ = self.configs[name]
        with patch.object(os, "execv", return_value=0) as recorder:
            code, out, _ = self.execute("record","--config",path,"--episodes",5,"--check-only")
            self.assertEqual(code,0)
            self.assertEqual((json.loads(out)["first_new_index"],json.loads(out)["last_new_index"]),(0,4))
            recorder.assert_not_called()
            self.assertEqual(self.execute("record","--config",path,"--episodes",5)[0],0)
            self.assertEqual(recorder.call_args.args[1],
                             [batch.sys.executable,"-m",batch.RECORDER,f"--config_path={path}",
                              "--resume=false","--dataset.num_episodes=5"])
            self.make_data(name,5)
            reviewed = fixture(self.root)
            for i,src in enumerate(reviewed["sources"]):
                src["reviews"] = src["reviews"][:5] if i==0 else []
                src["episodes"] = [0,1,3,4] if i==0 else []
            reviewed["sources"][0]["reviews"][2].update(qualified="no",reason="SYNTHETIC obscured withdrawal")
            accepted=handover_v2.validate_reviews(reviewed,complete=False)
            self.assertEqual(len(accepted),4)
            count = 10 - len(accepted)
            self.assertEqual(count,6)
            code,out,err = self.execute("record","--config",path,"--resume","--episodes",count)
            self.assertEqual((code,err),(0,""))
            self.assertEqual((json.loads(out)["first_new_index"],json.loads(out)["last_new_index"]),(5,10))
            self.assertEqual(recorder.call_args.args[1][-2:],["--resume=true","--dataset.num_episodes=6"])
            self.assertEqual(json.loads((self.root/name/"meta/info.json").read_text())["total_episodes"],5)

    def test_pumpkin_dev_real_rrd_and_module_viewer(self):
        name="pumpkin-seed-crisp-dev-01"
        path,config=self.configs[name]
        self.make_data(name,3)
        outdir=self.root/"independent-review"
        code,out,err=self.execute("view","--config",path,"--episode",2,"--save-only","--output-dir",outdir)
        self.assertEqual((code,err),(0,""))
        rrd=outdir/"local_handover-v2-pumpkin-seed-crisp-dev-01_episode_2.rrd"
        self.assertTrue(rrd.is_file()); self.assertGreater(rrd.stat().st_size,500)
        self.assertEqual(str(rrd),out.splitlines()[-1])
        original=subprocess.run
        calls=[]
        def headless(cmd, **kwargs):
            calls.append(cmd)
            if cmd[2]=="rerun":
                self.assertTrue(Path(cmd[-1]).is_file())
                return subprocess.CompletedProcess(cmd,0)
            return original(cmd,**kwargs)
        with patch.object(subprocess,"run",side_effect=headless):
            code,out,err=self.execute("view","--config",path,"--episode",1,"--output-dir",self.root/"second-view")
        self.assertEqual((code,err),(0,""))
        self.assertEqual(calls[0][0:3],[batch.sys.executable,"-m",batch.VIEWER])
        for key in ("repo_id","root"):
            flag={"repo_id":"--repo-id","root":"--root"}[key]
            self.assertEqual(calls[0][calls[0].index(flag)+1],config["dataset"][key])
        self.assertEqual(calls[1][:3],[batch.sys.executable,"-m","rerun"])

    def test_failed_preflight_never_starts_recorder_or_viewer(self):
        path, config=self.configs["pumpkin-seed-crisp-train-01"]
        with patch.object(os,"execv") as recorder,patch.object(subprocess,"run") as viewer:
            for params in [["record","--resume","--episodes",6],["record","--episodes",0],
                           ["view","--episode",0],["view","--episode",-1]]:
                with self.subTest(params):
                    self.assertNotEqual(self.execute(*params,"--config",path)[0],0)
            wrong=copy.deepcopy(config)
            wrong["teleop"]["use_degrees"]=False
            path.write_text(json.dumps(wrong))
            self.assertNotEqual(self.execute("record","--config",path,"--episodes",5)[0],0)
            recorder.assert_not_called(); viewer.assert_not_called()
            self.assertFalse((self.root/"pumpkin-seed-crisp-train-01").exists())

    def test_out_of_range_or_occupied_view_destination_stops_before_launch(self):
        path,_ = self.configs["mahua-dev-01"]
        self.make_data("mahua-dev-01",1)
        with patch.object(subprocess,"run") as viewer:
            for params in [["--episode",1],["--episode",0,"--output-dir",self.root]]:
                self.assertNotEqual(self.execute("view","--config",path,*params)[0],0)
            viewer.assert_not_called()

if __name__=="__main__":
    unittest.main()
