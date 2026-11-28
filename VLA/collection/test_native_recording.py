"""Real CPU LeRobot data, synthetic native terminal events, no devices."""
import copy
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from pprint import pformat

import draccus
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.scripts.lerobot_record import RecordConfig

from VLA.collection import handover_v2, recording_log
from VLA.collection.record_config import JOINT_FIELDS


def config(raw, name, task):
    cameras = {k:dict(type="opencv",width=640,height=480,fps=30,fourcc="MJPG",rotation=i*180,index_or_path=i)
               for i,k in enumerate(("top","wrist"))}
    return {"robot":dict(type="so101_follower",port="fixture-f",id="fixture-f",calibration_dir="cal",use_degrees=True,cameras=cameras),
            "teleop":dict(type="so101_leader",port="fixture-l",id="fixture-l",calibration_dir="cal",use_degrees=True),
            "dataset":dict(repo_id="test/"+name,root=str(raw),single_task=task,num_episodes=5,fps=30,push_to_hub=False,no_stamp=True),"resume":False}


def save(raw, cfg, count):
    ds = cfg["dataset"]
    if cfg["resume"]:
        data = LeRobotDataset.resume(ds["repo_id"],root=raw,video_backend="pyav")
    else:
        features = {k:dict(dtype="float32",shape=(6,),names=JOINT_FIELDS) for k in ("action","observation.state")}
        features.update({"observation.images."+k:dict(dtype="image",shape=(480,640,3),names=["height","width","channels"]) for k in ("top","wrist")})
        data = LeRobotDataset.create(ds["repo_id"],root=raw,fps=30,features=features,robot_type="so_follower",use_videos=False)
    start = data.meta.total_episodes
    for i in range(start,start+count):
        state = np.full(6,i,dtype=np.float32)
        image = np.full((480,640,3),i,dtype=np.uint8)
        for frame in range(3):
            data.add_frame({"action":state,"observation.state":state.copy(),"task":ds["single_task"],
                            "observation.images.top":image,"observation.images.wrist":image})
        data.save_episode()
    data.finalize()


def terminal(cfg,start,count):
    decoded = draccus.decode(RecordConfig,cfg)
    # Use the official configuration formatting. No synthetic event claims hardware execution.
    prefix="INFO 2026-11-20 12:34:56 "
    lines = ["ot_record.py:369 "+pformat(asdict(decoded)), "so_follower.py:109 fixture-f SOFollower connected.",
             "so_leader.py:78 fixture-l SOLeader connected.", "camera_opencv.py:195 OpenCVCamera(0) connected.",
             "camera_opencv.py:195 OpenCVCamera(1) connected."]+["utils.py:147 Recording episode "+str(i) for i in range(start,start+count)]
    return "\n".join(prefix+s for s in lines)+"\n"


class NativeCollectionTests(unittest.TestCase):
    def test_real_five_plus_six_and_separate_dev_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);review=root/"field";raw=root/"custom project"/"first"
            cfg=config(raw,"arbitrary-base","把小麻花递给我。")
            save(raw,cfg,5)
            initial=root/"first.log";initial.write_text(terminal(cfg,0,5))
            first=recording_log.register(review,"mahua-train-01",initial,root)
            self.assertEqual((first["first"],first["stop"]),(0,5))
            self.assertEqual(recording_log.register(review,"mahua-train-01",initial,root),first)
            from VLA.collection.test_handover_v2 import fixture
            rows = [dict(batch="mahua-train-01",**row) for row in fixture(root)["sources"][0]["reviews"]]
            original = copy.deepcopy(rows[:5])
            original[2].update(qualified="no",reason="synthetic rejected line of sight")

            def save_review(attempts):
                with (review/"review.csv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream,handover_v2.REVIEW_FIELDS)
                    writer.writeheader()
                    writer.writerows(attempts)
                return handover_v2.read_reviews(review,complete=False)["sources"][0]

            pilot = save_review(original)
            self.assertEqual(sorted(pilot["episodes"]),[0,1,3,4])
            resumed=copy.deepcopy(cfg);resumed["resume"]=True;resumed["dataset"]["num_episodes"]=6
            save(raw,resumed,6)
            second=root/"more.log";second.write_text(terminal(resumed,5,6),encoding="utf-16")
            s=recording_log.register(review,"mahua-train-01",second,root)
            self.assertEqual((s["first"],s["stop"]),(5,11))
            rest = [dict(rows[2],episode_index=5)] + [
                dict(row,episode_index=row["slot"]) for row in rows[5:]
            ]
            accepted = save_review(original+rest)
            self.assertEqual([(row["slot"],row["episode_index"]) for row in rest],
                             [(3,5),(6,6),(7,7),(8,8),(9,9),(10,10)])
            members = sorted(accepted["episodes"])
            self.assertEqual(members,[0,1,3,4,5,6,7,8,9,10])
            selection = root/"native split"
            subprocess.run([sys.executable,"-m","lerobot.scripts.lerobot_edit_dataset",
                            "--repo_id="+cfg["dataset"]["repo_id"],"--root="+str(raw),
                            "--new_root="+str(selection),"--operation.type=split",
                            "--operation.splits="+json.dumps({"accepted":members})],check=True,
                           capture_output=True,text=True)
            import pyarrow.parquet as pq
            files = sorted((selection/"accepted/data").rglob("*.parquet"))
            frames = [row for file in files for row in pq.read_table(file,columns=["frame_index","action"]).to_pylist()]
            self.assertEqual([int(row["action"][0]) for row in frames if row["frame_index"]==0],members)
            self.assertEqual(json.loads((raw/"meta/info.json").read_text())["total_episodes"],11)
            with self.assertRaisesRegex(ValueError,"Another batch|saved range|Register each"):
                recording_log.register(review,"mahua-train-02",second,root)
            pumpkin=config(root/"custom dev","pumpkin-only","把南瓜仁酥递给我。")
            save(Path(pumpkin["dataset"]["root"]),pumpkin,1)
            third=root/"pumpkin.log";third.write_text(terminal(pumpkin,0,1))
            recording_log.register(review,"pumpkin-seed-crisp-dev-01",third,root)
            manifest=handover_v2.native_manifest(review,False)
            self.assertEqual(sum(len(s.get("recording_sessions",[])) for s in manifest["sources"]),3)
            Path(first["log"]).write_bytes(b"tampered transcript")
            with self.assertRaises(ValueError):
                handover_v2.native_manifest(review,False)
