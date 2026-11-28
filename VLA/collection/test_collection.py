"""CPU-only manifest/config/export tests; no model or robot is created."""
import argparse,copy,importlib.util,json,tempfile,unittest
from pathlib import Path
BASE=Path(__file__).parent

def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
prepare=load("base_data",BASE/"prepare_data.py")
record=load("record_config",BASE/"record_config.py")
class DataTests(unittest.TestCase):
 def setUp(self): self.manifest=json.loads((BASE/"manifest.example.json").read_text())
 def test_counts_and_members(self):
  rows=prepare.validate(self.manifest);self.assertEqual(len(rows),150)
  self.assertEqual(sum(r["split"]=="train" for r in rows),120)
 def test_cross_partition_rejected(self):
  self.manifest["sources"][-1]["root"]=self.manifest["sources"][0]["root"]
  with self.assertRaisesRegex(ValueError,"only once"): prepare.validate(self.manifest)
 def test_duplicate_episode_rejected(self):
  self.manifest["sources"][0]["episodes"]=[0]*10
  with self.assertRaisesRegex(ValueError,"duplicate"): prepare.validate(self.manifest)
 def test_wrong_task_budget_rejected(self):
  self.manifest["sources"][0]["episodes"].pop()
  with self.assertRaisesRegex(ValueError,"expected"): prepare.validate(self.manifest)
 def test_existing_output_preserved(self):
  root=Path(tempfile.mkdtemp(prefix="vla-existing-"));(root/"keep").write_text("original")
  with self.assertRaisesRegex(ValueError,"already exists"): prepare.export(self.manifest,root)
  self.assertEqual((root/"keep").read_text(),"original")
 def test_full_record_config_parses_without_connecting(self):
  import draccus
  from lerobot.scripts.lerobot_record import RecordConfig
  tmp=Path(tempfile.mkdtemp(prefix="vla-config-"));cameras=tmp/"cameras.json"
  cameras.write_text(json.dumps({k:{"type":"opencv","index_or_path":i,"width":640,"height":480,"fps":30} for i,k in enumerate(["top","wrist"])}))
  args=argparse.Namespace(cameras=cameras,follower_port="test-follower",leader_port="test-leader",follower_id="follower",leader_id="leader",follower_calibration=Path("calibration/follower"),leader_calibration=Path("calibration/leader"),repo_id="local/test",root=tmp/"raw",episodes=5,snack="mahua",episode_seconds=60,resume=False)
  cfg=draccus.decode(RecordConfig,record.build(args))
  self.assertEqual(cfg.teleop.port,"test-leader");self.assertEqual(cfg.dataset.num_episodes,5)
  self.assertFalse(cfg.dataset.push_to_hub);self.assertTrue(cfg.dataset.no_stamp)
 def test_real_subset_stats_exclude_development(self):
  import numpy as np
  from lerobot.datasets.lerobot_dataset import LeRobotDataset
  tmp=Path(tempfile.mkdtemp(prefix="vla-real-split-"));manifest={"sources":[],"train_repo_id":"local/toy_train","dev_repo_id":"local/toy_dev"}
  features={k:{"dtype":"float32","shape":(6,),"names":["pan","lift","elbow","wrist","roll","grip"]} for k in ["observation.state","action"]}
  for index,snack in enumerate(record.TASKS):
   for split,scale in [("train",1),("dev",1000)]:
    batch=snack+"-"+split;root=tmp/batch
    ds=LeRobotDataset.create("local/"+batch,fps=30,features=features,root=root,robot_type="so101_follower",use_videos=False)
    for frame in range(3):
     a=np.full(6,(index+1)*scale+frame*.1,dtype=np.float32)
     ds.add_frame({"observation.state":a,"action":a.copy(),"task":record.TASKS[snack]})
    ds.save_episode();ds.finalize()
    manifest["sources"].append({"batch":batch,"snack":snack,"split":split,"repo_id":"local/"+batch,"root":str(root),"episodes":[0]})
  result=prepare.export(manifest,tmp/"export",True,expected={"train":1,"dev":1})
  stats=json.loads((tmp/"export/train/meta/stats.json").read_text())
  self.assertEqual(result["counts"],{"train":3,"dev":3})
  self.assertLess(stats["observation.state"]["mean"][0],4)
  self.assertEqual(len(result["episodeMap"]),6)
if __name__=="__main__": unittest.main()
