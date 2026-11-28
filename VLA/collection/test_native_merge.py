"""Small actual v3 dual-video native split/merge, including an excluded episode."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from lerobot.datasets.dataset_tools import merge_datasets, split_dataset
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from VLA.collection.verify_merge import verify_merge


class VideoMergeTests(unittest.TestCase):
    def test_native_video_identity_and_wrong_camera(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); export=root/"out"
            sources=[]; mapping=[]
            for split in ("train","dev"):
                raw=root/("raw-"+split)
                repo="test/"+split
                features={"action":{"dtype":"float32","shape":(1,),"names":["joint"]}}
                for key in ("top","wrist"):
                    features["observation.images."+key]={"dtype":"video","shape":(32,32,3),"names":["height","width","channels"]}
                data=LeRobotDataset.create(repo,root=raw,fps=30,features=features,robot_type="so_follower",use_videos=True,video_backend="pyav")
                for ep in range(3):
                    for frame in range(3):
                        top=np.full((32,32,3),20+ep*50+frame*8,np.uint8)
                        data.add_frame({"task":split,"action":np.array([frame],np.float32),
                                        "observation.images.top":top,"observation.images.wrist":255-top})
                    data.save_episode(parallel_encoding=False)
                data.finalize()
                data=LeRobotDataset(repo,root=raw,video_backend="pyav")
                subset=split_dataset(data,{"accepted":[0,2]},output_dir=root/("picked-"+split))["accepted"]
                merge_datasets([subset],output_repo_id="test/merged-"+split,output_dir=export/split)
                sources.append({"split":split,"batch":split,"root":str(raw),"episodes":[0,2]})
                mapping.extend({"batch":split,"originalEpisode":i} for i in (0,2))
            verify_merge({"sources":sources},export,mapping)
            self.assertEqual([r["exportedEpisode"] for r in mapping],[0,1,0,1])
            video=next((export/"train/videos/observation.images.top").rglob("*.mp4"))
            other=next((export/"train/videos/observation.images.wrist").rglob("*.mp4"))
            video.write_bytes(other.read_bytes())
            with self.assertRaisesRegex(ValueError,"camera frames"):
                verify_merge({"sources":sources},export,mapping)
