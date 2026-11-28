"""CPU checks of recorded-input metadata; no checkpoint is loaded."""
import copy
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("molmo_observation", Path(__file__).with_name("prepare_observation.py"))
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)

def make_recording(root, repo_id, task, video=False):
    """Real synthetic LeRobot data and canonical recording config, no hardware."""
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    features = {key: {"dtype": "float32", "shape": (6,), "names": prepare.JOINTS}
                for key in ("observation.state", "action")}
    for view in ("top", "wrist"):
        features[f"observation.images.{view}"] = {"dtype": "video" if video else "image", "shape": (480, 640, 3), "names": ["height", "width", "channels"]}
    dataset = LeRobotDataset.create(repo_id, fps=30, features=features, root=root,
                                    robot_type="so_follower", use_videos=video, video_backend="pyav")
    for frame in range(3):
        state = np.array([frame, -20+frame, 30, 0, 0, 30], np.float32)
        dataset.add_frame({"observation.state": state, "action": state.copy(), "task": task,
            **{f"observation.images.{view}": np.full((480, 640, 3), 30 + frame*20 + index*50, np.uint8)
               for index, view in enumerate(("top", "wrist"))}})
    dataset.save_episode(parallel_encoding=False)
    dataset.finalize()
    config = {"robot": {"type": "so101_follower", "port": "SYNTHETIC-FOLLOWER", "id": "synthetic-follower",
              "calibration_dir": "synthetic/calibration/follower", "use_degrees": True,
              "cameras": {view: {"type": "opencv", "index_or_path": index, "width": 640, "height": 480,
              "fps": 30, "fourcc": "MJPG", "rotation": rotation} for view, index, rotation in (("top", 0, 0), ("wrist", 1, 180))}},
              "teleop": {"type": "so101_leader", "port": "SYNTHETIC-LEADER", "id": "synthetic-leader",
              "calibration_dir": "synthetic/calibration/leader", "use_degrees": True},
              "dataset": {"root": str(root.resolve()), "repo_id": repo_id, "single_task": task,
              "fps": 30, "push_to_hub": False}}
    path = root.parent / (root.name + "-recording.json")
    path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    return path


class ObservationTests(unittest.TestCase):
    def test_missing_local_data_never_falls_back_to_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Local"):
                prepare.inspect(Path(tmp), Path(tmp) / "config.json", 0, 0)

    def test_negative_frame_rejected_before_io(self):
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            prepare.inspect(Path("absent"), Path("absent"), 0, -1)


class ActualObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.raw = cls.root / "raw-video"
        cls.recording = make_recording(cls.raw, "local/molmo-fixture", "把小麻花递给我。", video=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_batch_cli_resolves_the_saved_root_even_from_another_directory(self):
        script = Path(prepare.__file__).resolve()
        course = script.parents[3]
        saved = json.loads(self.recording.read_text(encoding="utf-8"))
        saved["dataset"]["root"] = os.path.relpath(self.raw, course)
        config = self.root / "selected-batch.json"
        config.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
        args = [sys.executable, str(script), "--recording-config", str(config), "--episode", "0", "--frame", "1"]
        checked = subprocess.run([*args, "--check-only"], cwd=self.root, capture_output=True, text=True, check=True)
        result = json.loads(checked.stdout)
        self.assertEqual((result["repo_id"], result["episode"], result["frame"]), ("local/molmo-fixture", 0, 1))
        output = self.root / "exported-cli"
        subprocess.run([*args, "--output", str(output)], cwd=self.root, capture_output=True, text=True, check=True)
        observation = json.loads((output / "observation.json").read_text(encoding="utf-8"))
        self.assertEqual(observation["state"], [1, -19, 30, 0, 0, 30])
        self.assertEqual({path.name for path in output.iterdir()}, {"observation.json", "top.png", "wrist.png"})

    def test_actual_synchronized_video_frame_extraction(self):
        result = prepare.extract("local/molmo-fixture", self.raw, self.recording, 0, 1, self.root / "observation")
        self.assertEqual(result["task"], "把小麻花递给我。")
        self.assertEqual(result["state"], [1, -19, 30, 0, 0, 30])
        self.assertEqual(result["units"], ["degree"]*5 + ["percent_0_100"])
        self.assertFalse(result["model_loaded"])
        from PIL import Image
        for image in result["images"]:
            with Image.open(image) as opened:
                self.assertEqual(opened.size, (640, 480))

    def test_same_repo_id_with_other_root_is_not_unit_evidence(self):
        import shutil
        other = self.root / "copied-video"
        shutil.copytree(self.raw, other)
        try:
            with self.assertRaisesRegex(ValueError, "dataset.root"):
                prepare.extract("local/molmo-fixture", other, self.recording, 0, 0, check_only=True)
        finally:
            shutil.rmtree(other)

    def test_actual_config_wrong_arm_camera_task_and_unit_rejected(self):
        original = json.loads(self.recording.read_text(encoding="utf-8"))
        for edit in (lambda c: c["robot"].update(type="so100_follower"),
                     lambda c: c["teleop"].update(type="so100_leader"),
                     lambda c: c["robot"]["cameras"]["top"].update(width=320),
                     lambda c: c["robot"].update(use_degrees=False),
                     lambda c: c["dataset"].update(single_task="把南瓜仁酥递给我。")):
            changed = copy.deepcopy(original)
            edit(changed)
            path = self.root / "changed.json"
            path.write_text(json.dumps(changed, ensure_ascii=False), encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare.extract("local/molmo-fixture", self.raw, path, 0, 0, check_only=True)

    def test_actual_dataset_wrong_repo_and_missing_frame_rejected(self):
        with self.assertRaisesRegex(ValueError, "Dataset ID"):
            prepare.extract("local/wrong", self.raw, self.recording, 0, 0, check_only=True)
        with self.assertRaisesRegex(ValueError, "exactly one row"):
            prepare.extract("local/molmo-fixture", self.raw, self.recording, 0, 9, check_only=True)


if __name__ == "__main__":
    unittest.main()
