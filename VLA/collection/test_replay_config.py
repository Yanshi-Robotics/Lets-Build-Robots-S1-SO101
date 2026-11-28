"""CPU-only Rest diagnostic ReplayConfig generation; no replay/hardware calls."""
import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from .record_config import DIAGNOSTIC_TASK, JOINT_FIELDS, TASKS, build, build_replay, main, prepare_replay


class ReplayPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import datasets
        import numpy as np
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        datasets.disable_progress_bars()
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        cls.dataset_root = cls.root / "diagnostic"
        features = {name: {"dtype": "float32", "shape": (6,), "names": JOINT_FIELDS}
                    for name in ("observation.state", "action")}
        for camera in ("top", "wrist"):
            features[f"observation.images.{camera}"] = {"dtype": "image", "shape": (480, 640, 3),
                                                       "names": ["height", "width", "channels"]}
        dataset = LeRobotDataset.create("fixture/rest-diagnostic", fps=30, features=features,
                                        root=cls.dataset_root, robot_type="so_follower", use_videos=False)
        for frame in range(2):
            dataset.add_frame({"observation.state": np.full(6, frame, dtype=np.float32),
                               "action": np.full(6, frame, dtype=np.float32),
                               "observation.images.top": np.zeros((480, 640, 3), dtype=np.uint8),
                               "observation.images.wrist": np.zeros((480, 640, 3), dtype=np.uint8),
                               "task": DIAGNOSTIC_TASK})
        dataset.save_episode()
        dataset.finalize()
        cls.original = {
            "robot": {"type": "so101_follower", "port": "fixture-not-a-port", "id": "follower",
                      "calibration_dir": str(cls.root / "calibration/follower"), "use_degrees": True,
                      "cameras": {name: {"type": "opencv", "index_or_path": index,
                                         "width": 640, "height": 480, "fps": 30,
                                         "fourcc": "MJPG", "rotation": rotation}
                                  for name, index, rotation in (("top", 0, 0), ("wrist", 4, 180))}},
            "teleop": {"type": "so101_leader", "port": "fixture-not-a-leader", "id": "leader",
                       "calibration_dir": str(cls.root / "calibration/leader"), "use_degrees": True},
            "dataset": {"repo_id": "fixture/rest-diagnostic", "root": str(cls.dataset_root),
                        "single_task": DIAGNOSTIC_TASK, "fps": 30, "num_episodes": 1,
                        "push_to_hub": False, "episode_time_s": 60, "reset_time_s": 60, "no_stamp": True},
            "display_data": False, "resume": False}

    def setUp(self):
        self.working = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(self.working.cleanup)
        self.config_path = Path(self.working.name) / "saved-diagnostic.json"
        self.config_path.write_text(json.dumps(self.original))
        self.output = Path(self.working.name) / "replay.json"

    def save(self, config):
        self.config_path.write_text(json.dumps(config))

    def test_real_schema_decodes_and_no_robot_or_replay_is_called(self):
        import draccus
        from lerobot.scripts.lerobot_replay import ReplayConfig
        before = {str(p.relative_to(self.dataset_root)): sha256(p.read_bytes()).hexdigest()
                  for p in self.dataset_root.rglob("*") if p.is_file()}
        with patch("lerobot.scripts.lerobot_replay.make_robot_from_config", side_effect=AssertionError("No robot")), \
             patch("lerobot.scripts.lerobot_replay.replay", side_effect=AssertionError("No replay")), \
             patch("socket.socket.connect", side_effect=AssertionError("No network")):
            config = prepare_replay(self.config_path, 0, self.output)
        parsed = draccus.decode(ReplayConfig, config)
        self.assertEqual(set(config), {"robot", "dataset", "play_sounds"})
        self.assertEqual(set(config["dataset"]), {"repo_id", "root", "episode"})
        self.assertEqual(config["robot"], self.original["robot"])
        self.assertTrue(parsed.robot.use_degrees)
        self.assertEqual(parsed.dataset.episode, 0)
        self.assertFalse(parsed.play_sounds)
        self.assertEqual(json.loads(self.output.read_text()), config)
        after = {str(p.relative_to(self.dataset_root)): sha256(p.read_bytes()).hexdigest()
                 for p in self.dataset_root.rglob("*") if p.is_file()}
        self.assertEqual(after, before)

    def test_episode_is_required_and_has_no_default(self):
        with self.assertRaises(SystemExit) as caught:
            main(["--replay-from", str(self.config_path), "--output", str(self.output)])
        self.assertEqual(caught.exception.code, 2)
        self.assertFalse(self.output.exists())

    def test_noninteger_negative_and_out_of_range_episode_are_rejected(self):
        for episode in (None, True, -1, 1):
            with self.subTest(episode=episode), self.assertRaises(ValueError):
                prepare_replay(self.config_path, episode, self.output)
            self.assertFalse(self.output.exists())

    def test_formal_task_unknown_units_and_mixed_units_are_rejected(self):
        variants = []
        formal = copy.deepcopy(self.original)
        formal["dataset"]["single_task"] = next(iter(TASKS.values()))
        variants.append(formal)
        unknown = copy.deepcopy(self.original)
        unknown["robot"].pop("use_degrees")
        variants.append(unknown)
        mixed = copy.deepcopy(self.original)
        mixed["teleop"]["use_degrees"] = False
        variants.append(mixed)
        wrong_count = copy.deepcopy(self.original)
        wrong_count["dataset"]["num_episodes"] = 5
        variants.append(wrong_count)
        for config in variants:
            self.save(config)
            with self.assertRaises(ValueError):
                prepare_replay(self.config_path, 0, self.output)
            self.assertFalse(self.output.exists())

    def test_explicit_old_normalized_units_are_preserved(self):
        saved = copy.deepcopy(self.original)
        saved["robot"]["use_degrees"] = False
        saved["teleop"]["use_degrees"] = False
        self.save(saved)
        self.assertFalse(build_replay(self.config_path, 0)["robot"]["use_degrees"])

    def test_missing_dataset_is_rejected_without_creating_anything(self):
        saved = copy.deepcopy(self.original)
        absent = Path(self.working.name) / "missing-data"
        saved["dataset"]["root"] = str(absent)
        self.save(saved)
        with self.assertRaisesRegex(ValueError, "existing local dataset metadata"):
            prepare_replay(self.config_path, 0, self.output)
        self.assertFalse(self.output.exists())
        self.assertFalse(absent.exists())

    def test_existing_output_is_preserved(self):
        self.output.write_text("keep original")
        with self.assertRaisesRegex(ValueError, "existing files are preserved"):
            prepare_replay(self.config_path, 0, self.output)
        self.assertEqual(self.output.read_text(), "keep original")

    def test_advertised_episode_without_local_metadata_is_rejected(self):
        root = Path(self.working.name) / "bad-metadata"
        shutil.copytree(self.dataset_root, root)
        info_path = root / "meta/info.json"
        info = json.loads(info_path.read_text())
        info["total_episodes"] = 2
        info_path.write_text(json.dumps(info))
        config = copy.deepcopy(self.original)
        config["dataset"]["root"] = str(root)
        self.save(config)
        with self.assertRaisesRegex(ValueError, "absent or ambiguous"):
            prepare_replay(self.config_path, 1, self.output)
        self.assertFalse(self.output.exists())

    def test_incomplete_local_episode_frames_are_rejected(self):
        import pyarrow.parquet as pq
        root = Path(self.working.name) / "bad-frames"
        shutil.copytree(self.dataset_root, root)
        data_path = next((root / "data").rglob("*.parquet"))
        table = pq.read_table(data_path)
        pq.write_table(table.slice(0, 1), data_path)
        config = copy.deepcopy(self.original)
        config["dataset"]["root"] = str(root)
        self.save(config)
        with self.assertRaisesRegex(ValueError, "incomplete or out of order"):
            prepare_replay(self.config_path, 0, self.output)
        self.assertFalse(self.output.exists())

    def test_cli_writes_replay_config_and_keeps_check_mode(self):
        main(["--check", str(self.config_path), "--resume", "--diagnostic"])
        self.assertFalse(self.output.exists())
        main(["--replay-from", str(self.config_path), "--episode", "0", "--output", str(self.output)])
        self.assertEqual(json.loads(self.output.read_text())["dataset"]["episode"], 0)

    def resume_arguments(self):
        cameras = Path(self.working.name) / "cameras.json"
        cameras.write_text(json.dumps(self.original["robot"]["cameras"]), encoding="utf-8")
        return argparse.Namespace(cameras=cameras, root=self.dataset_root, repo_id=self.original["dataset"]["repo_id"],
                                  episodes=1, episode_seconds=60, diagnostic=True, resume=True,
                                  resume_config=self.config_path, use_degrees=True,
                                  follower_port=self.original["robot"]["port"], follower_id=self.original["robot"]["id"],
                                  follower_calibration=Path(self.original["robot"]["calibration_dir"]),
                                  leader_port=self.original["teleop"]["port"], leader_id=self.original["teleop"]["id"],
                                  leader_calibration=Path(self.original["teleop"]["calibration_dir"]))

    def test_resume_preserves_both_arm_identities_and_calibration(self):
        args = self.resume_arguments()
        result = build(args)
        self.assertEqual(result["robot"], self.original["robot"])
        self.assertEqual(result["teleop"], self.original["teleop"])
        for field in ("follower_port", "follower_id", "follower_calibration",
                      "leader_port", "leader_id", "leader_calibration"):
            changed = copy.deepcopy(args)
            setattr(changed, field, Path(self.working.name) / "other-calibration" if field.endswith("calibration") else "different-identity")
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "differs from the original recording"):
                build(changed)

    def test_resume_rejects_missing_original_arm_identity(self):
        saved = copy.deepcopy(self.original)
        saved["teleop"].pop("calibration_dir")
        self.save(saved)
        with self.assertRaisesRegex(ValueError, "requires the original saved calibration_dir"):
            build(self.resume_arguments())


if __name__ == "__main__":
    unittest.main()
