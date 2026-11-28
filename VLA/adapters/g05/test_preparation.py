"""Synthetic CPU data checks; no real checkpoint is deserialized or model run."""
import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from types import ModuleType

import numpy as np

spec = importlib.util.spec_from_file_location("g05_prepare", Path(__file__).with_name("prepare_experiment.py"))
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)
CONTRACT = {"revision": prepare.REVISION, "signs": [1, -1, 1, 1, 1, 1], "offsets": [0, 90, 90, 0, 0, 0],
            "units": ["degree"] * 5 + ["percent_0_100"]}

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


class ConversionTests(unittest.TestCase):
    def test_affine_roundtrip_and_gripper_unchanged(self):
        values = np.array([[3, -34, 31, 56, -12, 13.4], [-20, 15, 60, -35, 20, 0]], np.float32)
        result = prepare.transform(values, CONTRACT)
        np.testing.assert_allclose(result[0], [3, 124, 121, 56, -12, 13.4])
        np.testing.assert_allclose(prepare.transform(result, CONTRACT, inverse=True), values, atol=1e-5)
        np.testing.assert_array_equal(result[:, -1], values[:, -1])

    def test_invalid_units_and_nonfinite_rejected(self):
        for values in ([0, 0, 0, 0, 0, 101], [0, float("nan"), 0, 0, 0, 1]):
            with self.assertRaises(ValueError):
                prepare.transform(values, CONTRACT)

    def test_negative_joint_statistics_reverse_quantiles(self):
        values = np.array([[i, 2*i, 3*i, 4*i, 5*i, 30] for i in range(10)], np.float32)
        measured = {"min": values.min(0).tolist(), "max": values.max(0).tolist(),
                    "mean": values.mean(0).tolist(), "std": values.std(0).tolist(), "count": [len(values)]}
        for q in (1, 10, 50, 90, 99):
            measured[f"q{q:02d}"] = np.quantile(values, q/100, axis=0).tolist()
        transformed = prepare.transform_stats({"observation.state": measured, "action": measured}, CONTRACT)
        actual = prepare.transform(values, CONTRACT)
        for key in ("observation.state", "action"):
            np.testing.assert_allclose(transformed[key]["mean"], actual.mean(0), atol=1e-6)
            np.testing.assert_allclose(transformed[key]["std"], actual.std(0), atol=1e-6)
            np.testing.assert_allclose(transformed[key]["q01"], np.quantile(actual, .01, axis=0), atol=1e-6)

    def test_actual_official_subset_data_and_episode_stats(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            features = {key: {"dtype": "float32", "shape": (6,), "names": prepare.JOINTS} for key in ("observation.state", "action")}
            dataset = LeRobotDataset.create("local/synthetic-g05", fps=30, features=features,
                                            root=raw, robot_type="so_follower", use_videos=False)
            for episode in range(3):
                for frame in range(4):
                    values = np.array([episode*10 + frame, -20+frame, 30+episode, 0, 0, 30], np.float32)
                    dataset.add_frame({"observation.state": values, "action": values.copy(), "task": "把小麻花递给我。"})
                dataset.save_episode()
            dataset.finalize()
            original_hashes = {str(p): prepare.sha256(p) for p in raw.rglob("*") if p.is_file()}
            source = {"root": str(raw), "repo_id": "local/synthetic-g05", "fixture": "synthetic; no cameras or robot"}
            output = Path(prepare.convert_subset(source, [0, 2], root / "converted/selected", CONTRACT))
            tables = [pq.read_table(p) for p in (output / "data").rglob("*.parquet")]
            rows = [r for table in tables for r in table.to_pylist()]
            self.assertEqual(len(rows), 8)
            self.assertEqual({r["episode_index"] for r in rows}, {0, 1})
            np.testing.assert_allclose(rows[0]["observation.state"], [0, 110, 120, 0, 0, 30])
            stats = json.loads((output / "meta/stats.json").read_text())
            converted = np.array([r["observation.state"] for r in rows])
            np.testing.assert_allclose(stats["observation.state"]["mean"], converted.mean(0), atol=1e-6)
            episodes = [r for p in (output / "meta/episodes").rglob("*.parquet") for r in pq.read_table(p).to_pylist()]
            np.testing.assert_allclose(episodes[0]["stats/observation.state/mean"], converted[:4].mean(0), atol=1e-6)
            reloaded = LeRobotDataset("local/synthetic-g05_selected", root=output, download_videos=False)
            np.testing.assert_allclose(reloaded[0]["observation.state"].numpy(), [0, 110, 120, 0, 0, 30])
            self.assertEqual(json.loads((output / "course-provenance.json").read_text())["episode_map"],
                             [{"original_episode": 0, "exported_episode": 0}, {"original_episode": 2, "exported_episode": 1}])
            self.assertEqual(original_hashes, {str(p): prepare.sha256(p) for p in raw.rglob("*") if p.is_file()})


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.upstream = self.root / "upstream"
        (self.upstream / "configs/task").mkdir(parents=True)
        (self.upstream / "configs/data").mkdir(parents=True)
        (self.upstream / "configs/task/so100.yaml").write_text("defaults: []\nmodel: {}\n")
        images = [{"key": key, "raw_shape": [3, 480, 640]} for key in ("exterior", "wrist_left", "wrist_right")]
        (self.upstream / "configs/data/so100.yaml").write_text(json.dumps({"embodiment_datasets": {"so100": {"shape_meta": {"images": images}}}}))
        checkpoint = self.root / "fake-run/checkpoints/model.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"FAKE checkpoint never loaded")
        stats = self.root / "fake-run/dataset_stats.json"
        stats.write_text(json.dumps({"so100": {kind: {"right_arm": {"global_q01": [0]*6, "global_q99": [100]*6}}
                                            for kind in ("state", "action")}}))
        self.manifest = {"schema_version": 1, "experiment_name": "fixture", "checkpoint": str(checkpoint),
                         "base_stats": str(stats), "steps": 2000, "batch": 4,
                         "train": {"episodes": [4, 2, 0, 3, 1]}, "development": {"episodes": [0]}}
        features = {"observation.images.top": {"shape": [480, 640, 3]}, "observation.images.wrist": {"shape": [480, 640, 3]}}
        self.sources = []
        for split, count in (("train", 5), ("dev", 1)):
            self.sources.append({"root": str(self.root / split), "repo_id": f"local/{split}",
                "info": {"total_episodes": count, "features": features, "fps": 30},
                "member_provenance": {i: {"root": str(self.root / f"raw-{split}"), "original_episode": i, "batch": split} for i in range(count)}})

    def tearDown(self):
        self.tmp.cleanup()

    def plan(self):
        with mock.patch.object(prepare, "dataset_source", side_effect=self.sources):
            return prepare.build_plan(self.manifest, self.upstream, self.root / "new-output", CONTRACT)

    def test_common_base_nested_members_and_independent_development(self):
        import yaml
        plan, files = self.plan()
        self.assertEqual([len(b["members"]) for b in plan["branches"]], [0, 1, 5])
        self.assertEqual(plan["branches"][1]["members"], plan["branches"][2]["members"][:1])
        self.assertEqual(len({b["checkpoint_sha256"] for b in plan["branches"]}), 1)
        cfg = yaml.safe_load(files["configs/task/fixture/g05-1.yaml"])
        self.assertEqual(cfg["data"]["val_set_proportion"], 0)
        self.assertIsNone(cfg["logger"]["type"])
        self.assertEqual(cfg["logger"]["mode"], "disabled")
        self.assertIsNone(cfg["resume_ckpt"])
        self.assertFalse(cfg["model"]["use_pretrained_norm_stats"])
        self.assertEqual(cfg["data"]["embodiment_datasets"]["so100"]["type"], "VLA.adapters.g05.dataset.CourseSO101Dataset")

    def test_duplicate_members_and_batch_leakage_rejected(self):
        self.manifest["train"]["episodes"] = [0] * 5
        with self.assertRaisesRegex(ValueError, "exactly five"):
            self.plan()
        self.manifest["train"]["episodes"] = list(range(5))
        self.sources[1]["member_provenance"][0]["batch"] = "train"
        with self.assertRaisesRegex(ValueError, "batches cross"):
            self.plan()

    def test_existing_upstream_task_is_preserved(self):
        target = self.upstream / "configs/task/fixture/g05-1.yaml"
        target.parent.mkdir()
        target.write_text("user WIP")
        with self.assertRaisesRegex(ValueError, "Preserve"):
            self.plan()
        self.assertEqual(target.read_text(), "user WIP")


class AdapterContractTests(unittest.TestCase):
    def test_real_adapter_selects_independent_roots_without_automatic_split(self):
        # Fake upstream base captures kwargs; this test does not import/train G0.5.
        class FakeBase:
            def __init__(self, **kwargs):
                self.received = kwargs
        upstream = ModuleType("g05.data.so100_canonical_dataset")
        upstream.SO100CanonicalLerobotDatasetV3 = FakeBase
        with mock.patch.dict("sys.modules", {"g05.data.so100_canonical_dataset": upstream}):
            spec = importlib.util.spec_from_file_location("course_g05_adapter", Path(__file__).with_name("dataset.py"))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            train, dev = Path(tmp) / "train", Path(tmp) / "dev"
            for root in (train, dev):
                root.mkdir()
                (root / "course-provenance.json").write_text(json.dumps({"coordinate_convention": "official_g05_so100_model_frame", "contract": CONTRACT}))
            for training, expected in ((True, train), (False, dev)):
                adapter = module.CourseSO101Dataset([train], [dev], is_training_set=training)
                self.assertEqual(adapter.received["dataset_dirs"], [str(expected.resolve())])
                self.assertEqual(adapter.received["val_set_proportion"], 0)
            with self.assertRaisesRegex(ValueError, "Disable"):
                module.CourseSO101Dataset([train], [dev], val_set_proportion=.05)


class SourceContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.raw = cls.root / "raw"
        cls.recording = make_recording(cls.raw, "local/raw", "把小麻花递给我。")
        cls.source = {"root": str(cls.raw), "repo_id": "local/raw", "recording_config": str(cls.recording), "batch": "mahua-train"}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_actual_complete_source_passes_canonical_recording_preflight(self):
        source = prepare.dataset_source(self.source)
        self.assertEqual(source["info"]["total_episodes"], 1)
        self.assertEqual(source["member_provenance"][0]["root"], str(self.raw.resolve()))

    def test_same_repo_id_different_raw_root_rejected(self):
        import shutil
        other = self.root / "copied-raw"
        shutil.copytree(self.raw, other)
        try:
            with self.assertRaisesRegex(ValueError, "dataset.root"):
                prepare.dataset_source({**self.source, "root": str(other)})
        finally:
            shutil.rmtree(other)

    def test_actual_recording_wrong_arm_camera_units_and_task_rejected(self):
        original = json.loads(self.recording.read_text(encoding="utf-8"))
        for edit in (lambda c: c["robot"].update(type="so100_follower"),
                     lambda c: c["teleop"].update(type="so100_leader"),
                     lambda c: c["robot"]["cameras"]["top"].update(fourcc="YUYV"),
                     lambda c: c["robot"].update(use_degrees=False),
                     lambda c: c["dataset"].update(single_task="把南瓜仁酥递给我。")):
            cfg = copy.deepcopy(original)
            edit(cfg)
            path = self.root / "changed-recording.json"
            path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare.dataset_source({**self.source, "recording_config": str(path)})

    def test_incomplete_frames_rejected_without_a_hub_request(self):
        import shutil
        import pyarrow.parquet as pq
        other = self.root / "missing-frame"
        shutil.copytree(self.raw, other)
        try:
            path = next((other / "data").rglob("*.parquet"))
            table = pq.read_table(path)
            pq.write_table(table.slice(0, len(table)-1), path)
            with mock.patch("huggingface_hub.HfApi.dataset_info", side_effect=AssertionError("Network forbidden")):
                with self.assertRaisesRegex(ValueError, "frame count"):
                    prepare.convert_subset({"root": str(other), "repo_id": "local/raw"}, [0], self.root / "never-written", CONTRACT)
            self.assertFalse((self.root / "never-written").exists())
        finally:
            shutil.rmtree(other)

    def test_existing_unreferenced_video_does_not_hide_missing_reference(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        raw = self.root / "bad-video-reference"
        make_recording(raw, "local/bad-video-reference", "把小麻花递给我。", video=True)
        path = next((raw / "meta/episodes").rglob("*.parquet"))
        table = pq.read_table(path)
        rows = table.to_pylist()
        rows[0]["videos/observation.images.top/file_index"] = 999
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
        self.assertTrue(list((raw / "videos/observation.images.top").rglob("*.mp4")))
        with self.assertRaisesRegex(ValueError, "Referenced local video"):
            prepare.local_dataset_files(raw)

    def test_missing_metadata_reader_fallback_is_explicitly_disabled(self):
        from lerobot.datasets import lerobot_dataset, dataset_metadata
        with prepare.local_dataset_operations():
            for call in (lambda: lerobot_dataset.get_safe_version("local/raw", "v3.0"),
                         lambda: dataset_metadata.get_safe_version("local/raw", "v3.0"),
                         lambda: dataset_metadata.LeRobotDatasetMetadata._pull_from_repo(None),
                         lambda: lerobot_dataset.LeRobotDataset._download(None)):
                with self.assertRaisesRegex(ValueError, "Hub downloads are disabled"):
                    call()

    def test_real_ep17_export_source_hashes_and_root_boundaries(self):
        from VLA.collection.prepare_data import export
        from VLA.collection.record_config import TASKS
        folder = self.root / "export-fixture"
        folder.mkdir()
        manifest = {"train_repo_id": "local/export-train", "dev_repo_id": "local/export-dev", "sources": []}
        for snack, task in TASKS.items():
            for split in ("train", "dev"):
                raw = folder / (snack + "-" + split)
                recording = make_recording(raw, "local/" + raw.name, task)
                manifest["sources"].append({"root": str(raw), "repo_id": "local/" + raw.name,
                    "snack": snack, "split": split, "batch": raw.name, "episodes": [0], "recording_config": str(recording)})
        output = folder / "ep17"
        export(manifest, output, apply=True, expected={"train": 1, "dev": 1}, require_recording_configs=True)
        source = {"root": str(output / "train"), "repo_id": manifest["train_repo_id"],
            "recording_config": manifest["sources"][0]["recording_config"], "split": "train", "episode_map": str(output / "episode-map.json")}
        checked = prepare.dataset_source(source)
        self.assertEqual(len(checked["member_provenance"]), 3)
        bad_id = {**source, "repo_id": "local/other-train"}
        with self.assertRaisesRegex(ValueError, "dataset ID"):
            prepare.dataset_source(bad_id)
        config_path = Path(source["recording_config"])
        changed = json.loads(config_path.read_text(encoding="utf-8"))
        changed["robot"]["cameras"]["wrist"]["rotation"] = 0
        config_path.write_text(json.dumps(changed, ensure_ascii=False), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash/root/repo"):
            prepare.dataset_source(source)


if __name__ == "__main__":
    unittest.main()
