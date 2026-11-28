"""Offline CPU checks, including actual LeRobot 0.6.1 dataset split/merge.

Fixtures contain synthetic joint/action values and two 640x480 image streams. They
are not robot recordings, model runs, or a test of production video encoding.
"""
import copy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .prepare_data import JOINT_FIELDS, export, normalize_manifest, recording_provenance, validate_manifest


def manifest_at(root):
    sources = []
    for group, split, count in (("old", "train", 120), ("old", "dev", 30),
                                ("new", "train", 36), ("new", "dev", 12)):
        sources.append({"id": f"{group}-{split}", "group": group, "split": split,
                        "root": str(root / f"{group}-{split}"), "repo_id": f"fixture/{group}-{split}",
                        "episodes": [{"episode": i, "batch": f"{group}-{split}"} for i in range(count)]})
    return {"schema_version": 2, "training_repo_id": "fixture/recovery-train", "sources": sources}


def create_synthetic_fixture(root):
    """Create real local LeRobot data plus explicitly synthetic recording evidence."""
    import datasets
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    datasets.disable_progress_bars()
    manifest = manifest_at(root)
    features = {name: {"dtype": "float32", "shape": (6,), "names": JOINT_FIELDS}
                for name in ("observation.state", "action")}
    features.update({f"observation.images.{camera}": {"dtype": "image", "shape": (480, 640, 3),
                                                     "names": ["height", "width", "channels"]}
                     for camera in ("top", "wrist")})
    cameras = {name: {"type": "opencv", "index_or_path": index, "width": 640, "height": 480,
                       "fps": 30, "fourcc": "MJPG", "rotation": rotation}
               for name, index, rotation in (("top", 0, 0), ("wrist", 4, 180))}

    def saved_record(path, data_root, repo_id):
        config = {"robot": {"type": "so101_follower", "port": "SYNTHETIC-NO-DEVICE", "id": "synthetic-follower",
                             "calibration_dir": "calibration/follower", "use_degrees": True, "cameras": cameras},
                  "teleop": {"type": "so101_leader", "port": "SYNTHETIC-NO-LEADER", "id": "synthetic-leader",
                              "calibration_dir": "calibration/leader", "use_degrees": True},
                  "dataset": {"root": str(data_root), "repo_id": repo_id, "single_task": "把小麻花递给我。",
                               "fps": 30, "push_to_hub": False, "num_episodes": 5}}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config, ensure_ascii=False))
        return path

    for source in manifest["sources"]:
        value = (1 if source["group"] == "old" else 3) if source["split"] == "train" else 1000
        dataset = LeRobotDataset.create(source["repo_id"], fps=30, features=features,
                                        root=Path(source["root"]), robot_type="so101_follower", use_videos=False)
        for episode in range(len(source["episodes"]) + 1):
            observed = value if episode < len(source["episodes"]) else 9999
            for frame in range(2):
                dataset.add_frame({"observation.state": np.full(6, observed, dtype=np.float32),
                                   "action": np.full(6, observed, dtype=np.float32),
                                   "observation.images.top": np.full((480, 640, 3), frame + 5, dtype=np.uint8),
                                   "observation.images.wrist": np.full((480, 640, 3), frame + 15, dtype=np.uint8),
                                   "task": "把小麻花递给我。"})
            dataset.save_episode()
        dataset.finalize()
        if source["group"] == "new":
            source["recording_config"] = str(saved_record(root / "recordings" / (source["id"] + ".json"),
                                                         source["root"], source["repo_id"]))
    parent_rows, original_records, original_sources = [], [], []
    for source in manifest["sources"][:2]:
        original_root = root / ("ep17-raw-" + source["split"])
        original_repo = "fixture/ep17-raw-" + source["split"]
        path = saved_record(root / "recordings" / ("ep17-" + source["split"] + ".json"), original_root, original_repo)
        original_records.append({"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()})
        original_sources.append({"root": str(original_root), "repo_id": original_repo,
                                 "recording_config": str(path), "split": source["split"]})
        for row in source["episodes"]:
            parent_rows.append({"root": str(original_root), "repoId": original_repo,
                                "originalEpisode": row["episode"] + (120 if source["split"] == "dev" else 0),
                                "exportedEpisode": row["episode"], "split": source["split"],
                                "batch": row["batch"], "snack": "mahua"})
    parent_map = root / "ep17-history/episode-map.json"
    parent_map.parent.mkdir(parents=True, exist_ok=True)
    parent_map.write_text(json.dumps({"episodeMap": parent_rows,
                                      "recordingConvention": {"use_degrees": True, "gripper_scale": "0-100",
                                                              "features": "named state/action order from dataset"},
                                      "sourceMetadataHashes": original_records,
                                      "manifestSha256": "synthetic-parent-manifest"}))
    (parent_map.parent / "source-manifest.json").write_text(json.dumps({"train_repo_id": "fixture/old-train",
                                                                       "dev_repo_id": "fixture/old-dev", "sources": original_sources}))
    for source in manifest["sources"][:2]:
        source["episode_map"] = str(parent_map)
    second = copy.deepcopy(manifest["sources"][2])
    second["id"] = "new-train-b"
    second["episodes"] = second["episodes"][18:]
    manifest["sources"][2]["episodes"] = manifest["sources"][2]["episodes"][:18]
    manifest["sources"].append(second)
    return manifest


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = manifest_at(self.root)

    def test_legacy_normalization_preserves_episode_indices(self):
        legacy = {"training_repo_id": "fixture/train", "sources": {}}
        for group, train, dev in (("old", 120, 30), ("new", 36, 12)):
            legacy["sources"][group] = {"root": str(self.root / group), "repo_id": f"fixture/{group}",
                                       "train": [{"episode": i, "batch": f"{group}-train"} for i in range(train)],
                                       "dev": [{"episode": i, "batch": f"{group}-dev"} for i in range(train, train + dev)]}
        normalized = normalize_manifest(legacy)
        rows = validate_manifest(legacy)
        self.assertEqual(normalized["schema_version"], 2)
        self.assertEqual(len(rows), 198)
        self.assertEqual([r["originalEpisode"] for r in rows if r["source"] == "old" and r["split"] == "dev"], list(range(120, 150)))
        self.assertEqual(sorted(r["mergedTrainEpisode"] for r in rows if r["split"] == "train"), list(range(156)))

    def test_identity_is_root_plus_episode_across_aliases(self):
        self.manifest["sources"][2]["root"] = str(self.root / "old-train" / ".." / "old-train")
        self.manifest["sources"][2]["repo_id"] = "fixture/old-train"
        with self.assertRaisesRegex(ValueError, r"root \+ episode"):
            validate_manifest(self.manifest)

    def test_batch_cannot_cross_any_partition(self):
        self.manifest["sources"][3]["episodes"][0]["batch"] = "old-train"
        with self.assertRaisesRegex(ValueError, "batch ID"):
            validate_manifest(self.manifest)

    def test_invalid_counts_types_and_ids_are_rejected(self):
        for field, value in (("episodes", []), ("id", "../escape"), ("split", "test")):
            data = copy.deepcopy(self.manifest)
            data["sources"][0][field] = value
            with self.assertRaises(ValueError):
                validate_manifest(data)
        self.manifest["sources"][0]["episodes"][0]["episode"] = True
        with self.assertRaises(ValueError):
            validate_manifest(self.manifest)

    def test_lineage_missing_mismatched_or_aliased_origin_is_rejected(self):
        source = self.manifest["sources"][0]
        path = self.root / "ep17.json"
        source["episode_map"] = str(path)
        with self.assertRaisesRegex(ValueError, "Missing source"):
            validate_manifest(self.manifest)
        rows = [{"root": str(self.root / "raw"), "originalEpisode": i,
                 "exportedEpisode": i, "split": "train", "batch": "old-train"} for i in range(120)]
        path.write_text(json.dumps({"episodeMap": rows}))
        self.assertEqual(validate_manifest(self.manifest)[0]["lineage"]["episode"], rows[0])
        rows[1]["originalEpisode"] = 0
        path.write_text(json.dumps({"episodeMap": rows}))
        with self.assertRaisesRegex(ValueError, "original episode"):
            validate_manifest(self.manifest)
        rows[1]["originalEpisode"] = 1
        rows[0]["batch"] = "different"
        path.write_text(json.dumps({"episodeMap": rows}))
        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_manifest(self.manifest)

    def test_dry_run_does_not_create_output_and_existing_is_rejected(self):
        output = self.root / "export"
        self.assertEqual(export(self.manifest, output)["training"], 156)
        self.assertFalse(output.exists())
        output.mkdir()
        with self.assertRaisesRegex(ValueError, "new output"):
            export(self.manifest, output)


class ActualDatasetTests(unittest.TestCase):
    def test_offline_multisource_export_preserves_lineage_images_and_train_stats(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = create_synthetic_fixture(root)
            before = {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
                      for p in root.rglob("*") if p.is_file()}
            output = root / "export"
            # Any attempted socket connection is an actual failure, not a mock
            # dataset operation. All split/merge/data reads below remain real.
            with patch("socket.socket.connect", side_effect=AssertionError("Network forbidden in CPU test")):
                result = export(manifest, output, apply=True)
                merged = LeRobotDataset("fixture/recovery-train", root=output / "train")
                self.assertEqual(merged.meta.total_episodes, 156)
                self.assertEqual(merged.meta.total_frames, 312)
                self.assertAlmostEqual(float(merged.meta.stats["observation.state"]["mean"][0]), (120 + 36 * 3) / 156, places=5)
                self.assertEqual(set(merged.meta.camera_keys), {"observation.images.top", "observation.images.wrist"})
                self.assertEqual(tuple(merged[0]["observation.images.top"].shape), (3, 480, 640))
                self.assertEqual(merged.meta.tasks.index.tolist(), ["把小麻花递给我。"])
            self.assertEqual(len(result["episodeMap"]), 198)
            self.assertEqual(len([row for row in result["episodeMap"] if "lineage" in row]), 150)
            self.assertEqual(len(result["sourceMetadataHashes"]), 5)
            self.assertTrue(result["recordingConvention"]["use_degrees"])
            self.assertEqual(result["recordingConvention"]["gripper_scale"], "0-100")
            self.assertEqual(set(result["sourceRecordingProvenance"]), {source["id"] for source in manifest["sources"]})
            self.assertEqual(result["derivedDatasets"]["train"], {"root": str(output / "train"),
                             "repo_id": manifest["training_repo_id"], "total_episodes": 156})
            dev_old = [row for row in result["episodeMap"] if row["source"] == "old" and row["split"] == "dev"]
            self.assertEqual(dev_old[0]["originalEpisode"], 0)
            self.assertEqual(dev_old[0]["lineage"]["episode"]["originalEpisode"], 120)
            self.assertIsNone(dev_old[0]["mergedTrainEpisode"])
            self.assertTrue((output / "old/dev/meta/stats.json").is_file())
            self.assertTrue((output / "new/dev/meta/stats.json").is_file())
            for name, digest in before.items():
                self.assertEqual(sha256((root / name).read_bytes()).hexdigest(), digest, name)
            self.assertEqual(json.loads((output / "normalized-source-manifest.json").read_text())["schema_version"], 2)

    def test_missing_input_is_rejected_without_output_or_network(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")):
                with self.assertRaisesRegex(ValueError, "Missing local dataset"):
                    export(manifest_at(root), root / "export", apply=True)
            self.assertFalse((root / "export").exists())
            self.assertFalse((root / "old-train").exists())


class RecordingProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = {"root": str(self.root / "raw"), "repo_id": "fixture/raw"}
        features = {key: {"dtype": "float32", "shape": [6], "names": JOINT_FIELDS}
                    for key in ("observation.state", "action")}
        features.update({"observation.images." + name: {"dtype": "image", "shape": [480, 640, 3]}
                         for name in ("top", "wrist")})
        self.dataset = SimpleNamespace(meta=SimpleNamespace(robot_type="so_follower", fps=30, features=features,
                                                            tasks=SimpleNamespace(index=["把小麻花递给我。"])))
        cameras = {name: {"type": "opencv", "index_or_path": index, "width": 640, "height": 480,
                           "fps": 30, "fourcc": "MJPG", "rotation": rotation}
                   for name, index, rotation in (("top", 0, 0), ("wrist", 4, 180))}
        self.config = {"robot": {"type": "so101_follower", "port": "SYNTHETIC-NONE", "id": "follower",
                                  "calibration_dir": "calibration/follower", "use_degrees": True, "cameras": cameras},
                       "teleop": {"type": "so101_leader", "port": "SYNTHETIC-NONE", "id": "leader",
                                   "calibration_dir": "calibration/leader", "use_degrees": True},
                       "dataset": {"root": self.source["root"], "repo_id": "fixture/raw", "fps": 30,
                                    "single_task": "把小麻花递给我。", "push_to_hub": False}}

    def save(self, name, config):
        path = self.root / name
        path.write_text(json.dumps(config))
        return str(path)

    def test_raw_sources_require_saved_recording_evidence(self):
        with self.assertRaisesRegex(ValueError, "Supply saved recording_config"):
            recording_provenance(self.source, self.dataset)

    def test_units_are_explicit_and_known_false_is_preserved(self):
        config = copy.deepcopy(self.config)
        config["robot"]["use_degrees"] = config["teleop"]["use_degrees"] = False
        self.source["recording_config"] = self.save("legacy.json", config)
        self.assertFalse(recording_provenance(self.source, self.dataset)["recordingConvention"]["use_degrees"])
        config["robot"].pop("use_degrees")
        self.source["recording_config"] = self.save("unknown.json", config)
        with self.assertRaisesRegex(ValueError, "Explicit saved use_degrees"):
            recording_provenance(self.source, self.dataset)

    def test_conflicting_units_or_camera_rotation_are_rejected(self):
        first = self.save("first.json", self.config)
        changed = copy.deepcopy(self.config)
        changed["robot"]["use_degrees"] = changed["teleop"]["use_degrees"] = False
        self.source["recording_configs"] = [first, self.save("mixed.json", changed)]
        with self.assertRaisesRegex(ValueError, "mixed recording unit"):
            recording_provenance(self.source, self.dataset)
        changed = copy.deepcopy(self.config)
        changed["robot"]["cameras"]["wrist"]["rotation"] = 0
        self.source["recording_configs"] = [first, self.save("rotated.json", changed)]
        with self.assertRaisesRegex(ValueError, "including rotation"):
            recording_provenance(self.source, self.dataset)

    def test_wrong_recording_identity_or_task_is_rejected(self):
        for field, value in (("root", str(self.root / "other")), ("repo_id", "fixture/other"),
                              ("single_task", "把南瓜仁酥递给我。")):
            config = copy.deepcopy(self.config)
            config["dataset"][field] = value
            self.source["recording_config"] = self.save(field + ".json", config)
            with self.assertRaises(ValueError):
                recording_provenance(self.source, self.dataset)


def integration_fixture(root, rollout_tools):
    """CLI integration: real synthetic export -> dummy saved package -> config.

    The output is retained for inspection. No model/hardware runner is invoked.
    """
    import os
    import subprocess
    import sys
    import draccus
    from lerobot.configs import FeatureType, PreTrainedConfig
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.utils.feature_utils import dataset_to_policy_features
    root = root.expanduser().resolve()
    if root.exists():
        raise ValueError("Use a new synthetic integration fixture directory")
    root.mkdir(parents=True)
    manifest = create_synthetic_fixture(root)
    manifest_path = root / "recovery-splits.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    environment = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                   "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    output = root / "export"
    command = [sys.executable, "-m", "VLA.recovery.prepare_data", "--manifest", str(manifest_path),
               "--output", str(output), "--apply"]
    completed = subprocess.run(command, env=environment, text=True, capture_output=True)
    (root / "export-cli.log").write_text(completed.stdout + completed.stderr)
    if completed.returncode:
        raise RuntimeError(f"Synthetic export CLI failed; inspect {root / 'export-cli.log'}")
    info = json.loads((output / "train/meta/info.json").read_text())
    features = dataset_to_policy_features(info["features"])
    config = SmolVLAConfig(device="cpu")
    config.input_features = {key: value for key, value in features.items() if value.type != FeatureType.ACTION}
    config.output_features = {key: value for key, value in features.items() if value.type == FeatureType.ACTION}
    checkpoint = root / "synthetic-C1/pretrained_model"
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text(json.dumps(draccus.encode(config, PreTrainedConfig), default=str))
    (checkpoint / "model.safetensors").write_bytes(b"SYNTHETIC DUMMY BYTES; NOT VALID MODEL WEIGHTS")
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        (checkpoint / name).write_text(json.dumps({"steps": []}))
    recording = root / "recordings/ep17-train.json"
    rollout = root / "synthetic-rollout.json"
    command = [sys.executable, str(rollout_tools / "prepare_rollout.py"), "--checkpoint", str(checkpoint),
               "--recording-config", str(recording), "--root", str(output / "train"),
               "--repo-id", manifest["training_repo_id"], "--duration", "60", "--action-steps", "10",
               "--device", "cpu", "--config", str(rollout)]
    completed = subprocess.run(command, env=environment, text=True, capture_output=True)
    (root / "rollout-cli.log").write_text(completed.stdout + completed.stderr)
    if completed.returncode:
        raise RuntimeError(f"Synthetic rollout CLI failed; inspect {root / 'rollout-cli.log'}")
    result = json.loads(rollout.read_text())
    assert result["robot"]["use_degrees"] is True
    assert result["return_to_initial_position"] is False
    assert "teleop" not in result
    assert result["policy"]["n_action_steps"] == 10
    (root / "SYNTHETIC-ONLY.md").write_text(
        "CPU integration fixture only: synthetic images/actions and invalid dummy model bytes.\n"
        "Actual LeRobot export and RolloutConfig generation completed; no model, device, replay or rollout ran.\n")
    print(json.dumps({"fixture": str(root), "training_episodes": 156, "lineage_episodes": 150,
                      "export_cli": True, "rollout_prepare_cli": True,
                      "model_loaded": False, "hardware_opened": False}, indent=2))


if __name__ == "__main__":
    import sys
    if "--integration-fixture" in sys.argv:
        import argparse
        parser = argparse.ArgumentParser(description="Retained synthetic CPU cross-tool integration; never runs a model")
        parser.add_argument("--integration-fixture", type=Path, required=True)
        parser.add_argument("--rollout-tools", type=Path, default=Path(__file__).resolve().parents[1] / "training")
        args = parser.parse_args()
        integration_fixture(args.integration_fixture, args.rollout_tools)
    else:
        unittest.main()
