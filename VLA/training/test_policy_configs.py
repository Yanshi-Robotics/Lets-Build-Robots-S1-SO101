"""CPU schema checks with synthetic metadata and dummy weight bytes, never real model loading."""
from __future__ import annotations

import json
import contextlib
import io
from hashlib import sha256
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import draccus
import pandas as pd

import prepare_policy
import prepare_rollout
import prepare_smolvla
from preparation_common import JOINT_FIELDS, TASKS, dataset_contract, write_new_json


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, default=str), encoding="utf-8")


class ConfigTests(unittest.TestCase):
    """No episodes, camera frames or valid tensors are represented by these fixtures."""
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="so101-synthetic-configs-")
        self.addCleanup(self.temporary.cleanup)
        self.home = Path(self.temporary.name)
        self.root = self.home / "export/train"
        self.raw = self.home / "raw"
        features = {k: {"dtype": "float32", "shape": [6], "names": JOINT_FIELDS} for k in ("observation.state", "action")}
        features.update({"observation.images." + k: {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channels"]} for k in ("top", "wrist")})
        dump(self.root / "meta/info.json", {"features": features, "fps": 30, "robot_type": "so_follower", "total_episodes": 120})
        dump(self.root / "meta/stats.json", {key: {"mean": [0.] * 6, "std": [1.] * 6, "min": [-2.] * 6, "max": [2.] * 6, "q01": [-1.] * 6, "q99": [1.] * 6} for key in ("observation.state", "action")})
        pd.DataFrame({"task_index": [0, 1, 2]}, index=sorted(TASKS)).to_parquet(self.root / "meta/tasks.parquet")
        self.recording = self.home / "recording.json"
        cameras = {k: {"type": "opencv", "index_or_path": i, "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0 if k == "top" else 180} for i, k in enumerate(("top", "wrist"))}
        dump(self.recording, {"robot": {"type": "so101_follower", "id": "synthetic-follower", "port": "SYNTHETIC-NO-DEVICE", "calibration_dir": "calibration/follower", "use_degrees": True, "cameras": cameras}, "teleop": {"type": "so101_leader", "use_degrees": True}, "dataset": {"root": str(self.raw), "repo_id": "local/synthetic-raw", "fps": 30, "single_task": sorted(TASKS)[0]}})
        self.camera_convention={name:{key:camera[key] for key in ("type","width","height","fps","fourcc","rotation")} for name,camera in cameras.items()}
        dump(self.root.parent / "episode-map.json", {"recordingConvention": {"use_degrees": True, "gripper_scale": "0-100"},
             "recordingCameraConvention":self.camera_convention,
             "sourceMetadataHashes":[{"path":str(self.recording),"sha256":sha256(self.recording.read_bytes()).hexdigest()}],
             "episodeMap": [{"root": str(self.raw), "split": "train", "originalEpisode": i, "exportedEpisode": i} for i in range(120)]})
        dump(self.root.parent / "source-manifest.json", {"train_repo_id": "local/synthetic-train"})
        self.revision = "1" * 40
        self.base = self.home / "base"
        self.base.mkdir()
        (self.base / "model.safetensors").write_bytes(b"SYNTHETIC NOT A REAL MODEL")

    def policy(self, kind="pi05", **kwargs):
        return prepare_policy.prepare(kind, self.base, self.revision, "local/synthetic-train", self.root, self.home / "new-output", self.recording, device="cpu", **kwargs)

    def pi05(self):
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies.pi05.configuration_pi05 import PI05Config
        dump(self.base / "config.json", draccus.encode(PI05Config(device="cpu"), PreTrainedConfig))
        for filename in ("policy_preprocessor.json", "policy_postprocessor.json"):
            dump(self.base / filename, {"steps": []})

    def saved(self):
        self.pi05()
        config = self.policy()["policy"]
        dump(self.base / "config.json", config)
        for filename in ("policy_preprocessor.json", "policy_postprocessor.json"):
            dump(self.base / filename, {"steps": []})

    def rollout(self, **kwargs):
        return prepare_rollout.prepare(self.base, self.recording, self.root, "local/synthetic-train", kwargs.pop("duration", 60), device="cpu", **kwargs)

    def test_pi05_schema_and_absolute_quantile_training(self):
        self.pi05()
        with patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")):
            config = self.policy()
        from lerobot.configs.train import TrainPipelineConfig
        decoded = draccus.decode(TrainPipelineConfig, config)
        self.assertEqual(decoded.policy.type, "pi05")
        self.assertEqual(config["policy"]["action_feature_names"], JOINT_FIELDS)
        self.assertFalse(config["policy"]["use_relative_actions"])
        self.assertEqual(config["policy"]["normalization_mapping"]["STATE"], "QUANTILES")
        self.assertEqual(config["dataset"]["root"], str(self.root))
        self.assertTrue(decoded.dataset.image_transforms.enable)
        self.assertEqual(decoded.dataset.image_transforms.tfs["affine"].weight, 0.0)
        for tf_name in ("brightness", "contrast", "saturation", "hue", "sharpness"):
            self.assertEqual(decoded.dataset.image_transforms.tfs[tf_name].weight, 1.0)
        self.assertFalse(config["wandb"]["enable"])
        self.assertFalse(config["save_checkpoint_to_hub"])

    def test_groot_raw_base_uses_base_model_path(self):
        dump(self.base / "config.json", {"model_type": "gr00t_n1_7"})
        for filename in ("processor_config.json", "statistics.json"):
            dump(self.base / filename, {})
        result = self.policy("groot")
        self.assertEqual(result["policy"]["base_model_path"], str(self.base))
        self.assertIsNone(result["policy"]["pretrained_path"])
        self.assertEqual(result["policy"]["embodiment_tag"], "new_embodiment")
        self.assertEqual(result["policy"]["report_to"], "none")
        self.assertFalse(result["policy"]["use_relative_actions"])

    def test_statistics_must_match_model(self):
        self.pi05()
        stats = json.loads((self.root / "meta/stats.json").read_text(encoding="utf-8"))
        del stats["action"]["q01"]
        dump(self.root / "meta/stats.json", stats)
        with self.assertRaisesRegex(ValueError, "q01"):
            self.policy()

    def test_joint_order_and_camera_names(self):
        self.pi05()
        original = json.loads((self.root / "meta/info.json").read_text(encoding="utf-8"))
        changed = json.loads(json.dumps(original))
        changed["features"]["action"]["names"] = list(reversed(JOINT_FIELDS))
        dump(self.root / "meta/info.json", changed)
        with self.assertRaisesRegex(ValueError, "named SO-101"):
            self.policy()
        changed = original
        changed["features"]["observation.images.front"] = changed["features"].pop("observation.images.top")
        dump(self.root / "meta/info.json", changed)
        with self.assertRaisesRegex(ValueError, "exactly observation.images"):
            self.policy()

    def test_unit_mismatch_or_unknown_units_rejected(self):
        self.pi05()
        record = json.loads(self.recording.read_text(encoding="utf-8"))
        record["robot"]["use_degrees"] = record["teleop"]["use_degrees"] = False
        dump(self.recording, record)
        with self.assertRaisesRegex(ValueError, "units differ"):
            self.policy()
        del record["robot"]["use_degrees"]
        dump(self.recording, record)
        with self.assertRaisesRegex(ValueError, "Explicit use_degrees"):
            self.policy()

    def test_missing_provenance_and_wrong_training_identity(self):
        self.pi05()
        dump(self.root.parent / "source-manifest.json", {"train_repo_id": "local/other"})
        with self.assertRaisesRegex(ValueError, "repo-id differs"):
            self.policy()
        dump(self.root.parent / "source-manifest.json", {"train_repo_id": "local/synthetic-train"})
        dump(self.root.parent / "episode-map.json", {"recordingConvention": {"use_degrees": True, "gripper_scale": "0-100"}, "episodeMap": []})
        with self.assertRaisesRegex(ValueError, "membership/count"):
            self.policy()

    def test_train_dev_source_episode_collision_rejected(self):
        self.pi05()
        mapping = json.loads((self.root.parent / "episode-map.json").read_text(encoding="utf-8"))
        mapping["episodeMap"].append({"root": str(self.raw), "split": "dev", "originalEpisode": 0, "exportedEpisode": 0})
        dump(self.root.parent / "episode-map.json", mapping)
        with self.assertRaisesRegex(ValueError, "crosses training/development"):
            self.policy()

    def test_unpinned_revision_and_missing_weights(self):
        self.pi05()
        with self.assertRaisesRegex(ValueError, "40-character"):
            prepare_policy.prepare("pi05", self.base, "main", "local/synthetic-train", self.root, self.home / "out", self.recording)
        with self.assertRaisesRegex(ValueError, "Missing local"):
            prepare_policy.prepare("pi05", self.home / "absent", self.revision, "local/synthetic-train", self.root, self.home / "out", self.recording)

    def test_rollout_no_leader_finite_no_scripted_return(self):
        self.saved()
        with patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")):
            result = self.rollout(action_steps=10)
        self.assertEqual(result["strategy"], {"type": "base"})
        self.assertEqual(result["inference"], {"type": "sync"})
        self.assertNotIn("teleop", result)
        self.assertNotIn("dataset", result)
        self.assertFalse(result["return_to_initial_position"])
        self.assertEqual(result["duration"], 60)
        self.assertTrue(result["robot"]["use_degrees"])
        self.assertEqual(result["policy"]["n_action_steps"], 10)
        self.assertEqual(result["task"], json.loads(self.recording.read_text(encoding="utf-8"))["dataset"]["single_task"])

    def test_smolvla_and_groot_saved_rollout_schemas(self):
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from preparation_common import policy_features
        cfg = SmolVLAConfig(device="cpu")
        cfg.input_features, cfg.output_features = policy_features(dataset_contract(self.root))
        dump(self.base / "config.json", draccus.encode(cfg, PreTrainedConfig))
        for filename in ("policy_preprocessor.json", "policy_postprocessor.json"):
            dump(self.base / filename, {"steps": []})
        self.assertEqual(self.rollout()["policy"]["type"], "smolvla")
        dump(self.base / "config.json", {"model_type": "gr00t_n1_7"})
        for filename in ("processor_config.json", "statistics.json"):
            dump(self.base / filename, {})
        generated = self.policy("groot")
        dump(self.base / "config.json", generated["policy"])
        self.assertEqual(self.rollout(action_steps=10)["policy"]["type"], "groot")

    def test_rollout_rejects_infinite_invalid_horizon_and_relative(self):
        self.saved()
        for duration in (0, -1, float("inf"), float("nan")):
            with self.assertRaisesRegex(ValueError, "finite positive"):
                self.rollout(duration=duration)
        with self.assertRaisesRegex(ValueError, "action-steps"):
            self.rollout(action_steps=51)
        cfg = json.loads((self.base / "config.json").read_text(encoding="utf-8"))
        cfg["use_relative_actions"] = True
        dump(self.base / "config.json", cfg)
        with self.assertRaisesRegex(ValueError, "relative-action"):
            self.rollout()

    def test_external_processor_state_rejected(self):
        self.saved()
        dump(self.base / "policy_preprocessor.json", {"steps": [{"registry_name":"normalizer_processor","state_file": "../external"}]})
        with self.assertRaisesRegex(ValueError, "external processor state"):
            self.rollout()

    def recovery_metadata(self):
        info=json.loads((self.root / "meta/info.json").read_text(encoding="utf-8"));info["total_episodes"]=156
        dump(self.root / "meta/info.json",info)
        dump(self.root.parent / "source-manifest.json", {"schema_version":2,"training_repo_id":"local/synthetic-train"})
        rows=[]
        for index in range(156):
            group="old" if index<120 else "new";local=index if group=="old" else index-120
            row={"source":group,"sourceId":group+"-train","root":str(self.home/group),"originalEpisode":local,
                 "exportedEpisode":local,"mergedTrainEpisode":index,"split":"train"}
            if group=="old":row["lineage"]={"episode":{"root":str(self.raw),"originalEpisode":local}}
            rows.append(row)
        dump(self.root.parent / "episode-map.json", {"schema_version":2,"recordingConvention":{"use_degrees":True,"gripper_scale":"0-100"},
             "episodeMap":rows,"derivedDatasets":{"train":{"root":str(self.root),"repo_id":"local/synthetic-train","total_episodes":156}},
             "recordingCameraConvention":self.camera_convention,
             "sourceRecordingProvenance":{sid:{"recordingConfigs":[{"path":str(self.recording),"sha256":sha256(self.recording.read_bytes()).hexdigest(),
                    "root":str(self.raw),"repoId":"local/synthetic-raw"}]} for sid in ("old-train","new-train")}})

    def test_recovery_v2_rollout_follows_merged_indices_and_original_lineage(self):
        self.saved();self.recovery_metadata()
        result=self.rollout()
        self.assertFalse(result["return_to_initial_position"])
        self.assertEqual(result["task"],json.loads(self.recording.read_text(encoding="utf-8"))["dataset"]["single_task"])

    def test_recovery_v2_rejects_derived_identity_and_merged_index_conflicts(self):
        self.saved();self.recovery_metadata()
        mapping=json.loads((self.root.parent / "episode-map.json").read_text(encoding="utf-8"))
        mapping["derivedDatasets"]["train"]["total_episodes"]=155
        dump(self.root.parent / "episode-map.json",mapping)
        with self.assertRaisesRegex(ValueError,"derived training identity/count"):
            self.rollout()
        mapping["derivedDatasets"]["train"]["total_episodes"]=156
        mapping["episodeMap"][-1]["mergedTrainEpisode"]=0
        dump(self.root.parent / "episode-map.json",mapping)
        with self.assertRaisesRegex(ValueError,"invalid exported indices"):
            self.rollout()

    def test_recovery_v2_original_lineage_cannot_cross_development(self):
        self.saved();self.recovery_metadata()
        mapping=json.loads((self.root.parent / "episode-map.json").read_text(encoding="utf-8"))
        mapping["episodeMap"].append({"root":str(self.home/"old-dev"),"originalEpisode":0,"split":"dev",
                                    "lineage":{"episode":{"root":str(self.raw),"originalEpisode":0}}})
        dump(self.root.parent / "episode-map.json",mapping)
        with self.assertRaisesRegex(ValueError,"crosses training/development"):
            self.rollout()

    def test_recording_config_hash_binds_camera_port_identity_and_calibration(self):
        self.saved()
        original=json.loads(self.recording.read_text(encoding="utf-8"))
        for field,value in (("rotation",0),("port","CHANGED-NO-DEVICE"),("id","different-identity"),("calibration_dir","calibration/other")):
            with self.subTest(field=field):
                changed=json.loads(json.dumps(original))
                if field=="rotation":changed["robot"]["cameras"]["wrist"]["rotation"]=value
                else:changed["robot"][field]=value
                dump(self.recording,changed)
                with self.assertRaisesRegex(ValueError,"config hash differs"):
                    self.rollout()
        dump(self.recording,original)
        # Provenance uses content hashes; byte-identical copies remain legitimate.
        copy=self.home/"identical-copy.json";copy.write_bytes(self.recording.read_bytes())
        result=prepare_rollout.prepare(self.base,copy,self.root,"local/synthetic-train",60,device="cpu")
        self.assertEqual(result["robot"]["port"],original["robot"]["port"])

    def test_recovery_hash_and_camera_convention_both_required(self):
        self.saved();self.recovery_metadata()
        original=json.loads(self.recording.read_text(encoding="utf-8"))
        changed=json.loads(json.dumps(original));changed["robot"]["port"]="CHANGED-NO-DEVICE"
        dump(self.recording,changed)
        with self.assertRaisesRegex(ValueError,"config hash differs"):
            self.rollout()
        dump(self.recording,original)
        mapping=json.loads((self.root.parent/"episode-map.json").read_text(encoding="utf-8"))
        mapping["recordingCameraConvention"]["wrist"]["rotation"]=0
        dump(self.root.parent/"episode-map.json",mapping)
        with self.assertRaisesRegex(ValueError,"camera convention differs"):
            self.rollout()

    def test_saved_processor_json_requires_real_pipeline_structure(self):
        self.saved()
        for invalid in ({}, {"steps":"not-a-list"}, {"steps":[{}]}, {"steps":["not-a-step"]}, {"steps":[{"registry_name":None}]}):
            dump(self.base/"policy_preprocessor.json",invalid)
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError,"processor .*structure"):
                self.rollout()
        dump(self.base/"policy_preprocessor.json",{"steps":[{"registry_name":"to_batch_processor","config":{}}]})
        self.assertFalse(self.rollout()["return_to_initial_position"])

    def test_smolvla_cli_requires_recording_provenance_even_though_function_api_is_legacy_compatible(self):
        output=self.home/"would-be-config.json"
        argv=["prepare_smolvla.py","--base",str(self.base),"--repo-id","local/synthetic-train", "--root",str(self.root),
              "--output-dir",str(self.home/"out"),"--config",str(output),"--steps","50","--batch","4"]
        error=io.StringIO()
        with patch("sys.argv",argv), contextlib.redirect_stderr(error), self.assertRaises(SystemExit) as stopped:
            prepare_smolvla.main()
        self.assertEqual(stopped.exception.code,2)
        self.assertIn("--recording-config",error.getvalue())
        self.assertFalse(output.exists())

    def test_never_overwrites_configuration(self):
        target = self.home / "config.json"
        write_new_json(target, {"value": "把小麻花递给我。"})
        with self.assertRaisesRegex(ValueError, "existing material"):
            write_new_json(target, {"value": 2})
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"value": "把小麻花递给我。"})

    def test_native_smolvla_base_localizes_only_the_tokenizer(self):
        backbone = self.home / "backbone"
        for filename in ("tokenizer.json", "tokenizer_config.json"):
            dump(backbone / filename, {})
        for filename in ("config.json", "policy_postprocessor.json"):
            dump(self.base / filename, {})
        processor = {"steps": [{"registry_name": "tokenizer_processor", "config": {
            "tokenizer_name": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "max_length": 48}}]}
        dump(self.base / "policy_preprocessor.json", processor)
        target = self.home / "prepared"
        for _ in range(2):
            self.assertEqual(prepare_smolvla.prepare_local_processor_base(self.base, backbone, target), target)
        self.assertTrue((target / "model.safetensors").samefile(self.base / "model.safetensors"))
        self.assertEqual(json.loads((self.base / "policy_preprocessor.json").read_text()), processor)
        processor["steps"][0]["config"]["tokenizer_name"] = str(backbone)
        self.assertEqual(json.loads((target / "policy_preprocessor.json").read_text()), processor)
        dump(target / "policy_preprocessor.json", {})
        with self.assertRaisesRegex(ValueError, "Existing local processor base differs"):
            prepare_smolvla.prepare_local_processor_base(self.base, backbone, target)

    def test_smolvla_interface_preserved_with_provenance_option(self):
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        dump(self.base / "config.json", draccus.encode(SmolVLAConfig(device="cpu"), PreTrainedConfig))
        cfg = prepare_smolvla.prepare(self.base, "local/synthetic-train", self.root, self.home / "out", 50, 4, recording_config=self.recording)
        self.assertEqual(cfg["policy"]["type"], "smolvla")
        self.assertFalse(cfg["wandb"]["enable"])
        self.assertEqual(cfg["policy"]["pretrained_revision"], "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6")

    def test_snack_sorting_v1_protocol_registration_and_policy_flags(self):
        from preparation_common import (
            DUAL_SORT_ONLY_TASKS,
            PROTOCOL_DEV_DIRS,
            PROTOCOL_MIN_TASKS,
            PROTOCOL_TASKS,
            PROTOCOL_TRAIN_DIRS,
            V3_PROTOCOLS,
        )
        import train as train_mod

        self.assertIn("snack-sorting-v1", V3_PROTOCOLS)
        self.assertEqual(PROTOCOL_TASKS["snack-sorting-v1"], DUAL_SORT_ONLY_TASKS)
        self.assertEqual(PROTOCOL_MIN_TASKS["snack-sorting-v1"], 3)
        self.assertEqual(PROTOCOL_TRAIN_DIRS["snack-sorting-v1"], "sort_train")
        self.assertEqual(PROTOCOL_DEV_DIRS["snack-sorting-v1"], "sort_dev")

        # Build a synthetic snack-sorting-v1 dataset in sort_train with 96 episodes (non-120!)
        sort_root = self.home / "sort_export/sort_train"
        features = {k: {"dtype": "float32", "shape": [6], "names": JOINT_FIELDS} for k in ("observation.state", "action")}
        features.update({"observation.images." + k: {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channels"]} for k in ("top", "wrist")})
        dump(sort_root / "meta/info.json", {"codebase_version": "v3.0", "features": features, "fps": 30, "robot_type": "so101_follower", "total_episodes": 96, "total_frames": 28434, "total_tasks": 3})
        dump(sort_root / "meta/stats.json", {key: {"mean": [0.] * 6, "std": [1.] * 6, "min": [-2.] * 6, "max": [2.] * 6, "q01": [-1.] * 6, "q99": [1.] * 6} for key in ("observation.state", "action")})
        pd.DataFrame({"task_index": [0, 1, 2]}, index=sorted(DUAL_SORT_ONLY_TASKS)).to_parquet(sort_root / "meta/tasks.parquet")
        dump(sort_root.parent / "source-manifest.json", {"protocol": "snack-sorting-v1", "train_repo_id": "local/sort_train"})
        dump(sort_root.parent / "episode-map.json", {"recordingProtocol": "snack-sorting-v1", "recordingConvention": {"use_degrees": True, "gripper_scale": "0-100"}, "recordingCameraConvention": self.camera_convention, "sourceMetadataHashes": [], "episodeMap": []})

        # Mock check_handover_membership & checked_partition_digest so pure-CPU config prep verifies protocol gating
        sort_rec = self.home / "sort_recording.json"
        rec_data = json.loads(self.recording.read_text(encoding="utf-8"))
        rec_data["dataset"]["single_task"] = sorted(DUAL_SORT_ONLY_TASKS)[0]
        rec_data["dataset"]["root"] = str(self.raw)
        rec_data["dataset"]["repo_id"] = "local/sort_mahua"
        dump(sort_rec, rec_data)
        dump(sort_root.parent / "episode-map.json", {
            "recordingProtocol": "snack-sorting-v1",
            "recordingConvention": {"use_degrees": True, "gripper_scale": "0-100"},
            "recordingCameraConvention": self.camera_convention,
            "sourceMetadataHashes": [{"path": str(sort_rec), "sha256": sha256(sort_rec.read_bytes()).hexdigest()}],
            "episodeMap": [{"root": str(self.raw), "split": "train", "originalEpisode": i, "exportedEpisode": i} for i in range(96)],
        })

        with patch("preparation_common.check_handover_membership", return_value=None):
            # 1) SmolVLA accepts 96-episode snack-sorting-v1 formal run
            from lerobot.configs import PreTrainedConfig
            from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
            smol_base = self.home / "smol_base"
            smol_base.mkdir()
            dump(smol_base / "config.json", draccus.encode(SmolVLAConfig(device="cpu"), PreTrainedConfig))
            (smol_base / "model.safetensors").write_bytes(b"synthetic")
            smol_cfg = prepare_smolvla.prepare(
                smol_base, "local/sort_train", sort_root, self.home / "smol_out", 40000, 32,
                recording_config=sort_rec, save_freq=4000,
            )
            self.assertEqual(smol_cfg["steps"], 40000)
            self.assertEqual(smol_cfg["save_freq"], 4000)
            with self.assertRaisesRegex(ValueError, "save_freq must be positive"):
                prepare_smolvla.prepare(
                    smol_base, "local/sort_train", sort_root, self.home / "smol_bad", 40000, 32,
                    recording_config=sort_rec, save_freq=0,
                )

            # 2) pi05 accepts snack-sorting-v1, safe save_freq (steps // 10), and explicit expert/vision flags
            self.pi05()
            pi_cfg = prepare_policy.prepare(
                "pi05", self.base, self.revision, "local/sort_train", sort_root, self.home / "pi_out", sort_rec,
                steps=30000, batch=32, device="cpu", train_expert_only=True, freeze_vision_encoder=True,
            )
            self.assertEqual(pi_cfg["save_freq"], 3000)
            self.assertTrue(pi_cfg["policy"]["train_expert_only"])
            self.assertTrue(pi_cfg["policy"]["freeze_vision_encoder"])
            self.assertEqual(pi_cfg["policy"]["scheduler_decay_steps"], 30000)

            # 3) GR00T accepts snack-sorting-v1, writes tune_vlln=True & use_flash_attention=False, rejects pi05-only flags
            groot_base = self.home / "groot_base"
            groot_base.mkdir()
            (groot_base / "model.safetensors").write_bytes(b"synthetic")
            dump(groot_base / "config.json", {"model_type": "gr00t_n1_7"})
            for filename in ("processor_config.json", "statistics.json"):
                dump(groot_base / filename, {})
            groot_cfg = prepare_policy.prepare(
                "groot", groot_base, self.revision, "local/sort_train", sort_root, self.home / "groot_out", sort_rec,
                steps=25000, batch=64, device="cpu",
            )
            self.assertEqual(groot_cfg["save_freq"], 2500)
            self.assertTrue(groot_cfg["policy"]["tune_vlln"])
            self.assertFalse(groot_cfg["policy"]["use_flash_attention"])
            self.assertEqual(groot_cfg["policy"]["max_steps"], 25000)
            with self.assertRaisesRegex(ValueError, "pi05 only"):
                prepare_policy.prepare(
                    "groot", groot_base, self.revision, "local/sort_train", sort_root, self.home / "groot_bad", sort_rec,
                    device="cpu", train_expert_only=True,
                )

        # 4) train.py preflight + V2 hook install/restore round-trip
        receipt = train_mod.preflight_training_config(pi_cfg)
        self.assertEqual(receipt["protocol"], "snack-sorting-v1")
        self.assertEqual(receipt["total_tasks"], 3)
        from lerobot.scripts import lerobot_train as lt
        orig_make_policy = lt.make_policy
        hook_state, passthrough = train_mod.install_v2_policy_hooks("pi05", ["--pi05-attn=eager", "--config_path=foo.json"])
        self.assertEqual(passthrough, ["--config_path=foo.json"])
        self.assertNotEqual(lt.make_policy, orig_make_policy)
        train_mod.restore_v2_policy_hooks(hook_state)
        self.assertEqual(lt.make_policy, orig_make_policy)


if __name__ == "__main__":
    unittest.main(verbosity=2)
