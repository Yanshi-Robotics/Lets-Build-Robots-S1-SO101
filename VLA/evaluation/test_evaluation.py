"""CPU-only evaluation protocol tests; fake checkpoint bytes are explicitly used."""
import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("evaluation_prepare", Path(__file__).with_name("prepare_evaluation.py"))
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.package = self.root / "fake-policy"
        self.package.mkdir()
        import draccus
        from lerobot.configs import PreTrainedConfig, PolicyFeature, FeatureType
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        policy = SmolVLAConfig(device="cpu", pretrained_path=self.package,
            input_features={"observation.state": PolicyFeature(FeatureType.STATE, (6,)),
                            **{f"observation.images.{view}": PolicyFeature(FeatureType.VISUAL, (3, 480, 640)) for view in ("top", "wrist")}},
            output_features={"action": PolicyFeature(FeatureType.ACTION, (6,))}, n_action_steps=16)
        self.policy = draccus.encode(policy, PreTrainedConfig)
        (self.package / "config.json").write_text(json.dumps(self.policy), encoding="utf-8")
        for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
            (self.package / name).write_text('{"steps": []}', encoding="utf-8")
        (self.package / "model.safetensors").write_bytes(b"FAKE checkpoint bytes, never loaded")
        self.execution = self.root / "execution.json"
        self.execution.write_text(json.dumps({"return_to_initial_position": False, "duration": 60,
            "strategy": {"type": "base"}, "inference": {"type": "sync"}, "task": "把小麻花递给我。",
            "robot": {"type": "so101_follower", "port": "SYNTHETIC-NO-DEVICE", "id": "synthetic",
                "use_degrees": True, "cameras": {view: {"type": "opencv", "index_or_path": index,
                "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": rotation}
                for view, index, rotation in (("top", 0, 0), ("wrist", 1, 180))}},
            "policy": self.policy}, ensure_ascii=False), encoding="utf-8")
        self.plan = {"schema_version": 1, "protocol": "common48", "max_duration_s": 60,
                     "scene_protocol": "Synthetic fixture scene, not physically executed",
                     "models": [{"name": "C0", "checkpoint": str(self.package), "execution_config": str(self.execution)}]}

    def tearDown(self):
        self.tmp.cleanup()

    def test_common_budget_and_empty_outcomes(self):
        result, rows = prepare.freeze_plan(self.plan)
        self.assertEqual((result["trials_per_model"], len(rows)), (48, 48))
        self.assertEqual(sum(r["condition"] == "normal" for r in rows), 36)
        self.assertTrue(all(r["full_success"] == "" for r in rows))

    def test_handover66_endpoints_and_matched_conditions(self):
        from collections import Counter
        self.plan["protocol"] = "handover66"
        vlm = self.root / "synthetic-vlm"
        vlm.mkdir()
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "preprocessor_config.json"):
            (vlm / name).write_text("{}")
        (vlm / "model.safetensors").write_bytes(b"synthetic")
        self.policy["vlm_model_name"] = str(vlm)
        self.execution.write_text(json.dumps(json.loads(self.execution.read_text()) | {"policy":self.policy}))
        (self.package / "policy_preprocessor.json").write_text(json.dumps({"steps":[{"registry_name":"tokenizer_processor",
                                                                               "config":{"tokenizer_name":str(vlm)}}]}))
        self.plan["models"] = [dict(self.plan["models"][0], name=m) for m in ("A", "B", "C")]
        frozen, rows = prepare.freeze_plan(self.plan)
        self.assertEqual((frozen["trials_per_model"],len(rows)),(66,198))
        rgb = self.execution.read_text()
        changed = json.loads(rgb)
        changed["robot"]["cameras"]["wrist"]["color_mode"] = "bgr"
        self.execution.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "RGB"):
            prepare.freeze_plan(self.plan)
        self.execution.write_text(rgb)
        first=[r for r in rows if r["model"]=="A"]
        for snack in prepare.TASKS:
            local = [row for row in first if row["snack"] == snack and row["condition"] != "no_hand"]
            cells = Counter((row["target_region"], row["start_region"]) for row in local)
            self.assertEqual(len(cells), 9)
            self.assertEqual(sorted(cells.values()), [2]*7+[3]*2)
            moving = [row for row in local if row["condition"] == "move_lateral"]
            self.assertEqual({row["hand_region"] for row in moving}, {"left","middle","right"})
            for row in local:
                self.assertEqual(row["start_region"], row["hand_region"])
                self.assertEqual(row["direction"] in {"near_to_far","far_to_near"}, row["start_depth"] != row["end_depth"])
        counts=Counter(r["condition"] for r in first)
        self.assertEqual((counts["move_lateral"],counts["move_depth"],counts["no_hand"]),(9,9,6))
        for start in range(0,len(rows),3):
            self.assertEqual(len({tuple(r[k] for k in prepare.SCENE_FIELDS) for r in rows[start:start+3]}),1)
        trial=next(r for r in first if r["condition"]=="move_lateral")
        trial.update(started="yes",full_success="yes",returned_rest="yes",timeout="no",intervention="no",
                     followed_visible_palm="yes",supported_release="yes",correct_delivery="yes",false_cancel="no",collision="no")
        summary=prepare.summarize(frozen,rows)
        self.assertEqual(sum(g["started"] for g in summary["groups"]),1)
        trial["followed_visible_palm"]="unknown"
        with self.assertRaisesRegex(ValueError,"endpoint"):
            prepare.summarize(frozen,rows)
        trial["scene_id"]="changed"
        with self.assertRaisesRegex(ValueError,"frozen"):
            prepare.summarize(frozen,rows)

    def test_three_effective_task_configs_are_frozen_separately(self):
        import hashlib
        frozen, _ = prepare.freeze_plan(self.plan)
        variants = frozen["model_contracts"]["C0"]["task_variants"]
        self.assertEqual(set(variants), set(prepare.TASKS))
        base = json.loads(self.execution.read_text(encoding="utf-8"))
        for snack, variant in variants.items():
            config = frozen["execution_configs"][variant["path"]]
            self.assertEqual(config["task"], prepare.TASKS[snack])
            raw = json.dumps(config, ensure_ascii=False, indent=2) + "\n"
            self.assertEqual(hashlib.sha256(raw.encode("utf-8")).hexdigest(), variant["sha256"])
            config = copy.deepcopy(config)
            config["task"] = base["task"]
            self.assertEqual(config, base)

    def test_recovery_budget_and_alternation(self):
        self.plan["protocol"] = "recovery60"
        self.plan["models"].append({**self.plan["models"][0], "name": "C1"})
        result, rows = prepare.freeze_plan(self.plan)
        self.assertEqual((result["trials_per_model"], len(rows)), (60, 120))
        self.assertEqual([r["model"] for r in rows[:4]], ["C0", "C1", "C1", "C0"])

    def test_automatic_homing_and_unbounded_duration_rejected(self):
        data = json.loads(self.execution.read_text())
        data["return_to_initial_position"] = True
        self.execution.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "disable"):
            prepare.freeze_plan(self.plan)
        self.plan["max_duration_s"] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite"):
            prepare.freeze_plan(self.plan)

    def test_processor_state_required(self):
        (self.package / "policy_preprocessor.json").write_text(json.dumps({"steps": [{"registry_name": "synthetic_test_only", "state_file": "missing.safetensors"}]}))
        with self.assertRaisesRegex(ValueError, "state"):
            prepare.freeze_plan(self.plan)

    def test_unknown_outcome_remains_in_started_denominator(self):
        frozen, rows = prepare.freeze_plan(self.plan)
        rows[0].update(started="yes", full_success="unknown")
        result = prepare.summarize(frozen, rows)
        group = next(g for g in result["groups"] if g["condition"] == "normal")
        self.assertEqual((group["started"], group["full_success_unknown"]), (1, 1))

    def test_deleted_failures_and_false_success_rejected(self):
        frozen, rows = prepare.freeze_plan(self.plan)
        with self.assertRaisesRegex(ValueError, "every planned"):
            prepare.summarize(frozen, rows[:-1])
        rows[0].update(started="yes", full_success="yes", returned_rest="no", intervention="no", timeout="no")
        with self.assertRaisesRegex(ValueError, "Rest"):
            prepare.summarize(frozen, rows)

    def test_chunk_comparison_preserves_every_other_field(self):
        original = json.loads(self.execution.read_text())
        variants = prepare.chunk_variants(self.execution, [1, 8, 16])
        for name, variant in variants.items():
            variant["policy"]["n_action_steps"] = original["policy"]["n_action_steps"]
            self.assertEqual(variant, original)
        with self.assertRaisesRegex(ValueError, "between"):
            prepare.chunk_variants(self.execution, [51])

    def test_config_schema_decodes_without_model_or_hardware(self):
        import draccus
        from unittest.mock import patch
        from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
        from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
        from lerobot.rollout.configs import RolloutConfig
        with patch("sys.argv", ["test_evaluation.py"]):
            decoded = draccus.decode(RolloutConfig, json.loads(self.execution.read_text(encoding="utf-8")))
        self.assertEqual(decoded.inference.type, "sync")

    def test_frozen_package_must_match_actual_executor(self):
        other = self.root / "other-package"
        import shutil
        shutil.copytree(self.package, other)
        data = json.loads(self.execution.read_text(encoding="utf-8"))
        data["policy"]["pretrained_path"] = str(other)
        self.execution.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differs from the frozen"):
            prepare.freeze_plan(self.plan)

    def test_async_nonbase_wrong_fields_and_camera_units_rejected(self):
        original = json.loads(self.execution.read_text(encoding="utf-8"))
        mutations = [("inference", {"type": "async"}), ("strategy", {"type": "other"})]
        for key, value in mutations:
            data = copy.deepcopy(original)
            data[key] = value
            self.execution.write_text(json.dumps(data), encoding="utf-8")
            for operation in (lambda: prepare.freeze_plan(self.plan), lambda: prepare.chunk_variants(self.execution, [1])):
                with self.assertRaisesRegex(ValueError, "base strategy and sync"):
                    operation()
        for edit in (lambda d: d["policy"]["input_features"]["observation.state"].update(shape=[7]),
                     lambda d: d["robot"].update(use_degrees=False),
                     lambda d: d["robot"]["cameras"]["wrist"].update(fourcc="YUYV"),
                     lambda d: d.update(task="Hand over a snack.")):
            data = copy.deepcopy(original)
            edit(data)
            self.execution.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare.freeze_plan(self.plan)
            with self.assertRaises(ValueError):
                prepare.chunk_variants(self.execution, [1])

    def test_empty_processor_object_is_not_a_saved_pipeline(self):
        (self.package / "policy_preprocessor.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "steps list"):
            prepare.freeze_plan(self.plan)


if __name__ == "__main__":
    unittest.main()
