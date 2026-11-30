"""Unit tests for the unified 3-model offline evaluator V2 (`eval_dev_and_probe.py`)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np
import torch
from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_dev_and_probe as mod


def _make_dummy_samples(prompts: list[tuple[str, str]], n: int = 6, *, with_multi_gt: bool = False) -> list[dict]:
    out = []
    for i in range(n):
        rec = {
            "episode_index": i,
            "dataset_index": i * 10,
            "progress": 0.625,
            "task": prompts[i % len(prompts)][1],
            "state": torch.zeros(6),
            "action_gt": np.zeros(6, dtype=np.float32),
            "top": torch.zeros(3, 8, 8),
            "wrist": torch.zeros(3, 8, 8),
        }
        if with_multi_gt:
            gt_chunk = np.zeros((40, 6), dtype=np.float32)
            gt_chunk[:, :5] = 10.0  # non-zero motion from state=0 so Do-Nothing MAE = 10.0 deg
            gt_chunk[:, 5] = 20.0   # gripper Do-Nothing MAE = 20.0%
            rec["action_gt"] = gt_chunk[0]
            rec["action_gt_chunk"] = gt_chunk
            rec["action_gt_valid"] = np.ones((40,), dtype=bool)
        out.append(rec)
    return out


class TestEvalDevAndProbe(TestCase):
    def test_camera_remap_auto_detects_colab_smolvla_keys(self):
        cfg = {
            "type": "smolvla",
            "input_features": {
                "observation.images.camera1": {"type": "VISUAL", "shape": [3, 480, 640]},
                "observation.images.camera2": {"type": "VISUAL", "shape": [3, 480, 640]},
                "observation.state": {"type": "STATE", "shape": [6]},
            },
        }
        self.assertEqual(
            mod.resolve_camera_remap(cfg, preprocessor_json={"steps": []}),
            {
                "observation.images.top": "observation.images.camera1",
                "observation.images.wrist": "observation.images.camera2",
            },
        )

    def test_camera_remap_avoids_double_rename_when_preprocessor_already_maps(self):
        cfg = {
            "type": "smolvla",
            "input_features": {
                "observation.images.camera1": {"type": "VISUAL"},
                "observation.images.camera2": {"type": "VISUAL"},
            },
        }
        pre = {
            "steps": [
                {
                    "registry_name": "rename_observations_processor",
                    "config": {
                        "rename_map": {
                            "observation.images.top": "observation.images.camera1",
                            "observation.images.wrist": "observation.images.camera2",
                        }
                    },
                }
            ]
        }
        self.assertEqual(mod.resolve_camera_remap(cfg, preprocessor_json=pre), {})

    def test_camera_remap_native_keys_for_pi05_and_groot(self):
        cfg = {
            "type": "groot",
            "input_features": {
                "observation.images.top": {"type": "VISUAL"},
                "observation.images.wrist": {"type": "VISUAL"},
            },
        }
        self.assertEqual(mod.resolve_camera_remap(cfg), {})

    def test_tail_slice_works_for_both_groot_40_and_smolvla_50(self):
        groot_chunk = np.arange(40 * 6, dtype=np.float32).reshape(40, 6)
        smol_chunk = np.arange(50 * 6, dtype=np.float32).reshape(50, 6)
        t_groot = mod.extract_tail_slice(groot_chunk)
        t_smol = mod.extract_tail_slice(smol_chunk)
        self.assertEqual(t_groot.shape, (24, 6))
        self.assertEqual(t_smol.shape, (24, 6))
        np.testing.assert_array_equal(t_groot, t_smol)

    def test_select_best_prefers_language_gate_passing_checkpoint(self):
        results = [
            {
                "step": 20000,
                "overall_mae_deg": 1.2,
                "checkpoint": "/tmp/020000",
                "language_probe": {"language_gate_passed": False},
            },
            {
                "step": 10000,
                "overall_mae_deg": 2.4,
                "checkpoint": "/tmp/010000",
                "language_probe": {"language_gate_passed": True},
            },
            {
                "step": 15000,
                "overall_mae_deg": 1.9,
                "checkpoint": "/tmp/015000",
                "language_probe": {"language_gate_passed": True},
            },
        ]
        best, passed = mod.select_best_checkpoint(results)
        self.assertTrue(passed)
        self.assertEqual(best["step"], 15000)

    def test_select_best_rejects_do_nothing_failure_and_ood_and_ranks_by_h15(self):
        results = [
            {
                "step": 5000,
                "overall_mae_deg": 1.0,
                "h15_arm5_mae_deg": 1.5,
                "do_nothing_gate_passed": False,
                "state_ood_neg1_frames": 0,
                "checkpoint": "/tmp/005000",
                "language_probe": {"language_gate_passed": True},
            },
            {
                "step": 10000,
                "overall_mae_deg": 1.8,
                "h15_arm5_mae_deg": 1.2,
                "do_nothing_gate_passed": True,
                "state_ood_neg1_frames": 3,
                "checkpoint": "/tmp/010000",
                "language_probe": {"language_gate_passed": True},
            },
            {
                "step": 15000,
                "overall_mae_deg": 2.5,
                "h15_arm5_mae_deg": 2.1,
                "do_nothing_gate_passed": True,
                "state_ood_neg1_frames": 0,
                "checkpoint": "/tmp/015000",
                "language_probe": {"language_gate_passed": True},
            },
            {
                "step": 20000,
                "overall_mae_deg": 2.8,
                "h15_arm5_mae_deg": 1.7,
                "do_nothing_gate_passed": True,
                "state_ood_neg1_frames": 0,
                "checkpoint": "/tmp/020000",
                "language_probe": {"language_gate_passed": True},
            },
        ]
        best, passed = mod.select_best_checkpoint(results)
        self.assertTrue(passed)
        # 20000 wins over 15000 because primary selection metric is h15_arm5_mae_deg (1.7 < 2.1)
        self.assertEqual(best["step"], 20000)

    def test_select_best_flags_false_when_all_collapse(self):
        results = [
            {"step": 5000, "overall_mae_deg": 2.0, "checkpoint": "/tmp/005000", "language_probe": {"language_gate_passed": False}},
            {"step": 10000, "overall_mae_deg": 1.5, "checkpoint": "/tmp/010000", "language_probe": {"language_gate_passed": False}},
        ]
        best, passed = mod.select_best_checkpoint(results)
        self.assertFalse(passed)
        self.assertEqual(best["step"], 10000)

    def test_postprocess_chunk_handles_full_chunk_and_dict_and_fallback(self):
        chunk = torch.ones((1, 40, 6), dtype=torch.float32) * 2.0
        arr1 = mod.postprocess_chunk(lambda x: x * 3.0, chunk)
        self.assertEqual(arr1.shape, (40, 6))
        self.assertAlmostEqual(float(arr1[0, 0]), 6.0)

        arr2 = mod.postprocess_chunk(lambda x: {"action": x + 1.0}, chunk)
        self.assertEqual(arr2.shape, (40, 6))
        self.assertAlmostEqual(float(arr2[0, 0]), 3.0)

        def step_only(t):
            if t.ndim == 3:
                raise RuntimeError("expects 2D")
            return t * 5.0

        arr3 = mod.postprocess_chunk(step_only, chunk)
        self.assertEqual(arr3.shape, (40, 6))
        self.assertAlmostEqual(float(arr3[0, 0]), 10.0)

    def test_evaluate_checkpoint_mocked_groot_40_passes_sort_en3_gate(self):
        samples = _make_dummy_samples(mod.THREE_EN_SORT_PROMPTS)

        class FakeGrootPolicy:
            def reset(self):
                pass

            def predict_action_chunk(self, batch):
                task = batch["task"]
                out = torch.zeros((1, 40, 6), dtype=torch.float32)
                if "left" in task:
                    out[:, 16:40, 0] = 10.0
                elif "right" in task:
                    out[:, 16:40, 0] = -12.0
                return out

        fake_loader = (FakeGrootPolicy(), lambda x: x, lambda x: x, "groot", {})
        with mock.patch.object(mod, "load_policy_and_processors", return_value=fake_loader):
            res = mod.evaluate_checkpoint(Path("/tmp/fake_groot"), samples, "cpu", probe_count=3)
        self.assertEqual(res["policy_type"], "groot")
        self.assertEqual(res["language_probe"]["prompt_suite"], "sort_en3")
        self.assertEqual(res["chunk_horizon_observed"], 40)
        self.assertTrue(res["language_probe"]["language_gate_passed"])
        self.assertTrue(res["language_probe"]["pan_monotonic_strict"])
        self.assertTrue(res["language_probe"]["pan_physical_left_gt_mid_gt_right"])
        self.assertAlmostEqual(res["language_probe"]["tail_shoulder_pan_spread_deg"], 22.0, places=2)

    def test_e1_e2_e3_e4_v2_gates_do_nothing_non_monotonic_ood_and_bf16_parity(self):
        samples = _make_dummy_samples(mod.THREE_EN_SORT_PROMPTS, n=6, with_multi_gt=True)
        frame0 = _make_dummy_samples(mod.THREE_EN_SORT_PROMPTS, n=3, with_multi_gt=True)

        class GoodPolicy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.ones(1))

            def reset(self):
                pass

            def predict_action_chunk(self, batch):
                task = batch["task"]
                out = torch.zeros((1, 40, 6), dtype=torch.float32)
                out[:, :, :5] = 9.0   # MAE 1.0 deg vs Do-Nothing 10.0 deg -> ratio 0.10 < 1.0
                out[:, :, 5] = 18.0   # MAE 2.0% vs Do-Nothing 20.0% -> ratio 0.10 < 1.0
                if "left" in task:
                    out[:, 16:40, 0] = 12.0
                elif "middle" in task:
                    out[:, 16:40, 0] = 0.0
                elif "right" in task:
                    out[:, 16:40, 0] = -14.0
                return out * self.w.float()

        with mock.patch.object(
            mod,
            "load_policy_and_processors",
            return_value=(GoodPolicy(), lambda x: x, lambda x: x, "groot", {}),
        ):
            res = mod.evaluate_checkpoint(
                Path("/tmp/good_v2"),
                samples,
                "cpu",
                frame0_samples=frame0,
                probe_samples=samples[:3],
                num_seeds=3,
                run_bf16_parity=True,
            )
        self.assertTrue(res["do_nothing_gate_passed"])
        self.assertAlmostEqual(res["h15_arm5_mae_deg"], 1.0, places=2)
        self.assertAlmostEqual(res["h15_gripper_mae_pct"], 2.0, places=2)
        self.assertIsNotNone(res["rest_departure"])
        self.assertGreater(res["rest_departure"]["mean_departure_motion_deg"], 5.0)
        self.assertTrue(res["language_probe"]["all_pairs_and_passed"])
        self.assertIn("multi_seed_variance", res["language_probe"])
        self.assertIn("H15", res["chunk_seam_metrics"])
        self.assertTrue(res["bf16_parity"]["parity_passed"])

        # Non-monotonic / collapsed pan (like V1 false-positive) must FAIL strict V2 language gate!
        class NonMonotonicPolicy:
            def reset(self):
                pass

            def predict_action_chunk(self, batch):
                task = batch["task"]
                out = torch.zeros((1, 40, 6), dtype=torch.float32)
                if "left" in task:
                    out[:, 16:40, 0] = -10.5
                    out[:, 16:40, 1] = 20.0
                elif "middle" in task:
                    out[:, 16:40, 0] = -8.9
                elif "right" in task:
                    out[:, 16:40, 0] = -10.3
                    out[:, 16:40, 1] = -20.0
                return out

        with mock.patch.object(
            mod,
            "load_policy_and_processors",
            return_value=(NonMonotonicPolicy(), lambda x: x, lambda x: x, "smolvla", {}),
        ):
            res_bad = mod.evaluate_checkpoint(Path("/tmp/non_mono"), samples, "cpu", probe_samples=samples[:3])
        self.assertFalse(res_bad["language_probe"]["pan_monotonic_strict"])
        self.assertFalse(res_bad["language_probe"]["language_gate_passed"])

        # Verify pi0.5 state OOD `-1` counter catches out-of-range states cleanly.
        class _FakeNormalizer:
            def __init__(self, q01, q99):
                self.stats = {"observation.state": {"q01": q01, "q99": q99}}

        fake_pre_ood = SimpleNamespace(
            steps=[_FakeNormalizer([1.0] * 6, [10.0] * 6), Pi05PrepareStateTokenizerProcessorStep()]
        )
        self.assertEqual(mod.count_pi05_state_ood_neg1(fake_pre_ood, samples[:3], {}), 3)

        fake_pre_clean = SimpleNamespace(
            steps=[_FakeNormalizer([-5.0] * 6, [10.0] * 6), Pi05PrepareStateTokenizerProcessorStep()]
        )
        self.assertEqual(mod.count_pi05_state_ood_neg1(fake_pre_clean, samples[:3], {}), 0)

    def test_e4_streaming_hub_tag_resolution(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pm = root / "checkpoints" / "002500" / "pretrained_model"
            pm.mkdir(parents=True)
            (pm / "config.json").write_text('{"type": "groot"}', encoding="utf-8")
            resolved = mod._resolve_streamed_checkpoint_dir(root, "002500")
            self.assertEqual(resolved, pm)

    def test_serve_en3_probe_aligns_with_canonical_dual_tasks_json(self):
        tasks_file = Path(__file__).resolve().parents[1] / "collection" / "dual_snack_sorting_tasks.json"
        tasks = json.loads(tasks_file.read_text(encoding="utf-8"))
        serve_canonical = {t["instruction"] for t in tasks if t["mode"] == "serve"}
        self.assertEqual({p for _, p in mod.THREE_EN_SERVE_PROMPTS}, serve_canonical)

        samples = _make_dummy_samples(mod.THREE_EN_SERVE_PROMPTS)

        class FakeServePolicy:
            def reset(self):
                pass

            def predict_action_chunk(self, batch):
                task = batch["task"]
                out = torch.zeros((1, 50, 6), dtype=torch.float32)
                if "from the left box" in task:
                    out[:, 16:40, 0] = -14.0
                elif "from the right box" in task:
                    out[:, 16:40, 0] = 15.0
                return out

        fake_loader = (FakeServePolicy(), lambda x: x, lambda x: x, "pi05", {})
        with mock.patch.object(mod, "load_policy_and_processors", return_value=fake_loader):
            res = mod.evaluate_checkpoint(
                Path("/tmp/fake_pi05"), samples, "cpu", prompt_suite="serve_en3", probe_count=3
            )
        self.assertEqual(res["language_probe"]["prompt_suite"], "serve_en3")
        self.assertTrue(res["language_probe"]["language_gate_passed"])
        self.assertAlmostEqual(res["language_probe"]["tail_shoulder_pan_spread_deg"], 29.0, places=2)

    def test_dual_en6_rejects_direction_blind_policy_and_accepts_full_6task_policy(self):
        samples = _make_dummy_samples(mod.PROMPT_SUITES["dual_en6"])

        class DirectionBlindPolicy:
            def reset(self):
                pass

            def predict_action_chunk(self, batch):
                task = batch["task"]
                out = torch.zeros((1, 50, 6), dtype=torch.float32)
                if "left box" in task:
                    out[:, 16:40, 0] = -12.0
                elif "right box" in task:
                    out[:, 16:40, 0] = 12.0
                return out

        with mock.patch.object(
            mod, "load_policy_and_processors", return_value=(DirectionBlindPolicy(), lambda x: x, lambda x: x, "smolvla", {})
        ):
            res_blind = mod.evaluate_checkpoint(
                Path("/tmp/blind"), samples, "cpu", prompt_suite="dual_en6", probe_count=2
            )
        self.assertFalse(res_blind["language_probe"]["language_gate_passed"])
        self.assertAlmostEqual(res_blind["language_probe"]["mean_same_snack_sort_vs_serve_L1_deg"], 0.0, places=3)

        class FullDualPolicy:
            def reset(self):
                pass

            def predict_action_chunk(self, batch):
                task = batch["task"]
                out = torch.zeros((1, 50, 6), dtype=torch.float32)
                pan = -12.0 if "left box" in task else (12.0 if "right box" in task else 0.0)
                lift = -18.0 if task.startswith("Put ") else 18.0
                out[:, 16:40, 0] = pan
                out[:, 16:40, 1] = lift
                return out

        with mock.patch.object(
            mod, "load_policy_and_processors", return_value=(FullDualPolicy(), lambda x: x, lambda x: x, "smolvla", {})
        ):
            res_dual = mod.evaluate_checkpoint(
                Path("/tmp/dual"), samples, "cpu", prompt_suite="dual_en6", probe_count=2
            )
        self.assertTrue(res_dual["language_probe"]["language_gate_passed"])
        self.assertGreaterEqual(res_dual["language_probe"]["mean_same_snack_sort_vs_serve_L1_deg"], 5.0)
