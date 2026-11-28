"""Unit tests for the unified 3-model offline evaluator (`eval_dev_and_probe.py`)."""
from __future__ import annotations

import json
from pathlib import Path
from unittest import TestCase, mock

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_dev_and_probe as mod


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
        # Full-chunk tensor postprocessor (GR00T / batch unnormalizer)
        arr1 = mod.postprocess_chunk(lambda x: x * 3.0, chunk)
        self.assertEqual(arr1.shape, (40, 6))
        self.assertAlmostEqual(float(arr1[0, 0]), 6.0)

        # Dict return
        arr2 = mod.postprocess_chunk(lambda x: {"action": x + 1.0}, chunk)
        self.assertEqual(arr2.shape, (40, 6))
        self.assertAlmostEqual(float(arr2[0, 0]), 3.0)

        # Step-only postprocessor (raises on 3-D tensor, accepts (1, 6))
        def step_only(t):
            if t.ndim == 3:
                raise RuntimeError("expects 2D")
            return t * 5.0

        arr3 = mod.postprocess_chunk(step_only, chunk)
        self.assertEqual(arr3.shape, (40, 6))
        self.assertAlmostEqual(float(arr3[0, 0]), 10.0)

    def test_evaluate_checkpoint_mocked_groot_40_passes_language_gate(self):
        samples = [
            {
                "episode_index": i,
                "dataset_index": i * 10,
                "task": mod.THREE_EN_SORT_PROMPTS[i % 3][1],
                "state": torch.zeros(6),
                "action_gt": np.zeros(6, dtype=np.float32),
                "top": torch.zeros(3, 8, 8),
                "wrist": torch.zeros(3, 8, 8),
            }
            for i in range(6)
        ]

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
                else:
                    out[:, 16:40, 0] = 0.0
                return out

        fake_loader = (FakeGrootPolicy(), lambda x: x, lambda x: x, "groot", {})
        with mock.patch.object(mod, "load_policy_and_processors", return_value=fake_loader):
            res = mod.evaluate_checkpoint(Path("/tmp/fake_groot"), samples, "cpu", probe_count=3)
        self.assertEqual(res["policy_type"], "groot")
        self.assertEqual(res["chunk_horizon_observed"], 40)
        self.assertTrue(res["language_probe"]["language_gate_passed"])
        self.assertAlmostEqual(res["language_probe"]["tail_shoulder_pan_spread_deg"], 22.0, places=2)
