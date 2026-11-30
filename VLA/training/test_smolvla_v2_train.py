"""Pure-CPU unit tests for `run_smolvla_v2_train.py`."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_smolvla_v2_train as mod


class _ToySmolVLAPolicy(nn.Module):
    def __init__(self, use_amp: bool = False):
        super().__init__()
        self.config = SimpleNamespace(use_amp=use_amp)
        self.vlm = nn.Linear(8, 8, bias=False).to(dtype=torch.bfloat16)
        for p in self.vlm.parameters():
            p.requires_grad = False
        self.lm_expert = nn.Linear(8, 8, bias=False).to(dtype=torch.bfloat16)
        self.action_proj = nn.Linear(8, 6, bias=True).to(dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            h = self.vlm(x.to(dtype=self.vlm.weight.dtype))
        h = h.to(dtype=self.lm_expert.weight.dtype)
        h = self.lm_expert(h)
        return self.action_proj(h.to(dtype=self.action_proj.weight.dtype))


class TestSmolVLAV2Train(TestCase):
    def test_parse_wrapper_args_strips_only_v2_flags(self):
        opts, rest = mod.parse_v2_wrapper_args([
            "--no-smolvla-fp32-expert",
            "--batch_size=128",
            "--steps=25000",
            "--dataset.return_uint8=true",
        ])
        self.assertFalse(opts["fp32_expert"])
        self.assertEqual(rest, ["--batch_size=128", "--steps=25000", "--dataset.return_uint8=true"])

        opts2, rest2 = mod.parse_v2_wrapper_args(["--batch_size=128"])
        self.assertTrue(opts2["fp32_expert"])
        self.assertEqual(rest2, ["--batch_size=128"])

    def test_promote_trainable_to_fp32_keeps_frozen_vlm_bf16_and_eliminates_rounding_floor(self):
        policy = _ToySmolVLAPolicy(use_amp=False)
        before = mod.summarize_param_dtypes(policy)
        self.assertGreater(before["trainable_bf16"], 0)
        self.assertGreater(before["frozen_bf16"], 0)

        after = mod.promote_smolvla_trainable_to_fp32(policy)
        self.assertEqual(after["trainable_bf16"], 0)
        self.assertEqual(after["trainable_fp32"], before["trainable_bf16"] + before["trainable_fp32"])
        self.assertEqual(after["frozen_bf16"], before["frozen_bf16"])

        mod.assert_smolvla_v2_invariants(policy, fp32_expert=True)

        # Verify tiny cosine-decay LR (2.5e-6) actually updates FP32 expert weights (would wipe to 0 in BF16).
        opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=2.5e-6)
        w_before = policy.lm_expert.weight.detach().clone()
        x = torch.randn(4, 8)
        loss = policy(x).pow(2).mean()
        loss.backward()
        opt.step()
        delta = (policy.lm_expert.weight.detach() - w_before).abs().max().item()
        self.assertGreater(delta, 1e-7)

    def test_invariants_reject_use_amp_and_bf16_trainable(self):
        bad_amp = _ToySmolVLAPolicy(use_amp=True)
        mod.promote_smolvla_trainable_to_fp32(bad_amp)
        with self.assertRaisesRegex(RuntimeError, "use_amp"):
            mod.assert_smolvla_v2_invariants(bad_amp, fp32_expert=True)

        unpromoted = _ToySmolVLAPolicy(use_amp=False)
        with self.assertRaisesRegex(RuntimeError, "0 trainable BF16"):
            mod.assert_smolvla_v2_invariants(unpromoted, fp32_expert=True)
        # Allowed when fp32_expert=False fallback toggle is explicitly selected
        mod.assert_smolvla_v2_invariants(unpromoted, fp32_expert=False)
