"""Pure-CPU unit tests for `run_pi05_v2_train.py` covering all 5 V2 fixes (Full-FT + Expert-Only)."""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch
from lerobot.lerobot_types import TransitionKey
from lerobot.policies.pi05 import modeling_pi05 as mp
from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_pi05_v2_train as mod


def _build_tiny_pwe(
    *,
    train_expert_only: bool,
    freeze_vision_encoder: bool,
    precision: str = "float32",
) -> mp.PaliGemmaWithExpertModel:
    vlm_cfg = mp.GemmaConfig(width=64, depth=2, mlp_dim=128, num_heads=8, num_kv_heads=1, head_dim=8)
    exp_cfg = mp.GemmaConfig(width=64, depth=2, mlp_dim=128, num_heads=8, num_kv_heads=1, head_dim=8)
    return mp.PaliGemmaWithExpertModel(
        vlm_cfg,
        exp_cfg,
        use_adarms=[False, True],
        precision=precision,
        image_size=28,
        freeze_vision_encoder=freeze_vision_encoder,
        train_expert_only=train_expert_only,
    )


class TestPI05V2Train(TestCase):
    def test_parse_wrapper_args(self):
        opts, rest = mod.parse_v2_wrapper_args([
            "--pi05-attn=eager",
            "--no-pi05-freeze-vocab",
            "--batch_size=32",
            "--steps=30000",
        ])
        self.assertEqual(opts["attn_impl"], "eager")
        self.assertFalse(opts["freeze_vocab"])
        self.assertTrue(opts["mask_action_pad"])
        self.assertEqual(rest, ["--batch_size=32", "--steps=30000"])

        with self.assertRaises(ValueError):
            mod.parse_v2_wrapper_args(["--pi05-attn=invalid"])

    def test_p1_p2_p6_hybrid_precision_full_ft_and_expert_only(self):
        # Flagship Full-FT: SigLIP + PaliGemma layers + Expert layers are FP32 trainable;
        # vocab tables & dead gemma_expert.lm_head are frozen BF16.
        pwe_full = _build_tiny_pwe(train_expert_only=False, freeze_vision_encoder=False)
        mod.apply_pi05_v2_hybrid_precision(pwe_full, precision="bfloat16", freeze_vocab=True)
        policy_full = SimpleNamespace(
            config=SimpleNamespace(dtype="bfloat16", train_expert_only=False),
            parameters=pwe_full.parameters,
            named_parameters=pwe_full.named_parameters,
        )
        stats_full = mod.assert_pi05_v2_invariants(policy_full, freeze_vocab=True)
        self.assertEqual(stats_full["trainable_bf16"], 0)
        self.assertGreater(stats_full["trainable_fp32"], 0)
        self.assertGreater(stats_full["frozen_bf16"], 0)
        self.assertFalse(pwe_full.gemma_expert.lm_head.weight.requires_grad)
        self.assertFalse(pwe_full.paligemma.model.language_model.embed_tokens.weight.requires_grad)
        self.assertEqual(pwe_full.paligemma.model.language_model.embed_tokens.weight.dtype, torch.bfloat16)
        self.assertTrue(pwe_full.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.requires_grad)
        self.assertEqual(pwe_full.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype, torch.float32)

        # Expert-Only: PaliGemma LM layers are frozen BF16; Expert layers are FP32 trainable.
        pwe_exp = _build_tiny_pwe(train_expert_only=True, freeze_vision_encoder=True)
        mod.apply_pi05_v2_hybrid_precision(pwe_exp, precision="bfloat16", freeze_vocab=True)
        policy_exp = SimpleNamespace(
            config=SimpleNamespace(dtype="bfloat16", train_expert_only=True),
            parameters=pwe_exp.parameters,
            named_parameters=pwe_exp.named_parameters,
        )
        stats_exp = mod.assert_pi05_v2_invariants(policy_exp, freeze_vocab=True)
        self.assertEqual(stats_exp["trainable_bf16"], 0)
        self.assertFalse(pwe_exp.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.requires_grad)
        self.assertEqual(pwe_exp.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype, torch.bfloat16)
        self.assertTrue(pwe_exp.gemma_expert.model.layers[0].self_attn.q_proj.weight.requires_grad)
        self.assertEqual(pwe_exp.gemma_expert.model.layers[0].self_attn.q_proj.weight.dtype, torch.float32)

    def test_p3_full_ft_compute_layer_complete_sdpa_matches_upstream_eager(self):
        torch.manual_seed(7)
        pwe = _build_tiny_pwe(train_expert_only=False, freeze_vision_encoder=False, precision="float32")
        mod.apply_pi05_v2_freeze_rules(pwe, freeze_vocab=True)

        B, P, S = 2, 12, 6
        prefix_embs = torch.randn(B, P, 64, requires_grad=True)
        suffix_embs = torch.randn(B, S, 64, requires_grad=True)
        adarms = torch.randn(B, 64)
        pad_masks = torch.ones(B, P + S, dtype=torch.bool)
        pad_masks[1, P - 2 : P] = False
        att_masks = torch.zeros(B, P + S, dtype=torch.bool)
        att_masks[:, P] = True
        att_2d = mp.make_att_2d_masks(pad_masks, att_masks)
        pos_ids = torch.cumsum(pad_masks, dim=1) - 1
        att_4d = mp.prepare_attention_masks_4d(att_2d)

        rotary = pwe.paligemma.model.language_model.rotary_emb

        # Run across BOTH transformer layers so prefix grads flow from layer 1 suffix into layer 0 prefix
        # exactly as in `PI05Pytorch.forward` (where loss is taken on `suffix_out`, never padded prefix tokens).
        def _run_two_layers(fn, p_in, s_in, **extra):
            h = [p_in, s_in]
            for li in range(2):
                layer_pair = (
                    pwe.paligemma.model.language_model.layers[li],
                    pwe.gemma_expert.model.layers[li],
                )
                h = fn(h, att_4d, pos_ids, [None, adarms], layers=layer_pair, rotary_emb=rotary, **extra)
            return h

        ref_out = _run_two_layers(mp.compute_layer_complete, prefix_embs, suffix_embs)
        ref_out[1].pow(2).mean().backward()
        ref_grads = {n: p.grad.clone() for n, p in pwe.named_parameters() if p.grad is not None}
        # Confirm PaliGemma prefix layers genuinely received gradients from suffix loss.
        self.assertTrue(any("paligemma.model.language_model.layers.0" in n for n in ref_grads))

        for attn_impl in ("eager", "sdpa"):
            pwe.zero_grad()
            p_in = prefix_embs.detach().requires_grad_(True)
            s_in = suffix_embs.detach().requires_grad_(True)
            v2_out = _run_two_layers(mod.compute_layer_complete_v2, p_in, s_in, attn_impl=attn_impl)
            v2_out[1].pow(2).mean().backward()
            # Valid prefix tokens (non-padded) and all suffix tokens must match upstream < 1e-6.
            valid_p = pad_masks[:, :P].unsqueeze(-1)
            fwd_diff = max(
                ((ref_out[0].detach() - v2_out[0].detach()).abs() * valid_p).max().item(),
                (ref_out[1].detach() - v2_out[1].detach()).abs().max().item(),
            )
            grad_diff = max(
                (ref_grads[n] - p.grad).abs().max().item()
                for n, p in pwe.named_parameters()
                if p.grad is not None and n in ref_grads
            )
            self.assertTrue(torch.isfinite(v2_out[0]).all())
            self.assertTrue(torch.isfinite(v2_out[1]).all())
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in pwe.parameters() if p.grad is not None))
            self.assertLess(fwd_diff, 1e-6, f"Full-FT {attn_impl} fwd_diff={fwd_diff}")
            self.assertLess(grad_diff, 1e-6, f"Full-FT {attn_impl} grad_diff={grad_diff}")

    def test_p3_expert_only_no_grad_kv_cache_matches_upstream_and_hybrid_autocast(self):
        torch.manual_seed(11)
        pwe = _build_tiny_pwe(train_expert_only=True, freeze_vision_encoder=True, precision="float32")
        mod.apply_pi05_v2_freeze_rules(pwe, freeze_vocab=True)

        class _TinyPI05Pytorch(torch.nn.Module):
            def __init__(self, backbone):
                super().__init__()
                self.paligemma_with_expert = backbone
                self.config = SimpleNamespace(chunk_size=6)
                self.action_in_proj = torch.nn.Linear(6, 64)
                self.action_out_proj = torch.nn.Linear(64, 6)
                self.time_mlp_in = torch.nn.Linear(64, 64)
                self.time_mlp_out = torch.nn.Linear(64, 64)
                self._p_embs = None
                self._p_pad = None
                self._p_att = None

            def _apply_checkpoint(self, func, *args, **kwargs):
                return func(*args, **kwargs)

            def embed_prefix(self, images, img_masks, tokens, masks):
                return self._p_embs, self._p_pad, self._p_att

            def embed_suffix(self, x_t, time):
                emb = self.action_in_proj(x_t)
                cond = torch.nn.functional.silu(self.time_mlp_out(torch.nn.functional.silu(self.time_mlp_in(emb.mean(1)))))
                pad = torch.ones(x_t.shape[0], x_t.shape[1], dtype=torch.bool)
                att = torch.zeros(x_t.shape[0], x_t.shape[1], dtype=torch.bool)
                att[:, 0] = True
                return emb, pad, att, cond

        tiny = _TinyPI05Pytorch(pwe)
        torch.manual_seed(11)
        B, P, S = 2, 10, 6
        tiny._p_embs = torch.randn(B, P, 64)
        tiny._p_pad = torch.ones(B, P, dtype=torch.bool)
        tiny._p_pad[1, -2:] = False
        tiny._p_att = torch.zeros(B, P, dtype=torch.bool)
        actions = torch.randn(B, S, 6)
        noise = torch.randn(B, S, 6)
        t_val = torch.tensor([0.3, 0.7])

        # Reference joint forward (upstream PI05Pytorch.forward)
        ref_loss_mat = mp.PI05Pytorch.forward(tiny, None, None, None, None, actions, noise, t_val)
        ref_loss_mat.mean().backward()
        ref_grads = {n: p.grad.clone() for n, p in tiny.named_parameters() if p.grad is not None}

        for attn_impl in ("eager", "sdpa"):
            tiny.zero_grad()
            opt_loss_mat = mod.pi05_pytorch_forward_v2(
                tiny, None, None, None, None, actions, noise, t_val, attn_impl=attn_impl
            )
            opt_loss_mat.mean().backward()
            fwd_diff = (ref_loss_mat.detach() - opt_loss_mat.detach()).abs().max().item()
            grad_diff = max(
                (ref_grads[n] - p.grad).abs().max().item()
                for n, p in tiny.named_parameters()
                if p.grad is not None and n in ref_grads
            )
            tol = 1e-5
            self.assertLess(fwd_diff, tol, f"Expert-only {attn_impl} fwd_diff={fwd_diff}")
            self.assertLess(grad_diff, tol, f"Expert-only {attn_impl} grad_diff={grad_diff}")

        # Now apply Hybrid precision (BF16 frozen PaliGemma, FP32 trainable Expert) and verify both
        # CPU bf16 autocast and non-autocast execute cleanly.
        mod.apply_pi05_v2_hybrid_precision(pwe, precision="bfloat16", freeze_vocab=True)
        for use_ac in (True, False):
            for attn_impl in ("eager", "sdpa"):
                tiny.zero_grad()
                if use_ac:
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        lm = mod.pi05_pytorch_forward_v2(
                            tiny, None, None, None, None, actions, noise, t_val, attn_impl=attn_impl
                        )
                else:
                    lm = mod.pi05_pytorch_forward_v2(
                        tiny, None, None, None, None, actions, noise, t_val, attn_impl=attn_impl
                    )
                lm.mean().backward()
                self.assertTrue(torch.isfinite(lm).all())

    def test_p4_action_is_pad_exact_masking_mean_and_none(self):
        class _FakePI05Policy:
            def __init__(self, raw_losses):
                self.config = SimpleNamespace(output_features={ACTION: SimpleNamespace(shape=(6,))})
                self.model = SimpleNamespace(
                    sample_noise=lambda shape, device: torch.zeros(shape, device=device),
                    sample_time=lambda b, device: torch.zeros(b, device=device),
                    forward=lambda *args: raw_losses,
                )

            def _preprocess_images(self, batch):
                return [], []

            def prepare_action(self, batch):
                return batch[ACTION]

        raw = torch.ones((2, 4, 8), dtype=torch.float32)
        # Set padded slots to huge 1000.0 so any leakage fails loudly.
        raw[0, 2:, :6] = 1000.0
        raw[1, 3:, :6] = 1000.0
        raw[0, :2, :6] = 2.0
        raw[1, :3, :6] = 4.0

        batch = {
            OBS_LANGUAGE_TOKENS: torch.zeros((2, 4), dtype=torch.long),
            OBS_LANGUAGE_ATTENTION_MASK: torch.ones((2, 4), dtype=torch.bool),
            ACTION: torch.zeros((2, 4, 6)),
            "action_is_pad": torch.tensor([
                [False, False, True, True],
                [False, False, False, True],
            ]),
        }
        pol = _FakePI05Policy(raw)
        loss_mean, info_mean = mod.masked_pi05_policy_forward(pol, batch, reduction="mean", mask_action_pad=True)
        # Expected weighted mean over 2 valid steps @ 2.0 + 3 valid steps @ 4.0 = (4 + 12)/5 = 3.2
        self.assertAlmostEqual(float(loss_mean.item()), 3.2, places=5)
        self.assertAlmostEqual(info_mean["valid_action_fraction"], 5.0 / 8.0, places=5)

        loss_none, _ = mod.masked_pi05_policy_forward(pol, batch, reduction="none", mask_action_pad=True)
        self.assertAlmostEqual(float(loss_none[0].item()), 2.0, places=5)
        self.assertAlmostEqual(float(loss_none[1].item()), 4.0, places=5)

        # Edge case: all padded -> zero NaN
        batch_all_pad = dict(batch, action_is_pad=torch.ones((2, 4), dtype=torch.bool))
        loss_zero, _ = mod.masked_pi05_policy_forward(pol, batch_all_pad, reduction="mean", mask_action_pad=True)
        self.assertTrue(torch.isfinite(loss_zero).all())
        self.assertAlmostEqual(float(loss_zero.item()), 0.0, places=6)

    def test_p5_state_quantile_expansion_gives_zero_neg1_on_unpatched_native_tokenizer_and_no_resume_double_expand(self):
        # Use exact real V2 `pi05/sort_train` stats values (including wrist_flex min=-0.79, dev min=-1.14).
        orig_stats = {
            "observation.state": {
                "min": [-69.58, -103.78, -73.45, -0.79, -64.04, 0.75],
                "q01": [-53.23, -103.69, -45.93, 10.64, -53.76, 0.82],
                "q99": [30.90, 45.82, 96.13, 94.83, 110.37, 79.79],
                "max": [44.62, 55.60, 97.36, 100.75, 134.64, 87.81],
            },
            "action": {
                "min": [-69.58, -104.50, -73.45, -0.79, -64.04, 0.60],
                "q01": [-54.07, -104.44, -51.78, 8.31, -54.34, 0.65],
                "q99": [30.95, 42.55, 93.71, 95.58, 111.16, 82.79],
                "max": [44.62, 55.60, 97.36, 101.27, 134.64, 87.81],
            },
        }
        snapshot = copy.deepcopy(orig_stats)
        expanded = mod.expand_pi05_state_quantile_stats(orig_stats)

        # Caller dict & `action` quantiles must remain 100% untouched.
        self.assertEqual(orig_stats, snapshot)
        self.assertEqual(expanded["action"], snapshot["action"])

        # Normalize worst-case extreme dev/train state (including wrist_flex=-1.14, pan=-69.58)
        # using expanded q01/q99 and pass to UNPATCHED upstream Pi05PrepareStateTokenizerProcessorStep!
        q01 = np.array(expanded["observation.state"]["q01"], dtype=np.float64)
        q99 = np.array(expanded["observation.state"]["q99"], dtype=np.float64)
        extremes = np.array([
            [-69.58, -103.78, -73.45, -1.14, -64.04, 0.20],  # low extremes + slight real-robot rest overshoot
            [44.62, 55.60, 97.36, 101.27, 134.64, 87.81],     # high extremes
        ], dtype=np.float64)
        normed = 2.0 * (extremes - q01) / (q99 - q01) - 1.0
        step = Pi05PrepareStateTokenizerProcessorStep(max_state_dim=32)
        tr = {
            TransitionKey.OBSERVATION: {OBS_STATE: torch.tensor(normed, dtype=torch.float32)},
            TransitionKey.COMPLEMENTARY_DATA: {"task": ["Put snack A.", "Put snack B."]},
        }
        out = step(tr)
        for prompt in out[TransitionKey.COMPLEMENTARY_DATA]["task"]:
            self.assertNotIn(" -1", prompt, f"Unexpected -1 OOD token in native tokenizer output: {prompt}")
            self.assertNotIn("State: -1", prompt)

        # Verify `install_pi05_v2_hooks` expands on initial train and does NOT double-expand on `--resume=true`.
        from lerobot.scripts import lerobot_train

        captured: list[dict] = []
        orig_fn = lerobot_train.make_pre_post_processors

        def _fake_make_pre_post(*args, **kwargs):
            captured.append(kwargs)
            return ("pre", "post")

        lerobot_train.make_pre_post_processors = _fake_make_pre_post
        saved = mod.install_pi05_v2_hooks()
        try:
            # Initial train call (both dataset_stats and preprocessor_overrides present)
            lerobot_train.make_pre_post_processors(
                dataset_stats=orig_stats,
                preprocessor_overrides={"normalizer_processor": {"stats": orig_stats}},
                postprocessor_overrides={"unnormalizer_processor": {"stats": orig_stats}},
            )
            # Resume call (neither stats kwarg passed, matching lerobot_train.py:140-167)
            lerobot_train.make_pre_post_processors(
                preprocessor_overrides={"normalizer_processor": {"features": {}}},
                postprocessor_overrides={"unnormalizer_processor": {"features": {}}},
            )
        finally:
            lerobot_train.make_pre_post_processors = orig_fn
            mp.PaliGemmaWithExpertModel._set_requires_grad = saved["set_requires_grad"]  # noqa: SLF001
            mp.PaliGemmaWithExpertModel.to_bfloat16_for_selected_params = saved["to_bfloat16"]
            mp.compute_layer_complete = saved["compute_layer_complete"]
            mp.PI05Pytorch.forward = saved["pytorch_forward"]
            mp.PI05Policy.forward = saved["policy_forward"]
            from lerobot.policies.pi05 import processor_pi05
            processor_pi05.Pi05PrepareStateTokenizerProcessorStep.__call__ = saved["state_tok_call"]
            lerobot_train.make_policy = saved["make_policy"]

        self.assertEqual(len(captured), 2)
        # Call 0 (initial): observation.state expanded, action untouched
        self.assertLess(
            captured[0]["preprocessor_overrides"]["normalizer_processor"]["stats"]["observation.state"]["q01"][0],
            orig_stats["observation.state"]["q01"][0],
        )
        self.assertEqual(
            captured[0]["postprocessor_overrides"]["unnormalizer_processor"]["stats"]["action"],
            orig_stats["action"],
        )
        # Call 1 (resume): no stats injected/re-expanded
        self.assertNotIn("dataset_stats", captured[1])
        self.assertNotIn("stats", captured[1]["preprocessor_overrides"]["normalizer_processor"])
