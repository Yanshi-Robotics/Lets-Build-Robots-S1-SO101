#!/usr/bin/env python3
"""SmolVLA V2 training entry point for LeRobot 0.6.1 (zero site-packages edits).

Fixes the V1 SmolVLA late-decay BF16 rounding floor discovered on SO-101 sorting:
  - Upstream `lerobot/smolvla_base` stores 96.61M / 99.88M (96.72%) trainable `lm_expert`
    weights in pure `bfloat16` with `use_amp=False` (no FP32 master weights). Near cosine
    decay (`lr -> 2.5e-6`), AdamW updates fall below BF16 half-ULP and round to zero.
  - This wrapper hooks `lerobot.scripts.lerobot_train.make_policy` (active on BOTH fresh
    training AND `--resume=true`) to promote all trainable parameters (`lm_expert` +
    state/action projections) to FP32 master weights while keeping the frozen SmolVLM2
    backbone in BF16. `SmolVLMWithExpertModel` dynamically casts layer inputs/KV/outputs
    to each layer's weight dtype, and A100 runs FP32 matmuls on TF32 Tensor Cores
    (`allow_tf32=True`).
  - Hard-asserts at step 0: `trainable_bf16 == 0` and `use_amp is False` (forbidding the
    FP16 `GradScaler` vs BF16 VLM crash in `lerobot_train.py:253-256`).
"""
from __future__ import annotations

import logging
import sys
from typing import Any

import torch


def parse_v2_wrapper_args(argv: list[str]) -> tuple[dict[str, Any], list[str]]:
    """Strip SmolVLA V2 wrapper flags before passing remaining CLI args to `lerobot-train`."""
    opts: dict[str, Any] = {
        "fp32_expert": True,
    }
    passthrough: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--smolvla-fp32-expert":
            opts["fp32_expert"] = True
        elif tok == "--no-smolvla-fp32-expert":
            opts["fp32_expert"] = False
        elif tok.startswith("--smolvla-fp32-expert="):
            opts["fp32_expert"] = tok.split("=", 1)[1].strip().lower() in {"1", "true", "yes"}
        else:
            passthrough.append(tok)
        i += 1
    return opts, passthrough


def summarize_param_dtypes(model: torch.nn.Module) -> dict[str, int]:
    """Count trainable vs frozen parameters broken down by dtype."""
    summary = {
        "trainable_fp32": 0,
        "trainable_bf16": 0,
        "trainable_other": 0,
        "frozen_fp32": 0,
        "frozen_bf16": 0,
        "frozen_other": 0,
    }
    for param in model.parameters():
        n = param.numel()
        prefix = "trainable" if param.requires_grad else "frozen"
        if param.dtype == torch.float32:
            summary[f"{prefix}_fp32"] += n
        elif param.dtype == torch.bfloat16:
            summary[f"{prefix}_bf16"] += n
        else:
            summary[f"{prefix}_other"] += n
    return summary


def promote_smolvla_trainable_to_fp32(policy: torch.nn.Module) -> dict[str, int]:
    """Promote all trainable SmolVLA parameters to FP32 master weights; keep frozen VLM BF16."""
    promoted_tensors = 0
    promoted_numel = 0
    for param in policy.parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.to(dtype=torch.float32)
            promoted_tensors += 1
            promoted_numel += param.numel()
    stats = summarize_param_dtypes(policy)
    stats["promoted_tensors"] = promoted_tensors
    stats["promoted_numel"] = promoted_numel
    return stats


def assert_smolvla_v2_invariants(policy: torch.nn.Module, *, fp32_expert: bool = True) -> dict[str, int]:
    """Fail fast at step 0 if precision or AMP configuration would degrade or crash training."""
    cfg = getattr(policy, "config", None)
    if cfg is not None and bool(getattr(cfg, "use_amp", False)):
        raise RuntimeError(
            "SmolVLA V2 forbids `--policy.use_amp=true` under LeRobot 0.6.1 "
            "(triggers FP16 GradScaler unscale crash on BF16 VLM parameters)."
        )
    stats = summarize_param_dtypes(policy)
    if fp32_expert and stats["trainable_bf16"] != 0:
        raise RuntimeError(
            f"SmolVLA V2 invariant failed: expected 0 trainable BF16 parameters, "
            f"found {stats['trainable_bf16']}."
        )
    if stats["trainable_fp32"] + stats["trainable_bf16"] + stats["trainable_other"] == 0:
        raise RuntimeError("SmolVLA V2 invariant failed: model has 0 trainable parameters.")
    return stats


def install_smolvla_v2_hooks(*, fp32_expert: bool = True) -> dict[str, Any]:
    """Patch `lerobot.scripts.lerobot_train.make_policy` in-process without editing site-packages."""
    from lerobot.scripts import lerobot_train

    orig_make_policy = lerobot_train.make_policy

    def wrapped_make_policy(*args: Any, **kwargs: Any):
        policy = orig_make_policy(*args, **kwargs)
        if fp32_expert:
            stats = promote_smolvla_trainable_to_fp32(policy)
        else:
            stats = summarize_param_dtypes(policy)
        assert_smolvla_v2_invariants(policy, fp32_expert=fp32_expert)
        logging.info(
            "[SmolVLA-V2] Step-0 precision audit (fp32_expert=%s): "
            "trainable_fp32=%.2fM, trainable_bf16=%.2fM, frozen_bf16=%.2fM, frozen_fp32=%.2fM",
            fp32_expert,
            stats["trainable_fp32"] / 1e6,
            stats["trainable_bf16"] / 1e6,
            stats["frozen_bf16"] / 1e6,
            stats["frozen_fp32"] / 1e6,
        )
        print(
            f"[SmolVLA-V2] Step-0 audit PASS (fp32_expert={fp32_expert}): "
            f"trainable_fp32={stats['trainable_fp32'] / 1e6:.2f}M, "
            f"trainable_bf16={stats['trainable_bf16'] / 1e6:.2f}M, "
            f"frozen_bf16={stats['frozen_bf16'] / 1e6:.2f}M",
            flush=True,
        )
        return policy

    lerobot_train.make_policy = wrapped_make_policy
    return {"orig_make_policy": orig_make_policy}


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    opts, passthrough = parse_v2_wrapper_args(raw_argv)
    install_smolvla_v2_hooks(fp32_expert=opts["fp32_expert"])

    from lerobot.scripts import lerobot_train

    sys.argv = ["lerobot-train", *passthrough]
    lerobot_train.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
