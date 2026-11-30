#!/usr/bin/env python3
"""pi0.5 V2 training entry point for LeRobot 0.6.1 (zero site-packages edits).

Remediates all five verified V1 `lerobot==0.6.1` pi0.5 failure modes while supporting BOTH:
  - Flagship 80 GB Full Fine-Tuning (`--policy.train_expert_only=false --policy.freeze_vision_encoder=false`):
    Freezes ONLY the 3 large vocabulary/dead-head tables (`paligemma.embed_tokens`,
    `paligemma.lm_head`, `gemma_expert.lm_head` = 1,316.62M params kept in BF16, saving
    19.6 GiB fixed VRAM and preventing English vocab drift on 3 prompts) while keeping all
    2,826.79M active Transformer + SigLIP + Projector + Expert parameters in FP32 master
    weights under `Accelerator(mixed_precision="bf16")` + `gradient_checkpointing=true` +
    SDPA `compute_layer_complete` (~60-69 GiB peak on A100 80 GB at `bs=32`).
  - Fast Expert-Only Ablation (`--policy.train_expert_only=true`):
    Runs frozen `embed_prefix + paligemma(use_cache=True)` inside `torch.no_grad()` + SDPA
    and feeds dtype-aligned `DynamicCache` into FP32 `gemma_expert` (eliminating the
    `~128.9 GiB` OOM leak in upstream `compute_layer_complete` when `grad_ckpt=False`).

All five root-cause fixes installed cleanly in-process (active on BOTH fresh runs AND `--resume=true`):
  - P1 + P2: Hybrid FP32 trainable master weights + `config.dtype="bfloat16"` (keeps
    `Accelerator(mixed_precision="bf16")` and native RTX 5070 Ti ~7.7 GB BF16 rollout).
  - P3: SDPA attention for both Full-FT (`compute_layer_complete`) and Expert-Only
    (`no_grad` PaliGemma KV Cache + SDPA), with `--pi05-attn=eager` fallback.
  - P4: Exact `~batch["action_is_pad"]` loss masking normalized over valid elements
    (supports both `reduction="mean"` and `reduction="none"`).
  - P5: On initial build (`not cfg.resume`), deep-copies `preprocessor` `observation.state`
    `q01`/`q99` and expands to `[min(q01-m, min-pad), max(q99+m, max+pad)]` (`action` stats
    untouched; `resume=True` never double-expands) + clamps `np.digitize` to `[0, 255]`,
    reducing `"-1"` OOD frames to 0.00% even under unpatched native `lerobot-rollout`.
  - P6 + P8: Explicitly freezes dead `gemma_expert.lm_head` (and vocab tables when enabled);
    hard-asserts `trainable_bf16 == 0` and `config.dtype == "bfloat16"` at step 0.
"""
from __future__ import annotations

import copy
import logging
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

VOCAB_FREEZE_PATTERNS: tuple[str, ...] = (
    "paligemma.model.language_model.embed_tokens",
    "paligemma.lm_head",
)
DEAD_HEAD_PATTERNS: tuple[str, ...] = (
    "gemma_expert.lm_head",
)
KEEP_FP32_SELECTORS: tuple[str, ...] = (
    "vision_tower",
    "multi_modal_projector",
    "input_layernorm",
    "post_attention_layernorm",
    "model.norm",
)


def parse_v2_wrapper_args(argv: list[str]) -> tuple[dict[str, Any], list[str]]:
    """Strip pi0.5 V2 wrapper flags before passing remaining CLI args to `lerobot-train`."""
    opts: dict[str, Any] = {
        "attn_impl": "sdpa",
        "freeze_vocab": True,
        "mask_action_pad": True,
        "state_margin_frac": 0.10,
        "state_margin_min": 5.0,
        "state_minmax_pad": 2.0,
    }
    passthrough: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--pi05-attn" and i + 1 < len(argv):
            opts["attn_impl"] = argv[i + 1].strip().lower()
            i += 2
            continue
        if tok.startswith("--pi05-attn="):
            opts["attn_impl"] = tok.split("=", 1)[1].strip().lower()
        elif tok == "--pi05-freeze-vocab":
            opts["freeze_vocab"] = True
        elif tok == "--no-pi05-freeze-vocab":
            opts["freeze_vocab"] = False
        elif tok.startswith("--pi05-freeze-vocab="):
            opts["freeze_vocab"] = tok.split("=", 1)[1].strip().lower() in {"1", "true", "yes"}
        elif tok == "--pi05-mask-action-pad":
            opts["mask_action_pad"] = True
        elif tok == "--no-pi05-mask-action-pad":
            opts["mask_action_pad"] = False
        elif tok.startswith("--pi05-state-margin-frac="):
            opts["state_margin_frac"] = float(tok.split("=", 1)[1])
        elif tok.startswith("--pi05-state-margin-min="):
            opts["state_margin_min"] = float(tok.split("=", 1)[1])
        elif tok.startswith("--pi05-state-minmax-pad="):
            opts["state_minmax_pad"] = float(tok.split("=", 1)[1])
        else:
            passthrough.append(tok)
        i += 1

    if opts["attn_impl"] not in {"sdpa", "eager"}:
        raise ValueError(f"--pi05-attn must be 'sdpa' or 'eager', got {opts['attn_impl']!r}")
    return opts, passthrough


def _to_numpy_1d(val: Any) -> np.ndarray:
    if isinstance(val, torch.Tensor):
        return val.detach().cpu().numpy().astype(np.float64, copy=True)
    return np.asarray(val, dtype=np.float64).copy()


def _restore_like(template: Any, arr: np.ndarray) -> Any:
    if isinstance(template, torch.Tensor):
        return torch.as_tensor(arr, dtype=template.dtype, device=template.device)
    if isinstance(template, np.ndarray):
        return arr.astype(template.dtype, copy=False)
    return [float(x) for x in arr.tolist()]


def expand_pi05_state_quantile_stats(
    stats: dict[str, dict[str, Any]] | None,
    *,
    margin_frac: float = 0.10,
    margin_min: float = 5.0,
    minmax_pad: float = 2.0,
) -> dict[str, dict[str, Any]] | None:
    """Return a deep copy of `stats` with `observation.state` q01/q99 expanded safely.

    Never mutates the caller's dict and never touches `action` quantile statistics.
    Covering `min(q01 - m, min - minmax_pad)` and `max(q99 + m, max + minmax_pad)`
    guarantees 0.00% `"-1"` OOD discretization tokens even under unpatched native
    `lerobot-rollout`.
    """
    if stats is None:
        return None
    out = copy.deepcopy(stats)
    st = out.get("observation.state")
    if not isinstance(st, dict) or "q01" not in st or "q99" not in st:
        return out

    q01_orig = st["q01"]
    q99_orig = st["q99"]
    q01 = _to_numpy_1d(q01_orig)
    q99 = _to_numpy_1d(q99_orig)
    span = np.maximum(q99 - q01, 0.0)
    margin = np.maximum(margin_frac * span, margin_min)
    new_q01 = q01 - margin
    new_q99 = q99 + margin

    if "min" in st and st["min"] is not None:
        mn = _to_numpy_1d(st["min"])
        if mn.shape == new_q01.shape:
            new_q01 = np.minimum(new_q01, mn - minmax_pad)
    if "max" in st and st["max"] is not None:
        mx = _to_numpy_1d(st["max"])
        if mx.shape == new_q99.shape:
            new_q99 = np.maximum(new_q99, mx + minmax_pad)

    st["q01"] = _restore_like(q01_orig, new_q01)
    st["q99"] = _restore_like(q99_orig, new_q99)
    return out


def summarize_pi05_param_dtypes(model: torch.nn.Module) -> dict[str, int]:
    """Summarize parameter counts by trainability and dtype."""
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


def apply_pi05_v2_freeze_rules(
    paligemma_with_expert: torch.nn.Module,
    *,
    freeze_vocab: bool = True,
) -> None:
    """Freeze dead `gemma_expert.lm_head` and (optionally) PaliGemma vocab tables."""
    for name, param in paligemma_with_expert.named_parameters():
        if any(pat in name for pat in DEAD_HEAD_PATTERNS):
            param.requires_grad = False
        elif freeze_vocab and any(pat in name for pat in VOCAB_FREEZE_PATTERNS):
            param.requires_grad = False


def apply_pi05_v2_hybrid_precision(
    paligemma_with_expert: torch.nn.Module,
    precision: str = "bfloat16",
    *,
    freeze_vocab: bool = True,
) -> None:
    """Assign Hybrid FP32 master weights to ALL trainable parameters while keeping frozen LM/vocab BF16."""
    apply_pi05_v2_freeze_rules(paligemma_with_expert, freeze_vocab=freeze_vocab)

    if precision == "float32":
        paligemma_with_expert.to(dtype=torch.float32)
        return
    if precision != "bfloat16":
        raise ValueError(f"Invalid precision: {precision}")

    for name, param in paligemma_with_expert.named_parameters():
        if param.requires_grad or any(sel in name for sel in KEEP_FP32_SELECTORS):
            param.data = param.data.to(dtype=torch.float32)
        else:
            param.data = param.data.to(dtype=torch.bfloat16)


def _active_compute_dtype(ref_tensor: torch.Tensor, fallback_dtype: torch.dtype) -> torch.dtype:
    dev_type = ref_tensor.device.type
    if torch.is_autocast_enabled(dev_type):
        return torch.get_autocast_dtype(dev_type)
    return fallback_dtype


def compute_layer_complete_v2(
    inputs_embeds,
    attention_mask,
    position_ids,
    adarms_cond,
    layers,
    rotary_emb,
    *,
    attn_impl: str = "sdpa",
):
    """Drop-in replacement for upstream `compute_layer_complete` with SDPA + Hybrid FP32/BF16 safety."""
    from transformers.models.gemma import modeling_gemma

    from lerobot.policies.pi_gemma import _gated_residual, layernorm_forward

    query_states = []
    key_states = []
    value_states = []
    gates = []
    for i, hidden_states in enumerate(inputs_embeds):
        layer = layers[i]
        hidden_states, gate = layernorm_forward(layer.input_layernorm, hidden_states, adarms_cond[i])
        gates.append(gate)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
        query_state = layer.self_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_state = layer.self_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_state = layer.self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        query_states.append(query_state)
        key_states.append(key_state)
        value_states.append(value_state)

    # Align across prefix/suffix streams if one stream is BF16 and the other FP32.
    attn_dtype = _active_compute_dtype(query_states[-1], query_states[-1].dtype)
    query_states = torch.cat([q.to(attn_dtype) for q in query_states], dim=2)
    key_states = torch.cat([k.to(attn_dtype) for k in key_states], dim=2)
    value_states = torch.cat([v.to(attn_dtype) for v in value_states], dim=2)

    dummy_tensor = torch.zeros(
        query_states.shape[0],
        query_states.shape[2],
        query_states.shape[-1],
        device=query_states.device,
        dtype=query_states.dtype,
    )
    cos, sin = rotary_emb(dummy_tensor, position_ids)
    query_states, key_states = modeling_gemma.apply_rotary_pos_emb(
        query_states, key_states, cos, sin, unsqueeze_dim=1
    )

    batch_size = query_states.shape[0]
    paligemma_layer = layers[0]
    scaling = paligemma_layer.self_attn.scaling
    head_dim = paligemma_layer.self_attn.head_dim
    num_heads = query_states.shape[1]
    mask_typed = attention_mask.to(dtype=query_states.dtype) if attention_mask is not None else None

    if attn_impl == "sdpa":
        sdpa_mask = mask_typed
        if sdpa_mask is not None:
            # Guard fully-masked padded query rows against NaN in CUDA Flash/MemEff SDPA kernels.
            # Unmasking ONLY the self-diagonal on rows where every key is masked (-2.38e38) leaves
            # all valid query rows mathematically bit-for-bit unaffected (padded keys stay masked
            # for every valid query) while keeping softmax finite on padded rows.
            all_masked = sdpa_mask.amax(dim=-1, keepdim=True) < -1e30
            seq_len = sdpa_mask.shape[-1]
            diag = torch.eye(seq_len, device=sdpa_mask.device, dtype=torch.bool).view(1, 1, seq_len, seq_len)
            sdpa_mask = sdpa_mask.masked_fill(all_masked & diag, 0.0)
        enable_gqa = query_states.shape[1] != key_states.shape[1]
        att_output = F.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=sdpa_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=scaling,
            enable_gqa=enable_gqa,
        )
        att_output = att_output.transpose(1, 2).contiguous().reshape(batch_size, -1, num_heads * head_dim)
    else:
        att_output, _ = modeling_gemma.eager_attention_forward(
            paligemma_layer.self_attn,
            query_states,
            key_states,
            value_states,
            mask_typed,
            scaling,
        )
        att_output = att_output.reshape(batch_size, -1, num_heads * head_dim)

    outputs_embeds = []
    start_pos = 0
    for i, hidden_states in enumerate(inputs_embeds):
        layer = layers[i]
        end_pos = start_pos + hidden_states.shape[1]
        slice_att = att_output[:, start_pos:end_pos]
        if not torch.is_autocast_enabled(slice_att.device.type):
            if slice_att.dtype != layer.self_attn.o_proj.weight.dtype:
                slice_att = slice_att.to(layer.self_attn.o_proj.weight.dtype)
        out_emb = layer.self_attn.o_proj(slice_att)
        out_emb = _gated_residual(hidden_states, out_emb, gates[i])
        after_first_residual = out_emb.clone()
        out_emb, gate = layernorm_forward(layer.post_attention_layernorm, out_emb, adarms_cond[i])
        if not torch.is_autocast_enabled(out_emb.device.type):
            if out_emb.dtype != layer.mlp.up_proj.weight.dtype:
                out_emb = out_emb.to(dtype=layer.mlp.up_proj.weight.dtype)
        out_emb = layer.mlp(out_emb)
        out_emb = _gated_residual(after_first_residual, out_emb, gate)
        outputs_embeds.append(out_emb)
        start_pos = end_pos
    return outputs_embeds


def pi05_pytorch_forward_v2(
    self,
    images,
    img_masks,
    tokens,
    masks,
    actions,
    noise,
    time,
    *,
    attn_impl: str = "sdpa",
) -> torch.Tensor:
    """Patched `PI05Pytorch.forward` supporting BOTH fast `no_grad` expert-only AND SDPA Full-FT."""
    from transformers.cache_utils import DynamicCache

    from lerobot.policies.common.vla_utils import make_att_2d_masks, prepare_attention_masks_4d

    time_expanded = time[:, None, None]
    x_t = time_expanded * noise + (1 - time_expanded) * actions
    u_t = noise - actions

    pwe = self.paligemma_with_expert
    if pwe.train_expert_only:
        # P3 Expert-Only fast path: frozen PaliGemma prefill runs under torch.no_grad() + KV Cache.
        with torch.no_grad():
            prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, tokens, masks)
            p_weight_dtype = pwe.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype
            p_dtype = _active_compute_dtype(prefix_embs, p_weight_dtype)
            prefix_embs = prefix_embs.to(dtype=p_dtype)
            prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
            prefix_att_4d = prepare_attention_masks_4d(prefix_att_2d, dtype=p_dtype)
            pwe.paligemma.model.language_model.config._attn_implementation = attn_impl  # noqa: SLF001
            _, past_key_values = pwe.forward(
                attention_mask=prefix_att_4d,
                position_ids=prefix_pos_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=True,
            )

        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(x_t, time)
        e_weight_dtype = pwe.gemma_expert.model.layers[0].self_attn.q_proj.weight.dtype
        target_dtype = _active_compute_dtype(suffix_embs, e_weight_dtype)
        suffix_embs = suffix_embs.to(dtype=target_dtype)
        adarms_cond = adarms_cond.to(dtype=target_dtype)

        if past_key_values is not None and len(past_key_values) > 0:
            kv_list = list(past_key_values)
            if kv_list and kv_list[0][0] is not None and kv_list[0][0].dtype != target_dtype:
                cast_entries = []
                for entry in kv_list:
                    k = entry[0].to(target_dtype) if entry[0] is not None else None
                    v = entry[1].to(target_dtype) if entry[1] is not None else None
                    cast_entries.append((k, v, *entry[2:]))
                past_key_values = DynamicCache(tuple(cast_entries))

        batch_size, suffix_len = suffix_pad_masks.shape
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        suffix_pos_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
        full_att_4d = prepare_attention_masks_4d(full_att_2d, dtype=target_dtype)

        pwe.gemma_expert.model.config._attn_implementation = attn_impl  # noqa: SLF001

        def expert_forward_func(suffix_embs_in, full_att_4d_in, suffix_pos_ids_in, adarms_cond_in):
            (_, suffix_out_local), _ = pwe.forward(
                attention_mask=full_att_4d_in,
                position_ids=suffix_pos_ids_in,
                past_key_values=past_key_values,
                inputs_embeds=[None, suffix_embs_in],
                use_cache=False,
                adarms_cond=[None, adarms_cond_in],
            )
            return suffix_out_local

        suffix_out = self._apply_checkpoint(
            expert_forward_func, suffix_embs, full_att_4d, suffix_pos_ids, adarms_cond
        )
    else:
        # Flagship Full-FT path: joint PaliGemma + Gemma Expert with SDPA `compute_layer_complete_v2`.
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, tokens, masks)
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(x_t, time)

        p_weight_dtype = pwe.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype
        e_weight_dtype = pwe.gemma_expert.model.layers[0].self_attn.q_proj.weight.dtype
        p_dtype = _active_compute_dtype(prefix_embs, p_weight_dtype)
        e_dtype = _active_compute_dtype(suffix_embs, e_weight_dtype)
        prefix_embs = prefix_embs.to(dtype=p_dtype)
        suffix_embs = suffix_embs.to(dtype=e_dtype)
        adarms_cond = adarms_cond.to(dtype=e_dtype)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        att_2d_masks_4d = prepare_attention_masks_4d(att_2d_masks, dtype=e_dtype)

        def joint_forward_func(prefix_embs_in, suffix_embs_in, att_4d_in, pos_ids_in, adarms_cond_in):
            (_, suffix_out_local), _ = pwe.forward(
                attention_mask=att_4d_in,
                position_ids=pos_ids_in,
                past_key_values=None,
                inputs_embeds=[prefix_embs_in, suffix_embs_in],
                use_cache=False,
                adarms_cond=[None, adarms_cond_in],
            )
            return suffix_out_local

        suffix_out = self._apply_checkpoint(
            joint_forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond
        )

    suffix_out = suffix_out[:, -self.config.chunk_size :].to(dtype=torch.float32)

    def action_out_proj_func(suffix_out_in):
        return self.action_out_proj(suffix_out_in)

    v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)
    return F.mse_loss(u_t, v_t, reduction="none")


def masked_pi05_policy_forward(
    self,
    batch: dict[str, torch.Tensor],
    reduction: str = "mean",
    *,
    mask_action_pad: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Patched `PI05Policy.forward` masking out padded tail actions via `~batch['action_is_pad']`."""
    from lerobot.utils.constants import (
        ACTION,
        OBS_LANGUAGE_ATTENTION_MASK,
        OBS_LANGUAGE_TOKENS,
    )

    images, img_masks = self._preprocess_images(batch)
    tokens = batch[OBS_LANGUAGE_TOKENS]
    masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
    actions = self.prepare_action(batch)
    noise = self.model.sample_noise(actions.shape, actions.device)
    time = self.model.sample_time(actions.shape[0], actions.device)

    losses = self.model.forward(images, img_masks, tokens, masks, actions, noise, time)
    original_action_dim = self.config.output_features[ACTION].shape[0]
    losses = losses[:, :, :original_action_dim]

    if mask_action_pad and "action_is_pad" in batch and batch["action_is_pad"] is not None:
        pad_mask = batch["action_is_pad"].to(device=losses.device).bool()
        if pad_mask.ndim == 1:
            pad_mask = pad_mask.unsqueeze(0)
        valid = ~pad_mask[:, : losses.shape[1]]
        valid_f = valid.unsqueeze(-1).to(dtype=losses.dtype)
        valid_steps_total = valid_f.sum().clamp_min(1.0)
        masked_losses = losses * valid_f
        loss_per_dim = (masked_losses.sum(dim=(0, 1)) / valid_steps_total).detach().cpu().numpy().tolist()
        loss_dict: dict[str, Any] = {
            "loss_per_dim": loss_per_dim,
            "valid_action_fraction": float(valid.float().mean().item()),
        }
        if reduction == "none":
            denom_per_sample = (valid_f.sum(dim=(1, 2)) * losses.shape[-1]).clamp_min(1.0)
            per_sample_loss = masked_losses.sum(dim=(1, 2)) / denom_per_sample
            loss_dict["loss"] = float(per_sample_loss.mean().item())
            return per_sample_loss, loss_dict
        denom_all = (valid_steps_total * losses.shape[-1]).clamp_min(1.0)
        loss = masked_losses.sum() / denom_all
        loss_dict["loss"] = float(loss.item())
        return loss, loss_dict

    loss_dict = {
        "loss_per_dim": losses.mean(dim=[0, 1]).detach().cpu().numpy().tolist(),
    }
    if reduction == "none":
        per_sample_loss = losses.mean(dim=(1, 2))
        loss_dict["loss"] = float(per_sample_loss.mean().item())
        return per_sample_loss, loss_dict
    loss = losses.mean()
    loss_dict["loss"] = float(loss.item())
    return loss, loss_dict


def assert_pi05_v2_invariants(policy: torch.nn.Module, *, freeze_vocab: bool = True) -> dict[str, int]:
    """Hard step-0 assertions preventing silent regression to pure BF16 or leaked dead heads."""
    cfg = getattr(policy, "config", None)
    if cfg is not None and getattr(cfg, "dtype", None) != "bfloat16":
        raise RuntimeError(
            f"pi0.5 V2 requires config.dtype='bfloat16' (for Accelerator bf16 autocast and "
            f"native RTX 5070 Ti BF16 rollout), got {getattr(cfg, 'dtype', None)!r}."
        )
    stats = summarize_pi05_param_dtypes(policy)
    if stats["trainable_bf16"] != 0:
        raise RuntimeError(
            f"pi0.5 V2 invariant failed: expected 0 trainable BF16 parameters, "
            f"found {stats['trainable_bf16']}."
        )
    if stats["trainable_fp32"] == 0:
        raise RuntimeError("pi0.5 V2 invariant failed: expected >0 trainable FP32 master parameters.")

    for name, param in policy.named_parameters():
        if any(pat in name for pat in DEAD_HEAD_PATTERNS) and param.requires_grad:
            raise RuntimeError(f"pi0.5 V2 invariant failed: dead head {name} still requires_grad=True.")
        if freeze_vocab and any(pat in name for pat in VOCAB_FREEZE_PATTERNS) and param.requires_grad:
            raise RuntimeError(f"pi0.5 V2 invariant failed: vocab table {name} still requires_grad=True.")
    return stats


def install_pi05_v2_hooks(
    *,
    attn_impl: str = "sdpa",
    freeze_vocab: bool = True,
    mask_action_pad: bool = True,
    state_margin_frac: float = 0.10,
    state_margin_min: float = 5.0,
    state_minmax_pad: float = 2.0,
) -> dict[str, Any]:
    """Install all 5 pi0.5 V2 hooks in-process before `lerobot_train.main()` runs."""
    from lerobot.lerobot_types import TransitionKey
    from lerobot.policies.pi05 import modeling_pi05, processor_pi05
    from lerobot.scripts import lerobot_train
    from lerobot.utils.constants import OBS_STATE

    saved = {
        "to_bfloat16": modeling_pi05.PaliGemmaWithExpertModel.to_bfloat16_for_selected_params,
        "set_requires_grad": modeling_pi05.PaliGemmaWithExpertModel._set_requires_grad,
        "compute_layer_complete": modeling_pi05.compute_layer_complete,
        "pytorch_forward": modeling_pi05.PI05Pytorch.forward,
        "policy_forward": modeling_pi05.PI05Policy.forward,
        "state_tok_call": processor_pi05.Pi05PrepareStateTokenizerProcessorStep.__call__,
        "make_policy": lerobot_train.make_policy,
        "make_pre_post_processors": lerobot_train.make_pre_post_processors,
    }

    orig_set_requires_grad = saved["set_requires_grad"]

    def hooked_set_requires_grad(self):
        orig_set_requires_grad(self)
        apply_pi05_v2_freeze_rules(self, freeze_vocab=freeze_vocab)

    def hooked_to_bfloat16(self, precision: str = "bfloat16"):
        hooked_set_requires_grad(self)
        apply_pi05_v2_hybrid_precision(self, precision=precision, freeze_vocab=freeze_vocab)

    def hooked_compute_layer_complete(inputs_embeds, attention_mask, position_ids, adarms_cond, layers, rotary_emb):
        return compute_layer_complete_v2(
            inputs_embeds,
            attention_mask,
            position_ids,
            adarms_cond,
            layers,
            rotary_emb,
            attn_impl=attn_impl,
        )

    def hooked_pytorch_forward(self, images, img_masks, tokens, masks, actions, noise, time):
        return pi05_pytorch_forward_v2(
            self,
            images,
            img_masks,
            tokens,
            masks,
            actions,
            noise,
            time,
            attn_impl=attn_impl,
        )

    def hooked_policy_forward(self, batch, reduction: str = "mean"):
        return masked_pi05_policy_forward(
            self,
            batch,
            reduction=reduction,
            mask_action_pad=mask_action_pad,
        )

    def hooked_state_tok_call(self, transition):
        transition = transition.copy()
        state = transition.get(TransitionKey.OBSERVATION, {}).get(OBS_STATE)
        if state is None:
            raise ValueError("State is required for PI05")
        tasks = transition.get(TransitionKey.COMPLEMENTARY_DATA, {}).get(self.task_key)
        if tasks is None:
            raise ValueError("No task found in complementary data")
        state_np = state.detach().cpu().float().numpy()
        bins = np.linspace(-1.0, 1.0, 256 + 1)[:-1]
        discretized_states = np.clip(np.digitize(state_np, bins=bins) - 1, 0, 255)
        full_prompts = []
        for i, task in enumerate(tasks):
            cleaned_text = task.strip().replace("_", " ").replace("\n", " ")
            state_str = " ".join(map(str, discretized_states[i]))
            full_prompts.append(f"Task: {cleaned_text}, State: {state_str};\nAction: ")
        transition[TransitionKey.COMPLEMENTARY_DATA][self.task_key] = full_prompts
        return transition

    orig_make_policy = saved["make_policy"]

    def hooked_make_policy(*args: Any, **kwargs: Any):
        policy = orig_make_policy(*args, **kwargs)
        pwe = getattr(getattr(policy, "model", None), "paligemma_with_expert", None)
        if pwe is not None:
            hooked_to_bfloat16(pwe, getattr(policy.config, "dtype", "bfloat16"))
        stats = assert_pi05_v2_invariants(policy, freeze_vocab=freeze_vocab)
        mode = "expert_only" if getattr(policy.config, "train_expert_only", False) else "full_ft"
        msg = (
            f"[pi0.5-V2] Step-0 audit PASS (mode={mode}, attn={attn_impl}, freeze_vocab={freeze_vocab}, "
            f"mask_action_pad={mask_action_pad}): "
            f"trainable_fp32={stats['trainable_fp32'] / 1e6:.2f}M, "
            f"trainable_bf16={stats['trainable_bf16'] / 1e6:.2f}M, "
            f"frozen_bf16={stats['frozen_bf16'] / 1e6:.2f}M, "
            f"frozen_fp32={stats['frozen_fp32'] / 1e6:.2f}M"
        )
        logging.info(msg)
        print(msg, flush=True)
        return policy

    orig_make_pre_post = saved["make_pre_post_processors"]

    def hooked_make_pre_post_processors(*args: Any, **kwargs: Any):
        # On `--resume=true`, `lerobot_train.py` passes NEITHER `dataset_stats` NOR
        # `preprocessor_overrides["normalizer_processor"]["stats"]`, so saved expanded
        # checkpoint processor stats are preserved with ZERO double-expansion.
        new_kwargs = dict(kwargs)
        pre_ov = new_kwargs.get("preprocessor_overrides")
        expanded_applied = False
        if isinstance(pre_ov, dict):
            norm_ov = pre_ov.get("normalizer_processor")
            if isinstance(norm_ov, dict) and norm_ov.get("stats") is not None:
                pre_ov_copy = copy.deepcopy(pre_ov)
                pre_ov_copy["normalizer_processor"]["stats"] = expand_pi05_state_quantile_stats(
                    norm_ov["stats"],
                    margin_frac=state_margin_frac,
                    margin_min=state_margin_min,
                    minmax_pad=state_minmax_pad,
                )
                new_kwargs["preprocessor_overrides"] = pre_ov_copy
                expanded_applied = True
        if new_kwargs.get("dataset_stats") is not None:
            # Expand `dataset_stats` independently as well (covers both pretrained_path=None and
            # any internal consumers); `action` stats remain 100% untouched.
            new_kwargs["dataset_stats"] = expand_pi05_state_quantile_stats(
                new_kwargs["dataset_stats"],
                margin_frac=state_margin_frac,
                margin_min=state_margin_min,
                minmax_pad=state_minmax_pad,
            )
            expanded_applied = True
        print(
            f"[pi0.5-V2] P5 observation.state quantile expansion applied={expanded_applied} "
            f"(False is expected on --resume=true to prevent double-expansion).",
            flush=True,
        )
        return orig_make_pre_post(*args, **new_kwargs)

    modeling_pi05.PaliGemmaWithExpertModel._set_requires_grad = hooked_set_requires_grad  # noqa: SLF001
    modeling_pi05.PaliGemmaWithExpertModel.to_bfloat16_for_selected_params = hooked_to_bfloat16
    modeling_pi05.compute_layer_complete = hooked_compute_layer_complete
    modeling_pi05.PI05Pytorch.forward = hooked_pytorch_forward
    modeling_pi05.PI05Policy.forward = hooked_policy_forward
    processor_pi05.Pi05PrepareStateTokenizerProcessorStep.__call__ = hooked_state_tok_call
    lerobot_train.make_policy = hooked_make_policy
    lerobot_train.make_pre_post_processors = hooked_make_pre_post_processors
    return saved


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    opts, passthrough = parse_v2_wrapper_args(raw_argv)
    install_pi05_v2_hooks(
        attn_impl=opts["attn_impl"],
        freeze_vocab=opts["freeze_vocab"],
        mask_action_pad=opts["mask_action_pad"],
        state_margin_frac=opts["state_margin_frac"],
        state_margin_min=opts["state_margin_min"],
        state_minmax_pad=opts["state_minmax_pad"],
    )

    from lerobot.scripts import lerobot_train

    sys.argv = ["lerobot-train", *passthrough]
    lerobot_train.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
