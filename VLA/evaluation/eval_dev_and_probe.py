#!/usr/bin/env python3
"""Unified 3-model offline dev evaluator + strict carry-phase language probe (V2).

Supports all three Season 1 VLA policies under LeRobot 0.6.1 + LeRobotDataset v3.0:
  - SmolVLA (`smolvla`, auto-adapting both native `top`/`wrist` and Colab `--rename_map`)
  - pi0.5   (`pi05`, including `state_ood_neg1_frames` audit)
  - GR00T N1.7 (`groot`, `chunk_size=40`, including `--bf16-inference` & `--check-bf16-parity`)

V2 Upgrades (E1-E4, backward compatible with existing schema v2 consumers):
  - E1: Multi-horizon evaluation (`t=0`, `t=0:15` [primary selection metric], `t=0:40`),
        split units (`arm5_mae_deg` for j0-j4 in degrees vs `gripper_mae_pct` for j5 in %),
        and per-joint `MAE / Do-Nothing < 1.0x` rejection gate.
  - E2: Dedicated `frame 0` (`rest_departure`) slice + pi0.5 `state_ood_neg1_frames` count.
  - E3: Balanced 50%-75% carry-phase language probe frames (eliminating stride-16 aliasing),
        evaluating both `[0:15]` and `[16:40]` with all-pairwise AND separation (L-M, M-R, L-R)
        plus strict `shoulder_pan` monotonicity check.
  - E4: Chunk seam smoothness/jump metrics (`H=15, 25, chunk_size`), `device_processor` CPU/CUDA
        override, `--base-vlm`, `--bf16-inference`, `--check-bf16-parity`, `K`-seed noise variance,
        processor `.reset()`, and `--hf-repo-id` + `--stream-hub-tags` streaming one-by-one Hub
        evaluation so DiskGuard v3 pruned checkpoints still yield complete 10-point U-curves.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

THREE_EN_SORT_PROMPTS: list[tuple[str, str]] = [
    ("left_guoren", "Put the brown macadamia snack into the left box."),
    ("middle_nangua", "Put the pumpkin seed crisp into the middle box."),
    ("right_mahua", "Put the yellow twist snack into the right box."),
]

THREE_EN_SERVE_PROMPTS: list[tuple[str, str]] = [
    ("serve_left_guoren", "Pick up the brown macadamia snack from the left box."),
    ("serve_middle_nangua", "Pick up the pumpkin seed crisp from the middle box."),
    ("serve_right_mahua", "Pick up the yellow twist snack from the right box."),
]

DUAL_SAME_SNACK_PAIRS: list[tuple[str, str]] = [
    ("left_guoren", "serve_left_guoren"),
    ("middle_nangua", "serve_middle_nangua"),
    ("right_mahua", "serve_right_mahua"),
]

PROMPT_SUITES: dict[str, list[tuple[str, str]]] = {
    "sort_en3": THREE_EN_SORT_PROMPTS,
    "serve_en3": THREE_EN_SERVE_PROMPTS,
    "dual_en6": THREE_EN_SORT_PROMPTS + THREE_EN_SERVE_PROMPTS,
}

UNIFIED_HEAD_END = 15
UNIFIED_TAIL_START = 16
UNIFIED_TAIL_END = 40  # Common upper bound for GR00T (40) & SmolVLA/pi05 (50)
MAX_GT_HORIZON = 40


def resolve_camera_remap(
    config_json: dict[str, Any],
    preprocessor_json: dict[str, Any] | None = None,
    explicit_rename_map: dict[str, str] | None = None,
) -> dict[str, str]:
    """Determine observation key remapping from native `top`/`wrist` to checkpoint keys."""
    if explicit_rename_map:
        return dict(explicit_rename_map)

    if preprocessor_json:
        for step in preprocessor_json.get("steps", []):
            if step.get("registry_name") == "rename_observations_processor":
                rmap = step.get("config", {}).get("rename_map") or {}
                if "observation.images.top" in rmap or "observation.images.wrist" in rmap:
                    return {}

    input_features = config_json.get("input_features") or {}
    if "observation.images.top" in input_features and "observation.images.wrist" in input_features:
        return {}
    if "observation.images.camera1" in input_features and "observation.images.camera2" in input_features:
        return {
            "observation.images.top": "observation.images.camera1",
            "observation.images.wrist": "observation.images.camera2",
        }
    return {}


def build_observation_dict(
    sample: dict[str, Any],
    camera_remap: dict[str, str],
    task_override: str | None = None,
) -> dict[str, Any]:
    """Construct a model-facing single-frame observation dict with automatic key mapping."""
    top_key = camera_remap.get("observation.images.top", "observation.images.top")
    wrist_key = camera_remap.get("observation.images.wrist", "observation.images.wrist")
    return {
        "observation.state": sample["state"],
        top_key: sample["top"],
        wrist_key: sample["wrist"],
        "task": task_override if task_override is not None else sample["task"],
    }


def extract_tail_slice(chunk: np.ndarray, start: int = UNIFIED_TAIL_START, end: int = UNIFIED_TAIL_END) -> np.ndarray:
    """Slice chunk `[start:end]` safely for any chunk horizon (40, 50, etc.)."""
    if chunk.ndim != 2 or chunk.shape[0] == 0:
        raise ValueError(f"Expected 2-D non-empty chunk (T, D), got {chunk.shape}")
    hi = min(chunk.shape[0], end)
    lo = min(start, max(0, hi - 1))
    return chunk[lo:hi]


def _selection_score(record: dict[str, Any]) -> float:
    """Primary selection key: `h15_arm5_mae_deg` (V2) falling back to `overall_mae_deg` (V1)."""
    if record.get("h15_arm5_mae_deg") is not None:
        return float(record["h15_arm5_mae_deg"])
    return float(record["overall_mae_deg"])


def _passes_all_gates(record: dict[str, Any]) -> bool:
    if not record.get("language_probe", {}).get("language_gate_passed", False):
        return False
    if record.get("do_nothing_gate_passed") is False:
        return False
    ood_cnt = record.get("state_ood_neg1_frames")
    if ood_cnt is not None and int(ood_cnt) > 0:
        return False
    return True


def select_best_checkpoint(
    results: list[dict[str, Any]],
    min_lang_delta_deg: float = 3.0,
) -> tuple[dict[str, Any] | None, bool]:
    """Select the lowest-error checkpoint passing all active V2 gates.

    Returns `(best_record, passed_all_gates)`. Never silently pretends a collapsed or
    worse-than-Do-Nothing checkpoint passed the gate.
    """
    if not results:
        return None, False
    passing = [r for r in results if _passes_all_gates(r)]
    if passing:
        return min(passing, key=_selection_score), True
    return min(results, key=_selection_score), False


def load_policy_and_processors(
    ckpt_dir: Path,
    device: str,
    explicit_rename_map: dict[str, str] | None = None,
    *,
    base_vlm: str | None = None,
    bf16_inference: bool = False,
):
    cfg_json = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    pre_path = ckpt_dir / "policy_preprocessor.json"
    pre_json = json.loads(pre_path.read_text(encoding="utf-8")) if pre_path.is_file() else None
    ptype = cfg_json.get("type")

    if ptype == "smolvla":
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as PolicyCls
    elif ptype == "pi05":
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy as PolicyCls
    elif ptype == "groot":
        from lerobot.policies.groot.modeling_groot import GrootPolicy as PolicyCls
    else:
        raise ValueError(f"Unsupported policy type {ptype!r} at {ckpt_dir}")

    from lerobot.policies.factory import make_pre_post_processors

    if ptype == "smolvla" and base_vlm:
        from lerobot.configs import PreTrainedConfig

        pol_cfg = PreTrainedConfig.from_pretrained(str(ckpt_dir))
        pol_cfg.vlm_model_name = str(base_vlm)
        pol_cfg.device = device
        policy = PolicyCls.from_pretrained(str(ckpt_dir), config=pol_cfg)
    else:
        policy = PolicyCls.from_pretrained(str(ckpt_dir))

    policy.to(device)
    if bf16_inference:
        pwe = getattr(getattr(policy, "model", None), "paligemma_with_expert", None)
        if ptype == "pi05" and pwe is not None and hasattr(pwe, "to_bfloat16_for_selected_params"):
            # Match native `lerobot-rollout` BF16 for pi0.5: cast transformer blocks while keeping
            # action/time projections, vision tower, and layernorms in FP32.
            pwe.to_bfloat16_for_selected_params("bfloat16")
        else:
            policy.to(dtype=torch.bfloat16)
    policy.eval()

    pre_overrides: dict[str, Any] = {
        "device_processor": {"device": str(torch.device(device).type)},
    }
    if ptype == "smolvla" and base_vlm and pre_json:
        for step in pre_json.get("steps", []):
            if step.get("registry_name") == "tokenizer_processor":
                pre_overrides["tokenizer_processor"] = {"tokenizer_name": str(base_vlm)}
                break

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=str(ckpt_dir),
        preprocessor_overrides=pre_overrides,
    )
    camera_remap = resolve_camera_remap(cfg_json, pre_json, explicit_rename_map)
    return policy, preprocessor, postprocessor, ptype, camera_remap


def _extract_gt_chunk(ds: Any, idx: int, ep_hi: int, horizon: int = MAX_GT_HORIZON) -> tuple[np.ndarray, np.ndarray]:
    """Read up to `horizon` real future actions within `[idx, ep_hi)` plus boolean valid mask."""
    end = min(ep_hi, idx + horizon)
    acts: list[np.ndarray] = []
    for k in range(idx, end):
        item_k = ds[k]
        acts.append(item_k["action"].float().numpy().reshape(-1))
    dim = acts[0].shape[0]
    chunk = np.zeros((horizon, dim), dtype=np.float32)
    valid = np.zeros((horizon,), dtype=bool)
    n_real = len(acts)
    chunk[:n_real] = np.stack(acts, axis=0)
    if n_real < horizon:
        chunk[n_real:] = acts[-1]
    valid[:n_real] = True
    return chunk, valid


def _load_sample_record(ds: Any, ep_idx: int, idx: int, ep_lo: int, ep_hi: int, *, is_frame0: bool = False) -> dict[str, Any]:
    item = ds[idx]
    top = item["observation.images.top"]
    wrist = item["observation.images.wrist"]
    if top.dtype == torch.uint8:
        top = top.float() / 255.0
    else:
        top = top.float()
    if wrist.dtype == torch.uint8:
        wrist = wrist.float() / 255.0
    else:
        wrist = wrist.float()
    gt_chunk, gt_valid = _extract_gt_chunk(ds, idx, ep_hi, horizon=MAX_GT_HORIZON)
    span = max(1, ep_hi - ep_lo - 1)
    return {
        "episode_index": ep_idx,
        "dataset_index": idx,
        "episode_from_index": ep_lo,
        "episode_to_index": ep_hi,
        "progress": round(float((idx - ep_lo) / span), 4),
        "is_frame0": is_frame0,
        "task": str(item["task"]),
        "state": item["observation.state"].float(),
        "action_gt": item["action"].float().numpy(),
        "action_gt_chunk": gt_chunk,
        "action_gt_valid": gt_valid,
        "top": top,
        "wrist": wrist,
    }


def _open_dev_dataset(
    dev_root: Path | None = None,
    dev_repo_id: str | None = None,
    dev_revision: str | None = None,
):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if dev_root is not None:
        return LeRobotDataset(repo_id=dev_repo_id or "local/sort_dev", root=str(dev_root))
    if dev_repo_id:
        kwargs: dict[str, Any] = {"repo_id": dev_repo_id}
        if dev_revision:
            kwargs["revision"] = dev_revision
        return LeRobotDataset(**kwargs)
    raise ValueError("Provide either --dev-root or --dev-repo-id")


def sample_dev_bundle(
    dev_root: Path | None = None,
    dev_repo_id: str | None = None,
    dev_revision: str | None = None,
    frames_per_episode: int = 8,
    probe_frames: int = 18,
) -> dict[str, list[dict[str, Any]]]:
    """Sample dev evaluation frames, frame-0 rest-departure frames, and 50%-75% carry-phase probe frames."""
    ds = _open_dev_dataset(dev_root=dev_root, dev_repo_id=dev_repo_id, dev_revision=dev_revision)

    main_samples: list[dict[str, Any]] = []
    frame0_samples: list[dict[str, Any]] = []
    carry_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for ep_idx in range(ds.meta.total_episodes):
        ep_meta = ds.meta.episodes[ep_idx]
        lo = int(ep_meta["dataset_from_index"])
        hi = int(ep_meta["dataset_to_index"])
        span = max(1, hi - lo)

        # Main multi-horizon eval points (10% .. 85% of episode)
        pts = np.linspace(
            lo + int(span * 0.10),
            max(lo, hi - int(span * 0.15) - 1),
            num=frames_per_episode,
            dtype=int,
        )
        for idx in sorted({int(x) for x in pts}):
            main_samples.append(_load_sample_record(ds, ep_idx, idx, lo, hi, is_frame0=False))

        # E2: Frame 0 rest-departure slice (every episode)
        frame0_samples.append(_load_sample_record(ds, ep_idx, lo, lo, hi, is_frame0=True))

        # E3: 50%-75% carry-phase candidate frame (exact midpoint at 62.5% per episode)
        carry_idx = min(hi - 1, lo + int(span * 0.625))
        rec_carry = _load_sample_record(ds, ep_idx, carry_idx, lo, hi, is_frame0=False)
        carry_by_task[rec_carry["task"]].append(rec_carry)

    # Select balanced carry-phase probe frames across all tasks (fixes V1 stride-16 aliasing).
    probe_samples: list[dict[str, Any]] = []
    tasks_sorted = sorted(carry_by_task.keys())
    if tasks_sorted:
        per_task = max(1, probe_frames // len(tasks_sorted))
        for t in tasks_sorted:
            pool = carry_by_task[t]
            if len(pool) <= per_task:
                probe_samples.extend(pool)
            else:
                idxs = np.linspace(0, len(pool) - 1, num=per_task, dtype=int)
                probe_samples.extend(pool[int(i)] for i in idxs)
        # Fill any remainder round-robin
        if len(probe_samples) < probe_frames:
            used_ids = {s["dataset_index"] for s in probe_samples}
            for t in tasks_sorted:
                for s in carry_by_task[t]:
                    if s["dataset_index"] not in used_ids and len(probe_samples) < probe_frames:
                        probe_samples.append(s)
                        used_ids.add(s["dataset_index"])

    return {
        "samples": main_samples,
        "frame0_samples": frame0_samples,
        "probe_samples": probe_samples,
    }


def sample_dev_frames(
    dev_root: Path | None = None,
    dev_repo_id: str | None = None,
    dev_revision: str | None = None,
    frames_per_episode: int = 8,
) -> list[dict[str, Any]]:
    """Backward-compatible wrapper returning main evaluation samples."""
    return sample_dev_bundle(
        dev_root=dev_root,
        dev_repo_id=dev_repo_id,
        dev_revision=dev_revision,
        frames_per_episode=frames_per_episode,
    )["samples"]


def postprocess_chunk(postprocessor: Any, chunk: torch.Tensor) -> np.ndarray:
    """Unnormalize an entire predicted chunk cleanly for SmolVLA, pi0.5, and GR00T N1.7."""
    if hasattr(postprocessor, "reset"):
        postprocessor.reset()
    try:
        out = postprocessor(chunk)
        if isinstance(out, dict):
            out = out["action"]
        arr = out.detach().cpu().float().numpy()
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim == 2 and arr.shape[0] >= 1:
            return arr[:50]
    except Exception:
        pass

    c2 = chunk[0] if chunk.ndim == 3 else chunk
    steps_out = []
    for t in range(min(c2.shape[0], 50)):
        act = postprocessor(c2[t : t + 1])
        if isinstance(act, dict):
            act = act["action"]
        steps_out.append(act.detach().cpu().float().numpy().reshape(-1))
    return np.stack(steps_out, axis=0)


def count_pi05_state_ood_neg1(preprocessor: Any, samples: list[dict[str, Any]], camera_remap: dict[str, str]) -> int | None:
    """Count how many frames produce `"-1"` discretized state OOD tokens in pi0.5 preprocessor."""
    steps = getattr(preprocessor, "steps", None)
    if not steps:
        return None
    norm_step = None
    state_tok_step = None
    for st in steps:
        cls_name = type(st).__name__
        if "Normalizer" in cls_name and norm_step is None:
            norm_step = st
        if "Pi05PrepareStateTokenizer" in cls_name:
            state_tok_step = st
    if norm_step is None or state_tok_step is None:
        return None

    # Read serialized q01/q99 directly from normalizer buffers/stats if available.
    stats = getattr(norm_step, "stats", None) or {}
    st_stats = stats.get("observation.state")
    if not isinstance(st_stats, dict) or "q01" not in st_stats or "q99" not in st_stats:
        return None
    q01 = np.asarray(
        st_stats["q01"].detach().cpu().numpy() if isinstance(st_stats["q01"], torch.Tensor) else st_stats["q01"],
        dtype=np.float64,
    )
    q99 = np.asarray(
        st_stats["q99"].detach().cpu().numpy() if isinstance(st_stats["q99"], torch.Tensor) else st_stats["q99"],
        dtype=np.float64,
    )
    denom = np.where(np.abs(q99 - q01) > 1e-8, q99 - q01, 1.0)
    bins = np.linspace(-1.0, 1.0, 256 + 1)[:-1]
    ood_frames = 0
    for s in samples:
        raw = s["state"].detach().cpu().numpy().astype(np.float64).reshape(-1)
        normed = 2.0 * (raw - q01) / denom - 1.0
        disc = np.digitize(normed, bins=bins) - 1
        if np.any(disc < 0):
            ood_frames += 1
    return ood_frames


def predict_chunk(
    policy: Any,
    preprocessor: Any,
    postprocessor: Any,
    sample: dict[str, Any],
    camera_remap: dict[str, str],
    task_override: str | None = None,
    seed: int = 42,
) -> np.ndarray:
    policy.reset()
    if hasattr(preprocessor, "reset"):
        preprocessor.reset()
    obs = build_observation_dict(sample, camera_remap, task_override=task_override)
    batch = preprocessor(obs)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    with torch.inference_mode():
        chunk = policy.predict_action_chunk(batch)
    return postprocess_chunk(postprocessor, chunk)


def _pair_slice_l1(slices: dict[str, np.ndarray], left_key: str, right_key: str) -> float:
    a, b = slices[left_key], slices[right_key]
    min_t = min(a.shape[0], b.shape[0])
    return float(np.mean(np.abs(a[:min_t] - b[:min_t])))


def _check_three_way_suite(
    pan_means: dict[str, float],
    pair_l1: dict[str, float],
    keys: tuple[str, str, str],
    min_delta: float,
) -> dict[str, Any]:
    k_l, k_m, k_r = keys
    pan_l, pan_m, pan_r = pan_means[k_l], pan_means[k_m], pan_means[k_r]
    pan_spread = round(max(pan_l, pan_m, pan_r) - min(pan_l, pan_m, pan_r), 3)
    pair_pan = {
        "LM": round(abs(pan_l - pan_m), 3),
        "MR": round(abs(pan_m - pan_r), 3),
        "LR": round(abs(pan_l - pan_r), 3),
    }
    monotonic_strict = bool((pan_l > pan_m > pan_r) or (pan_l < pan_m < pan_r))
    physical_sort_order_ok = bool(pan_l > pan_m > pan_r)
    pair_passed = {
        pk: bool((pair_pan[pk] >= min_delta) or (pair_l1[pk] >= min_delta))
        for pk in ("LM", "MR", "LR")
    }
    all_pairs_and_ok = bool(all(pair_passed.values()))
    lr_ok = bool((pan_spread >= min_delta) or (pair_l1["LR"] >= min_delta))
    gate_passed = bool(all_pairs_and_ok and monotonic_strict and lr_ok)
    return {
        "pan_spread_deg": pan_spread,
        "pairwise_pan_deg": pair_pan,
        "pairwise_l1_deg": {k: round(v, 3) for k, v in pair_l1.items()},
        "pairwise_passed": pair_passed,
        "all_pairs_and_passed": all_pairs_and_ok,
        "pan_monotonic_strict": monotonic_strict,
        "pan_physical_left_gt_mid_gt_right": physical_sort_order_ok,
        "gate_passed": gate_passed,
    }


def evaluate_language_probe(
    policy: Any,
    pre: Any,
    post: Any,
    probe_samples: list[dict[str, Any]],
    camera_remap: dict[str, str],
    *,
    prompt_suite: str = "sort_en3",
    min_lang_delta_deg: float = 3.0,
    seed: int = 42,
    num_seeds: int = 1,
) -> tuple[dict[str, Any], int]:
    """Run counterfactual prompt swaps on identical visual frames (both `[0:15]` & `[16:40]`)."""
    if prompt_suite not in PROMPT_SUITES:
        raise ValueError(f"Unsupported prompt_suite {prompt_suite!r}; expected one of {sorted(PROMPT_SUITES)}")

    prompts = PROMPT_SUITES[prompt_suite]
    pan_tail_by_prompt: dict[str, list[float]] = defaultdict(list)
    pan_head_by_prompt: dict[str, list[float]] = defaultdict(list)
    sort_tail_pairs: dict[str, list[float]] = defaultdict(list)
    sort_head_pairs: dict[str, list[float]] = defaultdict(list)
    serve_tail_pairs: dict[str, list[float]] = defaultdict(list)
    serve_head_pairs: dict[str, list[float]] = defaultdict(list)
    same_snack_dir_diffs: list[float] = []
    seed_arm5_stds: list[float] = []
    seed_grip_stds: list[float] = []
    horizon_observed = 0

    for s in probe_samples:
        tails: dict[str, np.ndarray] = {}
        heads: dict[str, np.ndarray] = {}
        for tag, prompt in prompts:
            ch = predict_chunk(policy, pre, post, s, camera_remap, task_override=prompt, seed=seed)
            horizon_observed = max(horizon_observed, int(ch.shape[0]))
            tail = extract_tail_slice(ch, UNIFIED_TAIL_START, UNIFIED_TAIL_END)
            head = extract_tail_slice(ch, 0, UNIFIED_HEAD_END)
            pan_tail_by_prompt[tag].append(float(np.mean(tail[:, 0])))
            pan_head_by_prompt[tag].append(float(np.mean(head[:, 0])))
            tails[tag] = tail
            heads[tag] = head

        if num_seeds > 1:
            seed_chunks = [
                predict_chunk(policy, pre, post, s, camera_remap, task_override=s["task"], seed=seed + k)
                for k in range(num_seeds)
            ]
            min_h = min(c.shape[0] for c in seed_chunks)
            stacked = np.stack([c[: min(min_h, UNIFIED_HEAD_END)] for c in seed_chunks], axis=0)
            std_mat = np.std(stacked, axis=0)
            seed_arm5_stds.append(float(np.mean(std_mat[:, :5])))
            if std_mat.shape[1] >= 6:
                seed_grip_stds.append(float(np.mean(std_mat[:, 5])))

        if prompt_suite in ("sort_en3", "dual_en6"):
            for pk, (a, b) in (
                ("LM", ("left_guoren", "middle_nangua")),
                ("MR", ("middle_nangua", "right_mahua")),
                ("LR", ("left_guoren", "right_mahua")),
            ):
                sort_tail_pairs[pk].append(_pair_slice_l1(tails, a, b))
                sort_head_pairs[pk].append(_pair_slice_l1(heads, a, b))

        if prompt_suite in ("serve_en3", "dual_en6"):
            for pk, (a, b) in (
                ("LM", ("serve_left_guoren", "serve_middle_nangua")),
                ("MR", ("serve_middle_nangua", "serve_right_mahua")),
                ("LR", ("serve_left_guoren", "serve_right_mahua")),
            ):
                serve_tail_pairs[pk].append(_pair_slice_l1(tails, a, b))
                serve_head_pairs[pk].append(_pair_slice_l1(heads, a, b))

        if prompt_suite == "dual_en6":
            per_snack = [_pair_slice_l1(tails, k_sort, k_serve) for k_sort, k_serve in DUAL_SAME_SNACK_PAIRS]
            same_snack_dir_diffs.append(float(np.mean(per_snack)))

    mean_pan_tail = {tag: round(float(np.mean(vals)), 3) for tag, vals in pan_tail_by_prompt.items()}
    mean_pan_head = {tag: round(float(np.mean(vals)), 3) for tag, vals in pan_head_by_prompt.items()}
    progresses = [float(s["progress"]) for s in probe_samples if "progress" in s]
    progress_summary = (
        {"min": round(min(progresses), 3), "max": round(max(progresses), 3)}
        if progresses
        else None
    )

    if prompt_suite == "sort_en3":
        tail_l1 = {pk: float(np.mean(v)) for pk, v in sort_tail_pairs.items()}
        head_l1 = {pk: float(np.mean(v)) for pk, v in sort_head_pairs.items()}
        chk = _check_three_way_suite(
            mean_pan_tail,
            tail_l1,
            ("left_guoren", "middle_nangua", "right_mahua"),
            min_lang_delta_deg,
        )
        probe_out: dict[str, Any] = {
            "prompt_suite": prompt_suite,
            "window": f"[{UNIFIED_TAIL_START}:{UNIFIED_TAIL_END}]",
            "head_window": f"[0:{UNIFIED_HEAD_END}]",
            "seed": seed,
            "num_seeds": num_seeds,
            "frames_tested": len(probe_samples),
            "probe_progress_range": progress_summary,
            "mean_tail_shoulder_pan_by_prompt": mean_pan_tail,
            "mean_head_shoulder_pan_by_prompt": mean_pan_head,
            "tail_shoulder_pan_spread_deg": chk["pan_spread_deg"],
            "mean_chunk_L1_divergence_left_vs_right_deg": chk["pairwise_l1_deg"]["LR"],
            "pairwise_pan_tail_deg": chk["pairwise_pan_deg"],
            "pairwise_l1_tail_deg": chk["pairwise_l1_deg"],
            "pairwise_l1_head_0_15_deg": {k: round(v, 3) for k, v in head_l1.items()},
            "pairwise_passed": chk["pairwise_passed"],
            "all_pairs_and_passed": chk["all_pairs_and_passed"],
            "pan_monotonic_strict": chk["pan_monotonic_strict"],
            "pan_physical_left_gt_mid_gt_right": chk["pan_physical_left_gt_mid_gt_right"],
            "min_lang_delta_deg": min_lang_delta_deg,
            "language_gate_passed": chk["gate_passed"],
        }
    elif prompt_suite == "serve_en3":
        tail_l1 = {pk: float(np.mean(v)) for pk, v in serve_tail_pairs.items()}
        head_l1 = {pk: float(np.mean(v)) for pk, v in serve_head_pairs.items()}
        chk = _check_three_way_suite(
            mean_pan_tail,
            tail_l1,
            ("serve_left_guoren", "serve_middle_nangua", "serve_right_mahua"),
            min_lang_delta_deg,
        )
        probe_out = {
            "prompt_suite": prompt_suite,
            "window": f"[{UNIFIED_TAIL_START}:{UNIFIED_TAIL_END}]",
            "head_window": f"[0:{UNIFIED_HEAD_END}]",
            "seed": seed,
            "num_seeds": num_seeds,
            "frames_tested": len(probe_samples),
            "probe_progress_range": progress_summary,
            "mean_tail_shoulder_pan_by_prompt": mean_pan_tail,
            "mean_head_shoulder_pan_by_prompt": mean_pan_head,
            "tail_shoulder_pan_spread_deg": chk["pan_spread_deg"],
            "mean_chunk_L1_divergence_left_vs_right_deg": chk["pairwise_l1_deg"]["LR"],
            "pairwise_pan_tail_deg": chk["pairwise_pan_deg"],
            "pairwise_l1_tail_deg": chk["pairwise_l1_deg"],
            "pairwise_l1_head_0_15_deg": {k: round(v, 3) for k, v in head_l1.items()},
            "pairwise_passed": chk["pairwise_passed"],
            "all_pairs_and_passed": chk["all_pairs_and_passed"],
            "pan_monotonic_strict": chk["pan_monotonic_strict"],
            "min_lang_delta_deg": min_lang_delta_deg,
            "language_gate_passed": chk["gate_passed"],
        }
    else:
        sort_tail_l1 = {pk: float(np.mean(v)) for pk, v in sort_tail_pairs.items()}
        serve_tail_l1 = {pk: float(np.mean(v)) for pk, v in serve_tail_pairs.items()}
        chk_sort = _check_three_way_suite(
            mean_pan_tail,
            sort_tail_l1,
            ("left_guoren", "middle_nangua", "right_mahua"),
            min_lang_delta_deg,
        )
        chk_serve = _check_three_way_suite(
            mean_pan_tail,
            serve_tail_l1,
            ("serve_left_guoren", "serve_middle_nangua", "serve_right_mahua"),
            min_lang_delta_deg,
        )
        same_snack_l1 = round(float(np.mean(same_snack_dir_diffs)), 3) if same_snack_dir_diffs else 0.0
        dir_ok = same_snack_l1 >= min_lang_delta_deg
        gate_passed = bool(chk_sort["gate_passed"] and chk_serve["gate_passed"] and dir_ok)
        probe_out = {
            "prompt_suite": prompt_suite,
            "window": f"[{UNIFIED_TAIL_START}:{UNIFIED_TAIL_END}]",
            "head_window": f"[0:{UNIFIED_HEAD_END}]",
            "seed": seed,
            "num_seeds": num_seeds,
            "frames_tested": len(probe_samples),
            "probe_progress_range": progress_summary,
            "mean_tail_shoulder_pan_by_prompt": mean_pan_tail,
            "mean_head_shoulder_pan_by_prompt": mean_pan_head,
            "tail_shoulder_pan_spread_deg": round(min(chk_sort["pan_spread_deg"], chk_serve["pan_spread_deg"]), 3),
            "mean_chunk_L1_divergence_left_vs_right_deg": round(
                min(chk_sort["pairwise_l1_deg"]["LR"], chk_serve["pairwise_l1_deg"]["LR"]), 3
            ),
            "sort_tail_shoulder_pan_spread_deg": chk_sort["pan_spread_deg"],
            "serve_tail_shoulder_pan_spread_deg": chk_serve["pan_spread_deg"],
            "sort_L1_LR_deg": chk_sort["pairwise_l1_deg"]["LR"],
            "serve_L1_LR_deg": chk_serve["pairwise_l1_deg"]["LR"],
            "sort_all_pairs_and_passed": chk_sort["all_pairs_and_passed"],
            "serve_all_pairs_and_passed": chk_serve["all_pairs_and_passed"],
            "mean_same_snack_sort_vs_serve_L1_deg": same_snack_l1,
            "min_lang_delta_deg": min_lang_delta_deg,
            "language_gate_passed": gate_passed,
        }

    if seed_arm5_stds:
        probe_out["multi_seed_variance"] = {
            "num_seeds": num_seeds,
            "mean_arm5_std_deg": round(float(np.mean(seed_arm5_stds)), 4),
            "mean_gripper_std_pct": round(float(np.mean(seed_grip_stds)), 4) if seed_grip_stds else None,
        }

    return probe_out, horizon_observed


def _compute_horizon_metrics(
    pred_chunks: list[np.ndarray],
    samples: list[dict[str, Any]],
    horizon: int,
) -> dict[str, Any]:
    """Compute arm5 (deg), gripper (%), overall MAE/P90, and per-joint Do-Nothing ratio on `[0:horizon]`."""
    err_rows: list[np.ndarray] = []
    dn_rows: list[np.ndarray] = []

    for pred, s in zip(pred_chunks, samples, strict=True):
        if "action_gt_chunk" in s and s["action_gt_chunk"] is not None:
            gt_ch = np.asarray(s["action_gt_chunk"], dtype=np.float32)
            valid = np.asarray(s.get("action_gt_valid", np.ones(gt_ch.shape[0], dtype=bool)), dtype=bool)
        else:
            gt_ch = np.asarray(s["action_gt"], dtype=np.float32).reshape(1, -1)
            valid = np.ones((1,), dtype=bool)

        h_eff = min(horizon, pred.shape[0], gt_ch.shape[0])
        v_mask = valid[:h_eff]
        if not np.any(v_mask):
            continue
        p_sl = pred[:h_eff][v_mask]
        g_sl = gt_ch[:h_eff][v_mask]
        err_rows.append(np.abs(p_sl - g_sl))

        state_np = s["state"].detach().cpu().float().numpy().reshape(1, -1)
        if state_np.shape[1] == g_sl.shape[1]:
            dn_rows.append(np.abs(state_np - g_sl))

    err_mat = np.vstack(err_rows)
    per_joint_mae = np.mean(err_mat, axis=0)
    arm5 = err_mat[:, :5] if err_mat.shape[1] >= 5 else err_mat
    grip = err_mat[:, 5] if err_mat.shape[1] >= 6 else None

    out: dict[str, Any] = {
        "horizon": horizon,
        "overall_mae_deg": round(float(np.mean(err_mat)), 3),
        "overall_p90_deg": round(float(np.percentile(err_mat, 90)), 3),
        "arm5_mae_deg": round(float(np.mean(arm5)), 3),
        "arm5_p90_deg": round(float(np.percentile(arm5, 90)), 3),
        "gripper_mae_pct": round(float(np.mean(grip)), 3) if grip is not None else None,
        "gripper_p90_pct": round(float(np.percentile(grip, 90)), 3) if grip is not None else None,
        "per_joint_mae": [round(float(v), 3) for v in per_joint_mae],
    }

    if dn_rows:
        dn_mat = np.vstack(dn_rows)
        dn_per_joint = np.mean(dn_mat, axis=0)
        dn_arm5 = float(np.mean(dn_mat[:, :5])) if dn_mat.shape[1] >= 5 else float(np.mean(dn_mat))
        dn_grip = float(np.mean(dn_mat[:, 5])) if dn_mat.shape[1] >= 6 else None
        has_motion = bool(np.all(dn_per_joint > 1e-4))
        ratios = (
            [round(float(per_joint_mae[j] / dn_per_joint[j]), 3) for j in range(len(per_joint_mae))]
            if has_motion
            else None
        )
        out["do_nothing_arm5_mae_deg"] = round(dn_arm5, 3)
        out["do_nothing_gripper_mae_pct"] = round(dn_grip, 3) if dn_grip is not None else None
        out["do_nothing_per_joint_mae"] = [round(float(v), 3) for v in dn_per_joint]
        out["mae_to_do_nothing_ratio"] = ratios
        out["do_nothing_gate_passed"] = bool(all(r < 1.0 for r in ratios)) if ratios is not None else True
    else:
        out["do_nothing_gate_passed"] = True
    return out


def _compute_chunk_seam_metrics(pred_chunks: list[np.ndarray]) -> dict[str, Any]:
    """Measure internal boundary step jumps at H=15, H=25, and chunk_size-1 vs median step delta."""
    out: dict[str, Any] = {}
    if not pred_chunks:
        return out
    ch_len = pred_chunks[0].shape[0]
    for h in (15, 25, ch_len):
        idx = min(h, ch_len) - 1
        if idx <= 0:
            continue
        deltas = []
        base_deltas = []
        for ch in pred_chunks:
            if ch.shape[0] <= idx:
                continue
            arm = ch[:, :5] if ch.shape[1] >= 5 else ch
            step_diff = np.abs(np.diff(arm, axis=0))
            if step_diff.shape[0] > 0:
                base_deltas.append(float(np.median(step_diff)))
            if idx < ch.shape[0] and idx >= 1:
                deltas.append(float(np.mean(np.abs(arm[idx] - arm[idx - 1]))))
        if deltas:
            med_step = max(float(np.median(base_deltas)) if base_deltas else 0.0, 1e-6)
            mean_jump = float(np.mean(deltas))
            out[f"H{h}"] = {
                "mean_step_delta_deg": round(mean_jump, 3),
                "ratio_to_median_step": round(mean_jump / med_step, 3),
            }
    return out


def check_bf16_inference_parity(
    policy: Any,
    pre: Any,
    post: Any,
    samples: list[dict[str, Any]],
    camera_remap: dict[str, str],
    *,
    seed: int = 42,
    max_samples: int = 8,
    max_allowed_arm5_diff_deg: float = 0.1,
) -> dict[str, Any]:
    """Compare FP32 vs BF16 (`policy.to(torch.bfloat16)`) action predictions on real dev frames."""
    subset = samples[: max(1, min(max_samples, len(samples)))]
    fp32_chunks = [predict_chunk(policy, pre, post, s, camera_remap, seed=seed) for s in subset]

    bf16_policy = copy.deepcopy(policy)
    pwe = getattr(getattr(bf16_policy, "model", None), "paligemma_with_expert", None)
    if pwe is not None and hasattr(pwe, "to_bfloat16_for_selected_params"):
        pwe.to_bfloat16_for_selected_params("bfloat16")
    else:
        bf16_policy = bf16_policy.to(dtype=torch.bfloat16)
    bf16_policy.eval()
    dev_type = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.autocast(device_type=dev_type, dtype=torch.bfloat16):
        bf16_chunks = [predict_chunk(bf16_policy, pre, post, s, camera_remap, seed=seed) for s in subset]
    del bf16_policy
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    arm5_diffs = []
    grip_diffs = []
    max_diff = 0.0
    for a, b in zip(fp32_chunks, bf16_chunks, strict=True):
        diff = np.abs(a - b)
        max_diff = max(max_diff, float(np.max(diff)))
        arm5_diffs.append(float(np.mean(diff[:, :5])) if diff.shape[1] >= 5 else float(np.mean(diff)))
        if diff.shape[1] >= 6:
            grip_diffs.append(float(np.mean(diff[:, 5])))

    mean_arm5 = float(np.mean(arm5_diffs))
    mean_grip = float(np.mean(grip_diffs)) if grip_diffs else None
    return {
        "samples_checked": len(subset),
        "arm5_mean_abs_diff_deg": round(mean_arm5, 4),
        "gripper_mean_abs_diff_pct": round(mean_grip, 4) if mean_grip is not None else None,
        "max_abs_diff": round(max_diff, 4),
        "threshold_deg": max_allowed_arm5_diff_deg,
        "parity_passed": bool(mean_arm5 < max_allowed_arm5_diff_deg),
    }


def evaluate_checkpoint(
    ckpt_dir: Path,
    samples: list[dict[str, Any]],
    device: str,
    *,
    frame0_samples: list[dict[str, Any]] | None = None,
    probe_samples: list[dict[str, Any]] | None = None,
    prompt_suite: str = "sort_en3",
    probe_count: int = 9,
    min_lang_delta_deg: float = 3.0,
    seed: int = 42,
    num_seeds: int = 1,
    explicit_rename_map: dict[str, str] | None = None,
    base_vlm: str | None = None,
    bf16_inference: bool = False,
    run_bf16_parity: bool = False,
) -> dict[str, Any]:
    if prompt_suite not in PROMPT_SUITES:
        raise ValueError(f"Unsupported prompt_suite {prompt_suite!r}; expected one of {sorted(PROMPT_SUITES)}")

    policy, pre, post, ptype, camera_remap = load_policy_and_processors(
        ckpt_dir,
        device,
        explicit_rename_map=explicit_rename_map,
        base_vlm=base_vlm,
        bf16_inference=bf16_inference,
    )

    pred_chunks: list[np.ndarray] = []
    abs_errs_t0: list[np.ndarray] = []
    per_task_errs: dict[str, list[np.ndarray]] = defaultdict(list)

    for s in samples:
        pred_chunk = predict_chunk(policy, pre, post, s, camera_remap, seed=seed)
        pred_chunks.append(pred_chunk)
        err = np.abs(pred_chunk[0] - s["action_gt"])
        abs_errs_t0.append(err)
        per_task_errs[s["task"]].append(err)

    h1 = _compute_horizon_metrics(pred_chunks, samples, horizon=1)
    h15 = _compute_horizon_metrics(pred_chunks, samples, horizon=UNIFIED_HEAD_END)
    h40 = _compute_horizon_metrics(pred_chunks, samples, horizon=UNIFIED_TAIL_END)

    per_task_summary = {
        t: {
            "samples": len(v),
            "mae_deg": round(float(np.mean(np.vstack(v))), 3),
            "p90_deg": round(float(np.percentile(np.vstack(v), 90)), 3),
        }
        for t, v in sorted(per_task_errs.items())
    }

    # E2: Frame-0 rest_departure evaluation
    rest_departure: dict[str, Any] | None = None
    if frame0_samples:
        f0_chunks = [predict_chunk(policy, pre, post, s, camera_remap, seed=seed) for s in frame0_samples]
        f0_h15 = _compute_horizon_metrics(f0_chunks, frame0_samples, horizon=UNIFIED_HEAD_END)
        f0_motion = [
            float(np.mean(np.abs(ch[: min(ch.shape[0], UNIFIED_HEAD_END), :5] - s["state"].numpy()[:5])))
            for ch, s in zip(f0_chunks, frame0_samples, strict=True)
        ]
        rest_departure = {
            "episodes_checked": len(frame0_samples),
            "h15_arm5_mae_deg": f0_h15["arm5_mae_deg"],
            "h15_gripper_mae_pct": f0_h15["gripper_mae_pct"],
            "mean_departure_motion_deg": round(float(np.mean(f0_motion)), 3),
        }

    # E2: pi0.5 state OOD `-1` token check across main + frame0 samples
    all_state_samples = list(samples) + (list(frame0_samples) if frame0_samples else [])
    state_ood_neg1 = count_pi05_state_ood_neg1(pre, all_state_samples, camera_remap)

    # E3: Carry-phase balanced probe samples (fallback to evenly spaced samples for mocked tests)
    if probe_samples is None:
        probe_stride = max(1, len(samples) // max(1, probe_count))
        selected_probe = samples[::probe_stride][:probe_count]
    else:
        selected_probe = probe_samples

    probe_result, horizon_observed = evaluate_language_probe(
        policy,
        pre,
        post,
        selected_probe,
        camera_remap,
        prompt_suite=prompt_suite,
        min_lang_delta_deg=min_lang_delta_deg,
        seed=seed,
        num_seeds=num_seeds,
    )

    seam_metrics = _compute_chunk_seam_metrics(pred_chunks)
    bf16_parity = (
        check_bf16_inference_parity(policy, pre, post, samples, camera_remap, seed=seed)
        if (run_bf16_parity and not bf16_inference)
        else None
    )

    del policy
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Primary Do-Nothing gate uses h15 when multi-horizon gt is available, else h1.
    has_multi_gt = any("action_gt_chunk" in s for s in samples)
    primary_h = h15 if has_multi_gt else h1

    return {
        "checkpoint": str(ckpt_dir),
        "policy_type": ptype,
        "camera_remap": camera_remap,
        "bf16_inference": bf16_inference,
        "chunk_horizon_observed": horizon_observed,
        "samples": len(samples),
        # Backward-compatible V1 top-level fields (t=0)
        "overall_mae_deg": h1["overall_mae_deg"],
        "overall_p90_deg": h1["overall_p90_deg"],
        "per_joint_mae_deg": h1["per_joint_mae"],
        "gripper_mae_deg": h1["gripper_mae_pct"],
        # V2 split-unit & multi-horizon fields (E1)
        "arm5_mae_deg": h1["arm5_mae_deg"],
        "gripper_mae_pct": h1["gripper_mae_pct"],
        "h15_arm5_mae_deg": h15["arm5_mae_deg"],
        "h15_gripper_mae_pct": h15["gripper_mae_pct"],
        "h15_overall_mae_deg": h15["overall_mae_deg"],
        "h40_arm5_mae_deg": h40["arm5_mae_deg"],
        "h40_gripper_mae_pct": h40["gripper_mae_pct"],
        "horizons": {"t0": h1, "t0_15": h15, "t0_40": h40},
        "do_nothing_gate_passed": primary_h["do_nothing_gate_passed"],
        "mae_to_do_nothing_ratio": primary_h.get("mae_to_do_nothing_ratio"),
        # E2 / E4 diagnostics
        "rest_departure": rest_departure,
        "state_ood_neg1_frames": state_ood_neg1,
        "chunk_seam_metrics": seam_metrics,
        "bf16_parity": bf16_parity,
        "per_task": per_task_summary,
        "language_probe": probe_result,
    }


def discover_checkpoints(checkpoints_root: Path | None, single_checkpoint: Path | None) -> list[tuple[str, Path]]:
    if single_checkpoint is not None:
        label = single_checkpoint.parent.name if single_checkpoint.name == "pretrained_model" else single_checkpoint.name
        return [(label, single_checkpoint)]
    if checkpoints_root is None or not checkpoints_root.is_dir():
        return []
    ckpts = []
    for child in sorted(checkpoints_root.iterdir()):
        if child.is_dir() and child.name.isdigit() and (child / "pretrained_model" / "config.json").is_file():
            ckpts.append((child.name, child / "pretrained_model"))
    return ckpts


def list_remote_numeric_step_tags(hf_repo_id: str) -> list[str]:
    """List numeric step tags (e.g., `002500`, `005000`) on a HF model repository."""
    from huggingface_hub import HfApi

    refs = HfApi().list_repo_refs(hf_repo_id, repo_type="model")
    tags = [t.name for t in refs.tags if t.name.isdigit()]
    return sorted(tags, key=lambda x: int(x))


def _resolve_streamed_checkpoint_dir(tmp_dir: Path, step_tag: str) -> Path:
    """Locate `pretrained_model/` inside a downloaded HF checkpoint snapshot."""
    candidates = [
        tmp_dir / "checkpoints" / step_tag / "pretrained_model",
        tmp_dir / "pretrained_model",
        tmp_dir,
    ]
    for cand in candidates:
        if (cand / "config.json").is_file():
            return cand
    for cfg in tmp_dir.rglob("config.json"):
        if (cfg.parent / "model.safetensors").is_file():
            return cfg.parent
    raise FileNotFoundError(f"No pretrained_model config.json found in streamed tag {step_tag} at {tmp_dir}")


def _download_hub_step_tag(hf_repo_id: str, step_tag: str, dst_dir: Path) -> Path:
    from huggingface_hub import snapshot_download

    tmp_cache = dst_dir / ".hf_tmp_cache"
    snapshot_download(
        repo_id=hf_repo_id,
        repo_type="model",
        revision=step_tag,
        local_dir=str(dst_dir),
        cache_dir=str(tmp_cache),
        allow_patterns=[
            f"checkpoints/{step_tag}/pretrained_model/*",
            f"checkpoints/{step_tag}/pretrained_model/**",
        ],
        ignore_patterns=["**/training_state/*", "training_state/*"],
    )
    if (dst_dir / "checkpoints" / step_tag / "pretrained_model" / "config.json").is_file():
        return dst_dir / "checkpoints" / step_tag / "pretrained_model"
    # Fallback for root-tagged repos (e.g. best-step-XXXXXX), still excluding checkpoints/**.
    snapshot_download(
        repo_id=hf_repo_id,
        repo_type="model",
        revision=step_tag,
        local_dir=str(dst_dir),
        cache_dir=str(tmp_cache),
        ignore_patterns=["checkpoints/*", "checkpoints/**", "**/training_state/*", "training_state/*"],
    )
    return _resolve_streamed_checkpoint_dir(dst_dir, step_tag)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=False)
    group.add_argument("--checkpoints-root", type=Path, help="Directory with numeric checkpoint folders (002500, ...)")
    group.add_argument("--checkpoint", type=Path, help="Single pretrained_model checkpoint directory")
    p.add_argument("--hf-repo-id", type=str, default=None, help="Optional HF model repo for streaming pruned Hub tags")
    p.add_argument(
        "--stream-hub-tags",
        action="store_true",
        help="Stream DiskGuard-pruned numeric HF step tags one-by-one into a temp dir and clean immediately",
    )
    ds_group = p.add_mutually_exclusive_group(required=True)
    ds_group.add_argument("--dev-root", type=Path, help="Local dev LeRobotDataset v3.0 directory")
    ds_group.add_argument("--dev-repo-id", type=str, help="Hugging Face dataset repo ID for dev split")
    p.add_argument("--dev-revision", type=str, default=None, help="Immutable HF tag/SHA for --dev-repo-id")
    p.add_argument("--prompt-suite", choices=sorted(PROMPT_SUITES), default="sort_en3")
    p.add_argument("--frames-per-episode", type=int, default=8)
    p.add_argument("--probe-frames", type=int, default=18)
    p.add_argument("--min-lang-delta-deg", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-seeds", type=int, default=3, help="Multi-seed ODE variance count on probe frames")
    p.add_argument("--rename-map", type=str, default=None, help="Optional JSON dict override for camera keys")
    p.add_argument("--base-vlm", type=str, default=None, help="Optional local VLM path override for offline SmolVLA")
    p.add_argument("--bf16-inference", action="store_true", help="Cast policy weights to bfloat16 for inference eval")
    p.add_argument("--check-bf16-parity", action="store_true", help="Verify FP32 vs BF16 action parity on winning/evaluated ckpts")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args(argv)

    if args.checkpoints_root is None and args.checkpoint is None and not (args.hf_repo_id and args.stream_hub_tags):
        p.error("Provide --checkpoints-root, --checkpoint, or (--hf-repo-id with --stream-hub-tags)")

    explicit_remap = json.loads(args.rename_map) if args.rename_map else None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bundle = sample_dev_bundle(
        dev_root=args.dev_root,
        dev_repo_id=args.dev_repo_id,
        dev_revision=args.dev_revision,
        frames_per_episode=args.frames_per_episode,
        probe_frames=args.probe_frames,
    )
    samples = bundle["samples"]
    frame0_samples = bundle["frame0_samples"]
    probe_samples = bundle["probe_samples"]

    local_ckpts = dict(discover_checkpoints(args.checkpoints_root, args.checkpoint))
    eval_plan: list[tuple[str, Path | None]] = [(lbl, path) for lbl, path in sorted(local_ckpts.items())]

    if args.stream_hub_tags and args.hf_repo_id:
        remote_tags = list_remote_numeric_step_tags(args.hf_repo_id)
        all_labels = sorted(set(local_ckpts.keys()) | set(remote_tags), key=lambda x: (int(x) if x.isdigit() else -1, x))
        eval_plan = [(lbl, local_ckpts.get(lbl)) for lbl in all_labels]

    results: list[dict[str, Any]] = []
    for step_label, ckpt_path in eval_plan:
        tmp_dir: Path | None = None
        try:
            if ckpt_path is None:
                assert args.hf_repo_id is not None
                tmp_dir = Path(tempfile.mkdtemp(prefix=f"eval_stream_{step_label}_"))
                print(f"Streaming pruned Hub tag {args.hf_repo_id}@{step_label} -> {tmp_dir} ...", flush=True)
                ckpt_path = _download_hub_step_tag(args.hf_repo_id, step_label, tmp_dir)
                source_tag = f"hf://{args.hf_repo_id}@{step_label}"
            else:
                source_tag = str(ckpt_path)

            print(f"Evaluating {step_label} ({args.prompt_suite}): {source_tag} ...", flush=True)
            res = evaluate_checkpoint(
                ckpt_path,
                samples,
                args.device,
                frame0_samples=frame0_samples,
                probe_samples=probe_samples,
                prompt_suite=args.prompt_suite,
                probe_count=args.probe_frames,
                min_lang_delta_deg=args.min_lang_delta_deg,
                seed=args.seed,
                num_seeds=args.num_seeds,
                explicit_rename_map=explicit_remap,
                base_vlm=args.base_vlm,
                bf16_inference=args.bf16_inference,
                run_bf16_parity=args.check_bf16_parity,
            )
            res["step"] = int(step_label) if step_label.isdigit() else step_label
            res["checkpoint_source"] = source_tag
            if tmp_dir is not None:
                res["checkpoint"] = source_tag
            results.append(res)
            lp = res["language_probe"]
            print(
                f"  [{res['policy_type']}] step={res['step']} | h15_arm5={res['h15_arm5_mae_deg']} deg | "
                f"h15_grip={res['h15_gripper_mae_pct']}% | t0_MAE={res['overall_mae_deg']} deg | "
                f"dn_gate={'PASS' if res['do_nothing_gate_passed'] else 'FAIL'} | "
                f"ood_neg1={res['state_ood_neg1_frames']} | "
                f"pan_spread={lp['tail_shoulder_pan_spread_deg']} deg | "
                f"L1_LR={lp['mean_chunk_L1_divergence_left_vs_right_deg']} deg | "
                f"lang_gate={'PASS' if lp['language_gate_passed'] else 'FAIL'}",
                flush=True,
            )
        finally:
            if tmp_dir is not None and tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)

    best, passed_gate = select_best_checkpoint(results, min_lang_delta_deg=args.min_lang_delta_deg)
    summary = {
        "schema_version": 3,
        "prompt_suite": args.prompt_suite,
        "dev_source": str(args.dev_root.resolve()) if args.dev_root else f"{args.dev_repo_id}@{args.dev_revision or 'HEAD'}",
        "frames_evaluated": len(samples),
        "frame0_episodes_evaluated": len(frame0_samples),
        "probe_frames_evaluated": len(probe_samples),
        "head_window": f"[0:{UNIFIED_HEAD_END}]",
        "tail_window": f"[{UNIFIED_TAIL_START}:{UNIFIED_TAIL_END}]",
        "min_lang_delta_deg": args.min_lang_delta_deg,
        "selection_metric": "h15_arm5_mae_deg",
        "best_by_dev_mae": best["step"] if best else None,
        "best_checkpoint_path": best["checkpoint"] if best else None,
        "best_passed_language_gate": bool(best["language_probe"]["language_gate_passed"]) if best else False,
        "best_passed_all_gates": passed_gate,
        "checkpoints": results,
    }
    out_file = args.out_dir / "dev_curve.json"
    out_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Saved {out_file} | suite={args.prompt_suite} | best={summary['best_by_dev_mae']} "
        f"(all_gates={passed_gate}, lang_gate={summary['best_passed_language_gate']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
