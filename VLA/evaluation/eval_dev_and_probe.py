#!/usr/bin/env python3
"""Unified 3-model offline sort_dev evaluator + counterfactual language probe.

Supports all three Season 1 VLA policies under LeRobot 0.6.1 + LeRobotDataset v3.0:
  - SmolVLA (`smolvla`, auto-adapting both native `top`/`wrist` and Colab `--rename_map` `camera1`/`camera2`)
  - pi0.5   (`pi05`)
  - GR00T N1.7 (`groot`, `chunk_size=40`)

Evaluates one or more checkpoints on the independently rearranged `sort_dev` split
(from either a local `--dev-root` directory or a private Hugging Face `--dev-repo-id`
+ `--dev-revision`), computes overall / per-snack / per-joint MAE & P90, runs a
fixed-seed 3-prompt counterfactual language probe on the unified chunk tail `[16:40]`
(compatible with both `chunk_size=40` and `chunk_size=50`), and selects the winning
`best_by_dev_mae` checkpoint that satisfies the anti-collapse language gate (`>= 3.0 deg`).
"""
from __future__ import annotations

import argparse
import json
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

UNIFIED_TAIL_START = 16
UNIFIED_TAIL_END = 40  # Inclusive upper bound = 40 steps -> works for GR00T (40) & SmolVLA/pi05 (50)


def resolve_camera_remap(
    config_json: dict[str, Any],
    preprocessor_json: dict[str, Any] | None = None,
    explicit_rename_map: dict[str, str] | None = None,
) -> dict[str, str]:
    """Determine observation key remapping from native `top`/`wrist` to checkpoint keys.

    If the checkpoint's serialized `policy_preprocessor.json` already contains a non-empty
    `rename_observations_processor` mapping `observation.images.top`, return `{}` so we
    never double-rename. Otherwise, if `config.json` expects `camera1`/`camera2` (from
    Colab `--rename_map`), map `top -> camera1` and `wrist -> camera2`.
    """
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
    """Slice the unified chunk tail `[16:40]` safely for any chunk horizon (40, 50, etc.)."""
    if chunk.ndim != 2 or chunk.shape[0] == 0:
        raise ValueError(f"Expected 2-D non-empty chunk (T, D), got {chunk.shape}")
    hi = min(chunk.shape[0], end)
    lo = min(start, max(0, hi - 1))
    return chunk[lo:hi]


def select_best_checkpoint(results: list[dict[str, Any]], min_lang_delta_deg: float = 3.0) -> tuple[dict[str, Any] | None, bool]:
    """Select the lowest-MAE checkpoint that passes the language counterfactual gate.

    Returns `(best_record, passed_language_gate)`. Never silently pretends a collapsed
    checkpoint passed the gate.
    """
    if not results:
        return None, False
    passing = [r for r in results if r.get("language_probe", {}).get("language_gate_passed", False)]
    if passing:
        return min(passing, key=lambda r: float(r["overall_mae_deg"])), True
    return min(results, key=lambda r: float(r["overall_mae_deg"])), False


def load_policy_and_processors(
    ckpt_dir: Path,
    device: str,
    explicit_rename_map: dict[str, str] | None = None,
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

    policy = PolicyCls.from_pretrained(str(ckpt_dir))
    policy.to(device)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=str(ckpt_dir),
    )
    camera_remap = resolve_camera_remap(cfg_json, pre_json, explicit_rename_map)
    return policy, preprocessor, postprocessor, ptype, camera_remap


def sample_dev_frames(
    dev_root: Path | None = None,
    dev_repo_id: str | None = None,
    dev_revision: str | None = None,
    frames_per_episode: int = 8,
) -> list[dict[str, Any]]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if dev_root is not None:
        ds = LeRobotDataset(repo_id=dev_repo_id or "local/sort_dev", root=str(dev_root))
    elif dev_repo_id:
        kwargs: dict[str, Any] = {"repo_id": dev_repo_id}
        if dev_revision:
            kwargs["revision"] = dev_revision
        ds = LeRobotDataset(**kwargs)
    else:
        raise ValueError("Provide either --dev-root or --dev-repo-id")

    ep_to_indices: dict[int, list[int]] = defaultdict(list)
    for ep_idx in range(ds.meta.total_episodes):
        ep_meta = ds.meta.episodes[ep_idx]
        lo = int(ep_meta["dataset_from_index"])
        hi = int(ep_meta["dataset_to_index"])
        span = max(1, hi - lo)
        pts = np.linspace(
            lo + int(span * 0.10),
            max(lo, hi - int(span * 0.15) - 1),
            num=frames_per_episode,
            dtype=int,
        )
        for idx in sorted({int(x) for x in pts}):
            ep_to_indices[ep_idx].append(idx)

    samples = []
    for ep_idx, indices in sorted(ep_to_indices.items()):
        for idx in indices:
            item = ds[idx]
            samples.append({
                "episode_index": ep_idx,
                "dataset_index": idx,
                "task": str(item["task"]),
                "state": item["observation.state"].float(),
                "action_gt": item["action"].float().numpy(),
                "top": item["observation.images.top"].float(),
                "wrist": item["observation.images.wrist"].float(),
            })
    return samples


def postprocess_chunk(postprocessor: Any, chunk: torch.Tensor) -> np.ndarray:
    """Unnormalize an entire predicted chunk cleanly for SmolVLA, pi0.5, and GR00T N1.7."""
    # Prefer full-chunk postprocessing (required by GR00T N1.7 and supported by standard pipelines)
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

    # Fallback: step-by-step unnormalization
    c2 = chunk[0] if chunk.ndim == 3 else chunk
    steps_out = []
    for t in range(min(c2.shape[0], 50)):
        act = postprocessor(c2[t : t + 1])
        if isinstance(act, dict):
            act = act["action"]
        steps_out.append(act.detach().cpu().float().numpy().reshape(-1))
    return np.stack(steps_out, axis=0)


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
    obs = build_observation_dict(sample, camera_remap, task_override=task_override)
    batch = preprocessor(obs)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    with torch.inference_mode():
        chunk = policy.predict_action_chunk(batch)
    return postprocess_chunk(postprocessor, chunk)


def evaluate_checkpoint(
    ckpt_dir: Path,
    samples: list[dict[str, Any]],
    device: str,
    *,
    probe_count: int = 9,
    min_lang_delta_deg: float = 3.0,
    seed: int = 42,
    explicit_rename_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    policy, pre, post, ptype, camera_remap = load_policy_and_processors(
        ckpt_dir, device, explicit_rename_map=explicit_rename_map
    )
    abs_errs = []
    per_task_errs: dict[str, list[np.ndarray]] = defaultdict(list)

    for s in samples:
        pred_chunk = predict_chunk(policy, pre, post, s, camera_remap, seed=seed)
        pred_0 = pred_chunk[0]
        err = np.abs(pred_0 - s["action_gt"])
        abs_errs.append(err)
        per_task_errs[s["task"]].append(err)

    err_mat = np.vstack(abs_errs)
    overall_mae = float(np.mean(err_mat))
    overall_p90 = float(np.percentile(err_mat, 90))
    per_joint_mae = [round(float(v), 3) for v in np.mean(err_mat, axis=0)]
    per_task_summary = {
        t: {
            "samples": len(v),
            "mae_deg": round(float(np.mean(np.vstack(v))), 3),
            "p90_deg": round(float(np.percentile(np.vstack(v), 90)), 3),
        }
        for t, v in sorted(per_task_errs.items())
    }

    probe_stride = max(1, len(samples) // max(1, probe_count))
    probe_samples = samples[::probe_stride][:probe_count]
    pan_by_prompt: dict[str, list[float]] = defaultdict(list)
    pair_diffs = []
    horizon_observed = 0

    for s in probe_samples:
        prompt_tails: dict[str, np.ndarray] = {}
        for tag, prompt in THREE_EN_SORT_PROMPTS:
            ch = predict_chunk(policy, pre, post, s, camera_remap, task_override=prompt, seed=seed)
            horizon_observed = max(horizon_observed, int(ch.shape[0]))
            tail = extract_tail_slice(ch)
            pan_by_prompt[tag].append(float(np.mean(tail[:, 0])))
            prompt_tails[tag] = tail
        min_t = min(prompt_tails["left_guoren"].shape[0], prompt_tails["right_mahua"].shape[0])
        diff_lr = float(np.mean(np.abs(prompt_tails["left_guoren"][:min_t] - prompt_tails["right_mahua"][:min_t])))
        pair_diffs.append(diff_lr)

    mean_pan = {tag: round(float(np.mean(vals)), 3) for tag, vals in pan_by_prompt.items()}
    pan_spread = round(max(mean_pan.values()) - min(mean_pan.values()), 3) if mean_pan else 0.0
    mean_l1_lr = round(float(np.mean(pair_diffs)), 3) if pair_diffs else 0.0
    lang_gate_passed = (pan_spread >= min_lang_delta_deg) or (mean_l1_lr >= min_lang_delta_deg)

    del policy
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "checkpoint": str(ckpt_dir),
        "policy_type": ptype,
        "camera_remap": camera_remap,
        "chunk_horizon_observed": horizon_observed,
        "samples": len(samples),
        "overall_mae_deg": round(overall_mae, 3),
        "overall_p90_deg": round(overall_p90, 3),
        "per_joint_mae_deg": per_joint_mae,
        "gripper_mae_deg": per_joint_mae[-1] if per_joint_mae else None,
        "per_task": per_task_summary,
        "language_probe": {
            "window": f"[{UNIFIED_TAIL_START}:{UNIFIED_TAIL_END}]",
            "seed": seed,
            "frames_tested": len(probe_samples),
            "mean_tail_shoulder_pan_by_prompt": mean_pan,
            "tail_shoulder_pan_spread_deg": pan_spread,
            "mean_chunk_L1_divergence_left_vs_right_deg": mean_l1_lr,
            "min_lang_delta_deg": min_lang_delta_deg,
            "language_gate_passed": lang_gate_passed,
        },
    }


def discover_checkpoints(checkpoints_root: Path | None, single_checkpoint: Path | None) -> list[tuple[str, Path]]:
    if single_checkpoint is not None:
        label = single_checkpoint.parent.name if single_checkpoint.name == "pretrained_model" else single_checkpoint.name
        return [(label, single_checkpoint)]
    assert checkpoints_root is not None
    ckpts = []
    for child in sorted(checkpoints_root.iterdir()):
        if child.is_dir() and child.name.isdigit() and (child / "pretrained_model" / "config.json").is_file():
            ckpts.append((child.name, child / "pretrained_model"))
    return ckpts


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoints-root", type=Path, help="Directory with numeric checkpoint folders (002500, ...)")
    group.add_argument("--checkpoint", type=Path, help="Single pretrained_model checkpoint directory")
    ds_group = p.add_mutually_exclusive_group(required=True)
    ds_group.add_argument("--dev-root", type=Path, help="Local sort_dev LeRobotDataset v3.0 directory")
    ds_group.add_argument("--dev-repo-id", type=str, help="Hugging Face dataset repo ID for sort_dev")
    p.add_argument("--dev-revision", type=str, default=None, help="Immutable HF tag/SHA for --dev-repo-id")
    p.add_argument("--frames-per-episode", type=int, default=8)
    p.add_argument("--probe-frames", type=int, default=9)
    p.add_argument("--min-lang-delta-deg", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rename-map", type=str, default=None, help="Optional JSON dict override for camera keys")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args(argv)

    explicit_remap = json.loads(args.rename_map) if args.rename_map else None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    samples = sample_dev_frames(
        dev_root=args.dev_root,
        dev_repo_id=args.dev_repo_id,
        dev_revision=args.dev_revision,
        frames_per_episode=args.frames_per_episode,
    )

    ckpts = discover_checkpoints(args.checkpoints_root, args.checkpoint)
    results = []
    for step_label, ckpt_path in ckpts:
        print(f"Evaluating {step_label}: {ckpt_path} ...", flush=True)
        res = evaluate_checkpoint(
            ckpt_path,
            samples,
            args.device,
            probe_count=args.probe_frames,
            min_lang_delta_deg=args.min_lang_delta_deg,
            seed=args.seed,
            explicit_rename_map=explicit_remap,
        )
        res["step"] = int(step_label) if step_label.isdigit() else step_label
        results.append(res)
        lp = res["language_probe"]
        print(
            f"  [{res['policy_type']}] step={res['step']} | MAE={res['overall_mae_deg']} deg | "
            f"P90={res['overall_p90_deg']} deg | gripper={res['gripper_mae_deg']} deg | "
            f"pan_spread={lp['tail_shoulder_pan_spread_deg']} deg | L1_LR={lp['mean_chunk_L1_divergence_left_vs_right_deg']} deg | "
            f"lang_gate={'PASS' if lp['language_gate_passed'] else 'FAIL'}",
            flush=True,
        )

    best, passed_gate = select_best_checkpoint(results, min_lang_delta_deg=args.min_lang_delta_deg)
    summary = {
        "schema_version": 2,
        "dev_source": str(args.dev_root.resolve()) if args.dev_root else f"{args.dev_repo_id}@{args.dev_revision or 'HEAD'}",
        "frames_evaluated": len(samples),
        "tail_window": f"[{UNIFIED_TAIL_START}:{UNIFIED_TAIL_END}]",
        "min_lang_delta_deg": args.min_lang_delta_deg,
        "best_by_dev_mae": best["step"] if best else None,
        "best_checkpoint_path": best["checkpoint"] if best else None,
        "best_passed_language_gate": passed_gate,
        "checkpoints": results,
    }
    out_file = args.out_dir / "dev_curve.json"
    out_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_file} | best={summary['best_by_dev_mae']} (lang_gate={passed_gate})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
