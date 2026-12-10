"""Lossless leading & trailing idle-frame trimmer for LeRobotDataset v3.0 (0.6.1).

Robot-agnostic & task-agnostic:
  - Preserves original MP4 videos byte-for-byte (zero re-encoding) by shifting
    per-episode video from_timestamp/to_timestamp in meta/episodes and slicing
    Parquet rows with schema-faithful Arrow types.
  - Fail-closed: refuses to overwrite an existing `--dst` directory or touch
    `--src` in place.
  - Supports arbitrary robot DoF via `--arm-dims` and unit-aware rest thresholds
    (`deg`, `rad`, `meters`, or `custom`).
  - Computes TRUE GLOBAL mean/std/min/max and q01..q99 quantiles over all
    concatenated trimmed frames for numeric/state/action features, eliminating
    LeRobot 0.6.1's per-episode weighted-mean quantile shrinkage bug.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

UNIT_PRESETS: dict[str, tuple[float, float]] = {
    # (vel_threshold_per_frame, pose_radius_from_start)
    "deg": (0.6, 4.0),
    "rad": (0.0105, 0.07),
    "meters": (0.002, 0.015),
}

NUMERIC_STAT_FEATURES = (
    "action",
    "observation.state",
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
)


def _compute_array_stats(arr: np.ndarray) -> dict[str, np.ndarray]:
    """Compute exact LeRobot v3.0 stats dict for a 1D or 2D numeric feature array."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    return {
        "min": np.min(a, axis=0),
        "max": np.max(a, axis=0),
        "mean": np.mean(a, axis=0),
        "std": np.std(a, axis=0, ddof=0),
        "count": np.array([a.shape[0]], dtype=np.int64),
        "q01": np.percentile(a, 1.0, axis=0),
        "q10": np.percentile(a, 10.0, axis=0),
        "q50": np.percentile(a, 50.0, axis=0),
        "q90": np.percentile(a, 90.0, axis=0),
        "q99": np.percentile(a, 99.0, axis=0),
    }


def _to_pure_list(obj):
    if isinstance(obj, np.ndarray):
        return [_to_pure_list(x) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_to_pure_list(x) for x in obj]
    return obj


def _parse_arm_dims(raw: str | Sequence[int] | None, state_dim: int) -> list[int]:
    if state_dim < 1:
        raise ValueError(f"Invalid observation.state dimension: {state_dim}")
    if raw is None:
        return list(range(min(5, state_dim))) if state_dim >= 6 else list(range(state_dim))
    if isinstance(raw, str):
        parts = [tok.strip() for tok in raw.split(",") if tok.strip()]
        if not parts:
            raise ValueError("--arm-dims must specify at least one 0-based joint index")
        dims = [int(tok) for tok in parts]
    else:
        dims = [int(x) for x in raw]
    if not dims:
        raise ValueError("arm_dims must not be empty")
    if len(set(dims)) != len(dims):
        raise ValueError(f"Duplicate indices in arm_dims: {dims}")
    if any(d < 0 or d >= state_dim for d in dims):
        raise ValueError(f"arm_dims {dims} out of range for observation.state dim={state_dim}")
    return dims


def _resolve_thresholds(
    *,
    units: str,
    vel_threshold: float | None,
    pose_radius: float | None,
) -> tuple[float, float]:
    if units == "custom":
        if vel_threshold is None or pose_radius is None:
            raise ValueError("units='custom' requires explicit --vel-threshold and --pose-radius")
        v, r = float(vel_threshold), float(pose_radius)
    elif units in UNIT_PRESETS:
        default_v, default_r = UNIT_PRESETS[units]
        v = default_v if vel_threshold is None else float(vel_threshold)
        r = default_r if pose_radius is None else float(pose_radius)
    else:
        raise ValueError(f"Unsupported units {units!r}; choose from {sorted(UNIT_PRESETS) + ['custom']}")
    if v < 0 or r < 0 or not (np.isfinite(v) and np.isfinite(r)):
        raise ValueError(f"Thresholds must be finite non-negative numbers, got vel={v}, radius={r}")
    return v, r


def _series_to_arrow(series: pd.Series, field: pa.Field) -> pa.Array:
    """Convert a pandas Series to a PyArrow array matching the exact source Arrow field type."""
    dtype = field.type
    if pa.types.is_fixed_size_list(dtype):
        val_type = dtype.value_type
        np_dtype = val_type.to_pandas_dtype()
        mat = np.stack(series.to_numpy()).astype(np_dtype, copy=False)
        if mat.ndim == 1:
            mat = mat[:, None]
        if mat.shape[1] != dtype.list_size:
            raise ValueError(
                f"Column {field.name!r} width {mat.shape[1]} != Arrow FixedSizeList width {dtype.list_size}"
            )
        flat = pa.array(mat.reshape(-1), type=val_type)
        return pa.FixedSizeListArray.from_arrays(flat, dtype.list_size)
    if pa.types.is_list(dtype) or pa.types.is_large_list(dtype):
        return pa.array([_to_pure_list(v) for v in series.tolist()], type=dtype)
    if pa.types.is_boolean(dtype):
        return pa.array([None if pd.isna(v) else bool(v) for v in series.tolist()], type=dtype)
    if pa.types.is_integer(dtype) or pa.types.is_floating(dtype):
        np_dtype = dtype.to_pandas_dtype()
        return pa.array(series.to_numpy().astype(np_dtype, copy=False), type=dtype)
    return pa.array(series.tolist(), type=dtype)


def _compute_global_stats_json(
    df_out: pd.DataFrame,
    per_ep_image_stats: list[dict[str, dict[str, np.ndarray]]],
    src_stats: dict,
    image_features: list[str],
) -> dict:
    """Build exact global meta/stats.json without per-episode weighted-mean quantile shrinkage."""
    stats_json: dict[str, dict] = {}

    # Preserve non-recomputed keys from src_stats if any, then overwrite with exact global stats.
    for feat, val in src_stats.items():
        if feat in image_features:
            continue
        stats_json[feat] = val

    # Aggregate image stats if present in episode metadata (videos are lossless, never re-encoded).
    if per_ep_image_stats and any(per_ep_image_stats):
        non_empty = [d for d in per_ep_image_stats if d]
        if non_empty:
            from lerobot.datasets.compute_stats import aggregate_stats

            agg_img = aggregate_stats(non_empty)
            for feat, sdict in agg_img.items():
                stats_json[feat] = {
                    k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in sdict.items()
                }
    else:
        for cam in image_features:
            if cam in src_stats:
                stats_json[cam] = src_stats[cam]

    # Exact TRUE GLOBAL statistics over ALL concatenated trimmed frames for numeric features.
    for feat in df_out.columns:
        if feat in image_features:
            continue
        if feat not in NUMERIC_STAT_FEATURES and feat not in src_stats:
            continue
        col = df_out[feat]
        first_val = col.iloc[0] if len(col) > 0 else None
        if isinstance(first_val, (np.ndarray, list, tuple)):
            arr = np.stack(col.to_numpy()).astype(np.float64)
        elif pd.api.types.is_bool_dtype(col.dtype):
            continue
        elif pd.api.types.is_numeric_dtype(col.dtype):
            arr = col.to_numpy().astype(np.float64)
        else:
            continue
        exact = _compute_array_stats(arr)
        stats_json[feat] = {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in exact.items()
        }

    return stats_json


def trim_dataset(
    src_root: Path,
    dst_root: Path,
    *,
    keep_lead: int = 5,
    keep_trail: int = 10,
    min_episode_frames: int = 10,
    arm_dims: str | Sequence[int] | None = None,
    units: str = "deg",
    vel_threshold: float | None = None,
    pose_radius: float | None = None,
    verify_loader: bool = True,
) -> dict:
    """Losslessly trim leading & trailing stationary frames into a fresh isolated directory."""
    if keep_lead < 0 or keep_trail < 0:
        raise ValueError("keep_lead and keep_trail must be non-negative")
    if min_episode_frames < 1:
        raise ValueError("min_episode_frames must be >= 1")

    src_root = Path(src_root).expanduser().resolve()
    dst_root = Path(dst_root).expanduser().resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(f"Source dataset directory not found: {src_root}")
    if dst_root == src_root or dst_root.is_relative_to(src_root) or src_root.is_relative_to(dst_root):
        raise ValueError("dst_root must be isolated from src_root")
    if dst_root.exists():
        raise FileExistsError(
            f"Destination already exists; choose a fresh --dst (refusing to overwrite): {dst_root}"
        )

    info_path = src_root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing LeRobot meta/info.json at {src_root}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("codebase_version") not in (None, "v3.0"):
        raise ValueError(f"Expected LeRobotDataset v3.0, found {info.get('codebase_version')!r}")
    fps = float(info["fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid dataset fps: {fps}")

    resolved_vel, resolved_radius = _resolve_thresholds(
        units=units,
        vel_threshold=vel_threshold,
        pose_radius=pose_radius,
    )

    data_files = sorted((src_root / "data").rglob("*.parquet"))
    ep_files = sorted((src_root / "meta" / "episodes").rglob("*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No parquet files found under {src_root / 'data'}")
    if not ep_files:
        raise FileNotFoundError(f"No episode metadata parquet files found under {src_root / 'meta' / 'episodes'}")

    orig_data_schema = pq.read_schema(data_files[0])
    df_all = pd.concat([pq.read_table(p).to_pandas() for p in data_files], ignore_index=True)
    if df_all.empty:
        raise ValueError(f"Source dataset contains 0 frames: {src_root}")

    first_state = np.asarray(df_all["observation.state"].iloc[0], dtype=np.float64)
    state_dim = int(first_state.shape[-1]) if first_state.ndim >= 1 else 1
    resolved_arm_dims = _parse_arm_dims(arm_dims, state_dim)

    orig_ep_schema = pq.read_schema(ep_files[0])
    ep_df = pd.concat([pq.read_table(p).to_pandas() for p in ep_files], ignore_index=True)
    ep_df = ep_df.sort_values("episode_index").reset_index(drop=True)

    src_stats_path = src_root / "meta" / "stats.json"
    src_stats = json.loads(src_stats_path.read_text(encoding="utf-8")) if src_stats_path.is_file() else {}

    # All preflight validation passed; create destination atomically.
    dst_root.mkdir(parents=True, exist_ok=False)
    try:
        if (src_root / "videos").is_dir():
            shutil.copytree(src_root / "videos", dst_root / "videos")
        (dst_root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
        (dst_root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
        if (src_root / "meta" / "tasks.parquet").is_file():
            shutil.copy2(src_root / "meta" / "tasks.parquet", dst_root / "meta" / "tasks.parquet")
        elif (src_root / "meta" / "tasks.jsonl").is_file():
            shutil.copy2(src_root / "meta" / "tasks.jsonl", dst_root / "meta" / "tasks.jsonl")

        trimmed_chunks: list[pd.DataFrame] = []
        ep_rows: list[dict] = []
        per_ep_image_stats: list[dict[str, dict[str, np.ndarray]]] = []
        global_idx = 0
        receipt_eps: list[dict] = []

        image_features = [
            k for k, v in info.get("features", {}).items() if v.get("dtype") in {"video", "image"}
        ]

        for _, ep_row in ep_df.iterrows():
            ep = int(ep_row["episode_index"])
            g = df_all[df_all["episode_index"] == ep].sort_values("frame_index").reset_index(drop=True)
            n = len(g)
            if n == 0:
                continue
            st_full = np.stack(g["observation.state"].to_numpy()).astype(np.float64)
            if st_full.ndim == 1:
                st_full = st_full[:, None]
            st_arm = st_full[:, resolved_arm_dims]

            start_ref = st_arm[0]
            end_ref = st_arm[-1]
            dist_from_start = np.max(np.abs(st_arm - start_ref), axis=1)
            dist_from_end = np.max(np.abs(st_arm - end_ref), axis=1)
            deltas = np.zeros(n, dtype=np.float64)
            if n > 1:
                deltas[1:] = np.max(np.abs(np.diff(st_arm, axis=0)), axis=1)
            is_lead_rest = (dist_from_start <= resolved_radius) & (deltas <= resolved_vel)
            is_trail_rest = (dist_from_end <= resolved_radius) & (deltas <= resolved_vel)

            if (~is_lead_rest).any() and (~is_trail_rest).any():
                first_active = int(np.argmax(~is_lead_rest))
                last_active = int(n - 1 - np.argmax(~is_trail_rest[::-1]))
                if first_active > last_active:
                    first_active = 0
                    last_active = n - 1
            else:
                first_active = 0
                last_active = n - 1

            cut_front = max(0, first_active - keep_lead)
            cut_back = max(0, (n - 1 - last_active) - keep_trail)
            if n - cut_front - cut_back < min_episode_frames:
                cut_front = 0
                cut_back = 0

            end_excl = n - cut_back
            sub = g.iloc[cut_front:end_excl].copy().reset_index(drop=True)
            new_n = len(sub)

            sub["frame_index"] = np.arange(new_n, dtype=np.int64)
            sub["timestamp"] = (np.arange(new_n, dtype=np.float32) / np.float32(fps)).astype(np.float32)
            sub["index"] = np.arange(global_idx, global_idx + new_n, dtype=np.int64)
            trimmed_chunks.append(sub)

            row_dict = ep_row.to_dict()
            row_dict["length"] = int(new_n)
            if "data/chunk_index" in row_dict:
                row_dict["data/chunk_index"] = 0
            if "data/file_index" in row_dict:
                row_dict["data/file_index"] = 0
            if "dataset_from_index" in row_dict:
                row_dict["dataset_from_index"] = int(global_idx)
            if "dataset_to_index" in row_dict:
                row_dict["dataset_to_index"] = int(global_idx + new_n)
            if "meta/episodes/chunk_index" in row_dict:
                row_dict["meta/episodes/chunk_index"] = 0
            if "meta/episodes/file_index" in row_dict:
                row_dict["meta/episodes/file_index"] = 0

            for cam in image_features:
                f_col = f"videos/{cam}/from_timestamp"
                t_col = f"videos/{cam}/to_timestamp"
                if f_col in row_dict and t_col in row_dict:
                    old_from = float(row_dict[f_col])
                    old_to = float(row_dict[t_col])
                    new_from = old_from + cut_front / fps
                    new_to = old_to - cut_back / fps
                    row_dict[f_col] = new_from
                    row_dict[t_col] = max(new_from + 1.0 / fps, new_to)

            # Recompute exact per-episode numeric stats columns if present in orig_ep_schema.
            for feat in NUMERIC_STAT_FEATURES:
                if feat not in sub.columns:
                    continue
                if feat in ("action", "observation.state"):
                    arr = np.stack(sub[feat].to_numpy()).astype(np.float64)
                else:
                    arr = sub[feat].to_numpy().astype(np.float64)
                s = _compute_array_stats(arr)
                for stat_name, val in s.items():
                    col_name = f"stats/{feat}/{stat_name}"
                    if col_name in row_dict:
                        row_dict[col_name] = val.tolist()

            ep_img_entry: dict[str, dict[str, np.ndarray]] = {}
            for cam in image_features:
                cam_stats: dict[str, np.ndarray] = {}
                for stat_name in ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99"):
                    col_name = f"stats/{cam}/{stat_name}"
                    if col_name in row_dict and row_dict[col_name] is not None:
                        pure = _to_pure_list(row_dict[col_name])
                        cam_stats[stat_name] = np.asarray(
                            pure, dtype=np.int64 if stat_name == "count" else np.float64
                        )
                if cam_stats:
                    ep_img_entry[cam] = cam_stats
            per_ep_image_stats.append(ep_img_entry)
            ep_rows.append(row_dict)
            receipt_eps.append(
                {
                    "episode_index": ep,
                    "raw_frames": n,
                    "trimmed_frames": new_n,
                    "cut_front": cut_front,
                    "cut_back": cut_back,
                    "orig_first_active": first_active,
                    "orig_last_active": last_active,
                }
            )
            global_idx += new_n

        df_out = pd.concat(trimmed_chunks, ignore_index=True)
        arrays = [_series_to_arrow(df_out[field.name], field) for field in orig_data_schema]
        data_table = pa.Table.from_arrays(arrays, schema=orig_data_schema)
        pq.write_table(data_table, dst_root / "data" / "chunk-000" / "file-000.parquet")

        ep_out_df = pd.DataFrame(ep_rows)
        ep_table = pa.Table.from_pandas(ep_out_df, schema=orig_ep_schema, preserve_index=False)
        pq.write_table(ep_table, dst_root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

        # True global stats & quantiles (ZERO weighted-mean quantile drift).
        stats_json = _compute_global_stats_json(df_out, per_ep_image_stats, src_stats, image_features)
        (dst_root / "meta" / "stats.json").write_text(
            json.dumps(stats_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        info["total_frames"] = int(global_idx)
        info["total_episodes"] = len(ep_rows)
        info["splits"] = {"train": f"0:{len(ep_rows)}"}
        (dst_root / "meta" / "info.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=4) + "\n", encoding="utf-8"
        )

        has_video_features = any(v.get("dtype") == "video" for v in info.get("features", {}).values())
        if verify_loader and (not has_video_features or (dst_root / "videos").is_dir()):
            from lerobot.datasets.lerobot_dataset import LeRobotDataset

            ds = LeRobotDataset(f"local/{dst_root.name}", root=dst_root)
            if ds.meta.total_episodes != len(ep_rows) or ds.meta.total_frames != global_idx:
                raise RuntimeError("LeRobotDataset loader verification mismatch after trim")
            _ = ds[0]
            _ = ds[len(ds) - 1]

        raw_total = sum(r["raw_frames"] for r in receipt_eps)
        receipt = {
            "schema_version": 2,
            "source": str(src_root),
            "destination": str(dst_root),
            "keep_lead_frames": keep_lead,
            "keep_trail_frames": keep_trail,
            "min_episode_frames": min_episode_frames,
            "arm_dims": resolved_arm_dims,
            "units": units,
            "vel_threshold": resolved_vel,
            "pose_radius": resolved_radius,
            "true_global_quantiles": True,
            "episodes": len(receipt_eps),
            "raw_total_frames": raw_total,
            "trimmed_total_frames": global_idx,
            "removed_idle_frames": raw_total - global_idx,
            "removed_pct": round((raw_total - global_idx) / max(1, raw_total) * 100.0, 2),
            "per_episode": receipt_eps,
        }
        (dst_root / "meta" / "trim_receipt.json").write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return receipt
    except Exception:
        shutil.rmtree(dst_root, ignore_errors=True)
        raise


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", "--src-root", dest="src", type=Path, required=True, help="Read-only source LeRobot v3.0 dataset directory")
    p.add_argument("--dst", "--dst-root", dest="dst", type=Path, required=True, help="Fresh isolated destination directory (fail-closed if exists)")
    p.add_argument("--keep-lead", type=int, default=5, help="Rest lead-in frames to retain before motion onset")
    p.add_argument("--keep-trail", "--keep-tail", dest="keep_trail", type=int, default=10, help="Trailing settle frames to retain after last motion")
    p.add_argument("--min-episode-frames", type=int, default=10, help="Skip trimming an episode if fewer frames would remain")
    p.add_argument(
        "--arm-dims",
        default=None,
        help="Comma-separated 0-based observation.state indices for motion detection (default: 0,1,2,3,4 for >=6 DoF)",
    )
    p.add_argument(
        "--units",
        choices=["deg", "rad", "meters", "custom"],
        default="deg",
        help="Joint/pose unit preset for default rest thresholds (deg: 0.6/4.0, rad: 0.0105/0.07, meters: 0.002/0.015)",
    )
    p.add_argument("--vel-threshold", "--rest-vel-threshold", dest="vel_threshold", type=float, default=None)
    p.add_argument("--pose-radius", "--rest-pose-radius", dest="pose_radius", type=float, default=None)
    p.add_argument("--skip-loader-verify", action="store_true", help="Skip LeRobotDataset frame decode verification")
    args = p.parse_args()
    r = trim_dataset(
        args.src,
        args.dst,
        keep_lead=args.keep_lead,
        keep_trail=args.keep_trail,
        min_episode_frames=args.min_episode_frames,
        arm_dims=args.arm_dims,
        units=args.units,
        vel_threshold=args.vel_threshold,
        pose_radius=args.pose_radius,
        verify_loader=not args.skip_loader_verify,
    )
    print(
        f"Trimmed {args.src.name}: {r['episodes']} eps | "
        f"{r['raw_total_frames']} -> {r['trimmed_total_frames']} frames "
        f"(-{r['removed_idle_frames']} idle frames, -{r['removed_pct']}%) | "
        f"arm_dims={r['arm_dims']} units={r['units']}"
    )


if __name__ == "__main__":
    main()
