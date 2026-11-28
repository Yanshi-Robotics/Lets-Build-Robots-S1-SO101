"""Recompute true global mean/std/count/min/max and q01..q99 quantiles for pi05 normalization.

LeRobot 0.6.1 aggregates per-episode quantiles via weighted averaging in
`compute_stats.py`, which shrinks the effective [q01, q99] span on multi-box
tasks with wide shoulder_pan excursions. Run this script AFTER `verify_merge.py`
passes on the native export, writing either a patched sibling copy (default,
e.g. `pi05/sort_train`) or updating in place with `--in-place`, and always
emitting an auditable receipt at `meta/global_quantiles_patch.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

QUANTILES = (
    ("q01", 1.0),
    ("q10", 10.0),
    ("q50", 50.0),
    ("q90", 90.0),
    ("q99", 99.0),
)
DEFAULT_FEATURES = ("observation.state", "action")


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load_concatenated_feature(root: Path, feature: str) -> np.ndarray:
    data_files = sorted((root / "data").rglob("*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No parquet files found under {root / 'data'}")
    chunks: list[np.ndarray] = []
    for pf in data_files:
        table = pq.read_table(pf, columns=[feature])
        arr = np.asarray(table[feature].to_pylist(), dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        chunks.append(arr)
    return np.vstack(chunks)


def _oob_pct(arr: np.ndarray, q01: list[float], q99: list[float]) -> list[float]:
    lo = np.asarray(q01, dtype=np.float64)
    hi = np.asarray(q99, dtype=np.float64)
    mask = (arr < lo) | (arr > hi)
    return [round(float(v), 3) for v in (mask.mean(axis=0) * 100.0)]


def recompute_global_quantiles(
    src_root: Path,
    *,
    out_root: Path | None = None,
    in_place: bool = False,
    features: tuple[str, ...] = DEFAULT_FEATURES,
) -> dict:
    src_root = Path(src_root).expanduser().resolve()
    stats_path = src_root / "meta" / "stats.json"
    info_path = src_root / "meta" / "info.json"
    if not stats_path.is_file():
        raise FileNotFoundError(f"Missing meta/stats.json at {src_root}")
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if info.get("codebase_version") not in (None, "v3.0"):
            raise ValueError(f"Expected LeRobotDataset v3.0, found {info.get('codebase_version')!r}")
    if in_place and out_root is not None:
        raise ValueError("Choose either --out-root or --in-place, not both")
    if not in_place and out_root is None:
        raise ValueError("Specify --out-root <dir> (recommended) or pass --in-place explicitly")

    if in_place:
        dst_root = src_root
    else:
        dst_root = Path(out_root).expanduser().resolve()
        if dst_root.exists():
            raise FileExistsError(f"Destination already exists; choose a fresh --out-root: {dst_root}")
        shutil.copytree(src_root, dst_root)

    dst_stats_path = dst_root / "meta" / "stats.json"
    before_sha = _file_sha256(dst_stats_path)
    stats = json.loads(dst_stats_path.read_text(encoding="utf-8"))
    summary: dict[str, dict] = {}

    for feat in features:
        if feat not in stats:
            continue
        arr = _load_concatenated_feature(dst_root, feat)
        before_q01 = [float(x) for x in stats[feat].get("q01", [])]
        before_q99 = [float(x) for x in stats[feat].get("q99", [])]
        before_mean = [float(x) for x in stats[feat].get("mean", [])]
        before_std = [float(x) for x in stats[feat].get("std", [])]
        before_count = stats[feat].get("count")
        before_oob = _oob_pct(arr, before_q01, before_q99) if (before_q01 and before_q99) else []

        computed = {
            key: [float(v) for v in np.percentile(arr, pct, axis=0)]
            for key, pct in QUANTILES
        }
        true_mean = [float(v) for v in np.mean(arr, axis=0)]
        true_std = [float(v) for v in np.std(arr, axis=0, ddof=0)]
        true_min = [float(v) for v in np.min(arr, axis=0)]
        true_max = [float(v) for v in np.max(arr, axis=0)]

        for key, vals in computed.items():
            stats[feat][key] = vals
        stats[feat]["mean"] = true_mean
        stats[feat]["std"] = true_std
        stats[feat]["min"] = true_min
        stats[feat]["max"] = true_max
        stats[feat]["count"] = [int(arr.shape[0])]
        after_oob = _oob_pct(arr, computed["q01"], computed["q99"])

        max_mean_diff = (
            float(np.max(np.abs(np.asarray(before_mean) - np.asarray(true_mean))))
            if len(before_mean) == len(true_mean)
            else None
        )
        max_std_diff = (
            float(np.max(np.abs(np.asarray(before_std) - np.asarray(true_std))))
            if len(before_std) == len(true_std)
            else None
        )

        summary[feat] = {
            "num_frames": int(arr.shape[0]),
            "before_count": before_count,
            "after_count": [int(arr.shape[0])],
            "max_mean_diff": round(max_mean_diff, 6) if max_mean_diff is not None else None,
            "max_std_diff": round(max_std_diff, 6) if max_std_diff is not None else None,
            "before_q01": before_q01,
            "before_q99": before_q99,
            "after_q01": computed["q01"],
            "after_q99": computed["q99"],
            "before_oob_pct_per_dim": before_oob,
            "after_oob_pct_per_dim": after_oob,
            "before_max_oob_pct": max(before_oob) if before_oob else 0.0,
            "after_max_oob_pct": max(after_oob) if after_oob else 0.0,
        }

    dst_stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    after_sha = _file_sha256(dst_stats_path)
    receipt = {
        "schema_version": 2,
        "codebase_version": "v3.0",
        "patched_at": datetime.now(timezone.utc).isoformat(),
        "source_root": str(src_root),
        "target_root": str(dst_root),
        "in_place": in_place,
        "source_stats_sha256": before_sha,
        "patched_stats_sha256": after_sha,
        "features": summary,
    }
    receipt_path = dst_root / "meta" / "global_quantiles_patch.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        "--in-root",
        dest="root",
        type=Path,
        required=True,
        help="Verified LeRobot v3.0 dataset root (e.g. smolvla-and-groot/sort_train)",
    )
    parser.add_argument("--out-root", type=Path, help="New isolated output directory for the pi05-safe patched copy")
    parser.add_argument("--in-place", action="store_true", help="Patch meta/stats.json directly in place")
    args = parser.parse_args()
    receipt = recompute_global_quantiles(args.root, out_root=args.out_root, in_place=args.in_place)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
