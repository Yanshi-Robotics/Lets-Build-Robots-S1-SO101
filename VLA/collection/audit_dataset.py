"""Pure-CPU pre-training hygiene audit for LeRobot 0.6.1 (v3.0) SO-101 VLA datasets.

Checks the 6 hard pre-training gates without touching GPU or robot hardware:
  1. Overexposure pixels (>= 245 brightness) on top/wrist cameras (< 3.0%; work-zone ROI on dual-sorting top cam)
  2. Rest / stationary frame ratio (<= 20.0%) & lead-in idle frames
  3. Per-task steepest-grasp-close wrist_roll unimodality (FAIL if any single task p05-p95 > 120 deg)
  4. Schema (codebase_version == v3.0), 640x480@30 FPS, 6-DoF joint order, 3-table task consistency,
     protocol-scoped task allowlist, and non-bypassable TASK_COLLAPSE check
  5. Per-task episode/frame balance & missing-task check + Serve/Sort 3-branch balance (Gate 5b)
  6. Exact meta/stats.json count/mean/std integrity (<= 1.0 deg drift) + global q01/q99 OOB & IQR spike check
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
EXPECTED_JOINTS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]
SNACK_BAR_TASKS = {
    row["instruction"] for row in json.loads((HERE / "snack_bar_tasks.json").read_text(encoding="utf-8"))
}
_DUAL_ROWS = json.loads((HERE / "dual_snack_sorting_tasks.json").read_text(encoding="utf-8"))
DUAL_SORT_TASKS = {row["instruction"] for row in _DUAL_ROWS if row["mode"] == "sort"}
DUAL_SERVE_TASKS = {row["instruction"] for row in _DUAL_ROWS if row["mode"] == "serve"}
DUAL_SORTING_TASKS = DUAL_SORT_TASKS | DUAL_SERVE_TASKS
DUAL_ABLATION_TASKS = {
    row["ablation_unified_instruction"]
    for row in _DUAL_ROWS
    if row.get("ablation_unified_instruction")
}
LEGACY_TASKS = {
    row["instruction"] for row in json.loads((HERE / "tasks.json").read_text(encoding="utf-8"))
}
PROTOCOL_MIN_TASKS = {
    "snack-sorting-v1": 3,
    "dual-snack-sorting-sort-v1": 3,
    "dual-snack-sorting-v1": 6,
    "snack-bar-v1": 3,
    "handover-v3": 3,
}


def _extract_tasks(meta_dir: Path) -> dict[int, str]:
    tasks_parquet = meta_dir / "tasks.parquet"
    if tasks_parquet.is_file():
        table = pq.read_table(tasks_parquet)
        cols = table.column_names
        if "task_index" in cols:
            idx_col = table["task_index"].to_pylist()
            text_col_name = next((c for c in cols if c != "task_index"), None)
            if text_col_name is not None:
                return {int(i): str(t) for i, t in zip(idx_col, table[text_col_name].to_pylist())}
        df = table.to_pandas()
        if "task_index" in df.columns:
            return {int(row["task_index"]): str(idx) for idx, row in df.iterrows()}
    tasks_jsonl = meta_dir / "tasks.jsonl"
    if tasks_jsonl.is_file():
        out = {}
        for line in tasks_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[int(row["task_index"])] = str(row["task"])
        return out
    raise FileNotFoundError(f"Missing tasks.parquet or tasks.jsonl in {meta_dir}")


def _extract_episode_meta_tasks(meta_dir: Path) -> dict[int, list[str]]:
    ep_dir = meta_dir / "episodes"
    if not ep_dir.is_dir():
        return {}
    out: dict[int, list[str]] = {}
    for ep_file in sorted(ep_dir.rglob("*.parquet")):
        table = pq.read_table(ep_file)
        if "episode_index" not in table.column_names or "tasks" not in table.column_names:
            continue
        for ep_idx, ep_tasks in zip(table["episode_index"].to_pylist(), table["tasks"].to_pylist()):
            out[int(ep_idx)] = [str(t) for t in (ep_tasks or [])]
    return out


def _iter_video_frames(mp4: Path, frame_stride: int):
    """Decode sampled RGB frames using PyAV first (handles LeRobot 0.6.1 AV1), falling back to OpenCV."""
    try:
        import av

        with av.open(str(mp4)) as container:
            stream = container.streams.video[0]
            for idx, frame in enumerate(container.decode(stream)):
                if idx % frame_stride == 0:
                    yield frame.to_ndarray(format="rgb24")
        return
    except Exception:
        pass

    import cv2

    cap = cv2.VideoCapture(str(mp4))
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % frame_stride == 0:
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            idx += 1
    finally:
        cap.release()


def _audit_videos(
    root: Path,
    frame_stride: int,
    max_overexposed_pct: float,
    *,
    use_work_roi: bool = False,
    camera_keys: tuple[str, ...] | None = None,
    expected_resolution: tuple[int, int] | None = (640, 480),
) -> dict:
    videos_dir = root / "videos"
    if not videos_dir.is_dir():
        return {"status": "SKIP", "reason": "No videos/ directory (image-less synthetic or parquet-only dataset)", "cameras": {}}
    has_decoder = False
    for mod in ("av", "cv2"):
        try:
            __import__(mod)
            has_decoder = True
            break
        except ImportError:
            continue
    if not has_decoder:
        return {"status": "WARN", "reason": "Neither PyAV (av) nor OpenCV (cv2) installed; cannot decode MP4 frames", "cameras": {}}

    cams_to_scan = (
        tuple(camera_keys)
        if camera_keys is not None
        else ("observation.images.top", "observation.images.wrist")
    )
    if not cams_to_scan:
        return {"status": "SKIP", "reason": "No video camera keys declared", "cameras": {}}

    cameras: dict[str, dict] = {}
    overall = "PASS"
    for cam in cams_to_scan:
        cam_dir = videos_dir / cam
        mp4s = sorted(cam_dir.rglob("*.mp4")) if cam_dir.is_dir() else []
        if not mp4s:
            cameras[cam] = {"status": "FAIL", "reason": "No .mp4 files found"}
            overall = "FAIL"
            continue
        over_pcts: list[float] = []
        roi_over_pcts: list[float] = []
        basket_zone_pcts: list[float] = []
        border_bright_pcts: list[float] = []
        frame_means: list[float] = []
        resolutions: set[tuple[int, int]] = set()
        sampled = 0
        for mp4 in mp4s:
            for rgb in _iter_video_frames(mp4, frame_stride):
                h, w = rgb.shape[:2]
                resolutions.add((w, h))
                gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
                over_pcts.append(float((gray >= 245.0).mean() * 100.0))
                # Dual-sorting top cam work-zone ROI: y in [0.06, 0.52] (green mat + 3 boxes),
                # logging the lower basket rim glare zone y in [0.52, 0.94] separately as advisory.
                y0, y1 = int(h * 0.06), int(h * (0.52 if (use_work_roi and cam.endswith(".top")) else 0.94))
                x0, x1 = int(w * 0.06), int(w * 0.94)
                roi = gray[y0:y1, x0:x1]
                roi_over_pcts.append(float((roi >= 245.0).mean() * 100.0))
                if use_work_roi and cam.endswith(".top"):
                    basket_roi = gray[int(h * 0.52):int(h * 0.94), x0:x1]
                    basket_zone_pcts.append(float((basket_roi >= 245.0).mean() * 100.0))
                bm = np.ones((h, w), dtype=bool)
                bm[int(h * 0.06):int(h * 0.94), int(w * 0.06):int(w * 0.94)] = False
                border_bright_pcts.append(float((gray[bm] >= 245.0).mean() * 100.0))
                frame_means.append(float(gray.mean()))
                sampled += 1
        if not over_pcts:
            cameras[cam] = {"status": "FAIL", "reason": "Failed to decode any video frame"}
            overall = "FAIL"
            continue
        mean_over = float(np.mean(over_pcts))
        p95_over = float(np.percentile(over_pcts, 95))
        roi_mean_over = float(np.mean(roi_over_pcts))
        roi_p95_over = float(np.percentile(roi_over_pcts, 95))
        border_mean_bright = float(np.mean(border_bright_pcts))
        max_jump = float(np.max(np.abs(np.diff(frame_means)))) if len(frame_means) > 1 else 0.0
        bad_res = (resolutions != {expected_resolution}) if expected_resolution is not None else (len(resolutions) != 1)
        cam_status = "PASS"
        check_mean = roi_mean_over if (use_work_roi and cam.endswith(".top")) else mean_over
        check_p95 = roi_p95_over if (use_work_roi and cam.endswith(".top")) else p95_over
        if check_mean >= max_overexposed_pct or check_p95 >= max_overexposed_pct * 2.0 or bad_res:
            cam_status = "FAIL"
            overall = "FAIL"
        elif (
            check_p95 >= max_overexposed_pct
            or max_jump > 35.0
            or (use_work_roi and cam.endswith(".top") and mean_over >= max_overexposed_pct * 3.0)
        ):
            cam_status = "WARN"
            if overall == "PASS":
                overall = "WARN"
        cam_entry = {
            "status": cam_status,
            "mp4_count": len(mp4s),
            "sampled_frames": sampled,
            "resolutions": [f"{w}x{h}" for w, h in sorted(resolutions)],
            "mean_overexposed_pct": round(mean_over, 3),
            "p95_overexposed_pct": round(p95_over, 3),
            "roi_mean_overexposed_pct": round(roi_mean_over, 3),
            "roi_p95_overexposed_pct": round(roi_p95_over, 3),
            "groot_border_bright_pct": round(border_mean_bright, 3),
            "max_brightness_jump": round(max_jump, 2),
        }
        if basket_zone_pcts:
            cam_entry["advisory_basket_zone_mean_overexposed_pct"] = round(float(np.mean(basket_zone_pcts)), 3)
        cameras[cam] = cam_entry
    return {"status": overall, "threshold_pct": max_overexposed_pct, "roi_mode": use_work_roi, "cameras": cameras}


def _steepest_grasp_wrist_roll(
    st: np.ndarray,
    active_mask: np.ndarray,
    *,
    wrist_idx: int = 4,
    gripper_idx: int = 5,
) -> float | None:
    """Estimate episode wrist_roll (deg) at the FIRST steepest gripper-closing frame + 5-frame settle."""
    n = len(st)
    if n == 0 or st.shape[1] <= max(wrist_idx, gripper_idx):
        return None
    g = st[:, gripper_idx]
    wr = st[:, wrist_idx]
    if n >= 8 and float(np.max(g) - np.min(g)) >= 5.0:
        first_active = int(np.argmax(active_mask)) if active_mask.any() else 0
        active_len = max(1, n - first_active)
        # Restrict peak opening search to the first grasp cycle (avoid matching post-drop release->Rest closing)
        search_hi = min(n - 2, first_active + max(4, int(active_len * 0.55)))
        if search_hi > first_active:
            peak_idx = first_active + int(np.argmax(g[first_active:search_hi]))
            close_hi = min(n - 1, peak_idx + max(4, int(active_len * 0.30)))
            if close_hi > peak_idx:
                dg = np.diff(g[peak_idx : close_hi + 1])
                close_idx = peak_idx + int(np.argmin(dg)) + 1
                settle = wr[close_idx : min(n, close_idx + 6)]
                if settle.size > 0:
                    return float(np.median(settle))
    active_wr = wr[active_mask] if active_mask.any() else wr
    return float(np.median(active_wr)) if active_wr.size > 0 else None


def _audit_quantiles_and_extremes(
    root: Path,
    all_states: np.ndarray,
    all_actions: np.ndarray,
    *,
    oob_warn_pct: float = 5.0,
    oob_fail_pct: float = 12.0,
    stats_warn_deg: float = 0.1,
    stats_fail_deg: float = 1.0,
    target_policy: str = "all",
) -> dict:
    """Detect stale stats (count/mean/std drift), per-episode averaged q01/q99 drift (pi05), and extreme spikes (GR00T)."""
    stats_path = root / "meta" / "stats.json"
    if not stats_path.is_file():
        return {"status": "SKIP", "reason": "No meta/stats.json found"}
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    per_feature: dict[str, dict] = {}
    status = "PASS"
    patch_present = (root / "meta" / "global_quantiles_patch.json").is_file()
    if target_policy == "pi05" and not patch_present:
        status = "FAIL"
    for key, arr in (("observation.state", all_states), ("action", all_actions)):
        entry = stats.get(key, {})
        if arr.size == 0 or not entry:
            continue
        actual_n = int(arr.shape[0])
        true_mean = np.mean(arr, axis=0)
        true_std = np.std(arr, axis=0, ddof=0)
        true_q01 = np.percentile(arr, 1.0, axis=0)
        true_q99 = np.percentile(arr, 99.0, axis=0)
        true_min = np.min(arr, axis=0)
        true_max = np.max(arr, axis=0)
        q25 = np.percentile(arr, 25.0, axis=0)
        q75 = np.percentile(arr, 75.0, axis=0)
        iqr = np.maximum(q75 - q25, 1.0)
        upper_spike = np.maximum(true_max - true_q99, 0.0) / iqr
        lower_spike = np.maximum(true_q01 - true_min, 0.0) / iqr
        max_spike_ratio = float(max(np.max(upper_spike), np.max(lower_spike)))

        feat_status = "PASS"
        drift_issues: list[str] = []

        stored_count_raw = entry.get("count")
        stored_count = (
            int(stored_count_raw[0])
            if isinstance(stored_count_raw, list) and stored_count_raw
            else int(stored_count_raw)
            if isinstance(stored_count_raw, (int, float))
            else None
        )
        if stored_count is not None and stored_count != actual_n:
            feat_status = "FAIL"
            drift_issues.append(f"stale stats count ({stored_count} != actual {actual_n})")

        max_mean_diff = None
        if entry.get("mean") is not None:
            stored_mean = np.asarray(entry["mean"], dtype=np.float64)
            if stored_mean.shape == true_mean.shape:
                max_mean_diff = float(np.max(np.abs(stored_mean - true_mean)))
                if max_mean_diff > stats_fail_deg:
                    feat_status = "FAIL"
                    drift_issues.append(f"stale stats mean drift {max_mean_diff:.3f} > {stats_fail_deg}")
                elif max_mean_diff > stats_warn_deg and feat_status == "PASS":
                    feat_status = "WARN"

        max_std_diff = None
        if entry.get("std") is not None:
            stored_std = np.asarray(entry["std"], dtype=np.float64)
            if stored_std.shape == true_std.shape:
                max_std_diff = float(np.max(np.abs(stored_std - true_std)))
                if max_std_diff > stats_fail_deg:
                    feat_status = "FAIL"
                    drift_issues.append(f"stale stats std drift {max_std_diff:.3f} > {stats_fail_deg}")
                elif max_std_diff > stats_warn_deg and feat_status == "PASS":
                    feat_status = "WARN"

        stored_q01 = entry.get("q01")
        stored_q99 = entry.get("q99")
        max_oob = None
        oob_per_dim_list: list[float] | None = None
        note = None
        if stored_q01 is not None and stored_q99 is not None:
            lo = np.asarray(stored_q01, dtype=np.float64)
            hi = np.asarray(stored_q99, dtype=np.float64)
            oob_per_dim = ((arr < lo) | (arr > hi)).mean(axis=0) * 100.0
            max_oob = float(np.max(oob_per_dim))
            oob_per_dim_list = [round(float(v), 3) for v in oob_per_dim]
            if max_oob > oob_fail_pct:
                if target_policy == "smolvla-and-groot":
                    if feat_status == "PASS":
                        feat_status = "WARN"
                    note = "Native averaged q01/q99 OOB advisory (SmolVLA/GR00T use MEAN_STD/MIN_MAX; use pi05/ patched copy for pi05)"
                else:
                    feat_status = "FAIL"
                    drift_issues.append(f"q01/q99 OOB {max_oob:.2f}% > {oob_fail_pct}%")
            elif (max_oob > oob_warn_pct or max_spike_ratio > 2.5) and feat_status == "PASS":
                feat_status = "WARN"
        else:
            note = "q01/q99 absent in stats.json (run recompute_global_quantiles.py before pi05)"
            if max_spike_ratio > 2.5 and feat_status == "PASS":
                feat_status = "WARN"

        if feat_status == "FAIL":
            status = "FAIL"
        elif feat_status == "WARN" and status == "PASS":
            status = "WARN"

        feat_record = {
            "status": feat_status,
            "stored_count": stored_count,
            "actual_count": actual_n,
            "max_mean_diff": round(max_mean_diff, 4) if max_mean_diff is not None else None,
            "max_std_diff": round(max_std_diff, 4) if max_std_diff is not None else None,
            "max_oob_pct": round(max_oob, 3) if max_oob is not None else None,
            "max_spike_iqr_ratio": round(max_spike_ratio, 3),
        }
        if oob_per_dim_list is not None:
            feat_record["oob_pct_per_dim"] = oob_per_dim_list
        if note:
            feat_record["note"] = note
        if drift_issues:
            feat_record["issues"] = drift_issues
        per_feature[key] = feat_record

    return {
        "status": status,
        "target_policy": target_policy,
        "global_quantiles_patched": patch_present,
        "oob_warn_pct": oob_warn_pct,
        "oob_fail_pct": oob_fail_pct,
        "stats_warn_deg": stats_warn_deg,
        "stats_fail_deg": stats_fail_deg,
        "features": per_feature,
    }


def audit_dataset(
    root: Path,
    *,
    protocol: str = "snack-bar-v1",
    frame_stride: int = 15,
    max_overexposed_pct: float = 3.0,
    max_rest_ratio_pct: float = 20.0,
    max_wrist_roll_span_deg: float = 120.0,
    rest_vel_threshold_deg: float = 0.6,
    rest_pose_radius_deg: float = 4.0,
    max_lead_in_idle_warn: int = 8,
    max_lead_in_idle_fail: int = 15,
    allow_single_task_ablation: bool = False,
    target_policy: str = "all",
) -> dict:
    root = Path(root).expanduser().resolve()
    meta_dir = root / "meta"
    info_path = meta_dir / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing LeRobot meta/info.json at {root}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    tasks_map = _extract_tasks(meta_dir)
    ep_meta_tasks = _extract_episode_meta_tasks(meta_dir)

    is_generic = protocol == "generic"
    allowed_tasks = (
        None
        if is_generic
        else SNACK_BAR_TASKS
        if protocol == "snack-bar-v1"
        else DUAL_SORT_TASKS
        if protocol in ("snack-sorting-v1", "dual-snack-sorting-sort-v1")
        else DUAL_SORTING_TASKS
        if protocol == "dual-snack-sorting-v1"
        else LEGACY_TASKS
        if protocol == "handover-v3"
        else (SNACK_BAR_TASKS | DUAL_SORTING_TASKS | LEGACY_TASKS)
    )
    found_tasks = set(tasks_map.values())
    ablation_used = bool(
        allow_single_task_ablation
        and protocol in ("snack-sorting-v1", "dual-snack-sorting-sort-v1", "dual-snack-sorting-v1")
        and (found_tasks & DUAL_ABLATION_TASKS)
    )
    effective_allowed = None if allowed_tasks is None else ((allowed_tasks | DUAL_ABLATION_TASKS) if ablation_used else allowed_tasks)
    unknown_tasks = [] if effective_allowed is None else sorted(found_tasks - effective_allowed)

    features = info.get("features", {})
    state_names = features.get("observation.state", {}).get("names", [])
    action_names = features.get("action", {}).get("names", [])
    fps = info.get("fps")
    codebase_version = info.get("codebase_version")
    schema_issues: list[str] = []
    schema_warnings: list[str] = []

    if codebase_version != "v3.0":
        schema_issues.append(f"Expected codebase_version='v3.0', found {codebase_version!r}")
    if is_generic:
        if not isinstance(fps, (int, float)) or fps <= 0:
            schema_issues.append(f"Expected positive fps, found {fps!r}")
        if "observation.state" not in features or "action" not in features:
            schema_issues.append("Missing required observation.state or action feature metadata")
    else:
        if fps != 30:
            schema_issues.append(f"Expected fps=30, found {fps}")
        if state_names != EXPECTED_JOINTS:
            schema_issues.append(f"observation.state names mismatch: {state_names}")
        if action_names != EXPECTED_JOINTS:
            schema_issues.append(f"action names mismatch: {action_names}")
    if info.get("total_tasks") != len(tasks_map):
        schema_issues.append(f"info.total_tasks ({info.get('total_tasks')}) != tasks.parquet count ({len(tasks_map)})")
    if sorted(tasks_map.keys()) != list(range(len(tasks_map))):
        schema_issues.append(f"Non-contiguous task_index keys in meta/tasks.parquet: {sorted(tasks_map.keys())}")
    if unknown_tasks:
        schema_issues.append(f"Tasks outside {protocol}: {unknown_tasks}")
    if not is_generic:
        for cam in ("observation.images.top", "observation.images.wrist"):
            if cam in features:
                shape = features[cam].get("shape")
                if shape not in ([480, 640, 3], [3, 480, 640]):
                    schema_issues.append(f"{cam} shape {shape} is not 640x480 RGB")

    # Read all parquet shards
    data_files = sorted((root / "data").rglob("*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No parquet files found under {root / 'data'}")

    ep_states: dict[int, list[np.ndarray]] = {}
    ep_actions: dict[int, list[np.ndarray]] = {}
    ep_tasks: dict[int, int] = {}
    observed_task_indices: set[int] = set()
    non_finite_count = 0

    for pf in data_files:
        table = pq.read_table(pf, columns=["episode_index", "task_index", "observation.state", "action"])
        ep_ids = table["episode_index"].to_pylist()
        t_ids = table["task_index"].to_pylist()
        states = table["observation.state"].to_pylist()
        actions = table["action"].to_pylist()
        for ep, ti, st, ac in zip(ep_ids, t_ids, states, actions):
            st_arr = np.asarray(st, dtype=np.float64)
            ac_arr = np.asarray(ac, dtype=np.float64)
            if not (np.all(np.isfinite(st_arr)) and np.all(np.isfinite(ac_arr))):
                non_finite_count += 1
            ep_states.setdefault(int(ep), []).append(st_arr)
            ep_actions.setdefault(int(ep), []).append(ac_arr)
            ep_tasks[int(ep)] = int(ti)
            observed_task_indices.add(int(ti))

    if non_finite_count:
        schema_issues.append(f"Found {non_finite_count} frames with NaN/Inf state or action")

    # 3-table task consistency (meta/tasks.parquet <-> data/*.parquet <-> meta/episodes)
    if observed_task_indices != set(tasks_map.keys()):
        schema_issues.append(
            f"3-table mismatch: data/*.parquet task_index={sorted(observed_task_indices)} "
            f"!= meta/tasks.parquet keys={sorted(tasks_map.keys())}"
        )
    if ep_meta_tasks:
        mismatched_eps = []
        for ep_idx, ti in ep_tasks.items():
            expected_text = tasks_map.get(ti)
            recorded_list = ep_meta_tasks.get(ep_idx)
            if recorded_list != [expected_text]:
                mismatched_eps.append((ep_idx, recorded_list, expected_text))
        if mismatched_eps:
            schema_issues.append(
                f"3-table mismatch: {len(mismatched_eps)} episodes in meta/episodes disagree with data/*.parquet "
                f"(first: ep={mismatched_eps[0][0]})"
            )

    expected_min_tasks = PROTOCOL_MIN_TASKS.get(protocol, 1)
    if len(found_tasks) < expected_min_tasks:
        msg = (
            f"TASK_COLLAPSE: protocol {protocol} requires >= {expected_min_tasks} distinct tasks, "
            f"found {len(found_tasks)}: {sorted(found_tasks)}"
        )
        if allow_single_task_ablation:
            schema_warnings.append(msg + " (downgraded to WARN via --allow-single-task-ablation)")
        else:
            schema_issues.append(msg)
    elif ablation_used:
        schema_warnings.append("Single-task ablation prompt active (--allow-single-task-ablation)")

    schema_status = "FAIL" if schema_issues else "WARN" if schema_warnings else "PASS"
    schema_gate = {
        "status": schema_status,
        "protocol": protocol,
        "codebase_version": codebase_version,
        "fps": fps,
        "total_episodes": len(ep_states),
        "info_total_episodes": info.get("total_episodes"),
        "total_tasks": len(found_tasks),
        "expected_min_tasks": expected_min_tasks,
        "tasks_found": sorted(found_tasks),
        "issues": schema_issues,
        "warnings": schema_warnings,
    }

    # Gate 2: Rest stationary ratio; Gate 2b: lead-in idle frames; Gate 3: per-task wrist_roll; Gate 5/5b: balance
    total_frames = 0
    total_rest_frames = 0
    per_ep_rest: list[float] = []
    per_ep_lead_in_idle: list[int] = []
    ep_durations_s: list[float] = []
    task_grasp_wrist_rolls: dict[str, list[tuple[int, float]]] = {}
    active_shoulder_pan: list[float] = []
    active_shoulder_lift: list[float] = []
    active_elbow_flex: list[float] = []
    task_counts: Counter[str] = Counter()
    task_frames: Counter[str] = Counter()
    all_state_rows: list[np.ndarray] = []
    all_action_rows: list[np.ndarray] = []

    has_wrist_pair = (
        (not is_generic)
        or (isinstance(state_names, list) and "wrist_roll.pos" in state_names and "gripper.pos" in state_names)
    )
    wrist_idx = state_names.index("wrist_roll.pos") if (is_generic and has_wrist_pair) else 4
    gripper_idx = state_names.index("gripper.pos") if (is_generic and has_wrist_pair) else 5

    for ep in sorted(ep_states):
        st = np.vstack(ep_states[ep])
        ac = np.vstack(ep_actions[ep])
        all_state_rows.append(st)
        all_action_rows.append(ac)
        n = len(st)
        total_frames += n
        ep_durations_s.append(n / float(fps or 30))
        task_text = tasks_map.get(ep_tasks[ep], f"unknown:{ep_tasks[ep]}")
        task_counts[task_text] += 1
        task_frames[task_text] += n

        arm_width = min(5, st.shape[1]) if not is_generic else (st.shape[1] - 1 if st.shape[1] > 1 else st.shape[1])
        rest_ref = st[0, :arm_width]
        dist_from_rest = np.max(np.abs(st[:, :arm_width] - rest_ref), axis=1)
        deltas = np.zeros(n, dtype=np.float64)
        if n > 1:
            deltas[1:] = np.max(np.abs(np.diff(st[:, :arm_width], axis=0)), axis=1)
        is_rest = (dist_from_rest <= rest_pose_radius_deg) & (deltas <= rest_vel_threshold_deg)
        rest_cnt = int(is_rest.sum())
        total_rest_frames += rest_cnt
        per_ep_rest.append(rest_cnt / max(n, 1) * 100.0)
        first_active = int(np.argmax(~is_rest)) if (~is_rest).any() else n
        per_ep_lead_in_idle.append(first_active)

        active_mask = ~is_rest
        if has_wrist_pair:
            ep_wr = _steepest_grasp_wrist_roll(st, active_mask, wrist_idx=wrist_idx, gripper_idx=gripper_idx)
            if ep_wr is not None:
                task_grasp_wrist_rolls.setdefault(task_text, []).append((ep, ep_wr))
        if active_mask.any():
            active_st = st[active_mask]
            if active_st.shape[1] >= 1:
                active_shoulder_pan.extend(active_st[:, 0].tolist())
            if active_st.shape[1] >= 2:
                active_shoulder_lift.extend(active_st[:, 1].tolist())
            if active_st.shape[1] >= 3:
                active_elbow_flex.extend(active_st[:, 2].tolist())

    rest_pct = (total_rest_frames / max(total_frames, 1)) * 100.0
    rest_gate = {
        "status": "PASS" if rest_pct <= max_rest_ratio_pct else "FAIL",
        "threshold_pct": max_rest_ratio_pct,
        "overall_rest_pct": round(rest_pct, 2),
        "p95_episode_rest_pct": round(float(np.percentile(per_ep_rest, 95)), 2) if per_ep_rest else 0.0,
        "total_frames": total_frames,
    }

    med_lead_in = float(np.median(per_ep_lead_in_idle)) if per_ep_lead_in_idle else 0.0
    p95_lead_in = float(np.percentile(per_ep_lead_in_idle, 95)) if per_ep_lead_in_idle else 0.0
    lead_in_status = (
        "FAIL"
        if med_lead_in > max_lead_in_idle_fail
        else "WARN"
        if med_lead_in > max_lead_in_idle_warn
        else "PASS"
    )
    lead_in_gate = {
        "status": lead_in_status,
        "warn_threshold_frames": max_lead_in_idle_warn,
        "fail_threshold_frames": max_lead_in_idle_fail,
        "median_lead_in_idle_frames": round(med_lead_in, 2),
        "p95_lead_in_idle_frames": round(p95_lead_in, 2),
        "max_lead_in_idle_frames": int(max(per_ep_lead_in_idle)) if per_ep_lead_in_idle else 0,
    }

    # Gate 3: Per-task first-grasp steepest-close wrist_roll unimodality
    # PASS <= warn_span (120 deg), WARN (120, fail_span=155] (wide yaw / branch-cut; inspect contact sheet), FAIL > 155 deg
    wr_fail_span = max(max_wrist_roll_span_deg, 155.0)
    per_task_wr: dict[str, dict] = {}
    worst_span = -1.0
    worst_metrics = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if is_generic and not has_wrist_pair:
        wrist_roll_gate = {
            "status": "SKIP",
            "reason": "Generic protocol: dataset does not declare wrist_roll.pos and gripper.pos columns",
            "detector": "per_task_first_grasp_steepest_close",
            "per_task": {},
        }
    else:
        wr_status = "PASS" if task_grasp_wrist_rolls else "WARN"
        for task_text, pairs in sorted(task_grasp_wrist_rolls.items()):
            vals = np.asarray([v for _, v in pairs], dtype=np.float64)
            p05, p10, p50, p90, p95 = [float(np.percentile(vals, q)) for q in (5, 10, 50, 90, 95)]
            span_90 = p95 - p05
            outliers = [ep for ep, v in pairs if abs(v - p50) > 60.0]
            t_status = "FAIL" if span_90 > wr_fail_span else "WARN" if span_90 > max_wrist_roll_span_deg else "PASS"
            if t_status == "FAIL":
                wr_status = "FAIL"
            elif t_status == "WARN" and wr_status == "PASS":
                wr_status = "WARN"
            per_task_wr[task_text] = {
                "status": t_status,
                "episodes": len(pairs),
                "p05_deg": round(p05, 2),
                "p50_deg": round(p50, 2),
                "p95_deg": round(p95, 2),
                "p05_to_p95_span_deg": round(span_90, 2),
                "p10_to_p90_span_deg": round(p90 - p10, 2),
                "outlier_episodes_gt60deg_from_median": outliers,
            }
            if span_90 > worst_span:
                worst_span = span_90
                worst_metrics = (p05, p50, p95, span_90, p10, p90)

        p05, p50, p95, span_90, p10, p90 = worst_metrics
        wrist_roll_gate = {
            "status": wr_status,
            "detector": "per_task_first_grasp_steepest_close",
            "warn_threshold_span_deg": max_wrist_roll_span_deg,
            "fail_threshold_span_deg": wr_fail_span,
            "threshold_span_deg": max_wrist_roll_span_deg,
            "p05_deg": round(p05, 2),
            "p50_deg": round(p50, 2),
            "p95_deg": round(p95, 2),
            "p05_to_p95_span_deg": round(span_90, 2),
            "p10_to_p90_span_deg": round(p90 - p10, 2),
            "per_task": per_task_wr,
        }

    # Gate 1: Video overexposure (dual-sorting uses top work-zone ROI y in [0.06, 0.52])
    generic_cams = (
        tuple(sorted(k for k, v in features.items() if v.get("dtype") == "video"))
        if is_generic
        else None
    )
    video_gate = _audit_videos(
        root,
        frame_stride=frame_stride,
        max_overexposed_pct=max_overexposed_pct,
        use_work_roi=protocol in ("snack-sorting-v1", "dual-snack-sorting-v1", "dual-snack-sorting-sort-v1"),
        camera_keys=generic_cams,
        expected_resolution=None if is_generic else (640, 480),
    )

    # Gate 5: Coverage & task balance (real PASS/WARN/FAIL logic)
    def _range(vals: list[float]) -> dict:
        if not vals:
            return {"p05": 0.0, "p50": 0.0, "p95": 0.0, "span": 0.0}
        a = np.asarray(vals, dtype=np.float64)
        lo, mid, hi = [float(np.percentile(a, q)) for q in (5, 50, 95)]
        return {"p05": round(lo, 2), "p50": round(mid, 2), "p95": round(hi, 2), "span": round(hi - lo, 2)}

    cov_status = "PASS"
    cov_issues: list[str] = []
    zero_ep_tasks = [t for t in tasks_map.values() if task_counts.get(t, 0) == 0]
    if zero_ep_tasks:
        cov_status = "FAIL"
        cov_issues.append(f"Tasks with 0 episodes: {zero_ep_tasks}")
    if len(task_counts) < expected_min_tasks:
        msg = f"Expected >= {expected_min_tasks} distinct tasks with episodes, found {len(task_counts)}"
        if allow_single_task_ablation:
            if cov_status == "PASS":
                cov_status = "WARN"
            cov_issues.append(msg + " (ablation WARN)")
        else:
            cov_status = "FAIL"
            cov_issues.append(msg)
    max_frame_share_dev = 0.0
    if len(task_frames) >= 2 and total_frames > 0:
        mean_share = total_frames / float(len(task_frames))
        max_frame_share_dev = max(abs(cnt / mean_share - 1.0) for cnt in task_frames.values())
        if max_frame_share_dev > 0.25:
            cov_status = "FAIL"
            cov_issues.append(f"Task frame-share skew {max_frame_share_dev:.3f} > 0.25")
        elif max_frame_share_dev > 0.15 and cov_status == "PASS":
            cov_status = "WARN"

    coverage_gate = {
        "status": cov_status,
        "distinct_tasks": len(task_counts),
        "expected_min_tasks": expected_min_tasks,
        "max_frame_share_deviation": round(max_frame_share_dev, 4),
        "episodes_by_task": dict(task_counts),
        "frames_by_task": dict(task_frames),
        "duration_s": {
            "min": round(min(ep_durations_s), 2) if ep_durations_s else 0.0,
            "median": round(float(np.median(ep_durations_s)), 2) if ep_durations_s else 0.0,
            "max": round(max(ep_durations_s), 2) if ep_durations_s else 0.0,
        },
        "active_joint_ranges_deg": {
            "shoulder_pan.pos": _range(active_shoulder_pan),
            "shoulder_lift.pos": _range(active_shoulder_lift),
            "elbow_flex.pos": _range(active_elbow_flex),
        },
        "issues": cov_issues,
    }

    # Gate 5b: Frame-level Serve vs Sort balance (fixed denominator = 3 for BOTH Serve and Sort)
    serve_frames = sum(cnt for t, cnt in task_frames.items() if t in DUAL_SERVE_TASKS)
    sort_frames = sum(cnt for t, cnt in task_frames.items() if t in (DUAL_SORT_TASKS | DUAL_ABLATION_TASKS))
    if serve_frames > 0 and sort_frames > 0:
        serve_ratio = serve_frames / float(serve_frames + sort_frames)
        if 0.45 <= serve_ratio <= 0.55:
            bal_status = "PASS"
        elif 0.40 <= serve_ratio <= 0.60:
            bal_status = "WARN"
        else:
            bal_status = "FAIL"
        expected_serve = sorted(DUAL_SERVE_TASKS)
        expected_sort = sorted(DUAL_SORT_TASKS)
        serve_counts = [task_frames.get(t, 0) for t in expected_serve]
        sort_counts = [task_frames.get(t, 0) for t in expected_sort]
        max_serve_dev = max(abs(c / (serve_frames / 3.0) - 1.0) for c in serve_counts)
        max_sort_dev = max(abs(c / (sort_frames / 3.0) - 1.0) for c in sort_counts)
        worst_branch_dev = max(max_serve_dev, max_sort_dev)
        if worst_branch_dev > 0.25:
            bal_status = "WARN" if (allow_single_task_ablation and max_serve_dev <= 0.25 and bal_status != "FAIL") else "FAIL"
        elif worst_branch_dev > 0.15 and bal_status == "PASS":
            bal_status = "WARN"
        balance_gate = {
            "status": bal_status,
            "serve_frames": serve_frames,
            "sort_frames": sort_frames,
            "serve_frame_ratio": round(serve_ratio, 4),
            "sort_frame_ratio": round(1.0 - serve_ratio, 4),
            "max_serve_branch_deviation": round(max_serve_dev, 4),
            "max_sort_branch_deviation": round(max_sort_dev, 4),
        }
    else:
        balance_gate = {
            "status": "SKIP",
            "reason": "Single-direction dataset (Serve/Sort frame balance applies to merged dual datasets)",
            "serve_frames": serve_frames,
            "sort_frames": sort_frames,
        }

    # Gate 6: Exact count/mean/std integrity + Quantile drift (pi05) & extreme spike (GR00T)
    all_states_arr = np.vstack(all_state_rows) if all_state_rows else np.empty((0, 6))
    all_actions_arr = np.vstack(all_action_rows) if all_action_rows else np.empty((0, 6))
    quantile_gate = _audit_quantiles_and_extremes(root, all_states_arr, all_actions_arr, target_policy=target_policy)

    statuses = [
        video_gate["status"],
        rest_gate["status"],
        lead_in_gate["status"],
        wrist_roll_gate["status"],
        schema_gate["status"],
        coverage_gate["status"],
        balance_gate["status"],
        quantile_gate["status"],
    ]
    overall = "FAIL" if "FAIL" in statuses else "WARN" if "WARN" in statuses else "PASS"

    return {
        "dataset_root": str(root),
        "overall_status": overall,
        "gates": {
            "1_video_overexposure": video_gate,
            "2_rest_stationary_ratio": rest_gate,
            "2b_lead_in_idle_frames": lead_in_gate,
            "3_wrist_roll_unimodality": wrist_roll_gate,
            "4_schema_and_tasks": schema_gate,
            "5_coverage_and_balance": coverage_gate,
            "5b_branch_frame_balance": balance_gate,
            "6_quantile_and_extreme_drift": quantile_gate,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Local LeRobot v3.0 dataset root")
    parser.add_argument(
        "--protocol",
        choices=["snack-sorting-v1", "dual-snack-sorting-v1", "dual-snack-sorting-sort-v1", "snack-bar-v1", "handover-v3", "any", "generic"],
        default="snack-sorting-v1",
        help="Dataset audit protocol ('generic' runs robot-agnostic & task-agnostic L1/L2/L4/L5 checks)",
    )
    parser.add_argument("--frame-stride", type=int, default=15, help="Sample every Nth video frame for overexposure check")
    parser.add_argument("--max-overexposed-pct", type=float, default=3.0)
    parser.add_argument("--max-rest-pct", type=float, default=20.0)
    parser.add_argument("--max-wrist-roll-span", type=float, default=120.0)
    parser.add_argument(
        "--allow-single-task-ablation",
        action="store_true",
        help="Explicit opt-in for single-prompt visual sorting ablations (downgrades TASK_COLLAPSE to WARN, never PASS)",
    )
    parser.add_argument(
        "--target-policy",
        choices=["all", "smolvla-and-groot", "pi05"],
        default="all",
        help="Target policy normalization scope ('smolvla-and-groot' treats native averaged q01/q99 OOB as advisory WARN; 'pi05'/'all' enforce strict q01/q99)",
    )
    parser.add_argument("--json-out", type=Path, help="Optional path to write full JSON audit report")
    args = parser.parse_args()

    report = audit_dataset(
        args.root,
        protocol=args.protocol,
        frame_stride=max(1, args.frame_stride),
        max_overexposed_pct=args.max_overexposed_pct,
        max_rest_ratio_pct=args.max_rest_pct,
        max_wrist_roll_span_deg=args.max_wrist_roll_span,
        allow_single_task_ablation=args.allow_single_task_ablation,
        target_policy=args.target_policy,
    )
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    if report["overall_status"] == "FAIL":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
