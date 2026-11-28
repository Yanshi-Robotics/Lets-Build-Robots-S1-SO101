"""Losslessly relabel a single-branch LeRobotDataset v3.0 dataset's task instruction.

Because Dual Snack Sorting recordings store each snack branch (`sort_mahua`,
`sort_nangua`, `sort_guoren`, `serve_mahua`, `serve_nangua`, `serve_guoren`) in
its own isolated raw root (`total_tasks == 1`), you can switch between:
  - `en_explicit` (alias `explicit`, DEFAULT): distinct Scheme A English atomic
    instructions (snack + visual cue + box location)
  - `en_unified`  (alias `unified`, opt-in ablation only): single shared English
    sort prompt ("Put the snack on the mat into its matching box.")
  - `zh_explicit`: legacy Chinese explicit snack instructions
  - `zh_unified`:  legacy Chinese unified sort prompt (ablation only)
without touching any MP4 video frames or joint-trajectory Parquet payloads.

Safety circuit breakers refuse to run on merged multi-task datasets
(`total_tasks != 1`, non-zero `task_index`, or sibling `source-manifest.json` /
`episode-map.json`) so a multi-task export can never be collapsed to 1 task.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
DUAL_TASKS = {
    row["id"]: row
    for row in json.loads((HERE / "dual_snack_sorting_tasks.json").read_text(encoding="utf-8"))
}

MODE_ALIASES = {
    "explicit": "en_explicit",
    "unified": "en_unified",
}
VALID_MODES = ("en_explicit", "en_unified", "zh_explicit", "zh_unified", "explicit", "unified")


def target_instruction(branch_id: str, mode: str) -> str:
    if branch_id not in DUAL_TASKS:
        raise ValueError(f"Unknown dual-sorting branch {branch_id!r}; expected one of {sorted(DUAL_TASKS)}")
    canonical_mode = MODE_ALIASES.get(mode, mode)
    row = DUAL_TASKS[branch_id]
    if canonical_mode == "en_explicit":
        return row["instruction"]
    if canonical_mode == "en_unified":
        if "ablation_unified_instruction" not in row:
            raise ValueError(f"Branch {branch_id!r} does not define an ablation_unified_instruction")
        return row["ablation_unified_instruction"]
    if canonical_mode == "zh_explicit":
        return row.get("zh_explicit_instruction", row.get("zh_display", row["instruction"]))
    if canonical_mode == "zh_unified":
        if "zh_unified_instruction" not in row:
            raise ValueError(f"Branch {branch_id!r} does not define a zh_unified_instruction")
        return row["zh_unified_instruction"]
    raise ValueError(f"Unsupported relabel mode {mode!r}; use one of {VALID_MODES}")


def _assert_single_branch_v3(src_root: Path) -> tuple[dict, list[str]]:
    info_path = src_root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing LeRobot meta/info.json at {src_root}")
    if (src_root.parent / "source-manifest.json").is_file() or (src_root.parent / "episode-map.json").is_file():
        raise ValueError(
            f"Refusing to relabel inside a merged export directory ({src_root.parent}); "
            "relabel_single_branch only operates on isolated single-branch raw datasets"
        )
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v3.0":
        raise ValueError(f"Expected LeRobotDataset codebase_version 'v3.0', found {info.get('codebase_version')!r}")
    if info.get("total_tasks") != 1:
        raise ValueError(
            f"Refusing to relabel multi-task dataset (info.total_tasks={info.get('total_tasks')}); "
            "relabel_single_branch requires total_tasks == 1"
        )
    tasks_path = src_root / "meta" / "tasks.parquet"
    if not tasks_path.is_file():
        raise FileNotFoundError(f"Missing meta/tasks.parquet at {src_root}")
    old_tasks = [str(x) for x in pd.read_parquet(tasks_path).index]
    if len(old_tasks) != 1:
        raise ValueError(
            f"Refusing to relabel multi-task tasks.parquet (found {len(old_tasks)} tasks: {old_tasks}); "
            "relabel_single_branch requires exactly 1 task"
        )
    for data_file in sorted((src_root / "data").rglob("*.parquet")):
        table = pq.read_table(data_file, columns=["task_index"])
        unique_indices = set(table["task_index"].to_pylist())
        if not unique_indices.issubset({0}):
            raise ValueError(
                f"Multi-task data shard detected ({data_file.name} has task_index values {sorted(unique_indices)}); "
                "refusing to overwrite multi-task dataset with single task"
            )
    return info, old_tasks


def relabel_single_branch(
    src_root: Path,
    dst_root: Path | None,
    branch_id: str,
    mode: str,
    *,
    in_place: bool = False,
) -> dict:
    src_root = Path(src_root).expanduser().resolve()
    if in_place and dst_root is not None:
        raise ValueError("Specify either --out-root or --in-place, not both")
    if not in_place and dst_root is None:
        raise ValueError("Specify --out-root <dir> or pass --in-place explicitly")

    info, old_tasks = _assert_single_branch_v3(src_root)
    new_task = target_instruction(branch_id, mode)
    canonical_mode = MODE_ALIASES.get(mode, mode)

    if in_place:
        target_root = src_root
    else:
        target_root = Path(dst_root).expanduser().resolve()
        if target_root.exists():
            raise FileExistsError(f"Destination already exists; choose a fresh --out-root: {target_root}")
        shutil.copytree(src_root, target_root)

    # 1. Update meta/tasks.parquet (single task_index = 0)
    tasks_path = target_root / "meta" / "tasks.parquet"
    new_tasks_df = pd.DataFrame({"task_index": [0]}, index=pd.Index([new_task], name="task"))
    new_tasks_df.to_parquet(tasks_path)

    # 2. Update meta/episodes/**/*.parquet `tasks` column (zero edits to videos/ or data/*.parquet)
    ep_files = sorted((target_root / "meta" / "episodes").rglob("*.parquet"))
    updated_episodes = 0
    for ep_file in ep_files:
        table = pq.read_table(ep_file)
        if "tasks" in table.column_names:
            new_col = pa.array([[new_task] for _ in range(table.num_rows)], type=table.schema.field("tasks").type)
            idx = table.column_names.index("tasks")
            table = table.set_column(idx, "tasks", new_col)
            pq.write_table(table, ep_file)
            updated_episodes += table.num_rows

    # 3. Preserve data/**/*.parquet untouched (already verified all task_index == 0 above)
    # 4. Ensure meta/info.json total_tasks == 1 and codebase_version == v3.0
    info_path = target_root / "meta" / "info.json"
    info["total_tasks"] = 1
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    receipt = {
        "schema_version": 2,
        "codebase_version": info.get("codebase_version"),
        "relabeled_at": datetime.now(timezone.utc).isoformat(),
        "source_root": str(src_root),
        "target_root": str(target_root),
        "in_place": in_place,
        "branch": branch_id,
        "mode": canonical_mode,
        "previous_tasks": old_tasks,
        "new_task": new_task,
        "updated_episodes": updated_episodes,
        "data_parquet_modified": False,
        "videos_modified": False,
    }
    (target_root / "meta" / "relabel_receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Raw single-branch dataset root (total_tasks == 1)")
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--out-root", type=Path, help="Fresh output root for relabeled dataset copy")
    dest.add_argument("--in-place", action="store_true", help="Losslessly relabel meta/ in place (back up meta/ first)")
    parser.add_argument("--branch", choices=sorted(DUAL_TASKS), required=True)
    parser.add_argument("--mode", choices=VALID_MODES, default="en_explicit")
    args = parser.parse_args()
    receipt = relabel_single_branch(args.root, args.out_root, args.branch, args.mode, in_place=args.in_place)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
