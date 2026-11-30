# Dual Snack Sorting Dataset Collection & Pre-Training Audit (`dual-snack-sorting-v1`, `LeRobotDataset v3.0`)

Run the official LeRobot **`0.6.1`** CLI inside the repository-root `.venv`. All datasets produced by `lerobot==0.6.1` use **`LeRobotDataset v3.0`** (`meta/info.json` → `"codebase_version": "v3.0"`).

Under **`dual-snack-sorting-v1`** (Scheme A), System 1 VLA policies consume **6 distinct English atomic prompts** (one per snack × direction), while Chinese UI copy stays strictly in System 2 (menu/voice/3D HUD). Collapsing multiple snacks into one generic prompt (e.g. `"Put the snack back."`) sets language-action mutual information $I(L;A)=0$ and triggers single-task collapse; all scripts in this directory now enforce hard circuit breakers against it.

## 1. Six Distinct English Atomic Prompts (Scheme A)

Source of truth: [`dual_snack_sorting_tasks.json`](dual_snack_sorting_tasks.json).

| Branch | Snack | Exact System 1 English Prompt (`--dataset.single_task`) | Default `repo_id` | Target Box |
| :--- | :--- | :--- | :--- | :--- |
| **Sort** (Stage 1) | 小麻花 (`mahua`) | `Put the yellow twist snack into the right box.` | `local/sort_mahua` | Right (`right`) |
| **Sort** (Stage 1) | 南瓜仁酥 (`nangua`) | `Put the pumpkin seed crisp into the middle box.` | `local/sort_nangua` | Middle (`middle`) |
| **Sort** (Stage 1) | 夏威夷果仁酥 (`guoren`) | `Put the brown macadamia snack into the left box.` | `local/sort_guoren` | Left (`left`) |
| **Serve** (Stage 2) | 小麻花 (`mahua`) | `Pick up the yellow twist snack from the right box.` | `local/serve_mahua` | Right box → tray (`right`) |
| **Serve** (Stage 2) | 南瓜仁酥 (`nangua`) | `Pick up the pumpkin seed crisp from the middle box.` | `local/serve_nangua` | Middle box → tray (`middle`) |
| **Serve** (Stage 2) | 夏威夷果仁酥 (`guoren`) | `Pick up the brown macadamia snack from the left box.` | `local/serve_guoren` | Left box → tray (`left`) |

## 2. Four-Directory Physical Isolation (No Mixing!)

Every recording campaign root (e.g. `S1-SO101/M1-Dataset/vla/2026-11-27-dual-snack-sorting-v1/`) MUST strictly separate raw, intermediate, native merged, and $\pi_{0.5}$ quantile-patched assets:

```text
<campaign-root>/
├── original-dataset/     # Untouched raw recordings (sort_*, serve_*) — parquet & mp4 never overwritten
├── processing/           # Trimmed intermediate sets, merge declarations, audit JSONs & legacy records
├── smolvla-and-groot/    # Native LeRobotDataset v3.0 merged train/dev + episode-map.json + source-manifest.json
└── pi05/                 # Isolated copy derived via recompute_global_quantiles.py (exact global q01/q99 + patch receipt)
```

> **Never** overwrite `smolvla-and-groot/` in-place with $\pi_{0.5}$ quantile patches, and **never** use ambiguous milestone names (such as `gate1_sort`) as dataset directories.

## 3. Recording (`lerobot-record`, 30 episodes/branch, `30s` episode / `15s` reset)

Verify ports, IDs, calibration dirs, and `cameras.json` first (`30 FPS`, `640×480`, `use_degrees=true`, direct desk lamp OFF). Example for `sort_mahua` (repeat with the exact English prompt for `sort_nangua` and `sort_guoren`, plus `serve_*` in Stage 2):

```bash
lerobot-record \
  --robot.type=so101_follower --robot.port=YOUR_FOLLOWER_PORT --robot.id=YOUR_FOLLOWER_ID \
  --robot.calibration_dir=YOUR_FOLLOWER_CALIBRATION --robot.use_degrees=true --robot.cameras="$(cat cameras.json)" \
  --teleop.type=so101_leader --teleop.port=YOUR_LEADER_PORT --teleop.id=YOUR_LEADER_ID \
  --teleop.calibration_dir=YOUR_LEADER_CALIBRATION --teleop.use_degrees=true \
  --dataset.repo_id=local/sort_mahua --dataset.root="${DATA_ROOT:-datasets/vla/dual}/original-dataset/sort_mahua" \
  --dataset.single_task="Put the yellow twist snack into the right box." \
  --dataset.num_episodes=30 --dataset.fps=30 --dataset.episode_time_s=30 --dataset.reset_time_s=15 \
  --dataset.no_stamp=true --dataset.push_to_hub=false --display_data=false --resume=false
```

- **Independent dev tail**: Keep the final 6 episodes (`ep24..29`, `--dev-start 24`) completely separate from training so offline `sort_dev` evaluation never leaks training episodes.
- **Lossless relabeling (`relabel_dual_tasks.py`)**: If a raw single-branch dataset needs its task text corrected (e.g. migrating legacy Chinese text to Scheme A English), run `python VLA/collection/relabel_dual_tasks.py --root <raw_branch> --branch sort_mahua --mode en_explicit --in-place`. It updates only `meta/tasks.parquet` and `meta/episodes/` while leaving `data/*.parquet` and `videos/` 100% byte-identical, and refuses multi-task or merged directories.
- **Offline visual review**:
  ```bash
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 lerobot-dataset-viz \
    --repo-id local/sort_mahua --root "${DATA_ROOT:-datasets/vla/dual}/original-dataset/sort_mahua" \
    --episode-index 0 --num-workers 0
  ```

## 4. Declare, Split, Merge, Verify, Quantile-Patch & 6-Gate CPU Audit

1. **Declare hardware settings** (`--review-dir "${REVIEW_DIR:-processing/records/sort-en3}"`), select episodes (`--protocol dual-snack-sorting-sort-v1` for 3-task Stage 1 or `dual-snack-sorting-v1` for 6-task full), generate the official `lerobot-edit-dataset` split/merge plan, and verify provenance:
   ```bash
   python VLA/collection/handover_v3.py declare-settings --review-dir "${REVIEW_DIR}" ...
   python VLA/collection/handover_v3.py select --protocol dual-snack-sorting-sort-v1 --source declared \
     --review-dir "${REVIEW_DIR}" --snack sort_mahua --root "${TRIM_ROOT}/sort_mahua" \
     --repo-id local/sort_mahua --dev-start 24
   # (repeat for sort_nangua and sort_guoren)
   python VLA/collection/handover_v3.py plan --protocol dual-snack-sorting-sort-v1 \
     --review-dir "${REVIEW_DIR}" --output "${DATA_ROOT}/smolvla-and-groot"
   # run the generated official lerobot-edit-dataset commands, then verify:
   python VLA/collection/handover_v3.py verify --protocol dual-snack-sorting-sort-v1 \
     --review-dir "${REVIEW_DIR}" --output "${DATA_ROOT}/smolvla-and-groot"
   ```
   `handover_v3.py` and `verify_merge.py` now fail immediately if two distinct branches share the same prompt string, if `codebase_version != "v3.0"`, or if `total_tasks < min_distinct_tasks`.

2. **Derive the isolated $\pi_{0.5}$ dataset with true global quantiles** (fixes LeRobot `0.6.1` averaged per-episode `q01/q99` shrinkage):
   ```bash
   python VLA/collection/recompute_global_quantiles.py \
     --in-root "${DATA_ROOT}/smolvla-and-groot/sort_train" \
     --out-root "${DATA_ROOT}/pi05/sort_train"
   ```

3. **Run the 6-gate pure-CPU audit (`audit_dataset.py`)** — never append `|| true`:
   ```bash
   # Native SmolVLA / GR00T dataset (checks exact count/mean/std; native q01/q99 OOB reported as advisory WARN)
   python VLA/collection/audit_dataset.py \
     --root "${DATA_ROOT}/smolvla-and-groot/sort_train" \
     --protocol dual-snack-sorting-sort-v1 --target-policy smolvla-and-groot

   # Isolated pi05 dataset (strictly enforces global_quantiles_patch.json & q01/q99 OOB <= 5%)
   python VLA/collection/audit_dataset.py \
     --root "${DATA_ROOT}/pi05/sort_train" \
     --protocol dual-snack-sorting-sort-v1 --target-policy pi05
   ```
   Gates checked: (1) top work-zone ROI & wrist overexposure, (2/2b) Rest ratio `<= 20%` & lead-in framing, (3) first-grasp steepest-close `wrist_roll` unimodality (`<= 120° PASS`, `<= 155° WARN`, `> 155° FAIL`), (4) `LeRobotDataset v3.0`, 3-table task consistency & non-bypassable `TASK_COLLAPSE` guard (`--allow-single-task-ablation` downgrades to `WARN` only), (5/5b) per-task balance & spatial/direction coverage, (6) exact `count`/`mean`/`std` drift (`<= 1.0°`) & `pi05` global `q01/q99` OOB (`<= 5%`).

## 5. Backward Compatibility

Historical `snack-bar-v1` (`bar_*`), `handover-v3` (`mahua|nangua|guoren`), and legacy 15-batch `handover-v2` (`handover_v2.py` / `prepare_data.py`) remain supported for reproducing archived experiments without modifying legacy records.
