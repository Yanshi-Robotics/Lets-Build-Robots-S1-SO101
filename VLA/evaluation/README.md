# Fixed Evaluation Plans & V2 Unified 3-Model Offline Evaluator (schema v3)

Run from the course repository root using `.venv` (Python 3.12). Preparation hashes policy packages and freezes trial tables without loading models or opening robot hardware.

## 0. Unified 3-Model Offline V2 Evaluator & Counterfactual Language Probe (`eval_dev_and_probe.py`, schema v3)

Before putting any SmolVLA, π₀.₅, or GR00T N1.7 checkpoint on physical SO-101 hardware, score every saved checkpoint on the stratified V2 held-out dev split [`yanshi-robotics/so101-snack-sorting-v2-dev@v2.0.0`](https://huggingface.co/datasets/yanshi-robotics/so101-snack-sorting-v2-dev) (`LeRobotDataset v3.0`, 24 episodes — 8 per English prompt, 7,464 frames; 192 main eval frames across 10%–85% episode progress, 24 `frame 0` rest-departure frames, and 18 balanced carry-phase language-probe frames at 62.4%–62.7% progress):

```bash
# Local checkpoints + local dev root (auto-adapts camera1/camera2 vs native top/wrist)
python VLA/evaluation/eval_dev_and_probe.py \
  --checkpoints-root outputs/smolvla/checkpoints \
  --dev-root datasets/vla/snack_sorting_v2/dev \
  --num-seeds 3 \
  --out-dir outputs/smolvla/eval

# Stream DiskGuard-pruned Hub step tags one-by-one (zero SSD blowup on Colab / cloud)
python VLA/evaluation/eval_dev_and_probe.py \
  --hf-repo-id <your-hf-user>/so101-pi05-sort-v2 \
  --stream-hub-tags \
  --dev-repo-id yanshi-robotics/so101-snack-sorting-v2-dev \
  --dev-revision v2.0.0 \
  --bf16-inference \
  --num-seeds 3 \
  --out-dir outputs/pi05/eval
```

### Schema v3 Metrics, Streaming & Selective BF16

- **Multi-horizon evaluation (`t0`, `t0_15`, `t0_40`)**: Evaluates single-step `t0` (`[0:1]`, retaining backward-compatible V1 top-level keys), **`t0_15`** (`[0:15]`, **primary checkpoint selection horizon** matching closed-loop execution cadence), and **`t0_40`** (`[0:40]`, common upper bound across GR00T `chunk_size=40` and SmolVLA/π₀.₅ `chunk_size=50`).
- **Split physical units**: Reports 5-DOF arm joints (`j0–j4`: `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`) as **`arm5_mae_deg`** (`°`) separately from the gripper (`j5`) as **`gripper_mae_pct`** (`%`), avoiding unit mixing.
- **Additional E2/E4 diagnostics**: `frame 0` `rest_departure` slice (`h15_arm5_mae_deg`, `mean_departure_motion_deg`), `chunk_seam_metrics` (`H15`, `H25`, `H40`/`H50`), `K`-seed ODE variance (`--num-seeds 3`), and `pi05` discretized state OOD audit (`state_ood_neg1_frames`).
- **Hub streaming (`--stream-hub-tags`)**: Queries numeric step tags (`002500`, `005000`, …) on `--hf-repo-id`, downloads only `checkpoints/<step>/pretrained_model` (excluding `training_state/`) into an ephemeral temp directory, evaluates it, and deletes the temp directory immediately — yielding complete 10-point U-curves even after DiskGuard v3 local pruning.
- **Selective BF16 (`--bf16-inference`, `--check-bf16-parity`)**:
  - For **`pi05`**, `--bf16-inference` calls `policy.model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")` (matching native `lerobot-rollout` BF16 behavior: casting transformer blocks while preserving action/time projections, vision tower, and layer norms in FP32) instead of a blanket `policy.to(torch.bfloat16)`.
  - For other policy types (such as `groot`), `--bf16-inference` casts via `policy.to(dtype=torch.bfloat16)`.
  - `--check-bf16-parity` deep-copies an FP32 checkpoint, applies the matching selective or full BF16 path under `torch.autocast(..., dtype=torch.bfloat16)`, and requires `arm5_mean_abs_diff_deg < 0.1°` for `parity_passed: true`.

### Exact 3-Clause `_passes_all_gates` & Fallback Selection Rule

`select_best_checkpoint()` evaluates `_passes_all_gates(record)` as a strict 3-clause conjunction:

1. **`language_gate_passed == True`**: On 18 balanced carry-phase frames (`62.4%–62.7%` progress) over the unified tail `[16:40]` (`sort_en3`, `--min-lang-delta-deg 3.0`), requires **all** of:
   - `all_pairs_and_passed`: every prompt pair (`LM`, `MR`, `LR`) satisfies `|Δpan| >= 3.0°` **or** `L1 >= 3.0°`;
   - `pan_monotonic_strict`: strictly monotonic `shoulder_pan` across prompts (`pan_L > pan_M > pan_R`, matching SO-101 physical geometry, or strict reverse);
   - `LR` separation (`tail_shoulder_pan_spread_deg >= 3.0°` **or** `L1_LR >= 3.0°`).
2. **`do_nothing_gate_passed == True`**: At primary horizon `t0_15` (`h15`), **every single joint (`j0–j5`)** must beat the static Do-Nothing baseline (`mae_to_do_nothing_ratio[j] < 1.0`). If even 1 of 6 joints has ratio `>= 1.0`, the gate fails.
3. **`state_ood_neg1_frames == 0`** (when non-`null`, i.e., `pi05` quantile-binned state): zero main or `frame 0` samples may trigger a `"-1"` out-of-distribution state token below `q01`.

**Fallback selection rule**: Among checkpoints passing all 3 clauses, `select_best_checkpoint()` chooses the lowest `h15_arm5_mae_deg` (`best_passed_all_gates: true`). If **no** checkpoint satisfies all 3 clauses, it **never** silently marks a failing run as passing: it falls back to the lowest `h15_arm5_mae_deg` checkpoint and records `best_passed_all_gates: false` in `dev_curve.json`.

### Observed V2 3-Model Diagnostics (Opposite `all_gates` Failure Modes)

Evaluated on `yanshi-robotics/so101-snack-sorting-v2-dev@v2.0.0` (192 main frames, 24 `frame 0`, 18 carry-phase probe frames, 3 ODE seeds; physical SO-101 rollout status for all three V2 checkpoints: **[Pending User Physical Rollout]**):

| Model (Selected Step) | `h15_arm5` (`°`) | `h15_grip` (`%`) | `do_nothing_gate` (Max Joint Ratio) | `state_ood` (`-1`) | `language_gate` (`pan_spread` / `L1_LR`) | `all_gates` & Root Reason |
|---|---:|---:|---|---:|---|---|
| **SmolVLA V2** (`017500`) | `4.067` | `6.765` | **PASS** (all 6 `< 1.0`, max `wrist_roll = 0.980`) | N/A | **PASS** (`17.002°` / `8.550°`, strict `L>M>R`) | **PASS** — only model passing all 3 clauses |
| **π₀.₅ V2 Full-FT** (`027000`) | `3.705` | `6.115` | **PASS** (all 6 `< 1.0`, max `wrist_roll = 0.797`) | `0` (**PASS**) | **FAIL** (`2.156°` / `1.293°`, strict `L>M>R` but `< 3.0°`) | **FAIL (fallback)** — best kinematics & `0` OOD, but visual-cue dominance suppresses fixed-frame prompt override (`all_pairs_and_passed = false`) |
| **GR00T N1.7 V2** (`012500`) | `5.561` | `7.438` | **FAIL** (5/6 `< 1.0`, **`wrist_roll = 1.530 >= 1.0`**) | N/A | **PASS** (`11.926°` / `4.130°`, strict `L>M>R`) | **FAIL (fallback)** — passes language gate on all 10 ckpts, but single-joint `wrist_roll` MAE (`6.785°`) exceeds `4.434°` Do-Nothing baseline (`1.415–1.732×` across `2.5k–25k`) |

Notice why `π₀.₅ V2` and `GR00T N1.7 V2` failed `all_gates` for **exact opposite reasons**: `π₀.₅ V2 Full-FT` learned the sharpest joint trajectories (`h15_arm5 = 3.705°`, `wrist_roll ratio = 0.797`) and eliminated 100% of V1's state OOD tokens (`0 / 35,898`), yet its unfreezed visual pathway anchored so strongly to the frozen carry-phase image that counterfactual text swaps shifted `shoulder_pan` monotonically (`-6.376° > -7.126° > -8.532°`) by only `2.156° < 3.0°`. Conversely, `GR00T N1.7 V2` (frozen VLM/vision + trainable projector/diffusion) obeyed counterfactual language strongly across all 10 checkpoints (`11.926°` spread), yet failed the strict per-joint Do-Nothing gate solely on `wrist_roll` (`ratio = 1.530 >= 1.0`).

## 1. Current EP21 protocol: `snack_bar_v1` (48 matched trials / model)

Copy [`templates/snack_bar_v1.example.json`](templates/snack_bar_v1.example.json) to `configs/snack_bar_v1.json`, fill in your three trained `pretrained_model` paths (SmolVLA, π₀.₅, GR00T N1.7) and their `prepare_rollout.py` execution configs (`duration=45`, `return_to_initial_position=false`), then freeze the plan:

```bash
python VLA/evaluation/prepare_evaluation.py --plan configs/snack_bar_v1.json --check-only
python VLA/evaluation/prepare_evaluation.py --plan configs/snack_bar_v1.json --output reports/ep21-snack-bar-01
```

`snack_bar_v1` schedules **48 independent trials per model** across the 3 canonical tin-box tasks (`把小麻花/南瓜仁酥/夏威夷果仁酥放进盒子里。`):
- **36 `normal` trials** (12 per snack, empty-tin / standard 6-bag free placement on the 30×24 cm green mat)
- **6 `non_empty_tin_followup` trials** (2 per snack, placing into a tin box that already contains 1–2 bags without emptying)
- **6 `crowded_neighbor` trials** (2 per snack, target near neighboring bags at ~2.5 cm clearance)

Models alternate order within matched scenes. Preparation hashes every checkpoint package, SmolVLA local VLM/tokenizer assets, `snack-bar-protocol-v1.json` (`protocol_sha256`), and writes 3 task-specific execution configs per model under `execution-configs/model-001/`.

Keep every row in `trials.csv`. Mark `started=yes` for every real launch (including failures, timeouts, and interventions), never delete failed rows, and summarize against the saved `frozen-plan.json`:

```bash
python VLA/evaluation/prepare_evaluation.py \
  --plan reports/ep21-snack-bar-01/frozen-plan.json \
  --summarize reports/ep21-snack-bar-01/trials.csv \
  --output reports/ep21-snack-bar-summary-01
```

## 2. Synchronous action-chunk contrast (`n_action_steps`)

For a pinned SmolVLA / π₀.₅ execution config (`strategy.type=base`, `inference.type=sync`, `return_to_initial_position=false`), generate matched `n_action_steps` variants:

```bash
python VLA/evaluation/prepare_evaluation.py \
  --execution-config configs/smolvla-rollout.json \
  --n-action-steps 1 8 10 16 --output configs/chunk-comparison-01
```

## 3. Supervised trial launch (`run_handover_trial.py`)

```bash
plan=reports/ep21-snack-bar-01/frozen-plan.json
trial=SmolVLA-001
log=$(mktemp "${plan%/*}/${trial}.XXXXXX.log") || exit
frozen_config=$(python VLA/evaluation/run_handover_trial.py --frozen-plan "$plan" --trial-id "$trial" --begin-native) || exit
task=$(python -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["task"])' "$frozen_config") || exit
printf '%s\n' "$task"
set +e
(set -x; lerobot-rollout --config_path="$frozen_config" --task="$task") 2>&1 | tee "$log"
rollout_status=${PIPESTATUS[0]}
python VLA/evaluation/run_handover_trial.py --frozen-plan "$plan" --trial-id "$trial" --finish-native "$log" --exit-code "$rollout_status"
```

## 4. Legacy protocols (`handover66`, `common48`, `recovery60`) & EP23 legacy packager

Historical palm-handover evaluation (`templates/handover66.example.json`, 66 trials/model) and `package_handover.py` (requires 66 scored `handover66` trials + legacy `--train-root datasets/vla/train`) remain fully supported for reproducing archived handover studies. For the standalone 3D Snack Bar flagship app (`Alice-Snack-Bar`, formerly `Lets-Build-Robots-S1-SO101-SnackBar-UI`), connect the winning `snack_bar_v1` policy package directly via `LeRobotRolloutBridge` or `NervMcpAdapter`.
