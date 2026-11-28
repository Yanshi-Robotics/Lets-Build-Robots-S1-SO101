# Fixed evaluation plans (`dual-snack-sorting-v1`, `snack_bar_v1` & legacy `handover66`)

Run from the course repository root using `.venv` (Python 3.12). Preparation hashes policy packages and freezes trial tables without loading models or opening robot hardware.

## 0. Unified 3-Model Offline `sort_dev` U-Curve & Counterfactual Language Probe (`eval_dev_and_probe.py`)

Before putting any SmolVLA, π₀.₅, or GR00T N1.7 checkpoint on physical hardware, score all saved checkpoints on the independently rearranged `sort_dev` partition (`LeRobotDataset v3.0`, 18 episodes, 3 English tasks):

```bash
# Local sort_dev directory (auto-adapts Colab SmolVLA camera1/camera2 vs native top/wrist)
python VLA/evaluation/eval_dev_and_probe.py \
  --checkpoints-root outputs/smolvla/checkpoints \
  --dev-root datasets/vla/dual_sorting/sort_dev \
  --out-dir outputs/smolvla/eval

# Directly from a private HF Hub sort_dev dataset (used inside Colab A100)
python VLA/evaluation/eval_dev_and_probe.py \
  --checkpoints-root /content/work/outputs/stage2_pi05/checkpoints \
  --dev-repo-id <org>/so101-dual-sort-en3-18ep-dev \
  --dev-revision v1.0-sort-en3-18ep-dev \
  --out-dir /content/work/outputs/stage2_pi05/eval
```

- Computes overall, per-snack, and per-joint (including gripper) MAE/P90 (`deg`).
- Runs a deterministic-seed (`--seed 42`) counterfactual language probe over the unified chunk tail **`[16:40]`** (valid for both GR00T `chunk_size=40` and SmolVLA/π₀.₅ `chunk_size=50`), flagging `language_gate_passed: true` when `tail_shoulder_pan_spread_deg >= 3.0°` or `mean_chunk_L1_divergence_left_vs_right_deg >= 3.0°`.
- Outputs `dev_curve.json` and selects `best_by_dev_mae` strictly preferring language-gate-passing checkpoints.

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
