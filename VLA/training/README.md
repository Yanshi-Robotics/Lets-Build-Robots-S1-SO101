# VLA training & rollout preparation (`snack-sorting-v1`)

Use LeRobot `0.6.1` and the repository-root `.venv` for recording (EP18), cleaning (EP19), training (EP20), and deployment/evaluation (EP21). `prepare_smolvla.py` and `prepare_policy.py` read verified EP18/EP19 `snack-sorting-v1` (or legacy `handover-v3` / `snack-bar-v1` / `dual-snack-sorting-*`) metadata and emit `TrainPipelineConfig` JSON with **5 photometric transforms enabled and `affine.weight = 0.0`** (preventing ±2.8–3.1 cm fixed-camera pixel–joint misalignment).

## 1. Download & verify pinned base weights

Store base models in a shared read-only directory outside the Git repository (default `models/`):

```bash
source .venv/bin/activate
BASE_DIR="${BASE_DIR:-models}"
hf download lerobot/smolvla_base --revision 5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6 --local-dir "$BASE_DIR/smolvla-base"
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct --revision 4cde9d208e19519c36917aa170fffc7e381aa0ad --local-dir "$BASE_DIR/smolvlm2-500m"
hf cache verify lerobot/smolvla_base --revision 5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6 --local-dir "$BASE_DIR/smolvla-base" --fail-on-missing-files
hf cache verify HuggingFaceTB/SmolVLM2-500M-Video-Instruct --revision 4cde9d208e19519c36917aa170fffc7e381aa0ad --local-dir "$BASE_DIR/smolvlm2-500m" --fail-on-missing-files
```

## 2. EP20 SmolVLA preparation & V2 FP32-expert training (`local/sort_train`)

Generate a smoke-test (50-step) or formal config (`bs=32 × 40,000`, `save_freq=4,000` on 16 GB local GPU; or `bs=128 × 25,000`, `save_freq=2,500` on 80 GB cloud GPU) from the verified `sort_train` export:

```bash
python VLA/training/prepare_smolvla.py \
  --base "$BASE_DIR/smolvla-base" --vlm "$BASE_DIR/smolvlm2-500m" \
  --local-processor-base "$BASE_DIR/smolvla-base-ep18-local" \
  --repo-id local/sort_train --root "${DATA_ROOT:-datasets/vla/snack_sorting}/sort_train" \
  --recording-config "${REVIEW_DIR:-records/vla}/sort_mahua/recording.json" \
  --output-dir outputs/smolvla-snack-sorting-smoke --config configs/smolvla-snack-sorting-smoke.json \
  --steps 50 --batch 16
```

Launch with the V2 FP32-expert wrapper (`run_smolvla_v2_train.py`, zero `site-packages` patches) so all trainable `lm_expert` parameters train in FP32 master weights while the frozen VLM stays BF16 (eliminating V1's 96.7% late-decay BF16 underflow). Never pass a partial `--dataset.image_transforms.tfs='{"affine":{"weight":0.0}}'` on raw CLI because `draccus` wipes out the other 5 photometric transforms:

```bash
python VLA/training/run_smolvla_v2_train.py \
  --config_path=configs/smolvla-snack-sorting-formal.json \
  --dataset.repo_id=local/sort_train --dataset.root="${DATA_ROOT:-datasets/vla/snack_sorting}/sort_train" \
  --dataset.image_transforms.enable=true \
  --policy.pretrained_path="$BASE_DIR/smolvla-base-ep18-local" \
  --output_dir=outputs/smolvla-snack-sorting-formal \
  --batch_size=32 --steps=40000 --seed=42 --save_freq=4000 --wandb.enable=false --resume=false
```

Resume after an interruption (keep using `run_smolvla_v2_train.py` so the FP32 master-weight hook stays active on resume):

```bash
python VLA/training/run_smolvla_v2_train.py \
  --config_path=outputs/smolvla-snack-sorting-formal/checkpoints/last/pretrained_model/train_config.json \
  --resume=true
```

> Note: `VLA/training/train.py` also installs the V2 hooks automatically for `smolvla` and `pi05`, prints the 6-line Model-Facing Tensor Receipt before CUDA init, and writes `course-training-receipt.json`.

## 3. EP20 π₀.₅ & GR00T N1.7 preparation (`sort_train` / `snack_sorting_pi05/sort_train`)

- **π₀.₅ (`prepare_policy.py --policy pi05`)**: Reads EP19's isolated true-global quantile copy (`datasets/vla/snack_sorting_pi05/sort_train`), validates `q01`/`q99`, defaults `save_freq = steps // 10` (~10 checkpoints to avoid ~700 GB disk overflow), and supports `--train-expert-only --freeze-vision-encoder` for 24–48 GB GPUs (omit for 80 GB Full-FT). Launch with `python VLA/training/run_pi05_v2_train.py` on both fresh and `--resume=true` runs.
- **GR00T N1.7 (`prepare_policy.py --policy groot`)**: Reads native `datasets/vla/snack_sorting/sort_train`, validates `min`/`max`, explicitly writes `tune_vlln=true`, `use_flash_attention=false` (native PyTorch SDPA), `max_steps=steps`, `use_relative_actions=false`, and `action_decode_transform=none`. Launch with `lerobot-train`.
- **Evidence binding (`native_evidence.py`)**: Supports both native exports and isolated `pi05/` quantile-patched copies (`resolve_provenance_parent`) as well as single `model.safetensors` and sharded `model.safetensors.index.json` checkpoints.

## 4. EP21 Rollout config preparation (`prepare_rollout.py`)

```bash
python VLA/training/prepare_rollout.py \
  --checkpoint LOCAL_PRETRAINED_MODEL \
  --recording-config "${REVIEW_DIR:-records/vla}/sort_mahua/recording.json" \
  --root "${DATA_ROOT:-datasets/vla/snack_sorting}/sort_train" --repo-id local/sort_train \
  --duration 45 --action-steps 10 --config configs/rollout-smolvla.json
```

`prepare_rollout.py` validates `RolloutConfig`, copies Follower hardware settings, forces `strategy.type=base`, `inference.type=sync`, finite positive `duration`, and `return_to_initial_position=false`. No model or hardware device is opened during preparation.

## Optional GR00T Linux video dependency check

The Linux base lock (`requirements/linux-py312.txt`) installs PyAV and TorchCodec for decoding LeRobot 0.6.1 AV1/H.264 recordings. For checking upstream `lerobot[groot]` extras on x86_64:

```bash
uv pip install --python .venv/bin/python -r requirements/ep20-linux-py312.txt
```

Restore the clean base lock afterwards with `uv pip sync --python .venv/bin/python requirements/linux-py312.txt`.

## 5. V2 Cloud Training Templates & Cross-24h Checkpoint Resume

All four notebooks under `notebooks/` embed canonical V2 runtime scripts with SHA-256 locks, Watchdog v2 (`600 s` normal / `1800 s` Hub upload silence window + 60 s heartbeat), two-tier DiskGuard v3 (`scheduler_state.json` atomic sentinel + Hub-verified rolling cleanup), and schema v3 `eval_dev_and_probe.py --stream-hub-tags` offline selection:

- `notebooks/vla_sorting_v2_serial_colab.ipynb` (generated by `build_sorting_v2_notebook.py`): 80 GB+ 3-model serial benchmark (`SmolVLA bs=128×25k` → `π₀.₅ Full-FT 2.83B bs=32×30k` → `GR00T N1.7 bs=64×25k`).
- `notebooks/smolvla_so101_train_template.ipynb`, `notebooks/pi05_so101_colab_template.ipynb`, `notebooks/groot_n17_so101_colab_template.ipynb` (generated by `build_standalone_colab_templates.py`): Standalone single-model templates supporting Colab, AutoDL, and RunPod across 24–96 GB GPUs.
