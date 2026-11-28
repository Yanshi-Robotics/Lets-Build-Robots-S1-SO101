# VLA training & rollout preparation (`snack-bar-v1`)

Use LeRobot `0.6.1` and the repository-root `.venv` for recording, training, deployment and viewing. `prepare_smolvla.py` and `prepare_policy.py` read verified EP17 metadata and emit `TrainPipelineConfig` JSON with **5 photometric transforms enabled and `affine.weight = 0.0`** (preventing ±2.5–4 cm fixed-camera pixel–joint misalignment).

## 1. Download & verify pinned base weights

Store base models in a shared directory outside the Git repository (e.g. `BASE_DIR="$SEASON_MODELS/base"` in Season 1 internal layout, or `models/` for standalone learners):

```bash
source .venv/bin/activate
BASE_DIR="${BASE_DIR:-models}"
hf download lerobot/smolvla_base --revision 5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6 --local-dir "$BASE_DIR/smolvla-base"
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct --revision 4cde9d208e19519c36917aa170fffc7e381aa0ad --local-dir "$BASE_DIR/smolvlm2-500m"
hf cache verify lerobot/smolvla_base --revision 5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6 --local-dir "$BASE_DIR/smolvla-base" --fail-on-missing-files
hf cache verify HuggingFaceTB/SmolVLM2-500M-Video-Instruct --revision 4cde9d208e19519c36917aa170fffc7e381aa0ad --local-dir "$BASE_DIR/smolvlm2-500m" --fail-on-missing-files
```

## 2. EP18 SmolVLA preparation & training (`local/bar_train`)

Generate a smoke-test (50-step) or formal config from the verified `bar_train` export (`DATA_ROOT="datasets/vla"` or `"$SEASON_DATA/vla"`):

```bash
python VLA/training/prepare_smolvla.py \
  --base "$BASE_DIR/smolvla-base" --vlm "$BASE_DIR/smolvlm2-500m" \
  --local-processor-base "$BASE_DIR/smolvla-base-ep18-local" \
  --repo-id local/bar_train --root "${DATA_ROOT:-datasets/vla}/bar_train" \
  --recording-config "${REVIEW_DIR:-records/vla}/bar_mahua/recording.json" \
  --output-dir outputs/smolvla-snack-bar-smoke --config configs/smolvla-snack-bar-smoke.json \
  --steps 50 --batch 16
```

Run the official trainer with `--dataset.image_transforms.enable=true` (activates the 5 photometric transforms while keeping `affine.weight=0.0` from the generated JSON; never pass partial `--dataset.image_transforms.tfs='{"affine":{"weight":0.0}}'` on raw CLI because `draccus` replaces the entire `tfs` dict):

```bash
lerobot-train --config_path=configs/smolvla-snack-bar-formal.json \
  --dataset.repo_id=local/bar_train --dataset.root="${DATA_ROOT:-datasets/vla}/bar_train" \
  --dataset.image_transforms.enable=true \
  --policy.pretrained_path="$BASE_DIR/smolvla-base-ep18-local" \
  --output_dir=outputs/smolvla-snack-bar-formal \
  --batch_size=16 --steps=20000 --seed=42 --save_freq=1000 --wandb.enable=false --resume=false
```

Resume after an interruption:

```bash
lerobot-train --config_path=outputs/smolvla-snack-bar-formal/checkpoints/last/pretrained_model/train_config.json --resume=true
```

> Note: `VLA/training/train.py` also supports `local/bar_train` (alongside legacy `local/vla_train` and `local/handover_v2_train`), binding `course-training-receipt.json` and the local SmolVLM2 tokenizer override.

## 3. EP19 π₀.₅ & EP20 GR00T N1.7 preparation (same `bar_train`)

`prepare_policy.py --policy pi05|groot` reads the identical `bar_train` export, validates training-only quantile (`q01`/`q99` for π₀.₅) or min/max (GR00T) statistics, writes 5-photometric-only `image_transforms` (`affine.weight=0.0`), and locks the 40-character upstream base commit. For cloud training on Google Colab A100, push the verified `bar_train` / `bar_dev` to a private Hugging Face repo (e.g. `yanshi-robotics/...`) and pull back the selected `pretrained_model` package (weights + stats + processors) for local RTX 5070 Ti inference.

## 4. Rollout config preparation (`prepare_rollout.py`)

```bash
python VLA/training/prepare_rollout.py \
  --checkpoint LOCAL_PRETRAINED_MODEL \
  --recording-config "${REVIEW_DIR:-records/vla}/bar_mahua/recording.json" \
  --root "${DATA_ROOT:-datasets/vla}/bar_train" --repo-id local/bar_train \
  --duration 45 --action-steps 10 --config configs/rollout-smolvla.json
```

`prepare_rollout.py` validates `RolloutConfig`, copies Follower hardware settings, forces `strategy.type=base`, `inference.type=sync`, finite positive `duration`, and `return_to_initial_position=false`. No model or hardware device is opened during preparation.

## EP20 Linux video dependency

The Linux base lock (`requirements/linux-py312.txt`) installs PyAV and TorchCodec for decoding LeRobot 0.6.1 AV1/H.264 recordings. For checking upstream `lerobot[groot]` extras on x86_64:

```bash
uv pip install --python .venv/bin/python -r requirements/ep20-linux-py312.txt
```

Restore the clean EP18/19 lock afterwards with `uv pip sync --python .venv/bin/python requirements/linux-py312.txt`.
