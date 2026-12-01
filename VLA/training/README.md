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

`prepare_policy.py --policy pi05|groot` reads the identical `bar_train` export, validates training-only quantile (`q01`/`q99` for π₀.₅) or min/max (GR00T) statistics, writes 5-photometric-only `image_transforms` (`affine.weight=0.0`), and locks the 40-character upstream base commit. For cloud training on Google Colab A100, push the sanitized `bar_train` / `bar_dev` to a Hugging Face repo (e.g. `yanshi-robotics/...`; default `public` on HF Hub to avoid the 100 GB free-tier private quota, and declare `private` only when explicitly required) and pull back the selected `pretrained_model` package (weights + stats + processors) for local RTX 5070 Ti inference.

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

## 5. V2 A100 80 GB Thorough Cloud Training & Cross-24h Checkpoint Resume (`2026-11-30`)

For Season 1 Module Final Freeze (`VLA-Sorting-Task-V2-2026-11-29`) and all subsequent A100 80 GB cloud runs, follow the **80 GB max-utilization & thorough-training iron rule**: do **not** truncate epochs or downsize batch sizes to fit a 24 h Colab session limit — instead maximize VRAM utilization within the 50-step `<= 74 GiB` smoke gate and rely on `--save_checkpoint_to_hub=true` + Drive `stage_status.json` for seamless multi-session resume.

- **Stage 1 (`run_smolvla_v2_train.py`)**: Promotes trainable `lm_expert` parameters to FP32 master weights while keeping the frozen VLM in BF16 (`--policy.use_amp=false`), eliminating 96.7% late-stage BF16 update zeroing while staying 100% compatible with native `lerobot-rollout`. Recommended A100 80 GB budget on 96 ep (`28,434` frames): `bs=128 × 25,000` (`save_freq=2,500`, 10 checkpoints, `lr=1.4e-4`, `--dataset.return_uint8=true`, `--prefetch_factor=4`, `--persistent_workers=true`).
- **Stage 2 (`run_pi05_v2_train.py`)**: Zero `site-packages` patches; applies all 5 V2 root fixes in-process before `lerobot_train.main()`:
  1. **Hybrid FP32 Master + BF16 Autocast** (`config.dtype="bfloat16"`): Flagship `full_ft_32` unfreezes all `2.83B` active weights (SigLIP + projector + PaliGemma 18L + Gemma Expert 18L + action/time heads) in FP32 while freezing only the 3 vocab/dead-head tables (`1.32B` kept BF16, saving `19.6 GiB` fixed VRAM); optional `expert_128` ablation uses `torch.no_grad()` PaliGemma KV cache.
  2. **SDPA Attention (`--pi05-attn=sdpa`, `--pi05-attn=eager` fallback)** with all-masked padded-row diagonal safety guard.
  3. **Exact `~batch["action_is_pad"]` loss masking**.
  4. **P5 `observation.state` quantile safety margin** (`0` `"-1"` OOD frames across 35,898 V2 frames; automatically skipped on `--resume=true` to prevent double expansion).
  5. **Step-0 `trainable_bf16 == 0` hard invariant assertion**.
- **Stage 3 (GR00T N1.7 V2)**: `bs=64 × 25,000` (`--policy.max_steps=25000`, `save_freq=2,500`, `lr=1.4e-4`, SDPA `use_flash_attention=false`), 0-CU gated check (`GR00T-N1.7-3B` + `Cosmos-Reason2-2B`), cloud FP32-vs-BF16 parity check.
- **Self-Contained Colab Notebook Generator (`build_sorting_v2_notebook.py`)**: Deterministically embeds `run_smolvla_v2_train.py`, `run_pi05_v2_train.py`, and `eval_dev_and_probe.py` with SHA-256 locks into `vla_sorting_v2_serial_colab.ipynb` (4 SHA-256 synced mirrors), integrating Watchdog v2 (`600 s` normal / `1800 s` upload silence window + `HF_XET_HIGH_PERFORMANCE=1`), two-tier DiskGuard v3 on all 3 stages (`scheduler_state.json` atomic sentinel + Hub-verified pruning), and `eval_dev_and_probe.py --stream-hub-tags` single-checkpoint streaming evaluation.
