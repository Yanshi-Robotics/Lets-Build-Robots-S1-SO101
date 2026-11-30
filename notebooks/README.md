# Cloud Training Notebooks (`LeRobot 0.6.1` · `LeRobotDataset v3.0`)

Zero-edit cross-cloud training templates supporting **Google Colab (A100 80/40 GB · L4 · T4)**, **AutoDL** (`/root/autodl-tmp`, `/etc/network_turbo`, `hf-mirror`), and **RunPod** (`/workspace`).

## One-Click Open in Colab

| Notebook | Target & Role | Open in Colab | Key Built-in Safeguards |
|---|---|---|---|
| [`vla_sorting_v2_serial_colab.ipynb`](vla_sorting_v2_serial_colab.ipynb) | **Module Final Freeze V2 Serial A100 80 GB Runner** (SmolVLA V2 `bs=128×25k` → π₀.₅ V2 Full-FT `2.83B` `bs=32×30k` → GR00T N1.7 V2 `bs=64×25k`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yanshi-Robotics/Lets-Build-Robots-S1-SO101/blob/main/notebooks/vla_sorting_v2_serial_colab.ipynb) | Zero-push self-contained (SHA-256 locked embedded V2 scripts), ignores 24h cap with seamless Hub Tag + Drive resume, 50-step `<=74 GiB` VRAM adaptive smoke gate, Watchdog v2 (`1800 s` upload window), 2-tier DiskGuard v3 on all 3 stages, streaming 10-ckpt V2 `24ep dev` selection + V1 `18ep dev` regression + GR00T BF16 parity + 60 s `runtime.unassign()` |
| [`smolvla_so101_train_template.ipynb`](smolvla_so101_train_template.ipynb) | **EP19 · SmolVLA** (`lerobot/smolvla_base`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yanshi-Robotics/Lets-Build-Robots-S1-SO101/blob/main/notebooks/smolvla_so101_train_template.ipynb) | `1.28M` official sample-step budget (`bs=64×20k` / `bs=32×40k`), synced `scheduler_decay_steps`, `--rename_map` + `empty_cameras=1`, 4-layer Watchdog, `--save_checkpoint_to_hub=true` + Hub resume, optional cloud `sort_dev` `best` promotion, `--display_data=false` rollout print |
| [`pi05_so101_colab_template.ipynb`](pi05_so101_colab_template.ipynb) | **EP20 · π₀.₅** (`lerobot/pi05_base`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yanshi-Robotics/Lets-Build-Robots-S1-SO101/blob/main/notebooks/pi05_so101_colab_template.ipynb) | Native `top`/`wrist` (`--policy.type=pi05 --policy.pretrained_path=lerobot/pi05_base`), `google/paligemma-3b-pt-224` gated license pre-check, `v3.0 + total_tasks >= 3 + global_quantiles_patch.json` gate, `1A` expert-only (`bs=32×15k`) & `1B` 80 GB full-FT (`bs=16×12.5k`) toggle, Watchdog + Hub resume + cloud `sort_dev` |
| [`groot_n17_so101_colab_template.ipynb`](groot_n17_so101_colab_template.ipynb) | **EP21 · GR00T N1.7** (`nvidia/GR00T-N1.7-3B`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yanshi-Robotics/Lets-Build-Robots-S1-SO101/blob/main/notebooks/groot_n17_so101_colab_template.ipynb) | Native `v3.0` via `lerobot==0.6.1`, 0-CU dual gated check (`GR00T-N1.7-3B` + `Cosmos-Reason2-2B`), PyTorch SDPA (`use_flash_attention=false`), DiskGuard rolling optimizer pruning (`-65 GB` peak SSD), Watchdog + Hub resume + cloud `sort_dev` |

> **Note on Open-in-Colab Badges**: Badges link to `https://colab.research.google.com/github/Yanshi-Robotics/Lets-Build-Robots-S1-SO101/blob/main/notebooks/<file>.ipynb`, which works directly once `main` is publicly pushed on GitHub. Before public push (or offline), upload the local `.ipynb` directly in `colab.research.google.com` (or download from the EP19–EP21 course pages).

## Crash Recovery & CU Stop-Loss Architecture

1. **Pre-Flight Zero-CU Gate**: Verifies GPU VRAM, HF write token, `paligemma` gated access (for π₀.₅), `LeRobotDataset v3.0`, `total_tasks >= MIN_DISTINCT_TASKS`, and disk headroom before downloading large base weights.
2. **4-Layer Live Watchdog**: Terminates the `lerobot-train` subprocess within 5 seconds on `NaN`/`Inf` loss or gradient, sustained `grad_norm > 100`, post-warmup loss divergence (`> 0.35`), 240 s stdout deadlock, or CUDA OOM.
3. **Zero-Loss Hub + Drive Resume**: `--save_checkpoint_to_hub=true` uploads every `checkpoints/<step>/{pretrained_model,training_state}` + `<step>` tag to Hugging Face Hub. After any Colab disconnect, re-running calls `resolve_resume_checkpoint()` and resumes via `--resume=true`.
4. **Cloud `sort_dev` Best Promotion & Auto-Disconnect**: Evaluates all saved checkpoints right on Colab (~2 min), promotes the lowest-MAE checkpoint that passes the `>= 3.0°` counterfactual language gate to the HF repo root (`best-step-XXXXXX`) alongside `dev_curve.json`, mirrors to Google Drive, and optionally calls `google.colab.runtime.unassign()` after 60 s so A100 CU billing stops immediately.

## Security & Cost Rules

- Never hardcode `HF_TOKEN` inside any `.ipynb` file; use **Colab Secrets (`HF_TOKEN`)** or interactive hidden `getpass`.
- Keep internal datasets and checkpoints `PRIVATE_OUTPUT_REPO=True` until audited for public release.
- Use consumer Colab Compute Units only; never enable post-paid GCP Billing / Vertex AI training endpoints.
