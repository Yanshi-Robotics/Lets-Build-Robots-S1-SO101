# Cloud Training Notebooks (`LeRobot 0.6.1` · `LeRobotDataset v3.0`)

Zero-edit cross-cloud training templates for Season 1 **EP20–EP21 & EP23** (`EP20` VLA Model Training · `EP21` VLA Deployment and Safety Supervision · `EP23` VLA and WAM History and Core — `SmolVLA` / `π₀.₅` / `GR00T N1.7`), supporting **Google Colab (A100 80/40 GB · G4 96 GB · L4 · T4)**, **AutoDL** (`/root/autodl-tmp`, `/etc/network_turbo`, `hf-mirror`), and **RunPod** (`/workspace`).

## One-Click Open in Colab

| Notebook | Season 1 Lessons & Role | Open in Colab | Key Built-in Safeguards |
|---|---|---|---|
| [`vla_sorting_v2_serial_colab.ipynb`](vla_sorting_v2_serial_colab.ipynb) | **EP20–EP21 / EP23 · V2 Serial 3-Model A100/G4 80 GB+ Template** (`SmolVLA bs=128×25k FP32 expert` → `π₀.₅ Full-FT 2.83B bs=32×30k` → `GR00T N1.7 bs=64×25k SDPA`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yanshi-Robotics/Lets-Build-Robots-S1-SO101/blob/main/notebooks/vla_sorting_v2_serial_colab.ipynb) | General reproducible template pre-wired to public `v2.0.0` datasets (`OUTPUT_HF_NAMESPACE` guarded at 0 CU), SHA-256 embedded V2 scripts, Hub Tag + Drive cross-24h resume, 50-step `<=74 GiB` smoke gate, Watchdog v2 (`1800 s` upload window), 2-tier DiskGuard v3, streaming 10-ckpt V2 `24ep dev` schema v3 selection + selective BF16 (`pi05`) + `runtime.unassign()` |
| [`smolvla_so101_train_template.ipynb`](smolvla_so101_train_template.ipynb) | **EP20 / EP21 · SmolVLA** (`lerobot/smolvla_base`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yanshi-Robotics/Lets-Build-Robots-S1-SO101/blob/main/notebooks/smolvla_so101_train_template.ipynb) | `1.28M` official sample-step budget (`bs=64×20k` / `bs=32×40k`), synced `scheduler_decay_steps`, `--rename_map` + `empty_cameras=1`, 4-layer Watchdog, `--save_checkpoint_to_hub=true` + Hub resume, cloud `sort_dev` promotion, `--display_data=false` rollout print |
| [`pi05_so101_colab_template.ipynb`](pi05_so101_colab_template.ipynb) | **EP20 / EP21 · π₀.₅** (`lerobot/pi05_base`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yanshi-Robotics/Lets-Build-Robots-S1-SO101/blob/main/notebooks/pi05_so101_colab_template.ipynb) | Native `top`/`wrist` (`--policy.type=pi05 --policy.pretrained_path=lerobot/pi05_base`), `google/paligemma-3b-pt-224` gated pre-check, `v3.0 + total_tasks >= 3 + global_quantiles_patch.json` gate, `1A` expert-only (`bs=32×15k`) & `1B` 80 GB full-FT (`bs=16×12.5k`) toggle, Watchdog + Hub resume + cloud `sort_dev` |
| [`groot_n17_so101_colab_template.ipynb`](groot_n17_so101_colab_template.ipynb) | **EP20 / EP21 · GR00T N1.7** (`nvidia/GR00T-N1.7-3B`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yanshi-Robotics/Lets-Build-Robots-S1-SO101/blob/main/notebooks/groot_n17_so101_colab_template.ipynb) | Native `v3.0` via `lerobot==0.6.1`, 0-CU dual gated check (`GR00T-N1.7-3B` + `Cosmos-Reason2-2B`), PyTorch SDPA (`use_flash_attention=false`), DiskGuard rolling optimizer pruning (`-65 GB` peak SSD), Watchdog + Hub resume + cloud `sort_dev` |

> **Note on Open-in-Colab Badges**: Badges link to `https://colab.research.google.com/github/Yanshi-Robotics/Lets-Build-Robots-S1-SO101/blob/main/notebooks/<file>.ipynb`. For offline or pre-push runs, upload the local `.ipynb` directly to `colab.research.google.com` (or download from the **EP20–EP21 & EP23** course pages).

## V2 80 GB Serial Training Recipe (`vla_sorting_v2_serial_colab.ipynb`)

All three stages train on the public `96 ep` (`28,434` frames) V2 datasets (`yanshi-robotics/so101-snack-sorting-v2-{train,train-pi05}@v2.0.0`) and evaluate across all 10 checkpoints on `so101-snack-sorting-v2-dev@v2.0.0` (`24 ep`, schema v3). Full offline metrics and clean public release repos live in [`VLA/README.md`](../VLA/README.md).

| Stage | Model & Precision Recipe | Budget (`bs × steps`) | Peak VRAM (Observed) | Save / Eval Cadence |
|---|---|---|---:|---|
| **Stage 1** | **SmolVLA V2** — `FP32 lm_expert` master weights + frozen `SmolVLM2-500M` (`use_amp=false`) | `bs=128 × 25,000` (`lr=1.4e-4`) | `40.41 GiB` | 10 ckpts (`save_freq=2,500`), FP32 eval |
| **Stage 2** | **π₀.₅ V2 Full-FT (2.83B)** — FP32 master + BF16 autocast + SDPA + 3 dead/vocab heads frozen (`-19.6 GiB`) + P5 OOD guard | `bs=32 × 30,000` (`lr=2.5e-5`) | `53.78 GiB` | 10 ckpts (`save_freq=3,000`), selective BF16 eval (`to_bfloat16_for_selected_params`) |
| **Stage 3** | **GR00T N1.7 V2 (3B)** — SDPA (`use_flash_attention=false`), frozen LLM/vision + trainable projector/diffusion + DiskGuard v3 | `bs=64 × 25,000` (`lr=1.4e-4`) | `42.10 GiB` | 10 ckpts (`save_freq=2,500`), FP32 eval + optional BF16 parity check |

## Crash Recovery & CU Stop-Loss Architecture

1. **Pre-Flight Zero-CU Gate**: Verifies GPU VRAM, HF write token & output namespace ownership, gated base licenses (`paligemma-3b-pt-224`, `GR00T-N1.7-3B`, `Cosmos-Reason2-2B`), `LeRobotDataset v3.0`, `total_tasks >= MIN_DISTINCT_TASKS`, and disk headroom before downloading large base weights.
2. **Watchdog v2 + 2-Tier DiskGuard v3**: Terminates the training subprocess on `NaN`/`Inf` loss or gradient, sustained `grad_norm > 100`, post-warmup loss divergence, CUDA OOM, or deadlocked stdout (`600 s` normal / `1800 s` checkpoint upload window with `HF_XET_HIGH_PERFORMANCE=1`), while atomically pruning Hub-verified old checkpoints so Colab SSD never overflows.
3. **Zero-Loss Hub + Drive Cross-24h Resume**: `--save_checkpoint_to_hub=true` uploads every `checkpoints/<step>/{pretrained_model,training_state}` + `<step>` tag to Hugging Face Hub. After any 24 h Colab disconnect, re-running **Run all** resumes cleanly via `--resume=true` and Drive `stage_status.json`.
4. **Streaming Schema v3 Selection & Auto-Disconnect**: Evaluates all 10 saved Hub tags one-by-one (`eval_dev_and_probe.py --stream-hub-tags`) on `h15_arm5_mae_deg` + the 3-clause `_passes_all_gates` check (`language_gate` AND `do_nothing_gate` AND `state_ood_neg1_frames == 0`), promotes the selected checkpoint + `dev_curve.json` to the HF repo root, mirrors artifacts to Google Drive, and optionally calls `google.colab.runtime.unassign()` after 60 s so CU billing stops immediately.

## Security & Cost Rules

- Never hardcode `HF_TOKEN` inside any `.ipynb` file; use **Colab Secrets (`HF_TOKEN`)** or interactive hidden `getpass`.
- **Output Namespace Guard (0 CU)**: Always set `OUTPUT_HF_NAMESPACE` / `OUTPUT_REPO_ID` in Cell 1 to **your own Hugging Face username** (or an organization where your token has write permission). Pre-flight checks verify write ownership via `HfApi().whoami()` before downloading base weights or burning GPU CU.
- **Hugging Face Default `public` Policy**: All 4 templates default to `PRIVATE_OUTPUT_REPO=False` (`public`) because free Hugging Face personal/org accounts enforce a hard `100 GB` private storage limit that multi-checkpoint VLA runs exceed. Set `PRIVATE_OUTPUT_REPO=True` only when you explicitly require private weights and have verified your HF private storage quota.
- Use consumer Colab Compute Units only; never enable post-paid GCP Billing / Vertex AI training endpoints.
