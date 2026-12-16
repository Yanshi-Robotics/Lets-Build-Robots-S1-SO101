# VLA Course Tools & Sorting Task V2 3-Model Benchmark

Start at the [course repository README](../README.md). Run collection, native training, offline evaluation, and safe closed-loop deployment from the repository root in `.venv` (`Python 3.12`, `LeRobot 0.6.1`, `LeRobotDataset v3.0`).

| Season 1 Lessons | Course Tools & Docs |
|---|---|
| EP18–19 | [Recording, dataset membership & offline curation](collection/README.md) |
| EP20 | [Policy configuration & V2 80 GB training](training/README.md) and [Colab notebooks](../notebooks/README.md) |
| EP21 | [V2 schema v3 offline evaluation & fixed rollout plans](evaluation/README.md) + [System 2 / System 1 / System 0 zero-drop safe rollout](rollout/README.md) |
| EP22 | Native full-duplex voice avatar & async sorting factory (`alice-sorting-factory v3.0.0`, standalone repo; optional local 4B VLM fine-tuning note in Open Knowledge) |
| EP23 | VLA & WAM history, flow-matching core & three-family synthesis (`SmolVLA` · `π₀.₅` · `GR00T N1.7`, benchmark below), plus adapters [G0.5](adapters/g05/README.md) & [MolmoAct2](adapters/molmoact2/README.md) |

The [historical C0/C1 experiment](recovery/README.md) preserves the earlier recovery study. Local model weights, episode data, camera settings, and calibration are stored outside Git.

---

## V2 Public Datasets (`LeRobotDataset v3.0`, `@v2.0.0`, `Apache-2.0`)

All three V2 models share the same cleaned, 6-gate-audited 3-SKU snack-sorting split (`30 fps`, `AV1`, `640×480`, `4,338` idle frames trimmed, `mean_std_drift_max = 0.0`):

| Dataset Split | Hugging Face Repo (`@v2.0.0`) | Size | Key Audit Facts |
|---|---|---|---|
| **Train (SmolVLA & GR00T)** | [`yanshi-robotics/so101-snack-sorting-v2-train`](https://huggingface.co/datasets/yanshi-robotics/so101-snack-sorting-v2-train) | `96 ep` · `28,434` frames | 3 EN prompts: 32 right (`yellow twist`), 33 middle (`pumpkin seed crisp`), 31 left (`brown macadamia`); rest `3.20%`, lead-in `<= 5` frames |
| **Train (π₀.₅ Quantile)** | [`yanshi-robotics/so101-snack-sorting-v2-train-pi05`](https://huggingface.co/datasets/yanshi-robotics/so101-snack-sorting-v2-train-pi05) | `96 ep` · `28,434` frames | Global `q01`/`q99` OOB `2.001%`; P5 state expansion yields **`0 / 35,898`** `"-1"` OOD frames across train (`28,434`) + dev (`7,464`) |
| **Shared Held-Out Dev** | [`yanshi-robotics/so101-snack-sorting-v2-dev`](https://huggingface.co/datasets/yanshi-robotics/so101-snack-sorting-v2-dev) | `24 ep` · `7,464` frames | Stratified `8 ep / task`; carry-phase GT `shoulder_pan`: `L +8.58° > M -10.79° > R -20.40°`; `h15` Do-Nothing baseline: `arm5 = 7.884°`, `gripper = 12.874%` |

---

## V2 3-Model Offline Comparison (`so101-snack-sorting-v2-dev@v2.0.0`, schema v3)

All numbers below come directly from the frozen offline evaluation curves (`192` main frames at 10%–85% progress, `24` `frame 0` rest-departure frames, `18` balanced carry-phase language-probe frames at `62.4%–62.7%` progress, `3` ODE seeds).

> **Layered Truth — Physical Rollout Boundary**: Offline dev metrics verify kinematics accuracy and fixed-frame counterfactual prompt steering only. Physical SO-101 closed-loop blind rollouts for all three V2 checkpoints are **[Pending User Physical Rollout]** (`pending_user_physical_rollout`). For a checkpoint that already completed qualitative physical SO-101 acceptance, see the V1 release [`yanshi-robotics/so101-smolvla-snack-sorting-v1`](https://huggingface.co/yanshi-robotics/so101-smolvla-snack-sorting-v1).

| Dimension / Metric | **SmolVLA V2** | **π₀.₅ V2 Full-FT (2.83B)** | **GR00T N1.7 V2 (3B)** |
|---|---|---|---|
| **Clean Release Repo (`Apache-2.0`)** | [`so101-smolvla-snack-sorting-v2`](https://huggingface.co/yanshi-robotics/so101-smolvla-snack-sorting-v2) | [`so101-pi05-snack-sorting-v2`](https://huggingface.co/yanshi-robotics/so101-pi05-snack-sorting-v2) | [`so101-groot-snack-sorting-v2`](https://huggingface.co/yanshi-robotics/so101-groot-snack-sorting-v2) |
| **Release Tag** | `v2.0.0-best-step-017500` | `v2.0.0-best-step-027000` | `v2.0.0-best-step-012500` |
| **Training Archive Repo (10 ckpts)** | [`so101-smolvla-sort-en3-v2-96ep-20261130`](https://huggingface.co/yanshi-robotics/so101-smolvla-sort-en3-v2-96ep-20261130) | [`so101-pi05-sort-en3-v2-96ep-20261130`](https://huggingface.co/yanshi-robotics/so101-pi05-sort-en3-v2-96ep-20261130) | [`so101-groot-sort-en3-v2-96ep-20261130`](https://huggingface.co/yanshi-robotics/so101-groot-sort-en3-v2-96ep-20261130) |
| **Base / VLM Backbone** | `lerobot/smolvla_base` / `SmolVLM2-500M` | `lerobot/pi05_base` / `PaliGemma-3B-224` | `nvidia/GR00T-N1.7-3B` / `Cosmos-Reason2-2B` |
| **Training Recipe (80 GB+)** | `bs=128 × 25k`, `lr=1.4e-4`, FP32 `lm_expert` + frozen VLM | `bs=32 × 30k`, `lr=2.5e-5`, Full-FT `2.83B` FP32 master + BF16 autocast + SDPA + P5 | `bs=64 × 25k`, `lr=1.4e-4`, SDPA, frozen LLM/vision + trainable projector/diffusion |
| **Peak VRAM / Final Loss** | `40.41 GiB` / `0.005` | `53.78 GiB` / `0.002` | `42.10 GiB` / `0.003` |
| **`chunk_size` / Rec. `n_action_steps`** | `50` / `30` | `50` / `30` | `40` / `30` |
| **Weights Size (`model.safetensors`)** | `1.024 GiB` (`1,099,927,592` B) | `12.983 GiB` (`13,940,522,912` B) | `11.713 GiB` (`12,576,215,296` B) |
| **Weights SHA-256** | `3c541fe3d113ab79dcafa4c9fa326107f48428820ed7b7c83194ae523bde7f8e` | `558ad29dfd1ed55de614e77f3006a463005833c4bc071b0c64241afe099c72bb` | `71e452683ed2595f49065dcb96d4db5d7d5fd7541f9939d3153e9a103b8959de` |
| **Selected Step** | **`17,500`** | **`27,000`** *(fallback)* | **`12,500`** *(fallback)* |
| **Eval Precision** | FP32 (`bf16_inference=false`) | Selective BF16 (`to_bfloat16_for_selected_params`) | FP32 (`bf16_inference=false`) |
| **`t0` Overall / Arm5 / Gripper** | `2.592°` / `2.201°` / `4.545%` (`p90 6.213°`) | **`2.309°` / `2.114°` / `3.284%`** (`p90 5.656°`) | `4.379°` / `4.242°` / `5.065%` (`p90 10.659°`) |
| **`t0_15` Arm5 MAE (`p90`) [Primary]** | `4.067°` (`10.142°`) | **`3.705°` (`9.008°`)** | `5.561°` (`13.432°`) |
| **`t0_15` Gripper MAE (`p90`)** | `6.765%` (`20.433%`) | **`6.115%` (`18.109%`)** | `7.438%` (`20.778%`) |
| **`t0_40` Arm5 / Gripper MAE** | `5.841°` / `8.446%` | **`5.160°` / `7.789%`** | `6.856°` / `8.513%` |
| **Do-Nothing Ratios `h15` (`j0–j5`)** | `[0.761, 0.302, 0.440, 0.741, 0.980, 0.525]` | **`[0.740, 0.277, 0.413, 0.697, 0.797, 0.475]`** | `[0.941, 0.429, 0.571, 0.937, 1.530, 0.578]` |
| **Do-Nothing Gate (all 6 `< 1.0`)** | **PASS** (max `wrist_roll = 0.980`) | **PASS** (max `wrist_roll = 0.797`) | **FAIL** (`wrist_roll = 1.530 >= 1.0`) |
| **`rest_departure` (`f0` `h15_arm5` / motion)** | `5.514°` / `10.946°` | `4.564°` / `10.254°` | **`3.988°`** / `7.825°` |
| **`state_ood_neg1_frames`** | N/A | **`0` (PASS)** | N/A |
| **Chunk Seam `H15` (`Δ°` / ratio)** | `0.737°` / `2.138×` | `0.766°` / `1.878×` | `0.814°` / **`1.079×`** |
| **Tail `shoulder_pan` (`L / M / R`)** | `+3.350° / -7.064° / -13.652°` | `-6.376° / -7.126° / -8.532°` | `-0.174° / -6.843° / -12.100°` |
| **`pan_spread` / `L1_LR` (`[16:40]`)** | **`17.002°` / `8.550°`** | `2.156°` / `1.293°` | `11.926°` / `4.130°` |
| **Pairwise Pan `LM / MR / LR`** | **`10.414° / 6.588° / 17.002°`** | `0.750° / 1.406° / 2.156°` | `6.669° / 5.257° / 11.926°` |
| **Monotonic `L > M > R` / `language_gate`** | `True` / **PASS** | `True` / **FAIL** (`< 3.0°`) | `True` / **PASS** |
| **3-Seed ODE Std (`arm5` / `grip`)** | **`0.2110°` / `0.2074%`** | `0.2526°` / `0.2738%` | `0.8029°` / `0.5643%` |
| **V1 `18ep dev` Cross-Gen Check** | `t0=1.048°`, `h15=1.429°`, `spread=13.466°`, **ALL GATES PASS** | Not run | Not run |
| **Offline `all_gates` Verdict** | **PASS (`true`)** | **FAIL (`false`, language gate)** | **FAIL (`false`, `wrist_roll` Do-Nothing)** |
| **Physical SO-101 Rollout** | **[Pending User Physical Rollout]** | **[Pending User Physical Rollout]** | **[Pending User Physical Rollout]** |

### Explicit `all_gates` Breakdown

A checkpoint passes `all_gates` (`_passes_all_gates` in [`VLA/evaluation/eval_dev_and_probe.py`](evaluation/eval_dev_and_probe.py)) only when **all three clauses** hold simultaneously:

1. **`language_gate_passed == True`**: On 18 balanced carry-phase frames (`[16:40]`), `pan_monotonic_strict` is true AND every prompt pair (`LM`, `MR`, `LR`) meets `|Δpan| >= 3.0°` or `L1 >= 3.0°`.
2. **`do_nothing_gate_passed == True`**: At primary horizon `t0_15`, every joint `j0–j5` achieves `MAE / Do-Nothing < 1.0`.
3. **`state_ood_neg1_frames == 0`** (when applicable to quantile-binned state models such as `pi05`).

- **SmolVLA V2 (`step 17,500`)** is the **only V2 checkpoint passing all offline gates**: frozen `SmolVLM2-500M` preserves strong prompt routing (`17.002°` tail pan spread, `LM 10.414° / MR 6.588° / LR 17.002°`) while FP32 `lm_expert` training clears all 6 Do-Nothing joint ratios (`<= 0.980`) at `1.024 GiB`.
- **π₀.₅ V2 Full-FT (`step 27,000`)** wins every pure kinematics metric (`h15_arm5 = 3.705°`, `h15_grip = 6.115%`, `h40_arm5 = 5.160°`, `wrist_roll ratio = 0.797`) and records `0` state OOD frames (`-1` eliminated completely), with strict physical monotonicity `L > M > R` across all 10 checkpoints (`3k–30k`), but fails `language_gate` (`pan_spread = 2.156° < 3.0°`, `L1_LR = 1.293° < 3.0°`) because full-FT visual features heavily dominate fixed-frame counterfactual text swaps.
- **GR00T N1.7 V2 (`step 12,500`)** passes `language_gate` on all 10 checkpoints (`2.5k–25k`, `pan_spread = 11.926°`, `L1_LR = 4.130°`), achieves the lowest frame-0 `rest_departure` MAE (`3.988°`), and has the smoothest `H15` chunk seam (`1.079×`), but fails `do_nothing_gate` solely on `wrist_roll` (`ratio = 1.530 >= 1.0`, `6.785°` vs `4.434°` baseline) while beating Do-Nothing on the other 5 joints.

See [`VLA/evaluation/README.md`](evaluation/README.md) for the full schema v3 specification and streaming Hub evaluation CLI.

---

## VLA Engineering Reality Check (Side-Question Synthesis)

A recurring engineering question after fine-tuning three VLAs (`0.45B–3B`) on `96` demonstrations is: *If small-data fine-tuning breaks open-world zero-shot generalization, why use a VLA at all instead of single-task ACT?*

1. **Be honest about small-data fine-tuning limits (catastrophic forgetting & embodiment binding)**: Fine-tuning a generalist VLA on `~96` episodes from one SO-101 tabletop rig binds the policy tightly to that specific arm calibration, dual-camera geometry, workspace lighting, and three canonical English instructions (`sort_en3`). It does **not** magically preserve open-world conversational reasoning or zero-shot unseen-object grasping. Even stronger, our V2 side-by-side comparison exposes a concrete small-data trade-off: unfreezing the full `2.83B` visual-language stack (`π₀.₅ V2 Full-FT`) yields the tightest in-distribution kinematics (`3.705°`), yet amplifies visual-shortcut anchoring under fixed-frame counterfactual prompt swaps (`2.156°` pan spread) compared to frozen-VLM architectures (`SmolVLA V2` `17.002°`, `GR00T N1.7 V2` `11.926°`).
2. **Where a language-switched System-1 VLA delivers real engineering value**: The right production pattern on a desktop arm is **not** asking one fine-tuned VLA to be a monolithic brain, but placing it cleanly inside a three-tier **System 2 + System 1 + System 0** stack ([`VLA/rollout/README.md`](rollout/README.md)):
   - **System 2 (Backend VLM / LLM)** owns open-world visual perception, bilingual dialogue, task decomposition, retry policy, and dispatches one canonical atomic English prompt (`Put the brown macadamia snack into the left box.`).
   - **System 1 (Fine-Tuned VLA)** serves as a **unified, language-switched multi-task visuomotor skill policy**: instead of loading, calibrating, and hot-swapping `N` separate single-task ACT policies, one policy package switches cleanly across semantically distinct trajectories on prompt demand while sharing low-level visuomotor priors.
   - **System 0 (Deterministic Single-Handle Safety Controller)** owns hardware physics invariants (`0 ms` torque-drop retract, 3-step anti-sweep recovery, grasp-attempt limits, stall timeout, `<35 ms` preemption) that learned neural policies cannot guarantee.
