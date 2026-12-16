# Let's Build Robots · Season 1 · SO-101

[![CI](https://github.com/Yanshi-Robotics/Lets-Build-Robots-S1-SO101/actions/workflows/vla-and-oss-ci.yml/badge.svg)](https://github.com/Yanshi-Robotics/Lets-Build-Robots-S1-SO101/actions/workflows/vla-and-oss-ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-2ea44f?style=flat-square)](LICENSE)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab?style=flat-square)
![LeRobot 0.6.1](https://img.shields.io/badge/LeRobot-0.6.1-ffcc4d?style=flat-square)
[![HF Models V2](https://img.shields.io/badge/HF_Models-Sorting_V2_3xVLA-ff9d00?style=flat-square)](https://huggingface.co/yanshi-robotics/so101-smolvla-snack-sorting-v2)

<a href="README.md"><img src="https://img.shields.io/badge/Language-English-2f81f7?style=flat-square" alt="English"></a>
<a href="docs/i18n/zh/README.md"><img src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-e67e22?style=flat-square" alt="简体中文"></a>

Open-source course programs, Colab VLA training templates, and safe closed-loop rollout tools for Season 1 of *Let's Build Robots* on the LeRobot SO-101 arm. Release: [v0.2.1](CHANGELOG.md).

---

## Overview

Season 1 starts with assembling two SO-101 arms and progresses through teleoperation, kinematics, ACT imitation learning, and language-conditioned VLA snack sorting (`SmolVLA`, `π₀.₅`, `GR00T N1.7`). Each lesson at the [Yanshi Robotics Learning Center](https://www.yanshirobotics.com/learn/lets-build-robots/season-1) maps directly to paths in this unified repository; downstream task-specific applications (such as `alice-sorting-factory` and future serving apps) live in separate standalone repositories.

Maintained by [Jeff Liu](https://github.com/jeffliulab) in close collaboration with **Antigravity (Google DeepMind)** (VLA curation diagnostics, counterfactual language validation, Colab benchmark pipeline, and System 2/1/0 safe-retract architecture), alongside contributions from [Claude Code](https://github.com/claude) and [OpenAI Codex](https://github.com/codex). Jeff performed all physical SO-101 hardware validation.

---

## Public Models & Colab Notebooks

Three pure-inference V2 VLA models (`Apache-2.0`, zero optimizer state) trained on `yanshi-robotics/so101-snack-sorting-v2-{train,train-pi05}@v2.0.0` (96 ep) and scored on `so101-snack-sorting-v2-dev@v2.0.0` (24 ep, schema v3; full metrics and SHA-256s in [VLA/README.md](VLA/README.md)):

| Public Model (`yanshi-robotics/...`) | Best Step / Size | `h15_arm5` / `pan_spread` | Offline Gates & Physical Status |
|---|---|---|---|
| [so101-smolvla-snack-sorting-v2](https://huggingface.co/yanshi-robotics/so101-smolvla-snack-sorting-v2) | `017500` · `1.024 GiB` | `4.067°` / `17.002°` | `all_gates PASS` · `[Pending Physical Rollout]` |
| [so101-pi05-snack-sorting-v2](https://huggingface.co/yanshi-robotics/so101-pi05-snack-sorting-v2) | `027000` · `12.983 GiB` | `3.705°` / `2.156°` | `OOD 0`, `lang FAIL (<3°)` · `[Pending Physical Rollout]` |
| [so101-groot-snack-sorting-v2](https://huggingface.co/yanshi-robotics/so101-groot-snack-sorting-v2) | `012500` · `11.713 GiB` | `5.561°` / `11.926°` | `lang PASS`, `wrist_roll DN 1.530` · `[Pending Physical Rollout]` |

The V1 baseline [so101-smolvla-snack-sorting-v1](https://huggingface.co/yanshi-robotics/so101-smolvla-snack-sorting-v1) (`v1.0.0-best-step-015000`) passed qualitative physical SO-101 acceptance. Run pure inference with `lerobot-rollout` (never `lerobot-record`), or wrap it with our single-handle zero-drop [System 2/1/0 safe rollout](VLA/rollout/README.md):

```bash
lerobot-rollout --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=so101_follower --policy.path=yanshi-robotics/so101-smolvla-snack-sorting-v2 --policy.device=cuda --task="Put the brown macadamia snack into the left box." --duration_s=25
```

Cloud training templates for EP20–EP21 and EP23 (`SmolVLA`, `π₀.₅`, `GR00T N1.7`, and the V2 serial 80 GB benchmark) live in [notebooks/README.md](notebooks/README.md) with one-click Open-in-Colab badges.

---

## What's in the repository

- **Assembly & Control**: `Bringup/`, `Teleop/` (supervised Linux torque shutdown), `Cartesian/` (URDF IK/FK via `placo`), and `Cameras/`.
- **ACT Imitation Learning**: `ACT-1-Pick/` (training, exact metrics, camera fine-tuning) and [autoDL](autoDL/README.md).
- **VLA & Safe Rollout**: [VLA/](VLA/README.md) (`collection/`, `training/`, `evaluation/`, `adapters/`, `recovery/`, and [rollout/](VLA/rollout/README.md) single-handle System 0 zero-drop retract) plus [notebooks/](notebooks/README.md) and `VLM/`.
- **Index & Governance**: [docs/course-map.md](docs/course-map.md), [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and [CITATION.cff](CITATION.cff).

Published lesson paths remain stable. Local calibration (`calibration/`), `cameras.json`, downloaded URDF assets (`models/`), raw datasets, and `.venv/` stay outside Git.

---

## Installation

Python 3.12 and LeRobot 0.6.1 inside a virtual environment at the repository root:

| System | Create | Activate |
|---|---|---|
| Linux, macOS | `python3.12 -m venv .venv` | `source .venv/bin/activate` |
| Windows 11 | `py -3.12 -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |

Each command is written on one line for PowerShell compatibility:

```bash
python -m pip install --upgrade pip
python -m pip install "lerobot[feetech]==0.6.1"
python -m pip install "viser[urdf]==1.1.0" "lerobot[kinematics,feetech]==0.6.1" "cmeel-urdfdom==4.0.1" "cmeel-tinyxml2==10.0.0"
python -m pip install "lerobot[core_scripts,feetech]==0.6.1"
python -m pip check
```

For Lesson 9 on macOS/Windows add `python -m pip install "lerobot[gamepad,feetech]==0.6.1"`. For VLA inference or training add `python -m pip install "lerobot[smolvla,feetech]==0.6.1"` (or see `requirements/`).

Two platform notes: Lesson 8 (`placo`) publishes Linux and macOS wheels only (no Windows wheel); on Windows, verify `torch.cuda.is_available()` and install a CUDA wheel if needed ([lerobot#4093](https://github.com/huggingface/lerobot/issues/4093)). Download the pinned SO-101 URDF once:

```bash
python Cartesian/fetch_model.py --model-dir models/so101
```

---

## Running & Testing

Run commands from the repository root after activating `.venv`:

```bash
python Cartesian/cartesian_control.py --model-dir models/so101 --model-only
python tests/test_bringup.py
python Cartesian/test_cartesian.py --model-dir models/so101
python -m unittest VLA/rollout/test_safe_episode_runner.py -v
python -m VLA.rollout.safe_episode_runner --mock --contract VLA/rollout/sorting_policy_contract.example.json
```

None of the test commands open a serial port. Software CI validates Linux, macOS, Windows, VLA/System 0 logic, notebooks, and OSS hygiene on every push; physical hardware validation is conducted separately on Linux.

---

## Stopping a Session

On Linux, supervise teleoperation via `Teleop/so101_shutdown_debug.py` ([Shutdown instructions](docs/teleop-shutdown.md)) and always physically support both arms before cutting torque. Press Ctrl+C once and wait for `Evidence saved:`. For manual recovery:

```bash
python Teleop/so101_shutdown_debug.py release --from-run "$RUN_DIR"
```

During VLA deployment, avoid disconnecting `SOFollower` mid-air (disconnecting disables torque). Use the single-handle System 0 retract controller (`VLA/rollout/system0_retract.py`) to transition seamlessly from policy control to rest with a 0 ms torque-drop window.

---

## License

Licensed under the [Apache License 2.0](LICENSE). Upstream dependencies [huggingface/lerobot](https://github.com/huggingface/lerobot) and [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) are also Apache-2.0.
