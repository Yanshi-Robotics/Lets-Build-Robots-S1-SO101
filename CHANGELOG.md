# Changelog

## [0.2.1] - 2026-12-03

### Added

- Add the complete V2 80 GB+ serial 3-model training wrappers (`VLA/training/run_smolvla_v2_train.py`, `run_pi05_v2_train.py`, `build_sorting_v2_notebook.py`) and generalized self-contained Colab template (`notebooks/vla_sorting_v2_serial_colab.ipynb`) with 0-CU Hugging Face namespace ownership guards, Watchdog v2, DiskGuard v3, and streaming Hub tag evaluation (`--stream-hub-tags`).
- Add 4 CPU regression unit tests in `VLA/evaluation/test_eval_dev_and_probe.py` covering selective BF16 loading for `pi05`, `check_bf16_inference_parity()` selective BF16 + `torch.autocast` and `>= 0.1°` failure rejection, single-joint `wrist_roll` Do-Nothing gate failure with lowest-`h15_arm5_mae_deg` fallback, and strict-monotonic sub-threshold (`< 3.0°`) language-gate rejection.
- Publish three clean pure-inference V2 VLA models (`Apache-2.0`, zero optimizer state) trained on `yanshi-robotics/so101-snack-sorting-v2-{train,train-pi05}@v2.0.0` (96 ep) and benchmarked on `so101-snack-sorting-v2-dev@v2.0.0` (24 ep, schema v3; physical SO-101 hardware rollouts remain `[Pending Physical Rollout]`):
  - [`yanshi-robotics/so101-smolvla-snack-sorting-v2`](https://huggingface.co/yanshi-robotics/so101-smolvla-snack-sorting-v2) (`v2.0.0-best-step-017500`, `1.024 GiB`; `h15_arm5 4.067°`, `pan_spread 17.002°`, `all_gates PASS`).
  - [`yanshi-robotics/so101-pi05-snack-sorting-v2`](https://huggingface.co/yanshi-robotics/so101-pi05-snack-sorting-v2) (`v2.0.0-best-step-027000`, `12.983 GiB`; `h15_arm5 3.705°`, `state_ood_neg1_frames 0`, `pan_spread 2.156° < 3.0°`, fallback selection).
  - [`yanshi-robotics/so101-groot-snack-sorting-v2`](https://huggingface.co/yanshi-robotics/so101-groot-snack-sorting-v2) (`v2.0.0-best-step-012500`, `11.713 GiB`; `h15_arm5 5.561°`, `pan_spread 11.926°`, `wrist_roll` Do-Nothing ratio `1.530 >= 1.0`, fallback selection).

### Fixed

- Fix `--bf16-inference` and `check_bf16_inference_parity()` in `VLA/evaluation/eval_dev_and_probe.py` (and re-sync the SHA-256 embedded payload in `notebooks/vla_sorting_v2_serial_colab.ipynb`) to use `paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")` + `torch.autocast` for `pi05`, matching native `lerobot-rollout` BF16 behavior instead of blanket `policy.to(torch.bfloat16)`.

### Changed

- Upgrade `VLA/evaluation/README.md` to V2 schema v3 (`t0`/`t0_15`/`t0_40`, split `arm5_mae_deg` vs `gripper_mae_pct`, exact 3-clause `_passes_all_gates`, fallback rule, `--stream-hub-tags`, and opposite `π₀.₅` vs `GR00T N1.7` gate failure diagnostics).
- Upgrade `VLA/README.md` with the complete V2 3-model offline comparison table, public dataset/model links, explicit `all_gates` breakdown, layered physical rollout boundary, and a concise VLA engineering reality check.
- Sync `notebooks/README.md` to Season 1 `EP20–EP24` and the V2 80 GB serial training recipe, and update bilingual root READMEs (`README.md`, `docs/i18n/zh/README.md`) to showcase the three V2 public model releases.

## [0.2.0] - 2026-11-28

### Added

- Merge the complete VLA toolchain (`VLA/`, `VLM/`, `notebooks/`, `requirements/`) into the unified Season 1 SO-101 repository under the Apache License 2.0 (`LICENSE`, `CITATION.cff`, `CONTRIBUTING.md`, `SECURITY.md`).
- Add `VLA/rollout/` implementing the single-handle zero-drop **System 2 / System 1 / System 0** safe-retract framework (`system0_retract.py`, `safe_episode_runner.py`, `sorting_policy_contract.example.json`, `test_safe_episode_runner.py`) with 3-step anti-sweep recovery, 3-attempt grasp counter, 4 s non-rest stall detection, and `<35 ms` mid-episode preemption.
- Add four Colab training templates (`notebooks/`) for SmolVLA, π₀.₅, GR00T N1.7, and the serial 3-model A100 80 GB benchmark, all linked to the unified repository.
- Add `.github/workflows/vla-and-oss-ci.yml` (zizmor pedantic compliant) covering System 2/1/0 tests, VLA/ACT unit tests, notebook JSON/AST validation, and zero-leak OSS hygiene checks.
- Publish the pure-inference SmolVLA checkpoint [`yanshi-robotics/so101-smolvla-snack-sorting-v1`](https://huggingface.co/yanshi-robotics/so101-smolvla-snack-sorting-v1) (`v1.0.0-best-step-015000`, `Apache-2.0`; offline `sort_dev MAE 2.413°`, `L1_LR 17.650°`; physical SO-101 qualitative pass).

### Changed

- Re-license the repository from all rights reserved to `Apache-2.0`.
- Update bilingual root READMEs to fix rollout CLI documentation (`lerobot-rollout`), reflect the merged repository structure, and credit Jeff Liu and Antigravity (Google DeepMind) alongside Claude Code and OpenAI Codex.

## [0.1.2] - 2026-10-12

### Fixed

- Limit the legacy wrapper's two real process-group tests to POSIX systems. The v0.1.1 Windows CI run incorrectly expected that unsupported wrapper to launch a controller.
- Add a regression that verifies an unsupported platform starts no child, attempts no release and reports the POSIX requirement with a failure code.

The control, signal, release and tracing implementation is unchanged from v0.1.1. This patch corrects the test contract; it does not add Windows shutdown support. The operator-confirmed Linux recovery results and known limits below still apply. The published v0.1.1 tag is preserved.

## [0.1.1] - 2026-10-12

### Fixed

- Add a Linux teleoperation supervisor that forwards the first Ctrl+C once to its own child process group. The cleanup deadline starts at the stop request, allowing sessions to run longer than the cleanup timeout.
- Confirm that the child process group has exited and both serial ports are idle before opening a bus for additional torque release. Refuse release when ownership is unknown or shutdown required forced termination.
- Release each motor independently and check all six torque registers in three verification rounds. A failed motor does not prevent an attempt on the remaining motors.
- Distinguish intentional Ctrl+C and normal completion from startup, runtime and external-signal failures. Fault cleanup preserves the existing torque state, including through upstream destructors, and keeps the original failure code.
- Suppress upstream configuration's automatic torque re-enable while an exception is propagating. A partially enabled arm remains a fault requiring explicit recovery.

### Added

- `Teleop/so101_shutdown_debug.py` provides supervised teleoperation, standalone manual release using saved port identities, and operator observations.
- `Teleop/_shutdown_trace.py` records serial packets, communication errors, register snapshots, cleanup callers, process ownership and installed source hashes without changing the installed LeRobot files.
- Offline regression tests and real LeRobot integration tests against emulated servo buses cover normal completion, terminal Ctrl+C, cleanup failures, runtime communication failures and manual recovery.
- [Shutdown instructions](docs/teleop-shutdown.md) describe the supported entry point and recovery procedure.

### Validation and scope

On 2026-10-12, the operator confirmed physical release after standalone manual recovery and after a successful teleoperation session stopped with Ctrl+C. The manual recovery changed the follower's remaining enabled motors 1 and 2 to OFF. A separate read-only check received all six follower positions in 30 rounds. The Ctrl+C run forwarded one SIGINT, exited without forced termination and finished with all torque verification samples OFF.

In that successful Ctrl+C run, upstream cleanup had already disabled torque before the supervisor's additional release. The result verifies the complete path; it does not establish which change alone explains earlier powered-but-stiff incidents. An earlier startup timeout while enabling follower motor 3 remains unexplained.

The supervised entry point supports Linux with the pinned dependencies in the instructions. Windows, macOS, recording and Cartesian shutdown are outside this release's physical acceptance. The legacy `Bringup/so101_run.py` is not the validated entry point: it can still perform additional release after a child fault. Full safety work planned for v0.2.0 remains separate.

[0.1.2]: https://github.com/Yanshi-Robotics/Lets-Build-Robots-S1-SO101/releases/tag/v0.1.2
[0.1.1]: https://github.com/Yanshi-Robotics/Lets-Build-Robots-S1-SO101/releases/tag/v0.1.1
