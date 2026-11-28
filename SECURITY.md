# Security & Hardware Safety Policy

## Physical Robot Safety (SO-101)

This repository includes scripts that interface with physical Feetech STS3215 servos on the SO-101 robot arm.

- **Always physically support the arm** before starting or stopping teleoperation, disabling torque, or switching controllers.
- **Never hot-disconnect a live arm under load**: `SOFollower` disables torque on `disconnect()` and during `configure()`. For safe mid-episode return to rest, use the single-handle System 0 retract controller (`VLA/rollout/system0_retract.py`) where `Torque_Enable = 1` stays active continuously.
- **Keep an immediate power cutoff reachable** whenever testing trained neural policies (ACT, SmolVLA, π₀.₅, GR00T) on hardware.
- **Software CI does not validate physical safety**: GitHub Actions tests only software logic on virtual/mock hardware.

## Reporting Security Issues or Accidental Credential Exposure

If you discover a security vulnerability, unsafe hardware default, or accidental credential exposure in this repository, please open a private security advisory via GitHub Security Advisories on `Yanshi-Robotics/Lets-Build-Robots-S1-SO101` rather than posting secrets publicly in an issue.
