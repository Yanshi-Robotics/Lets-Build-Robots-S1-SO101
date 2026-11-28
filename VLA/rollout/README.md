# Safe VLA Rollout — System 2 / System 1 / System 0 (Zero-Drop Handover)

This module implements the three-layer closed-loop safety harness for deploying SO-101 VLA policies (such as [`yanshi-robotics/so101-smolvla-snack-sorting-v1`](https://huggingface.co/yanshi-robotics/so101-smolvla-snack-sorting-v1)) without arm drop on handover or infinite retries on missed grasps.

## Why Three Layers?

- **System 2 (`AttemptAndStallMonitor`)**: Tracks natural rest-return completion, counts debounced grasp-attempt cycles (`gripper >= 28 deg -> <= 15 deg`, default limit `3`), detects non-rest stalls (`<= 2.5 deg/s` for `4.0 s`), enforces episode timeouts (`30.0 s`), and handles operator preemption (`return_to_rest_event`).
- **System 1 (VLA Policy)**: Memoryless closed-loop visuomotor control (`n_obs_steps = 1` for SmolVLA). Never polluted with "give up" training episodes.
- **System 0 (`SingleHandleRetractController`)**: Deterministic 3-step anti-sweep retract sharing the **same connected `SOFollower` handle**:
  1. **Zero-Drop Handover**: `Torque_Enable = 1` stays enabled continuously across the switch (`disconnect()` and `configure()` are never called), yielding a **0 ms torque-drop window**.
  2. **Step 1 (`s1_release`)**: Gently opens the gripper in place (`38 deg`) if away from rest and closed, dropping any pinched item safely.
  3. **Step 2 (`s2_lift`)**: **Freezes `shoulder_pan`** and lifts `shoulder_lift` / `elbow_flex` vertically clear of the sorting bins so the arm never sweeps sideways into obstacles.
  4. **Step 3 (`s3_center_pan` -> `s3_park_rest`)**: Centers `shoulder_pan` at clearance height, then folds smoothly into the measured `REST_POSE` (`[0.9, -103.5, 93.9, 74.1, 14.3, 1.0]`) at `<= 1.2 deg/tick` (`36 deg/s` at 30 Hz).
  5. **E-Stop Priority**: Every tick checks `estop_event` before sending the next command; if asserted, the arm freezes immediately at `Present_Position`.

## Quick CPU Verification (No Hardware Required)

```bash
python -m VLA.rollout.safe_episode_runner --mock --contract VLA/rollout/sorting_policy_contract.example.json
python -m unittest VLA/rollout/test_safe_episode_runner.py -v
```
