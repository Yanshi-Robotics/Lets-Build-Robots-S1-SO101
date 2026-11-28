"""System 0: Single-handle zero-drop deterministic 3-step Safe Retract for SO-101.

Why single-handle matters on Feetech STS3215 servos (LeRobot 0.6.1):
- `SOFollowerConfig.disable_torque_on_disconnect = True` kills holding torque on disconnect.
- `SOFollower.configure()` starts with `with self.bus.torque_disabled():`, killing torque on reconnect.
- Keeping ONE live `SOFollower` handle with `Torque_Enable = 1` continuous and switching ONLY
  the action source from System 1 (VLA) to System 0 (rate-limited trajectory) yields a 0 ms
  torque-drop window and zero arm sag.

Trajectory phases (anti-sweep):
  Step 0 (Bumpless anchor): Read live Present_Position -> zero step jump.
  Step 1 (`s1_release`): If away from rest and gripper closed, open to release held object in place.
  Step 2 (`s2_lift`): Freeze `shoulder_pan`; lift shoulder/elbow vertically clear of bins.
  Step 3 (`s3_park_rest`): Center `shoulder_pan` at clearance height, then fold smoothly to REST_POSE.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Literal, Protocol, Sequence

JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

# Measured median rest pose across 72 balanced sort_train demonstrations (deg).
DEFAULT_REST_POSE_DEG: tuple[float, ...] = (0.9, -103.5, 93.9, 74.1, 14.3, 1.0)

# High-altitude bin-clearing transit pose (shoulder_pan is always inherited from live q0!).
DEFAULT_CLEARANCE_POSE_DEG: tuple[float, ...] = (0.9, -12.0, 18.0, 48.0, 14.3, 2.0)

RetractPhase = Literal["s1_release", "s2_lift", "s3_center_pan", "s3_park_rest", "done", "estop_preempted"]


class SingleHandleArmProtocol(Protocol):
    """Minimal single-handle robot interface shared by System 1 (VLA) and System 0."""

    def read_joints_deg(self) -> list[float]:
        """Read current 6-DoF joint angles in degrees without altering Torque_Enable."""

    def send_joints_deg(self, targets_deg: Sequence[float], *, max_step_deg: float) -> list[float]:
        """Send slew-limited Goal_Position targets while Torque_Enable stays 1."""

    def hold_current_position(self) -> list[float]:
        """Freeze Goal_Position at live Present_Position (torque remains enabled)."""


@dataclass(frozen=True)
class RetractConfig:
    rest_pose_deg: tuple[float, ...] = DEFAULT_REST_POSE_DEG
    clearance_lift_deg: float = -12.0
    clearance_elbow_deg: float = 18.0
    clearance_wrist_flex_deg: float = 48.0
    control_hz: float = 30.0
    max_step_deg_per_tick: float = 1.2  # 36 deg/s at 30 Hz
    release_gripper_open_deg: float = 38.0
    release_gripper_closed_threshold_deg: float = 25.0
    release_gripper_settle_deg: float = 2.0
    release_hold_ticks: int = 8  # ~0.27 s at 30 Hz
    near_rest_arm_tol_deg: float = 15.0
    goal_tol_deg: float = 1.5
    max_total_ticks: int = 450  # 15 s hard safety bound at 30 Hz
    real_time_sleep: bool = True


@dataclass
class RetractResult:
    reached_rest: bool
    reason: str
    phases_executed: list[str] = field(default_factory=list)
    ticks: int = 0
    elapsed_s: float = 0.0
    max_observed_step_deg: float = 0.0
    final_joints_deg: list[float] = field(default_factory=list)
    max_rest_error_deg: float = 0.0


def _max_abs_diff(a: Sequence[float], b: Sequence[float], count: int = 6) -> float:
    return max(abs(float(a[i]) - float(b[i])) for i in range(count))


def _slew_step(current: Sequence[float], target: Sequence[float], max_step_deg: float) -> tuple[list[float], float]:
    nxt: list[float] = []
    peak = 0.0
    for c, t in zip(current, target):
        delta = float(t) - float(c)
        if delta > max_step_deg:
            delta = max_step_deg
        elif delta < -max_step_deg:
            delta = -max_step_deg
        peak = max(peak, abs(delta))
        nxt.append(float(c) + delta)
    return nxt, peak


class SingleHandleRetractController:
    """Deterministic 3-step anti-sweep Safe Retract sharing the live SO-101 handle."""

    def __init__(self, config: RetractConfig | None = None) -> None:
        self.config = config or RetractConfig()

    def execute(
        self,
        arm: SingleHandleArmProtocol,
        *,
        estop_event: threading.Event | None = None,
        on_tick: Callable[[str, list[float], int], None] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> RetractResult:
        cfg = self.config
        dt = 1.0 / max(cfg.control_hz, 1.0)
        t_start = clock_fn()

        # Step 0: Bumpless anchor directly from live Present_Position (Torque_Enable stays 1).
        q_cmd = [float(v) for v in arm.read_joints_deg()]
        if len(q_cmd) != 6:
            raise ValueError(f"Expected 6 joint angles, got {len(q_cmd)}")

        rest = list(cfg.rest_pose_deg)
        phases_executed: list[str] = []
        ticks = 0
        max_step_seen = 0.0

        def _check_estop() -> bool:
            if estop_event is not None and estop_event.is_set():
                arm.hold_current_position()
                return True
            return False

        def _drive_to(phase_name: str, goal: Sequence[float], *, hold_ticks: int = 0) -> bool:
            nonlocal q_cmd, ticks, max_step_seen
            if not phases_executed or phases_executed[-1] != phase_name:
                phases_executed.append(phase_name)
            while ticks < cfg.max_total_ticks:
                if _check_estop():
                    return False
                t0 = clock_fn()
                nxt, step_peak = _slew_step(q_cmd, goal, cfg.max_step_deg_per_tick)
                max_step_seen = max(max_step_seen, step_peak)
                applied = arm.send_joints_deg(nxt, max_step_deg=cfg.max_step_deg_per_tick)
                q_cmd = [float(v) for v in applied]
                ticks += 1
                if on_tick is not None:
                    on_tick(phase_name, list(q_cmd), ticks)
                if _max_abs_diff(q_cmd, goal, 6) <= cfg.goal_tol_deg:
                    break
                if cfg.real_time_sleep:
                    rem = dt - (clock_fn() - t0)
                    if rem > 0:
                        sleep_fn(rem)
            for _ in range(hold_ticks):
                if ticks >= cfg.max_total_ticks or _check_estop():
                    return False
                t0 = clock_fn()
                applied = arm.send_joints_deg(q_cmd, max_step_deg=cfg.max_step_deg_per_tick)
                q_cmd = [float(v) for v in applied]
                ticks += 1
                if on_tick is not None:
                    on_tick(phase_name, list(q_cmd), ticks)
                if cfg.real_time_sleep:
                    rem = dt - (clock_fn() - t0)
                    if rem > 0:
                        sleep_fn(rem)
            return True

        away_from_rest = _max_abs_diff(q_cmd, rest, count=5) > cfg.near_rest_arm_tol_deg

        # Step 1: In-place gentle gripper open to release any grasped item before moving arm.
        if away_from_rest and q_cmd[5] < cfg.release_gripper_closed_threshold_deg:
            open_goal = list(q_cmd)
            open_goal[5] = cfg.release_gripper_open_deg
            if not _drive_to("s1_release", open_goal, hold_ticks=cfg.release_hold_ticks):
                return self._finish(
                    reached=False,
                    reason="estop_preempted",
                    phases=phases_executed,
                    ticks=ticks,
                    elapsed_s=clock_fn() - t_start,
                    max_step=max_step_seen,
                    q_final=q_cmd,
                    rest=rest,
                )
            settle_goal = list(q_cmd)
            settle_goal[5] = cfg.release_gripper_settle_deg
            if not _drive_to("s1_release", settle_goal):
                return self._finish(
                    reached=False,
                    reason="estop_preempted",
                    phases=phases_executed,
                    ticks=ticks,
                    elapsed_s=clock_fn() - t_start,
                    max_step=max_step_seen,
                    q_final=q_cmd,
                    rest=rest,
                )

        # Step 2: Vertical lift clearance above bins with shoulder_pan STRICTLY FROZEN.
        if away_from_rest:
            pan_frozen = q_cmd[0]
            lift_goal = [
                pan_frozen,
                cfg.clearance_lift_deg,
                cfg.clearance_elbow_deg,
                cfg.clearance_wrist_flex_deg,
                rest[4],
                cfg.release_gripper_settle_deg,
            ]
            if not _drive_to("s2_lift", lift_goal):
                return self._finish(
                    reached=False,
                    reason="estop_preempted",
                    phases=phases_executed,
                    ticks=ticks,
                    elapsed_s=clock_fn() - t_start,
                    max_step=max_step_seen,
                    q_final=q_cmd,
                    rest=rest,
                )

            # Step 3a: Center shoulder_pan safely at clearance altitude before folding down.
            if abs(q_cmd[0] - rest[0]) > cfg.goal_tol_deg:
                center_goal = list(q_cmd)
                center_goal[0] = rest[0]
                if not _drive_to("s3_center_pan", center_goal):
                    return self._finish(
                        reached=False,
                        reason="estop_preempted",
                        phases=phases_executed,
                        ticks=ticks,
                        elapsed_s=clock_fn() - t_start,
                        max_step=max_step_seen,
                        q_final=q_cmd,
                        rest=rest,
                    )

        # Step 3b: Smooth slew-limited fold into REST_POSE (holding torque stays enabled).
        if not _drive_to("s3_park_rest", rest):
            return self._finish(
                reached=False,
                reason="estop_preempted",
                phases=phases_executed,
                ticks=ticks,
                elapsed_s=clock_fn() - t_start,
                max_step=max_step_seen,
                q_final=q_cmd,
                rest=rest,
            )

        err = _max_abs_diff(q_cmd, rest, 6)
        reached = err <= cfg.goal_tol_deg + 0.5
        return self._finish(
            reached=reached,
            reason="retracted_to_rest" if reached else "max_ticks_exceeded",
            phases=phases_executed,
            ticks=ticks,
            elapsed_s=clock_fn() - t_start,
            max_step=max_step_seen,
            q_final=q_cmd,
            rest=rest,
        )

    @staticmethod
    def _finish(
        *,
        reached: bool,
        reason: str,
        phases: list[str],
        ticks: int,
        elapsed_s: float,
        max_step: float,
        q_final: list[float],
        rest: Sequence[float],
    ) -> RetractResult:
        return RetractResult(
            reached_rest=reached,
            reason=reason,
            phases_executed=list(phases),
            ticks=ticks,
            elapsed_s=round(elapsed_s, 4),
            max_observed_step_deg=round(max_step, 4),
            final_joints_deg=[round(v, 3) for v in q_final],
            max_rest_error_deg=round(_max_abs_diff(q_final, rest, 6), 3),
        )
