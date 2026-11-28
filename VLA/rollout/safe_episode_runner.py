#!/usr/bin/env python3
"""System 2 + System 1 + System 0 safe episode runner for SO-101 VLA policies.

Layers in one process sharing ONE connected SOFollower handle (0 ms torque-drop window):
  - System 2 (Monitor): Tracks rest-return completion, grasp-attempt cycle count (default 3),
    non-rest stall detection (default 4.0 s), max episode duration (default 30.0 s), and
    mid-episode operator preemption (`return_to_rest_event` / `estop_event`).
  - System 1 (VLA Policy): Outputs 6-DoF action targets while active.
  - System 0 (Safe Retract): On failure, retry exhaustion, stall, timeout, or explicit
    `return_to_rest` preemption, seamlessly takes over the SAME live arm handle with
    `Torque_Enable = 1` intact and executes `s1_release -> s2_lift -> s3_park_rest`.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from .system0_retract import (
    DEFAULT_REST_POSE_DEG,
    JOINT_NAMES,
    RetractConfig,
    RetractResult,
    SingleHandleArmProtocol,
    SingleHandleRetractController,
)


@dataclass(frozen=True)
class AttemptAndStallConfig:
    rest_pose_deg: tuple[float, ...] = DEFAULT_REST_POSE_DEG
    leave_rest_threshold_deg: float = 22.0
    return_rest_threshold_deg: float = 10.0
    min_active_s: float = 4.5
    rest_stable_s: float = 0.6
    # Grasp cycle detection (calibrated from 72 sort_train episodes: open peak 39.7-73.5 deg).
    grasp_open_threshold_deg: float = 28.0
    grasp_close_threshold_deg: float = 15.0
    grasp_debounce_s: float = 2.0
    max_grasp_attempts: int = 3
    # Non-rest stall detection.
    stall_speed_deg_per_s: float = 2.5
    stall_duration_s: float = 4.0
    # Hard episode ceiling.
    max_run_s: float = 30.0


@dataclass
class MonitorDecision:
    stop: bool
    reason: str
    needs_system0_retract: bool
    grasp_attempts: int


class AttemptAndStallMonitor:
    """System 2 runtime monitor for early-stop, retry exhaustion, stall, and timeout."""

    def __init__(self, config: AttemptAndStallConfig | None = None) -> None:
        self.config = config or AttemptAndStallConfig()
        self.reset()

    def reset(self) -> None:
        self._left_rest = False
        self._rest_hold_s = 0.0
        self._gripper_was_open = False
        self._last_attempt_t = -1e9
        self.grasp_attempts = 0
        self._prev_joints: list[float] | None = None
        self._prev_t: float | None = None
        self._stall_s = 0.0

    def update(self, joints_deg: Sequence[float], elapsed_s: float) -> MonitorDecision:
        cfg = self.config
        arm_diff = max(abs(float(joints_deg[i]) - cfg.rest_pose_deg[i]) for i in range(5))
        dt = 0.0 if self._prev_t is None else max(0.0, elapsed_s - self._prev_t)

        if arm_diff >= cfg.leave_rest_threshold_deg:
            self._left_rest = True

        # 1. Natural rest-return completion (early stop success).
        if self._left_rest and elapsed_s >= cfg.min_active_s:
            if arm_diff <= cfg.return_rest_threshold_deg:
                self._rest_hold_s += dt
                if self._rest_hold_s >= cfg.rest_stable_s:
                    self._record_prev(joints_deg, elapsed_s)
                    return MonitorDecision(
                        stop=True,
                        reason="early_stop_rest",
                        needs_system0_retract=False,
                        grasp_attempts=self.grasp_attempts,
                    )
            else:
                self._rest_hold_s = 0.0

        # 2. Grasp attempt cycle counting (open >= 28 deg -> close <= 15 deg, debounced 2 s).
        grip = float(joints_deg[5])
        if grip >= cfg.grasp_open_threshold_deg:
            self._gripper_was_open = True
        elif self._gripper_was_open and grip <= cfg.grasp_close_threshold_deg:
            if elapsed_s - self._last_attempt_t >= cfg.grasp_debounce_s:
                self.grasp_attempts += 1
                self._last_attempt_t = elapsed_s
            self._gripper_was_open = False
            if self.grasp_attempts >= cfg.max_grasp_attempts:
                self._record_prev(joints_deg, elapsed_s)
                return MonitorDecision(
                    stop=True,
                    reason="retry_limit_exceeded",
                    needs_system0_retract=True,
                    grasp_attempts=self.grasp_attempts,
                )

        # 3. Non-rest stall detection (arm stuck away from rest moving <= 2.5 deg/s for 4 s).
        if self._prev_joints is not None and dt > 0.0 and arm_diff > cfg.return_rest_threshold_deg:
            max_vel = max(abs(float(joints_deg[i]) - self._prev_joints[i]) for i in range(6)) / dt
            if max_vel <= cfg.stall_speed_deg_per_s:
                self._stall_s += dt
                if self._stall_s >= cfg.stall_duration_s:
                    self._record_prev(joints_deg, elapsed_s)
                    return MonitorDecision(
                        stop=True,
                        reason="non_rest_stall",
                        needs_system0_retract=True,
                        grasp_attempts=self.grasp_attempts,
                    )
            else:
                self._stall_s = 0.0
        else:
            self._stall_s = 0.0

        # 4. Hard episode timeout.
        if elapsed_s >= cfg.max_run_s:
            self._record_prev(joints_deg, elapsed_s)
            return MonitorDecision(
                stop=True,
                reason="max_duration_timeout",
                needs_system0_retract=arm_diff > cfg.return_rest_threshold_deg,
                grasp_attempts=self.grasp_attempts,
            )

        self._record_prev(joints_deg, elapsed_s)
        return MonitorDecision(
            stop=False,
            reason="running",
            needs_system0_retract=False,
            grasp_attempts=self.grasp_attempts,
        )

    def _record_prev(self, joints_deg: Sequence[float], elapsed_s: float) -> None:
        self._prev_joints = [float(v) for v in joints_deg]
        self._prev_t = elapsed_s


class SimulatedSO101Handle:
    """Physics-faithful virtual SO-101 handle auditing torque continuity and slew limits."""

    def __init__(self, initial_joints_deg: Sequence[float] = DEFAULT_REST_POSE_DEG) -> None:
        self.joints_deg: list[float] = [float(v) for v in initial_joints_deg]
        self.torque_enabled: bool = True
        self.torque_drop_count: int = 0
        self.disconnect_count: int = 0
        self.configure_count: int = 0
        self.hold_count: int = 0
        self.command_history: list[list[float]] = []

    def read_joints_deg(self) -> list[float]:
        return list(self.joints_deg)

    def send_joints_deg(self, targets_deg: Sequence[float], *, max_step_deg: float) -> list[float]:
        if not self.torque_enabled:
            self.torque_drop_count += 1
        nxt: list[float] = []
        for cur, tgt in zip(self.joints_deg, targets_deg):
            delta = max(-max_step_deg, min(max_step_deg, float(tgt) - cur))
            nxt.append(cur + delta)
        self.joints_deg = nxt
        self.command_history.append(list(nxt))
        return list(nxt)

    def hold_current_position(self) -> list[float]:
        self.hold_count += 1
        return list(self.joints_deg)


@dataclass
class EpisodeOutcome:
    task: str
    reason: str
    steps: int
    grasp_attempts: int
    elapsed_s: float
    retract_triggered: bool
    retract_result: RetractResult | None = None
    preempt_latency_ms: float | None = None
    trace: list[str] = field(default_factory=list)


class SafeEpisodeRunner:
    """Orchestrates System 1 policy execution with instant System 0 zero-drop takeover."""

    def __init__(
        self,
        *,
        monitor_config: AttemptAndStallConfig | None = None,
        retract_config: RetractConfig | None = None,
        control_hz: float = 30.0,
        policy_max_step_deg: float = 8.0,
        real_time_sleep: bool = True,
    ) -> None:
        self.monitor = AttemptAndStallMonitor(monitor_config)
        self.retract = SingleHandleRetractController(retract_config)
        self.control_hz = control_hz
        self.policy_max_step_deg = policy_max_step_deg
        self.real_time_sleep = real_time_sleep

    def run_episode(
        self,
        arm: SingleHandleArmProtocol,
        policy_step_fn: Callable[[list[float], int, float], Sequence[float]],
        *,
        task: str,
        return_to_rest_event: threading.Event | None = None,
        estop_event: threading.Event | None = None,
        preempt_requested_at_ref: list[float] | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> EpisodeOutcome:
        self.monitor.reset()
        dt = 1.0 / max(self.control_hz, 1.0)
        t_start = clock_fn()
        step = 0
        trace: list[str] = ["system1_start"]
        stop_reason = "completed"
        need_retract = False
        preempt_latency_ms: float | None = None

        while True:
            t_tick = clock_fn()
            elapsed = t_tick - t_start if self.real_time_sleep else step * dt

            if estop_event is not None and estop_event.is_set():
                arm.hold_current_position()
                trace.append("estop_latched")
                return EpisodeOutcome(
                    task=task,
                    reason="estop_preempted",
                    steps=step,
                    grasp_attempts=self.monitor.grasp_attempts,
                    elapsed_s=round(elapsed, 4),
                    retract_triggered=False,
                    trace=trace,
                )

            if return_to_rest_event is not None and return_to_rest_event.is_set():
                if preempt_requested_at_ref:
                    preempt_latency_ms = round((clock_fn() - preempt_requested_at_ref[0]) * 1000.0, 3)
                stop_reason = "operator_return_to_rest"
                need_retract = True
                trace.append("system0_preempt_takeover")
                break

            q_now = arm.read_joints_deg()
            decision = self.monitor.update(q_now, elapsed)
            if decision.stop:
                stop_reason = decision.reason
                need_retract = decision.needs_system0_retract
                trace.append(f"monitor_stop:{decision.reason}")
                break

            target = policy_step_fn(q_now, step, elapsed)
            arm.send_joints_deg(target, max_step_deg=self.policy_max_step_deg)
            step += 1

            if self.real_time_sleep:
                rem = dt - (clock_fn() - t_tick)
                if rem > 0:
                    sleep_fn(rem)

        retract_res: RetractResult | None = None
        if need_retract:
            trace.append("system0_retract_begin")
            retract_res = self.retract.execute(
                arm,
                estop_event=estop_event,
                sleep_fn=sleep_fn,
                clock_fn=clock_fn,
            )
            trace.append(f"system0_retract_end:{retract_res.reason}")

        total_elapsed = (clock_fn() - t_start) if self.real_time_sleep else (step * dt + (retract_res.elapsed_s if retract_res else 0.0))
        return EpisodeOutcome(
            task=task,
            reason=stop_reason,
            steps=step,
            grasp_attempts=self.monitor.grasp_attempts,
            elapsed_s=round(total_elapsed, 4),
            retract_triggered=need_retract,
            retract_result=retract_res,
            preempt_latency_ms=preempt_latency_ms,
            trace=trace,
        )


def _demo_mock_cli(args: argparse.Namespace) -> int:
    arm = SimulatedSO101Handle(DEFAULT_REST_POSE_DEG)
    retract_cfg = RetractConfig(real_time_sleep=False)
    monitor_cfg = AttemptAndStallConfig(
        max_grasp_attempts=args.max_grasp_attempts,
        max_run_s=args.max_run_s,
    )
    runner = SafeEpisodeRunner(
        monitor_config=monitor_cfg,
        retract_config=retract_cfg,
        real_time_sleep=False,
    )

    def _mock_miss_policy(q: list[float], step: int, elapsed: float) -> list[float]:
        # Simulate repeated missed grasps over the right bin (pan=+28 deg, lift=+25 deg).
        cycle = step % 90
        grip = 42.0 if 20 <= cycle < 45 else 4.0
        return [28.0, 25.0, 22.0, 58.0, 12.0, grip]

    outcome = runner.run_episode(arm, _mock_miss_policy, task=args.task)
    payload = {
        "mode": "mock_cpu_simulation",
        "task": outcome.task,
        "reason": outcome.reason,
        "steps": outcome.steps,
        "grasp_attempts": outcome.grasp_attempts,
        "retract_triggered": outcome.retract_triggered,
        "retract_phases": outcome.retract_result.phases_executed if outcome.retract_result else [],
        "final_joints_deg": outcome.retract_result.final_joints_deg if outcome.retract_result else arm.read_joints_deg(),
        "torque_drop_count": arm.torque_drop_count,
        "disconnect_count": arm.disconnect_count,
    }
    print(json.dumps(payload, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SO-101 System 2 / 1 / 0 safe VLA episode runner")
    parser.add_argument("--task", default="Put the yellow twist snack into the right box.")
    parser.add_argument("--contract", type=Path, default=None, help="Optional policy_contract.json path")
    parser.add_argument("--max-grasp-attempts", type=int, default=3)
    parser.add_argument("--max-run-s", type=float, default=30.0)
    parser.add_argument("--mock", action="store_true", help="Run zero-hardware CPU simulation of 3-miss System 0 takeover")
    args = parser.parse_args(argv)

    if args.contract is not None:
        contract = json.loads(args.contract.read_text(encoding="utf-8"))
        allowed = set(contract.get("canonical_tasks", {}).values())
        if allowed and args.task not in allowed:
            print(f"ERROR: task {args.task!r} not in canonical_tasks whitelist: {sorted(allowed)}", file=sys.stderr)
            return 2

    if args.mock:
        return _demo_mock_cli(args)

    print(
        "Live SO-101 hardware integration uses a single connected SOFollower handle inside your application "
        "(see VLA/rollout/README.md or run with --mock for zero-hardware CPU simulation)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
