"""Unit tests for System 2 / System 1 / System 0 single-handle zero-drop rollout."""

from __future__ import annotations

import threading
import time
import unittest

from VLA.rollout.safe_episode_runner import (
    AttemptAndStallConfig,
    SafeEpisodeRunner,
    SimulatedSO101Handle,
)
from VLA.rollout.system0_retract import (
    DEFAULT_REST_POSE_DEG,
    RetractConfig,
    SingleHandleRetractController,
)


class TestSystem0Retract(unittest.TestCase):
    def test_anti_sweep_order_and_zero_torque_drop(self) -> None:
        # Arm is down over the right box holding a snack (pan=+32, lift=+28, gripper=5).
        arm = SimulatedSO101Handle([32.0, 28.0, 24.0, 60.0, 10.0, 5.0])
        ctrl = SingleHandleRetractController(RetractConfig(real_time_sleep=False))

        pan_during_s2: list[float] = []

        def on_tick(phase: str, q: list[float], _tick: int) -> None:
            if phase == "s2_lift":
                pan_during_s2.append(q[0])

        res = ctrl.execute(arm, on_tick=on_tick)

        self.assertTrue(res.reached_rest)
        self.assertEqual(res.reason, "retracted_to_rest")
        self.assertEqual(arm.torque_drop_count, 0)
        self.assertEqual(arm.disconnect_count, 0)
        self.assertEqual(arm.configure_count, 0)
        self.assertLessEqual(res.max_observed_step_deg, 1.201)
        self.assertLessEqual(res.max_rest_error_deg, 1.5)
        # Strict phase order: s1_release -> s2_lift -> s3_center_pan -> s3_park_rest
        self.assertEqual(
            res.phases_executed,
            ["s1_release", "s2_lift", "s3_center_pan", "s3_park_rest"],
        )
        # Pan MUST stay strictly frozen at 32.0 deg during vertical lift s2_lift!
        self.assertTrue(pan_during_s2)
        for p in pan_during_s2:
            self.assertAlmostEqual(p, 32.0, places=3)

    def test_estop_preempts_retract_immediately(self) -> None:
        arm = SimulatedSO101Handle([-30.0, 25.0, 20.0, 55.0, 10.0, 6.0])
        ctrl = SingleHandleRetractController(RetractConfig(real_time_sleep=False))
        estop = threading.Event()

        def on_tick(_phase: str, _q: list[float], tick: int) -> None:
            if tick == 10:
                estop.set()

        res = ctrl.execute(arm, estop_event=estop, on_tick=on_tick)
        self.assertFalse(res.reached_rest)
        self.assertEqual(res.reason, "estop_preempted")
        self.assertEqual(res.ticks, 10)
        self.assertEqual(arm.hold_count, 1)
        self.assertEqual(arm.torque_drop_count, 0)


class TestSafeEpisodeRunner(unittest.TestCase):
    def test_three_missed_grasps_trigger_system0_retract(self) -> None:
        arm = SimulatedSO101Handle(DEFAULT_REST_POSE_DEG)
        runner = SafeEpisodeRunner(
            monitor_config=AttemptAndStallConfig(max_grasp_attempts=3, max_run_s=30.0),
            retract_config=RetractConfig(real_time_sleep=False),
            real_time_sleep=False,
        )

        def miss_policy(_q: list[float], step: int, _elapsed: float) -> list[float]:
            cycle = step % 90
            grip = 45.0 if 20 <= cycle < 45 else 5.0
            return [26.0, 24.0, 20.0, 56.0, 14.0, grip]

        out = runner.run_episode(arm, miss_policy, task="Put the yellow twist snack into the right box.")
        self.assertEqual(out.reason, "retry_limit_exceeded")
        self.assertEqual(out.grasp_attempts, 3)
        self.assertTrue(out.retract_triggered)
        self.assertIsNotNone(out.retract_result)
        assert out.retract_result is not None
        self.assertTrue(out.retract_result.reached_rest)
        self.assertEqual(arm.torque_drop_count, 0)
        self.assertEqual(arm.disconnect_count, 0)

    def test_non_rest_stall_triggers_system0_retract(self) -> None:
        arm = SimulatedSO101Handle([-24.0, 20.0, 22.0, 55.0, 14.0, 8.0])
        runner = SafeEpisodeRunner(
            monitor_config=AttemptAndStallConfig(stall_duration_s=4.0, max_run_s=30.0),
            retract_config=RetractConfig(real_time_sleep=False),
            real_time_sleep=False,
        )

        def frozen_policy(q: list[float], _step: int, _elapsed: float) -> list[float]:
            return list(q)

        out = runner.run_episode(arm, frozen_policy, task="Put the brown macadamia snack into the left box.")
        self.assertEqual(out.reason, "non_rest_stall")
        self.assertTrue(out.retract_triggered)
        assert out.retract_result is not None
        self.assertTrue(out.retract_result.reached_rest)
        self.assertEqual(arm.torque_drop_count, 0)

    def test_mid_episode_operator_preemption_under_35ms(self) -> None:
        arm = SimulatedSO101Handle(DEFAULT_REST_POSE_DEG)
        runner = SafeEpisodeRunner(
            monitor_config=AttemptAndStallConfig(max_run_s=30.0),
            retract_config=RetractConfig(real_time_sleep=False),
            control_hz=30.0,
            real_time_sleep=True,
        )
        return_ev = threading.Event()
        req_ts: list[float] = []

        def active_policy(_q: list[float], step: int, _elapsed: float) -> list[float]:
            if step == 6:
                req_ts.append(time.monotonic())
                return_ev.set()
            return [20.0, 15.0, 25.0, 50.0, 14.0, 10.0]

        out = runner.run_episode(
            arm,
            active_policy,
            task="Put the pumpkin seed crisp into the middle box.",
            return_to_rest_event=return_ev,
            preempt_requested_at_ref=req_ts,
        )
        self.assertEqual(out.reason, "operator_return_to_rest")
        self.assertTrue(out.retract_triggered)
        self.assertIsNotNone(out.preempt_latency_ms)
        assert out.preempt_latency_ms is not None
        self.assertLess(out.preempt_latency_ms, 35.0)
        assert out.retract_result is not None
        self.assertTrue(out.retract_result.reached_rest)
        self.assertEqual(arm.torque_drop_count, 0)


if __name__ == "__main__":
    unittest.main()
