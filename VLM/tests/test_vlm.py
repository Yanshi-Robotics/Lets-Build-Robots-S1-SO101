"""Offline contract, real-URDF and fault-injection tests. No devices are opened.

Run from the repository root: .venv/bin/python -B -m unittest discover -s VLM/tests -v
Temporary test fixtures go in the leaf repository's ignored temp/ directory.
"""
from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from VLM.config import load, Action, Config, Box
from VLM.geometry import Geometry, Rejected, q_from_deg
from VLM.runtime import Runtime
from VLM.report import generate
from VLM.calibration import fit, locate
from VLM.capture import VideoRecorder, LiveCapture

REPO = Path(__file__).resolve().parents[2]
TEST_ROOT = REPO / "temp" / "vlm-tests"


def environment(folder):
    data = json.loads((REPO / "VLM/config.example.json").read_text())
    data.update(model_dir=str(REPO / "models/so101"), evidence_root=str(folder / "evidence"),
                report_root=str(folder / "reports"), runtime_root=str(folder / "ipc"), minimum_free_bytes=1)
    data["limits"]["settle_s"] = .02
    data["limits"]["control_hz"] = 100
    # Synthetic coloured test fixture, explicitly marked by offline metadata.
    image = folder / "synthetic.png"
    cv2.imwrite(str(image), np.full((48, 64, 3), (20, 60, 90), dtype=np.uint8))
    data["fixture_images"] = {"top": str(image), "wrist": str(image)}
    path = folder / "profile.json"
    path.write_text(json.dumps(data))
    return load(path), path


def action_from(state, observation_id, identity="move1", delta=0):
    # A test displacement, not a measured grasp coordinate or a live recommendation.
    xyz = list(state["xyz_m"])
    xyz[0] += delta
    return {"request_id": identity, "observation_id": observation_id, "xyz_m": xyz,
            "pitch_deg": state["pitch_deg"], "roll_deg": state["roll_deg"],
            "gripper_pct": state["gripper_pct"], "rationale": "offline contract test",
            "expected_result": "FK reaches proposed test target; no physical task claim"}


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        (TEST_ROOT / "README.md").write_text("Created 2026-10-15. Task: VLM offline tests. Individual fixtures may be removed after each test; keep validation logs for review.\n")
        self.temp = tempfile.TemporaryDirectory(dir=TEST_ROOT)
        self.folder = Path(self.temp.name)
        self.config, self.path = environment(self.folder)

    def tearDown(self):
        self.temp.cleanup()


class ConfigTests(WorkspaceTest):
    def test_default_is_not_live_ready(self):
        with self.assertRaisesRegex(ValueError, "accepted"):
            self.config.live_ready()

    def test_forbid_learned_controller(self):
        data = self.config.model_dump()
        data["controller"] = "act"
        with self.assertRaises(ValueError):
            Config.model_validate(data)

    def test_reject_nonfinite_action(self):
        a = {"request_id": "x", "observation_id": "o", "xyz_m": [float("nan"), 0, 0],
             "pitch_deg": 0, "roll_deg": 0, "gripper_pct": 30,
             "rationale": "test", "expected_result": "test"}
        with self.assertRaises(ValueError):
            Action.model_validate(a)

    def test_reject_unknown_fields_and_invalid_gripper(self):
        with self.assertRaises(ValueError):
            Action.model_validate(dict(request_id="x", observation_id="o", xyz_m=[0, 0, 0],
                                       pitch_deg=0, roll_deg=0, gripper_pct=101, rationale="t", expected_result="t", macro="pick"))

    def test_profile_paths_resolve_from_config(self):
        self.assertEqual(self.config.model_dir, REPO / "models/so101")


class GeometryTests(WorkspaceTest):
    def setUp(self):
        super().setUp()
        self.geometry = Geometry(self.config)
        self.q = q_from_deg(self.config.offline_state_deg)
        self.state = self.geometry.state(self.q)

    def action(self, **change):
        a = action_from(self.state, "obs")
        a.update(change)
        return Action.model_validate(a)

    def test_degree_radian_and_percent_boundary(self):
        self.assertAlmostEqual(self.q[1], math.radians(-30))
        self.assertEqual(self.q[5], 30)
        self.assertAlmostEqual(self.state["joints_deg"]["elbow_flex"], 60)

    def test_real_urdf_and_small_move(self):
        a = action_from(self.state, "obs", delta=.003)
        goal, receipt = self.geometry.validate(self.q, Action.model_validate(a))
        actual = self.geometry.state(goal)
        self.assertLess(np.linalg.norm(np.array(actual["xyz_m"]) - a["xyz_m"]), .001)
        self.assertGreaterEqual(receipt["path_samples"], 2)

    def test_workspace(self):
        with self.assertRaisesRegex(Rejected, "workspace"):
            self.geometry.validate(self.q, self.action(xyz_m=[2, 0, 0]))

    def test_translation_and_gripper_step(self):
        with self.assertRaisesRegex(Rejected, "translation_step"):
            self.geometry.validate(self.q, self.action(xyz_m=[.1, 0, .1]))
        with self.assertRaisesRegex(Rejected, "gripper_step"):
            self.geometry.validate(self.q, self.action(gripper_pct=80))

    def test_orientation_range_and_step(self):
        with self.assertRaisesRegex(Rejected, "pitch_range"):
            self.geometry.validate(self.q, self.action(pitch_deg=180))
        with self.assertRaisesRegex(Rejected, "rotation_step"):
            self.geometry.validate(self.q, self.action(roll_deg=40))

    def test_nonconverged_solution_is_rejected(self):
        solution = self.geometry.solver.solve(self.q, __import__('target').Target((.8, 0, .1), 0, 0, 30))
        with patch.object(self.geometry.solver, "solve", return_value=solution):
            with self.assertRaisesRegex(Rejected, "convergence"):
                self.geometry.validate(self.q, self.action())

    def test_orientation_residual_is_checked(self):
        from types import SimpleNamespace
        solution = SimpleNamespace(converged=True, q_goal=self.q.copy(),
                                   error=SimpleNamespace(position_m=0, pitch_rad=.1, roll_rad=0))
        with patch.object(self.geometry.solver, "solve", return_value=solution):
            with self.assertRaisesRegex(Rejected, "orientation"):
                self.geometry.validate(self.q, self.action())

    def test_whole_arm_obstacle_collision(self):
        config = self.config.model_copy(update={"obstacles": (Box(name="test_obstacle", center_m=tuple(self.state["xyz_m"]), size_m=(.05, .05, .05)),)})
        geometry = Geometry(config)
        with self.assertRaisesRegex(Rejected, "collision"):
            geometry.validate(self.q, self.action())

    def test_only_assembly_pairs_are_excluded(self):
        self.assertTrue(self.geometry.assembly_exclusions)
        self.assertGreater(len(self.geometry.collision_model.collisionPairs), 0)
        self.assertEqual(self.geometry.collisions(self.q), [])

    def test_collision_margin_is_retained(self):
        import coal
        margin = self.config.limits.collision_margin_m
        for request in self.geometry.collision_data.collisionRequests:
            self.assertEqual(request.security_margin, margin)
        for gap, expected in ((margin / 2, True), (margin * 2, False)):
            req, result = coal.CollisionRequest(), coal.CollisionResult()
            req.security_margin = margin
            box = coal.Box(.01, .01, .01)
            coal.collide(box, coal.Transform3s(), box,
                         coal.Transform3s(np.eye(3), np.array([.01 + gap, 0, 0])), req, result)
            self.assertEqual(result.isCollision(), expected)

    def test_fast_query_agrees_with_full_distance_queries(self):
        rng = np.random.default_rng(16)
        for _ in range(12):
            q = self.q.copy()
            q[:5] += rng.uniform(-.7, .7, 5)
            q[5] = rng.uniform(0, 100)
            fast = bool(self.geometry.collisions(q))
            self.geometry.pin.computeDistances(self.geometry.collision_model, self.geometry.collision_data)
            distances = [r.min_distance for r in self.geometry.collision_data.distanceResults]
            self.assertEqual(fast, min(distances) <= self.config.limits.collision_margin_m)


class RuntimeTests(WorkspaceTest):
    def setUp(self):
        super().setUp()
        self.capture_guard = patch.object(cv2, "VideoCapture", side_effect=AssertionError("offline must not open a camera"))
        self.capture_guard.start()
        self.arm_guard = patch("so101_arm.Arm.__init__", side_effect=AssertionError("offline must not construct hardware"))
        self.arm_guard.start()
        self.runtime = Runtime(self.config, self.path)
        self.runtime.start()

    def tearDown(self):
        self.runtime.close()
        self.assertFalse(self.runtime.thread.is_alive())
        self.capture_guard.stop()
        self.arm_guard.stop()
        super().tearDown()

    def prepare(self, identity="move1", delta=0):
        state = self.runtime.call("state")
        obs = self.runtime.call("observe")
        self.assertTrue(obs["ok"], obs)
        return action_from(state, obs["observation_id"], identity, delta)

    def begin(self):
        self.assertTrue(self.runtime.call("begin", {"kind": "exploration", "start_id": "fixed"})["ok"])

    def execute(self, a):
        checked = self.runtime.call("check", {"action": a})
        self.assertTrue(checked["ok"], checked)
        return self.runtime.call("move", {"action": a, "check_token": checked["check_token"]})

    def wait_receipt(self, identity="move1"):
        deadline = time.monotonic() + self.config.limits.move_timeout_s + 2
        while time.monotonic() < deadline:
            value = self.runtime.call("receipt", {"request_id": identity})["receipt"]
            if value and value["status"] != "running":
                return value
            time.sleep(.01)
        self.fail("receipt did not settle")

    def test_offline_never_loads_policies_or_robot_class(self):
        self.assertFalse(any(n.startswith(("lerobot.policies", "ACT-1-Pick")) for n in sys.modules))
        self.assertEqual(self.runtime.call("state")["mode"], "offline")

    def test_full_offline_command_cycle_and_report(self):
        self.begin()
        a = self.prepare(delta=.003)
        initial = self.execute(a)
        self.assertTrue(initial["ok"])
        receipt = self.wait_receipt()
        self.assertEqual(receipt["status"], "executed")
        self.assertEqual(initial["receipt"]["status"], "running")
        self.assertIsNotNone(receipt["after_observation"])
        self.runtime.call("note", {"text": "<script>not HTML</script>", "source": "model", "category": "correction"})
        self.assertTrue(self.runtime.call("end", {"source": "operator", "outcome": "uncertain"})["ok"])
        self.runtime.close()
        snapshots = json.loads((self.runtime.evidence.root / "source-snapshot.json").read_text())
        from VLM.evidence import sha256
        self.assertTrue(snapshots)
        self.assertTrue(all(sha256(self.runtime.evidence.root / entry["snapshot"]) == entry["sha256"]
                            for entry in snapshots.values()))
        result = generate(self.runtime.evidence.root, self.config.report_root)
        page = Path(result["timeline"]).read_text()
        self.assertIn("离线", page)
        self.assertIn("&lt;script&gt;", page)
        self.assertNotIn("<script>", page)
        manifest = json.loads((Path(result["report"]).parent / "asset-manifest.json").read_text())
        self.assertTrue(manifest)
        self.assertTrue(all(x["copy_sha256"] == x["source_sha256"] for x in manifest.values()))

    def test_requires_precheck(self):
        self.begin()
        value = self.runtime.call("move", {"action": self.prepare(), "check_token": "invalid"})
        self.assertFalse(value["ok"])

    def test_duplicate_never_executes_twice(self):
        self.begin()
        a = self.prepare()
        checked = self.runtime.call("check", {"action": a})
        args = {"action": a, "check_token": checked["check_token"]}
        self.assertTrue(self.runtime.call("move", args)["ok"])
        self.wait_receipt()
        value = self.runtime.call("move", args)
        self.assertIn("duplicate", value["reason"])
        self.assertEqual(self.runtime.episode["moves"], 1)

    def test_stale_observation(self):
        a = self.prepare()
        self.runtime.observations[a["observation_id"]]["t"] -= self.config.limits.observation_age_s + 1
        self.assertIn("stale", self.runtime.call("check", {"action": a})["reason"])

    def test_begin_required_and_busy_rejection(self):
        a = self.prepare()
        self.assertIn("begin", self.execute(a)["reason"])
        self.begin()
        self.assertTrue(self.execute(a)["ok"])
        value = self.runtime.call("check", {"action": {**a, "request_id": "other"}})
        self.assertEqual(value["reason"], "busy")

    def test_stop_requires_explicit_unlock(self):
        self.begin()
        self.execute(self.prepare())
        self.runtime.call("stop")
        self.assertEqual(self.wait_receipt()["status"], "stopped")
        self.assertIn("stopped", self.runtime.call("check", {"action": self.prepare("other")})["reason"])
        self.assertTrue(self.runtime.call("unlock", {"operator_confirmed": True, "config_sha256": self.config.digest})["ok"])

    def test_old_observation_invalid_after_zero_motion(self):
        self.begin()
        a = self.prepare()
        self.execute(a)
        self.wait_receipt()
        result = self.runtime.call("check", {"action": {**a, "request_id": "next"}})
        self.assertIn("new_idle_observation", result["reason"])

    def test_shutdown_during_motion_writes_terminal_receipt(self):
        self.begin()
        with patch.object(self.runtime.arm, "send_deg"):
            self.execute(self.prepare(delta=.003))
            self.runtime.call("shutdown")
            self.runtime.thread.join(3)
        self.assertFalse(self.runtime.thread.is_alive())
        receipt = json.loads((self.runtime.evidence.root / "receipt_move1.json").read_text())
        self.assertEqual(receipt["status"], "stopped")
        self.assertIn("shutdown", receipt["reason"])

    def test_move_timeout_is_terminal_and_locked(self):
        self.begin()
        with patch.object(self.runtime.arm, "send_deg"):
            self.execute(self.prepare(delta=.003))
            self.runtime.active["started"] -= self.config.limits.move_timeout_s + 1
            receipt = self.wait_receipt()
        self.assertEqual(receipt["reason"], "move_timeout")
        self.assertTrue(self.runtime.call("state")["stopped"])

    def test_shutdown_read_failure_still_writes_terminal_receipt(self):
        self.begin()
        original = self.runtime.arm.read_deg
        def read():
            if self.runtime.exiting.is_set():
                raise OSError("serial read failed during shutdown")
            return original()
        with patch.object(self.runtime.arm, "send_deg"), patch.object(self.runtime.arm, "read_deg", side_effect=read):
            self.execute(self.prepare(delta=.003))
            self.runtime.call("shutdown")
            self.runtime.thread.join(3)
        receipt = json.loads((self.runtime.evidence.root / "receipt_move1.json").read_text())
        self.assertEqual(receipt["status"], "failed")
        self.assertTrue(receipt["fresh_state_unavailable"])
        self.assertIsNone(receipt["after_observation"])

    def test_actual_segment_rejection_prevents_motor_write(self):
        self.begin()
        a = self.prepare(delta=.003)
        checked = self.runtime.call("check", {"action": a})
        original = self.runtime.geometry.validate
        with patch.object(self.runtime.geometry, "validate", side_effect=original), \
             patch.object(self.runtime.geometry, "validate_segment", side_effect=Rejected("actual_segment_collision")), \
             patch.object(self.runtime.arm, "send_deg") as send:
            # Bypass only the second preflight; exercise the actual actor tick checker.
            with patch.object(self.runtime.geometry, "validate", return_value=(q_from_deg(checked["goal_joints_deg"]), {})):
                self.runtime.call("move", {"action": a, "check_token": checked["check_token"]})
                self.runtime.thread.join(3)
            send.assert_not_called()
        self.assertIn("actual_segment_collision", self.runtime.fault)

    def test_stop_barrier_cancels_queued_unlock_and_move(self):
        import queue
        self.begin()
        a = self.prepare()
        checked = self.runtime.call("check", {"action": a})
        entered, release = threading.Event(), threading.Event()
        original = self.runtime.geometry.validate
        def blocked(*args):
            entered.set()
            release.wait(3)
            return original(*args)
        replies = [queue.Queue() for _ in range(4)]
        with patch.object(self.runtime.geometry, "validate", side_effect=blocked), \
             patch.object(self.runtime.arm, "send_deg") as send:
            epoch = self.runtime.stop_epoch
            self.runtime.requests.put(("check", {"action": a}, replies[0], epoch))
            self.assertTrue(entered.wait(2))
            self.runtime.requests.put(("unlock", {"operator_confirmed": True, "config_sha256": self.config.digest}, replies[1], epoch))
            self.runtime.requests.put(("move", {"action": a, "check_token": checked["check_token"]}, replies[2], epoch))
            self.runtime._cancel()
            self.runtime.requests.put(("stop", {}, replies[3], self.runtime.stop_epoch))
            release.set()
            for reply in replies:
                reply.get(timeout=3)
            send.assert_not_called()
        self.assertTrue(self.runtime.call("state")["stopped"])
        self.assertIsNone(self.runtime.receipts.get("move1"))

    def test_no_offline_physical_success(self):
        self.begin()
        result = self.runtime.call("end", {"source": "operator", "outcome": "success"})
        self.assertIn("offline", result["reason"])

    def test_changed_profile_blocks_next_move(self):
        a = self.prepare()
        self.path.write_text(self.path.read_text() + "\n")
        self.assertIn("changed", self.runtime.call("check", {"action": a})["reason"])

    def test_evidence_failure_prevents_command(self):
        self.begin()
        a = self.prepare()
        checked = self.runtime.call("check", {"action": a})
        with patch.object(self.runtime.evidence, "tick", side_effect=OSError("disk failed")), \
             patch.object(self.runtime.arm, "send_deg") as send:
            self.runtime.call("move", {"action": a, "check_token": checked["check_token"]})
            self.runtime.thread.join(2)
            self.assertFalse(self.runtime.thread.is_alive())
            send.assert_not_called()
            self.assertIn("disk failed", self.runtime.fault)

    def test_camera_failure_stops_controller(self):
        with patch.object(self.runtime.capture, "error", return_value="camera_fault"):
            self.runtime.thread.join(2)
            self.assertFalse(self.runtime.thread.is_alive())
            self.assertIn("camera_fault", self.runtime.fault)

    def test_export_requires_closed_run_and_never_overwrites(self):
        with self.assertRaisesRegex(ValueError, "close"):
            generate(self.runtime.evidence.root, self.config.report_root)
        self.runtime.close()
        generate(self.runtime.evidence.root, self.config.report_root)
        with self.assertRaises(FileExistsError):
            generate(self.runtime.evidence.root, self.config.report_root)

    def test_evaluation_repeat_budget(self):
        for _ in range(2):
            self.assertTrue(self.runtime.call("begin", {"kind": "evaluation", "start_id": "P1"})["ok"])
            self.runtime.call("end", {"source": "operator", "outcome": "uncertain"})
        self.assertIn("budget", self.runtime.call("begin", {"kind": "evaluation", "start_id": "P1"})["reason"])


class CalibrationTests(WorkspaceTest):
    def measurements(self):
        points = [{"pixel": [x, y], "xy_m": [x / 1000, y / 1000]}
                  for x, y in ((0, 0), (50, 0), (100, 0), (0, 50), (100, 50), (0, 100), (50, 100), (100, 100))]
        held = [{"pixel": [x, y], "xy_m": [x / 1000, y / 1000]}
                for x, y in ((20, 20), (80, 20), (20, 80), (80, 80))]
        return {"camera": "top", "camera_fixed": True, "plane": "table", "plane_z_m": 0, "image_size": [120, 120],
                "rotation": 0, "measured_by": "synthetic test fixture", "measured_at": "2026-10-15",
                "max_validation_error_m": .001, "image_sha256": "0" * 64,
                "fit_points": points, "validation_points": held}

    def test_planar_fit_heldout_and_roi(self):
        source, output = self.folder / "points.json", self.folder / "geometry.json"
        source.write_text(json.dumps(self.measurements()))
        fit(source, output)
        result = locate(output, "top", "table", [50, 50], {"image_size": [120, 120], "rotation": 0})
        np.testing.assert_allclose(result["xyz_m"], [.05, .05, 0], atol=1e-6)
        self.assertFalse(result["depth_estimated"])
        with self.assertRaisesRegex(ValueError, "outside"):
            locate(output, "top", "table", [200, 50], {"image_size": [120, 120], "rotation": 0})
        with self.assertRaisesRegex(ValueError, "convention"):
            locate(output, "top", "table", [50, 50], {"image_size": [120, 120], "rotation": 180})

    def test_reject_leaked_or_wrong_validation(self):
        source = self.folder / "points.json"
        data = self.measurements()
        data["validation_points"][0] = data["fit_points"][0]
        source.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "overlap"):
            fit(source, self.folder / "invalid.json")
        data = self.measurements()
        data["validation_points"][0]["xy_m"] = [2, 2]
        source.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "too large"):
            fit(source, self.folder / "invalid.json")

    def test_reject_moving_camera_and_nonfinite_plane(self):
        source = self.folder / "points.json"
        for change in ({"camera": "wrist"}, {"camera_fixed": False}, {"plane_z_m": float("nan")}):
            source.write_text(json.dumps({**self.measurements(), **change}))
            with self.assertRaises(ValueError):
                fit(source, self.folder / "invalid.json")


class LiveArmContractTests(WorkspaceTest):
    """Fake buses exercise configuration logic; never construct a LeRobot object."""
    def fixture(self, configure_error=False, cancel=False):
        from contextlib import contextmanager
        from types import SimpleNamespace
        from unittest.mock import Mock
        from VLM.live_arm import LiveArm
        bus = SimpleNamespace(is_calibrated=True, sync_write=Mock(), disable_torque=Mock(), enable_torque=Mock())
        @contextmanager
        def original():
            yield
        bus.torque_disabled = original
        stopped = threading.Event()
        def guarded(operation):
            if stopped.is_set():
                raise Rejected("unlock_cancelled")
            return operation()
        def configure():
            with bus.torque_disabled():
                if cancel:
                    stopped.set()
                if configure_error:
                    raise RuntimeError("configure failed")
        arm = LiveArm.__new__(LiveArm)
        arm.robot = SimpleNamespace(bus=bus, configure=configure)
        arm.torque_on = False
        arm.read_deg = lambda: self.config.offline_state_deg
        arm.validate_state = Mock()
        arm.guarded_operation = guarded
        return arm, bus, original

    def test_default_p16_is_explicit(self):
        from types import SimpleNamespace
        from VLM.live_arm import LiveArm
        with patch("so101_arm.Arm.__init__", return_value=None) as constructor:
            LiveArm(SimpleNamespace(port="unused", robot_id="fixture", calibration_dir=self.folder), lambda q: None, lambda op: op())
            self.assertEqual(constructor.call_args.kwargs["p_coefficient"], 16)

    def test_configure_exception_never_enables(self):
        arm, bus, original = self.fixture(configure_error=True)
        with self.assertRaisesRegex(RuntimeError, "configure failed"):
            arm.hold()
        bus.enable_torque.assert_not_called()
        self.assertIs(bus.torque_disabled, original)

    def test_cancel_during_configure_never_enables(self):
        arm, bus, original = self.fixture(cancel=True)
        with self.assertRaisesRegex(Rejected, "cancelled"):
            arm.hold()
        bus.enable_torque.assert_not_called()
        self.assertFalse(arm.torque_on)
        self.assertIs(bus.torque_disabled, original)

    def test_success_writes_present_before_enable(self):
        arm, bus, original = self.fixture()
        arm.hold()
        bus.sync_write.assert_called_once_with("Goal_Position", self.config.offline_state_deg)
        bus.enable_torque.assert_called_once()
        self.assertTrue(arm.torque_on)
        self.assertIs(bus.torque_disabled, original)


class RecordingTests(WorkspaceTest):
    def recorder(self):
        from types import SimpleNamespace
        root = self.folder / "recording"
        (root / "videos").mkdir(parents=True)
        return VideoRecorder(SimpleNamespace(root=root, check_disk=lambda: None), "synthetic", 15, .15)

    def test_real_mjpg_chunks_and_readback(self):
        recorder = self.recorder()
        for i in range(6):
            frame = np.full((48, 64, 3), i * 35, dtype=np.uint8)
            recorder.write(frame, {"host_received_monotonic_s": i * .1, "source": "synthetic_test"})
        recorder.close_segment()
        self.assertEqual(sum(r["decoded_frames"] for r in recorder.results), 6)
        self.assertTrue(all(r["verified"] for r in recorder.results))
        self.assertGreater(len(recorder.results), 1)

    def test_silent_writer_failure_detected_at_chunk_close(self):
        from unittest.mock import Mock
        recorder = self.recorder()
        with patch.object(cv2, "VideoWriter", return_value=Mock(isOpened=lambda: True)):
            recorder.write(np.zeros((48, 64, 3), np.uint8), {"host_received_monotonic_s": 0})
            with self.assertRaisesRegex(RuntimeError, "readback_failed"):
                recorder.close_segment()

    def test_stale_frames_and_unclosed_camera_thread_are_explicit(self):
        from unittest.mock import Mock
        profile = self.folder / "cameras.json"
        profile.write_text(json.dumps({n: {"index_or_path": str(self.folder / n), "type": "opencv", "width": 64, "height": 48, "fps": 15}
                                       for n in ("top", "wrist")}))
        capture = LiveCapture(profile, None, 1, 10)
        capture.frames = {n: {"image": np.zeros((48, 64, 3), np.uint8), "host_received_monotonic_s": time.monotonic() - 10}
                          for n in ("top", "wrist")}
        with self.assertRaisesRegex(RuntimeError, "stale"):
            capture.snapshot(1)
        capture.threads = [Mock(name="blocked", is_alive=lambda: True)]
        result = capture.stop()
        self.assertFalse(result["closed"])
        self.assertEqual(result["error"], "camera_thread_did_not_exit")


if __name__ == "__main__":
    unittest.main()
