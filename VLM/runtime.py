"""Single-owner serial/FK actor and a local JSON command transport.

The listener only dispatches requests. All robot and mutable kinematic operations
run on the actor thread; no learned action policy is imported or invoked.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import socket
import socketserver
import struct
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from .capture import FixtureCapture, LiveCapture
from .config import Action
from .evidence import Evidence, atomic_json, source_manifest, snapshot_sources, sha256, stamp
from .geometry import Geometry, FakeArm, ALL_JOINTS, q_from_deg, deg_from_q, planner, Rejected

MAX_MESSAGE_BYTES = 1048576  # Bound local JSON input to 1 MiB.
CLIENT_TIMEOUT_S = 15.0  # A timeout never causes an automatic movement retry.


class Runtime:
    def __init__(self, config, config_path, mode="offline", capture=None):
        if mode not in ("offline", "live", "sim"):
            raise ValueError("unknown mode")
        if mode == "live":
            config.live_ready()  # before constructing a robot or opening any camera
        if mode == "sim":
            if not config.sim_scene or config.live:
                raise ValueError("sim requires a scene and forbids live device configuration")
            from .sim.scene import load_scene, boxes
            from .config import Box
            scene = load_scene(config.sim_scene)
            expected = tuple(Box.model_validate(b) for b in boxes(scene))
            if config.obstacles != expected:
                raise ValueError("sim obstacles must match scene geometry")
        self.world = None
        self.config, self.config_path, self.mode = config, Path(config_path), mode
        self.evidence = Evidence(config, mode)
        self.sources = source_manifest(self.config_path, config)
        atomic_json(self.evidence.root / "sources.json", self.sources)
        snapshot_sources(self.evidence, self.sources)
        self.capture = capture or (FixtureCapture(config.fixture_images) if mode in ("offline", "sim") else
                                   LiveCapture(config.live.camera_config, self.evidence, config.limits.frame_age_s,
                                               config.video_segment_s))
        self.requests = queue.Queue()
        self.stop_signal, self.exiting = threading.Event(), threading.Event()
        self.cancel_lock = threading.RLock()
        self.stop_epoch = 0
        self.handled_stop_epoch = 0
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._run, name="vlm-serial-owner", daemon=False)
        self.fault = None
        self.stopped = False
        self.unlocked = mode in ("offline", "sim")
        self.active = None
        self.observations, self.checks, self.receipts = {}, {}, {}
        self.used_sim_generation = None
        self.motion_generation = 0
        self.episodes = []
        self.episode = None
        self.q = self.q_cmd = None
        self.arm = self.geometry = None

    def start(self):
        self.thread.start()
        try:
            self.ready.wait()
        except BaseException:
            self.close()
            raise
        if self.fault:
            self.thread.join()
            raise RuntimeError(self.fault)

    def close(self):
        self._cancel(exiting=True)
        if self.thread.ident is not None:
            self.thread.join()  # Do not close a bus still owned by a live thread.
        return self.fault

    def _cancel(self, exiting=False):
        with self.cancel_lock:
            self.stop_epoch += 1
            self.stop_signal.set()
            if exiting:
                self.exiting.set()

    def _guarded_unlock_operation(self, operation):
        with self.cancel_lock:
            if self.stop_signal.is_set() or self.exiting.is_set():
                raise Rejected("unlock_cancelled_by_stop_or_shutdown")
            return operation()

    def call(self, command, arguments=None, timeout=CLIENT_TIMEOUT_S):
        if command in ("stop", "shutdown"):
            self._cancel(exiting=command == "shutdown")
        if command == "shutdown":
            return {"ok": True, "shutting_down": True}
        if not self.thread.is_alive():
            raise RuntimeError("controller_not_running")
        reply = queue.Queue(maxsize=1)
        with self.cancel_lock:
            self.requests.put((command, arguments or {}, reply, self.stop_epoch))
        try:
            return reply.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError("request_timeout; query receipt before taking further action") from None

    def _run(self):
        try:
            calibration = (self.config.live.calibration_dir / (self.config.live.robot_id + ".json")) if self.mode == "live" else None
            self.geometry = Geometry(self.config, calibration)
            if self.mode == "live":
                # Lazy import/construction: offline mode never constructs SO101Follower.
                from .live_arm import LiveArm
                live = self.config.live
                self.arm = LiveArm(live, self._validate_live_state, self._guarded_unlock_operation)
            elif self.mode == "sim":
                from .sim.backend import World, SimArm, SimCapture
                self.world = World(self.config, self.geometry, self.evidence)
                self.arm = SimArm(self.world)
                self.capture = SimCapture(self.world)
            else:
                if set(self.config.offline_state_deg) != set(ALL_JOINTS):
                    raise ValueError("offline state needs exactly six named joints")
                self.arm = FakeArm(self.config.offline_state_deg)
            self.arm.connect()
            self._read_state()
            self.q_cmd = self.q.copy()
            self._finite_state()
            if self.mode == "live":
                self._validate_live_state(self.q)
            self.capture.start()
            self.evidence.event("controller_ready", state_source=self.mode,
                                assembly_exclusions=self.geometry.assembly_exclusions)
            self.ready.set()
            previous = time.monotonic()
            while not self.exiting.is_set():
                now = time.monotonic()
                elapsed = now - previous
                dt = min(elapsed, 1 / self.config.limits.control_hz)
                previous = now
                self._read_state()
                self._finite_state()
                if self.stop_signal.is_set() and self.handled_stop_epoch != self.stop_epoch:
                    self.handled_stop_epoch = self.stop_epoch
                    self._halt("stopped", "operator_or_client_stop")
                    self.evidence.event("stopped", torque_policy="preserve; no release or homing")
                if self.capture.error():
                    raise RuntimeError(self.capture.error())
                if self.episode and now - self.episode["began_monotonic_s"] >= self.config.episode_seconds:
                    if not self.stopped:
                        self._halt("failed", "episode_timeout")
                if self.active:
                    self._tick(now, dt, elapsed)
                try:
                    command, args, reply, epoch = self.requests.get(timeout=max(.001, 1 / self.config.limits.control_hz))
                except queue.Empty:
                    continue
                try:
                    if command in ("unlock", "check", "move") and epoch != self.stop_epoch:
                        raise Rejected("request_cancelled_by_stop_barrier")
                    result = self._handle(command, args, epoch)
                    reply.put({"ok": True, **result})
                except (ValueError, Rejected, KeyError) as exc:
                    self.evidence.event("rejected", command=command, arguments=args, reason=str(exc))
                    reply.put({"ok": False, "reason": str(exc)})
                except Exception as exc:
                    reply.put({"ok": False, "reason": f"controller_fault:{exc}"})
                    raise
        except Exception as exc:
            self.fault = f"{type(exc).__name__}:{exc}"
            try:
                self._finish("failed", self.fault)
                self.evidence.event("controller_fault", reason=self.fault)
            except Exception:
                pass
        finally:
            self.ready.set()
            if self.active:
                try:
                    # Normal exit must also leave a durable terminal receipt.
                    if not self.fault:
                        self._read_state()
                        self._finite_state()
                        self._halt("stopped", "controller_shutdown")
                    else:
                        self._finish("failed", self.fault)
                except Exception as exc:
                    self.fault = self.fault or f"final_receipt_failed:{exc}"
                    if self.active:
                        try:
                            self._finish("failed", self.fault, fresh_state_available=False)
                        except Exception:
                            pass  # An unavailable evidence disk cannot promise a durable receipt.
            # Closing is performed on the same owner thread. Never automatically unload.
            if self.arm is not None:
                try:
                    self.arm.close(release_torque=False)
                except Exception as exc:
                    self.fault = self.fault or f"bus_close_failed:{exc}"
            try:
                camera_status = self.capture.stop()
                if camera_status.get("error"):
                    self.fault = self.fault or camera_status["error"]
                self.evidence.close({"fault": self.fault, "camera": camera_status,
                                     "episodes": self.episodes, "physical_acceptance": "unverified"})
            except Exception as exc:
                self.fault = self.fault or f"evidence_close_failed:{exc}"
            while not self.requests.empty():
                _, _, reply, _ = self.requests.get_nowait()
                reply.put({"ok": False, "reason": "controller_exited:" + str(self.fault)})

    def _finite_state(self):
        if not np.isfinite(self.q).all() or not 0 <= self.q[5] <= 100:
            raise RuntimeError("invalid_measured_state")
        for i, name in enumerate(ALL_JOINTS[:5]):
            low, high = self.geometry.model.limits[name]
            if not low <= self.q[i] <= high:
                raise RuntimeError("measured_joint_out_of_range:" + name)

    def _read_state(self):
        self.q = q_from_deg(self.arm.read_deg())
        self.q_received_at = stamp()
        self.q_received_monotonic = time.monotonic()

    def _validate_live_state(self, q):
        if not np.isfinite(q).all() or not 0 <= q[5] <= 100:
            raise Rejected("invalid_live_state")
        lim = self.config.limits
        for i, name in enumerate(ALL_JOINTS[:5]):
            lo, hi = self.geometry.model.limits[name]
            if not lo <= q[i] <= hi:
                raise Rejected("live_joint_limit:" + name)
        xyz = np.array(self.geometry.model.target_from_q(q).xyz)
        if np.any(xyz < lim.workspace_min_m) or np.any(xyz > lim.workspace_max_m):
            raise Rejected("live_workspace")
        bad = self.geometry.collisions(q)
        if bad:
            raise Rejected(f"live_collision:{bad[0]}")

    def _unchanged(self):
        for name, digest in self.sources.items():
            if not Path(name).is_file() or sha256(name) != digest:
                raise Rejected("frozen_source_or_profile_changed:" + name)

    def _observe(self):
        self._read_state()
        self._finite_state()
        frames = self.capture.snapshot(self.config.limits.frame_age_s)
        for name, frame in frames.items():
            frame["image_size"] = [frame["image"].shape[1], frame["image"].shape[0]]
            frame["rotation"] = self.capture.data[name].get("rotation", 0) if self.mode == "live" else 0
        identity = uuid.uuid4().hex
        now = time.monotonic()
        result = self.evidence.observation(identity, frames, self.geometry.state(self.q),
                                           observed_monotonic_s=now, state_source=self.mode,
                                           state_host_received_at=self.q_received_at,
                                           state_host_received_monotonic_s=self.q_received_monotonic,
                                           state_hardware_sample_at=None,
                                           robot_moving=self.active is not None,
                                           episode_id=self.episode["episode_id"] if self.episode else None)
        self.observations[identity] = {"q": self.q.copy(), "t": now, "payload": result,
                                       "generation": self.motion_generation}
        return result

    def _observation(self, identity):
        obs = self.observations.get(identity)
        if not obs or time.monotonic() - obs["t"] > self.config.limits.observation_age_s:
            raise Rejected("missing_or_stale_observation")
        if obs["generation"] != self.motion_generation or obs["payload"]["robot_moving"]:
            raise Rejected("new_idle_observation_required_after_motion")
        if np.max(np.abs(self.q[:5] - obs["q"][:5])) > math.radians(self.config.limits.state_drift_deg):
            raise Rejected("state_changed_since_observation")
        if abs(self.q[5] - obs["q"][5]) > self.config.limits.gripper_tolerance_pct:
            raise Rejected("gripper_changed_since_observation")
        if self.mode == "live":
            self.capture.snapshot(self.config.limits.frame_age_s)
        return obs

    def _handle(self, command, args, epoch=None):
        if command == "reset":
            if self.mode != "sim":
                raise Rejected("reset_is_simulation_only")
            if self.episode or self.active:
                raise Rejected("end_episode_before_reset")
            self._unchanged()
            self.world.operation("reset", start_id=args["start_id"], seed=args["seed"])
            self.motion_generation += 1
            self.checks.clear()
            self._read_state()
            self.q_cmd = self.q.copy()
            self.sim_start_id = args["start_id"]
            return {"reset": True, "start_id": args["start_id"]}
        if command == "state":
            return {"mode": self.mode, "state_source": self.mode, **self.geometry.state(self.q),
                    "unlocked": self.unlocked, "stopped": self.stopped,
                    "active_request": self.active["id"] if self.active else None,
                    "episode": self.episode, "fault": self.fault,
                    "sim_time_s": self.world.snapshot()["sim_time_s"] if self.world else None}
        if command == "observe":
            return self._observe()
        if command == "receipt":
            return {"receipt": self.receipts.get(args["request_id"])}
        if command == "note":
            text = str(args["text"])
            if len(text) > 5000:
                raise ValueError("note_too_long")
            return {"event": self.evidence.event("note", text=text, category=args.get("category", "observation"),
                                                 source=args.get("source", "operator"))}
        if command in ("stop", "shutdown"):
            return {"stopping": True, "shutdown": command == "shutdown"}
        if command == "unlock":
            if args.get("operator_confirmed") is not True or args.get("config_sha256") != self.config.digest:
                raise Rejected("local_operator_confirmation_and_frozen_config_digest_required")
            self._unchanged()
            if self.active:
                raise Rejected("busy")
            self._finite_state()
            if self.geometry.collisions(self.q):
                raise Rejected("initial_collision")
            with self.cancel_lock:
                if epoch != self.stop_epoch or self.exiting.is_set():
                    raise Rejected("unlock_cancelled_by_stop_barrier")
                # Clearing is only permitted by an explicit post-stop unlock request.
                self.stop_signal.clear()
            if self.mode == "live" and not self.unlocked:
                self.arm.hold()
            with self.cancel_lock:
                if epoch != self.stop_epoch or self.stop_signal.is_set() or self.exiting.is_set():
                    raise Rejected("unlock_cancelled_by_stop_barrier")
                self.unlocked, self.stopped = True, False
            self.evidence.event("unlocked", mode=self.mode, operator_confirmed=True)
            return {"unlocked": True}
        if command == "begin":
            if self.episode or self.active:
                raise Rejected("episode_or_motion_already_active")
            kind, start_id = args["kind"], args["start_id"]
            if kind not in ("exploration", "evaluation"):
                raise ValueError("unknown_episode_kind")
            matching = [e for e in self.episodes if e["kind"] == kind]
            if kind == "exploration" and len(matching) >= self.config.exploration_episodes:
                raise Rejected("exploration_budget_exhausted")
            if kind == "evaluation" and (start_id not in self.config.evaluation_starts or
                    sum(e["start_id"] == start_id for e in matching) >= self.config.repeats_per_start):
                raise Rejected("evaluation_start_or_repeat_budget")
            if self.mode == "sim":
                generation = self.world.snapshot()["reset_generation"]
                if generation == self.used_sim_generation:
                    raise Rejected("fresh_reset_required_for_each_episode")
                if kind == "exploration" and start_id != "fixed":
                    raise Rejected("exploration_requires_fixed_start")
                actual_start = getattr(self, "sim_start_id", self.world.c["initial_start"])
                if actual_start != start_id:
                    raise Rejected("reset_to_requested_start_first")
                if kind == "evaluation":
                    recent = [e for e in self.episodes if e["kind"] == "exploration"][-3:]
                    if len(recent) != 3 or not all(e.get("simulation_outcome") == "success" and e["model_outcome"] == "success" and e["start_id"] == "fixed" for e in recent):
                        raise Rejected("three_confirmed_fixed_successes_required")
            self.episode = {"episode_id": uuid.uuid4().hex, "kind": kind, "start_id": start_id,
                            "began_monotonic_s": time.monotonic(), "moves": 0,
                            "model_outcome": "unknown", "operator_outcome": "unknown"}
            if self.world:
                self.world.operation("begin", episode_id=self.episode["episode_id"])
                self.used_sim_generation = self.world.snapshot()["reset_generation"]
            self.episodes.append(self.episode)
            self.evidence.event("episode_began", **self.episode)
            return {"episode": self.episode}
        if command == "end":
            if not self.episode or self.active:
                raise Rejected("no_idle_episode")
            who, outcome = args["source"], args["outcome"]
            if who not in ("model", "operator") or outcome not in ("success", "failure", "uncertain"):
                raise ValueError("invalid_result_source_or_outcome")
            if outcome == "success":
                if self.mode == "offline":
                    raise Rejected("offline_mode_cannot_claim_physical_success")
                required = ("lifted", "transferred", "released", "gripper_clear", "inside_basket", "no_handoff_or_takeover")
                if not all(args.get(k) is True for k in required) or args.get("observed_hold_s", 0) < self.config.success_hold_seconds:
                    raise Rejected("full_placement_evidence_required")
                before, after = self.observations[args["hold_start_observation"]], self.observations[args["hold_end_observation"]]
                if any(o["payload"].get("episode_id") != self.episode["episode_id"] or
                       o["payload"]["robot_moving"] for o in (before, after)):
                    raise Rejected("hold_evidence_must_belong_to_current_idle_episode")
                if after["t"] - before["t"] < self.config.success_hold_seconds:
                    raise Rejected("hold_observation_interval_too_short")
            self.episode[who + "_outcome"] = outcome
            self.evidence.event("episode_result", episode_id=self.episode["episode_id"], **args)
            if who == "operator" or args.get("close"):
                if self.world:
                    if who != "model":
                        raise Rejected("submit_model_result_before_simulation_evaluation")
                    evaluation = self.world.operation("end")
                    self.episode["simulation_outcome"] = "success" if evaluation["success"] else "failure"
                    self.episode["simulation_evaluation"] = evaluation
                self.episode["ended_at"] = stamp()
                self.evidence.event("episode_ended", **self.episode)
                self.episode = None
            return {"recorded": True}
        if command == "locate":
            from .calibration import locate
            if self.world:
                self._observation(args["observation_id"])
                if args["camera"] != "top" or args["plane"] != "table":
                    raise Rejected("sim_mapping_only_top_table")
                result = self.capture.locate(args["pixel"])
                self.evidence.event("located", observation_id=args["observation_id"], **result)
                return result
            if not self.config.live:
                raise Rejected("measured_geometry_not_configured")
            obs = self._observation(args["observation_id"])
            camera = args["camera"]
            result = locate(self.config.live.geometry_file, camera, args["plane"], args["pixel"],
                            obs["payload"]["images"][camera])
            self.evidence.event("located", observation_id=args["observation_id"], **result)
            return result
        if command not in ("check", "move"):
            raise ValueError("unknown_command")
        self._unchanged()
        action = Action.model_validate(args["action"])
        if action.request_id in self.receipts:
            raise Rejected("duplicate_request; use receipt")
        if self.active:
            raise Rejected("busy")
        if self.stopped or not self.unlocked:
            raise Rejected("stopped_or_locked")
        self._observation(action.observation_id)
        goal, details = self.geometry.validate(self.q, action)
        encoded = action.model_dump_json()
        if command == "check":
            token = uuid.uuid4().hex
            self.checks[token] = {"action": encoded, "q": self.q.copy()}
            self.evidence.event("checked", action=action.model_dump(), check_token=token, **details)
            return {"check_token": token, "goal_joints_deg": deg_from_q(goal), **details}
        checked = self.checks.get(args.get("check_token"))
        # Validation can take time; refresh the bus state before committing a move.
        self._read_state()
        self._finite_state()
        self._observation(action.observation_id)
        if (not checked or checked["action"] != encoded or
                np.max(np.abs(checked["q"][:5] - self.q[:5])) > math.radians(self.config.limits.state_drift_deg) or
                abs(checked["q"][5] - self.q[5]) > self.config.limits.gripper_tolerance_pct):
            raise Rejected("missing_or_invalidated_check")
        if not self.episode:
            raise Rejected("begin_episode_first")
        now = time.monotonic()
        if now - self.episode["began_monotonic_s"] >= self.config.episode_seconds or self.episode["moves"] >= self.config.episode_moves:
            raise Rejected("episode_budget_exhausted")
        before = self._observe()
        receipt = {"request_id": action.request_id, "status": "running", "action": action.model_dump(),
                   "episode_id": self.episode["episode_id"], "before_observation": before["observation_id"],
                   "mode": self.mode, "began_at": stamp()}
        with self.cancel_lock:
            if epoch != self.stop_epoch or self.stop_signal.is_set() or self.exiting.is_set():
                raise Rejected("request_cancelled_by_stop_barrier")
            self.evidence.event("move_started", **receipt)
            self.receipts[action.request_id] = receipt
            self.episode["moves"] += 1
            self.motion_generation += 1
            self.active = {"id": action.request_id, "goal": goal, "started": now,
                           "settled_since": None, "tracking_since": None}
            self.q_cmd = self.q.copy()
        return {"receipt": receipt}

    def _halt(self, status, reason):
        self.stopped = True
        self.q_cmd = self.q.copy()
        try:
            if self.mode in ("live", "sim") and (self.unlocked or self.arm.torque_on):
                # Persist the stop target too. An evidence failure prohibits this write.
                self.evidence.tick(request_id=self.active["id"] if self.active else None,
                                   measured=deg_from_q(self.q), command=deg_from_q(self.q), stop_hold=reason)
                self.arm.send_deg(deg_from_q(self.q))
        finally:
            self._finish(status, reason)

    def _tick(self, now, dt, elapsed=None):
        if self.stop_signal.is_set() or self.exiting.is_set():
            return
        lim, active = self.config.limits, self.active
        if now - active["started"] > lim.move_timeout_s:
            self._halt("failed", "move_timeout")
            return
        if now - self.episode["began_monotonic_s"] >= self.config.episode_seconds:
            self._halt("failed", "episode_timeout")
            return
        self.capture.snapshot(lim.frame_age_s)
        if self.mode == "live":
            self._validate_live_state(self.q)
        tracking = np.max(np.abs(self.q_cmd[:5] - self.q[:5]))
        if tracking > math.radians(lim.tracking_tolerance_deg):
            active["tracking_since"] = active["tracking_since"] or now
            if now - active["tracking_since"] > lim.tracking_timeout_s:
                raise RuntimeError("joint_tracking_error")
        else:
            active["tracking_since"] = None
        previous_command = self.q_cmd.copy()
        step = planner.step(previous_command, active["goal"], self.q, dt, self.geometry.planner_limits())
        # The speed/lead planner need not follow the prechecked q -> goal line.
        # Validate the actual next segment from both measured and commanded states.
        commanded_samples = self.geometry.validate_segment(previous_command, step.q_next)
        measured_samples = self.geometry.validate_segment(self.q, step.q_next)
        self.q_cmd = step.q_next
        # Persist the intended command before issuing it. Logging failure prevents this write.
        self.evidence.tick(request_id=active["id"], measured=deg_from_q(self.q), command=deg_from_q(self.q_cmd),
                           speed_limited=step.speed_limited, lead_limited=step.lead_limited,
                           commanded_path_samples=commanded_samples, measured_path_samples=measured_samples,
                           planned_dt_s=dt, interval_since_previous_iteration_s=elapsed,
                           pre_write_elapsed_s=time.monotonic() - now)
        with self.cancel_lock:
            if self.stop_signal.is_set() or self.exiting.is_set():
                return
            self.arm.send_deg(deg_from_q(self.q_cmd))
        proposed = self.receipts[active["id"]]["action"]
        actual = self.geometry.state(self.q)
        reached = (np.max(np.abs(self.q[:5] - active["goal"][:5])) <= math.radians(lim.orientation_tolerance_deg)
                   and np.linalg.norm(np.array(actual["xyz_m"]) - proposed["xyz_m"]) <= lim.position_tolerance_m
                   and max(abs(actual[k] - proposed[k]) for k in ("pitch_deg", "roll_deg")) <= lim.orientation_tolerance_deg
                   and abs(self.q[5] - proposed["gripper_pct"]) <= lim.gripper_tolerance_pct)
        if self.world and not reached:
            arm_reached = (np.linalg.norm(np.array(actual["xyz_m"]) - proposed["xyz_m"]) <= lim.position_tolerance_m
                           and max(abs(actual[k] - proposed[k]) for k in ("pitch_deg", "roll_deg")) <= lim.orientation_tolerance_deg)
            blocked = (arm_reached and self.q[5] > proposed["gripper_pct"] + lim.gripper_tolerance_pct
                       and self.arm.contact_settled())
            active["contact_since"] = (active.get("contact_since") or now) if blocked else None
            if blocked and now - active["contact_since"] >= self.world.c["contact_settle_s"]:
                self._finish("contact_stopped", "gripper blocked by simulated object; target aperture not reached; not grasp success")
                return
        if reached:
            active["settled_since"] = active["settled_since"] or now
            if now - active["settled_since"] >= lim.settle_s:
                self._finish("executed", "target_reached; not a grasp or placement verdict")
        else:
            active["settled_since"] = None

    def _finish(self, status, reason, fresh_state_available=True):
        if not self.active:
            return
        identity = self.active["id"]
        self.active = None
        # A caller may still hold the earlier running receipt. Build the terminal
        # record separately so it cannot observe half-written post-action fields.
        receipt = dict(self.receipts[identity])
        receipt.update(status=status, reason=reason, ended_at=stamp(),
                       fresh_state_unavailable=not fresh_state_available,
                       final_state_host_received_at=getattr(self, "q_received_at", None))
        try:
            receipt["final_state"] = self.geometry.state(self.q)
        except Exception as exc:
            receipt["final_state"] = None
            receipt["final_state_error"] = str(exc)
        # Faults can prevent a post-image; the missing evidence is explicit.
        receipt["after_observation"] = None
        try:
            receipt["after_observation"] = self._observe()["observation_id"]
        finally:
            self.receipts[identity] = receipt
            atomic_json(self.evidence.root / ("receipt_" + identity + ".json"), receipt)
            self.evidence.event("move_finished", **receipt)


def serve(config, config_path, mode, *, viewer=False, viewer_hz=20):
    if viewer and mode != "sim":
        raise ValueError("native viewer is available only in sim mode")
    if not math.isfinite(viewer_hz) or viewer_hz <= 0:
        raise ValueError("viewer_hz must be finite and positive")
    runtime = Runtime(config, config_path, mode)
    session_dir = None
    display = None
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                self.request.settimeout(CLIENT_TIMEOUT_S)
                _, peer_uid, _ = struct.unpack("3i", self.request.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED,
                                                                         struct.calcsize("3i")))
                if peer_uid != os.getuid():
                    raise PermissionError("local_peer_must_use_same_user_account")
                raw = self.rfile.readline(MAX_MESSAGE_BYTES + 1)
                if len(raw) > MAX_MESSAGE_BYTES:
                    raise ValueError("message_too_large")
                request = json.loads(raw)
                result = runtime.call(request["command"], request.get("arguments"))
            except Exception as exc:
                result = {"ok": False, "reason": str(exc)}
            self.wfile.write((json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n").encode())
    class Server(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True
    try:
        runtime.start()
        if viewer:
            from .sim.viewer import SnapshotViewer
            display = SnapshotViewer(runtime.world)
        config.runtime_root.mkdir(parents=True, exist_ok=True)
        session_dir = config.runtime_root / runtime.evidence.run_id
        session_dir.mkdir()
        (session_dir / "README.md").write_text(
            f"Created {stamp()}. Task: VLM local IPC for this run. May be removed after the controller exits and evidence is archived.\n")
        # Linux abstract sockets avoid the 108-byte limit on the long repository path.
        address_name = "so101-vlm-" + runtime.evidence.run_id
        address = "\0" + address_name
        session_file = session_dir / "session.json"
        atomic_json(session_file, {"run_id": runtime.evidence.run_id, "socket": address_name,
                                  "pid": os.getpid(), "mode": mode,
                                  "config_sha256": config.digest, "evidence": str(runtime.evidence.root)})
        with Server(address, Handler) as server:
            print(json.dumps({"session": str(session_file), "evidence": str(runtime.evidence.root),
                              "mode": mode}, ensure_ascii=False), flush=True)
            server.timeout = min(.2, 1 / viewer_hz) if display else .2
            while runtime.thread.is_alive() and not runtime.exiting.is_set():
                if display and not display.update():
                    break
                server.handle_request()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            fault = runtime.close() if runtime.thread.ident is not None else runtime.fault
        finally:
            if display:
                display.close()
        if session_dir is not None:
            atomic_json(session_dir / "closed.json", {"fault": fault, "closed_at": stamp()})
    return 1 if fault else 0


def request(session_file, command, arguments):
    session = json.loads(Path(session_file).read_text())
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(CLIENT_TIMEOUT_S)
        client.connect("\0" + session["socket"])
        client.sendall((json.dumps({"command": command, "arguments": arguments}, allow_nan=False) + "\n").encode())
        stream = client.makefile("rb")
        raw = stream.readline(MAX_MESSAGE_BYTES + 1)
        if len(raw) > MAX_MESSAGE_BYTES:
            raise ValueError("response_too_large")
        return json.loads(raw)
