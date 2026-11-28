"""Reuse Cartesian FK/IK; check sampled whole-arm geometry with installed Coal.

Sampling and rigid boxes do not prove continuous collision freedom or model a soft bag.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

# Existing course files import siblings by folder. Keep this compatibility at one boundary.
CARTESIAN = Path(__file__).resolve().parents[1] / "Cartesian"
if str(CARTESIAN) not in sys.path:
    sys.path.insert(0, str(CARTESIAN))
from so101_model import Model, ARM_JOINTS, ALL_JOINTS, GRIPPER  # noqa: E402
from solver import Solver, SOLVE_TOLERANCE_M, SOLVE_TOLERANCE_RAD  # noqa: E402
from target import Target  # noqa: E402
from so101_arm import FakeArm, q_from_deg, deg_from_q  # noqa: E402
import planner  # noqa: E402

MAX_PATH_SAMPLES = 10000  # Bound validation CPU work from an invalid sampling profile.


class Rejected(ValueError):
    pass


class Geometry:
    def __init__(self, config, calibration_path=None):
        import pinocchio as pin
        import coal
        self.pin = pin
        self.config = config
        self.model = Model(config.model_dir, calibration_path)
        self.solver = Solver(self.model,
                             # Leave the existing solver's tighter margin for
                             # actuator tracking; never loosen accepted limits.
                             tolerance_m=min(SOLVE_TOLERANCE_M, config.limits.position_tolerance_m),
                             tolerance_rad=min(SOLVE_TOLERANCE_RAD, math.radians(config.limits.orientation_tolerance_deg)))
        r = self.model.robot
        self.collision_model = pin.GeometryModel(r.collision_model)
        self.collision_model.removeAllCollisionPairs()
        self.assembly_exclusions = []
        objects = self.collision_model.geometryObjects
        # Same body and parent/child body meshes touch by design. Exclusion is explicit
        # and logged; adjacent joint folding is not certified by this check.
        for i in range(len(objects)):
            for j in range(i + 1, len(objects)):
                a, b = int(objects[i].parentJoint), int(objects[j].parentJoint)
                adjacent = a == b or int(r.model.parents[a]) == b or int(r.model.parents[b]) == a
                if adjacent:
                    self.assembly_exclusions.append([objects[i].name, objects[j].name])
                else:
                    self.collision_model.addCollisionPair(pin.CollisionPair(i, j))
        robot_count = len(objects)
        for box in config.obstacles:
            obj = pin.GeometryObject("scene_" + box.name, 0, 0,
                                     pin.SE3(np.eye(3), np.array(box.center_m)), coal.Box(*box.size_m))
            index = self.collision_model.addGeometryObject(obj)
            for i in range(robot_count):
                # The fixed base is mounted to the measured table, not a moving link.
                if box.base_mount_contact and int(objects[i].parentJoint) == 1:
                    continue
                self.collision_model.addCollisionPair(pin.CollisionPair(i, index))
        self.collision_data = pin.GeometryData(self.collision_model)
        for request in self.collision_data.collisionRequests:
            request.security_margin = config.limits.collision_margin_m
        self.robot_data = r.model.createData()

    def state(self, q):
        t = self.model.target_from_q(q)
        return {"joints_deg": deg_from_q(q), "xyz_m": list(t.xyz),
                "pitch_deg": math.degrees(t.pitch), "roll_deg": math.degrees(t.roll),
                "gripper_pct": t.gripper_pct}

    def collisions(self, q):
        self.model.fk(q)
        r = self.model.robot
        self.pin.updateGeometryPlacements(r.model, self.robot_data, self.collision_model,
                                         self.collision_data, r.state.q)
        # Collision queries prune separated BVH nodes. Computing exact distances
        # for every mesh pair was too slow for the control loop. Coal applies the
        # configured positive security margin to these collision requests too.
        for result in self.collision_data.collisionResults:
            result.clear()  # Later pairs may be unvisited after an early collision exit.
        if not self.pin.computeCollisions(self.collision_model, self.collision_data, True):
            return []
        index = next(i for i, result in enumerate(self.collision_data.collisionResults) if result.isCollision())
        pair = self.collision_model.collisionPairs[index]
        result = self.pin.computeDistance(self.collision_model, self.collision_data, index)
        objs = self.collision_model.geometryObjects
        return [[objs[pair.first].name, objs[pair.second].name, float(result.min_distance)]]

    def validate(self, q, action):
        lim = self.config.limits
        xyz = np.array(action.xyz_m)
        if np.any(xyz < lim.workspace_min_m) or np.any(xyz > lim.workspace_max_m):
            raise Rejected("workspace")
        if not lim.pitch_deg[0] <= action.pitch_deg <= lim.pitch_deg[1]:
            raise Rejected("pitch_range")
        if not lim.roll_deg[0] <= action.roll_deg <= lim.roll_deg[1]:
            raise Rejected("roll_range")
        current = self.model.target_from_q(q)
        if np.linalg.norm(xyz - current.xyz) > lim.max_translation_m:
            raise Rejected("translation_step")
        if max(abs(action.pitch_deg - math.degrees(current.pitch)),
               abs(action.roll_deg - math.degrees(current.roll))) > lim.max_rotation_deg:
            raise Rejected("rotation_step")
        if abs(action.gripper_pct - q[5]) > lim.max_gripper_change_pct:
            raise Rejected("gripper_step")
        target = Target(tuple(xyz), math.radians(action.pitch_deg),
                        math.radians(action.roll_deg), action.gripper_pct)
        solution = self.solver.solve(q.copy(), target)
        error = solution.error
        if not solution.converged or error.position_m > lim.position_tolerance_m:
            raise Rejected("ik_position_or_convergence")
        if max(abs(error.pitch_rad), abs(error.roll_rad)) > math.radians(lim.orientation_tolerance_deg):
            raise Rejected("ik_orientation")
        goal = solution.q_goal.copy()
        if not np.isfinite(goal).all():
            raise Rejected("nonfinite_ik")
        if np.max(np.abs(goal[:5] - q[:5])) > math.radians(lim.max_joint_step_deg):
            raise Rejected("joint_step")
        for i, name in enumerate(ARM_JOINTS):
            lo, hi = self.model.limits[name]
            if not lo <= goal[i] <= hi:
                raise Rejected("joint_limit")
        count = self.validate_segment(q, goal)
        return goal, {"position_error_m": error.position_m,
                      "pitch_error_deg": math.degrees(error.pitch_rad),
                      "roll_error_deg": math.degrees(error.roll_rad), "path_samples": count}

    def validate_segment(self, start, end):
        """Sample each actual command segment, including the moving gripper mesh.

        Independent motor timing remains unmodelled; this is a sampled geometric
        check, not a guarantee about the physical swept volume.
        """
        lim = self.config.limits
        angular_span = max(float(np.max(np.abs(end[:5] - start[:5]))),
                           abs(self.model.gripper_angle(end[5]) - self.model.gripper_angle(start[5])))
        count = max(2, math.ceil(angular_span / math.radians(lim.collision_sample_deg)) + 1)
        if count > MAX_PATH_SAMPLES:
            raise Rejected("path_sampling_budget_exceeded")
        try:
            for fraction in np.linspace(0, 1, count):
                q = start + fraction * (end - start)
                if not np.isfinite(q).all() or not 0 <= q[5] <= 100:
                    raise Rejected("path_invalid_state")
                for i, name in enumerate(ARM_JOINTS):
                    lo, hi = self.model.limits[name]
                    if not lo <= q[i] <= hi:
                        raise Rejected("path_joint_limit")
                xyz = np.array(self.model.target_from_q(q).xyz)
                if np.any(xyz < lim.workspace_min_m) or np.any(xyz > lim.workspace_max_m):
                    raise Rejected("path_workspace")
                bad = self.collisions(q)
                if bad:
                    raise Rejected(f"collision:{bad[0]}")
        finally:
            self.model.fk(start)
        return count

    def planner_limits(self):
        lim = self.config.limits
        return planner.Limits(np.array([lim.joint_speed_rad_s] * 5 + [lim.gripper_speed_pct_s]),
                              np.array([math.radians(lim.joint_lead_deg)] * 5 + [lim.gripper_lead_pct]))
