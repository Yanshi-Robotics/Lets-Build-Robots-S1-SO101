"""Strict experiment configuration. Example limits are offline fixtures, not safe limits."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class Limits(Strict):
    workspace_min_m: tuple[float, float, float]
    workspace_max_m: tuple[float, float, float]
    pitch_deg: tuple[float, float]
    roll_deg: tuple[float, float]
    max_translation_m: float = Field(gt=0)
    max_rotation_deg: float = Field(gt=0)
    max_gripper_change_pct: float = Field(gt=0, le=100)
    joint_speed_rad_s: float = Field(gt=0)
    gripper_speed_pct_s: float = Field(gt=0)
    gripper_tolerance_pct: float = Field(gt=0, le=100)
    joint_lead_deg: float = Field(gt=0)
    gripper_lead_pct: float = Field(gt=0, le=100)
    max_joint_step_deg: float = Field(gt=0)
    position_tolerance_m: float = Field(gt=0)
    orientation_tolerance_deg: float = Field(gt=0)
    tracking_tolerance_deg: float = Field(gt=0)
    tracking_timeout_s: float = Field(gt=0)
    state_drift_deg: float = Field(gt=0)
    collision_sample_deg: float = Field(gt=0)
    collision_margin_m: float = Field(ge=0)
    observation_age_s: float = Field(gt=0)
    frame_age_s: float = Field(gt=0)
    move_timeout_s: float = Field(gt=0)
    settle_s: float = Field(gt=0)
    control_hz: float = Field(gt=0)

    @model_validator(mode="after")
    def ordered(self):
        if any(a >= b for a, b in zip(self.workspace_min_m, self.workspace_max_m)):
            raise ValueError("workspace bounds must increase")
        if any(a >= b for a, b in (self.pitch_deg, self.roll_deg)):
            raise ValueError("orientation bounds must increase")
        return self


class Box(Strict):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    center_m: tuple[float, float, float]
    size_m: tuple[float, float, float]
    base_mount_contact: bool = False

    @model_validator(mode="after")
    def positive(self):
        if min(self.size_m) <= 0:
            raise ValueError("box sizes must be positive")
        return self


class Live(Strict):
    port: str
    robot_id: str
    calibration_dir: Path
    camera_config: Path
    geometry_file: Path
    operator: str
    measured_at: str
    accepted: bool = False
    servo_p_coefficient: Literal[16] = 16


class Config(Strict):
    controller: Literal["codex_session"] = "codex_session"
    model_label: str | None = None
    model_label_source: Literal["unknown", "user_reported", "client_metadata"] = "unknown"
    model_dir: Path
    evidence_root: Path
    report_root: Path
    runtime_root: Path
    offline_state_deg: dict[str, float]
    fixture_images: dict[str, Path] = Field(default_factory=dict)
    limits: Limits
    obstacles: tuple[Box, ...] = ()
    live: Live | None = None
    sim_scene: Path | None = None
    # Research budgets, not hardware safety thresholds.
    exploration_episodes: int = Field(default=3, gt=0)
    episode_seconds: float = Field(default=1200, gt=0)
    episode_moves: int = Field(default=60, gt=0)
    evaluation_starts: tuple[str, ...] = ("P1", "P2", "P3", "P4", "P5")
    repeats_per_start: int = Field(default=2, gt=0)
    success_hold_seconds: float = Field(default=3, ge=3)
    video_segment_s: float = Field(gt=0)  # Close/read back bounded chunks during a live run.
    minimum_free_bytes: int = Field(default=1073741824, gt=0)  # Reserve 1 GiB for evidence.

    @model_validator(mode="after")
    def identities(self):
        if len(set(self.evaluation_starts)) != len(self.evaluation_starts):
            raise ValueError("evaluation start IDs must be unique")
        if len({x.name for x in self.obstacles}) != len(self.obstacles):
            raise ValueError("obstacle names must be unique")
        if any(not math.isfinite(v) for v in self.offline_state_deg.values()):
            raise ValueError("offline joint state must be finite")
        return self

    @property
    def digest(self):
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()

    def live_ready(self):
        if self.live is None or not self.live.accepted:
            raise ValueError("live mode requires an operator-accepted measured profile")
        if not self.live.operator.strip() or not self.live.measured_at.strip():
            raise ValueError("operator and measurement date are required")
        for p in (self.live.camera_config, self.live.geometry_file,
                  self.live.calibration_dir / (self.live.robot_id + ".json")):
            if not p.is_file():
                raise ValueError(f"missing measured input: {p}")
        names = {x.name for x in self.obstacles}
        if "table" not in names or not any(n.startswith("basket_") for n in names):
            raise ValueError("measured table and basket obstacles are required")
        if self.evidence_root == self.report_root:
            raise ValueError("raw evidence and final reports need separate roots")
        from .calibration import mapping
        mapping(self.live.geometry_file)
        if any(b.base_mount_contact and b.name != "table" for b in self.obstacles):
            raise ValueError("only the table may contact the fixed base")


def load(path: Path) -> Config:
    path = path.resolve()
    data = json.loads(path.read_text())
    def resolve(value):
        p = Path(value).expanduser()
        return str(p.resolve() if p.is_absolute() else (path.parent / p).resolve())
    for key in ("model_dir", "evidence_root", "report_root", "runtime_root"):
        data[key] = resolve(data[key])
    data["fixture_images"] = {k: resolve(v) for k, v in data.get("fixture_images", {}).items()}
    if data.get("sim_scene"):
        data["sim_scene"] = resolve(data["sim_scene"])
    if data.get("live"):
        for key in ("calibration_dir", "camera_config", "geometry_file"):
            data["live"][key] = resolve(data["live"][key])
    return Config.model_validate(data)


class Action(Strict):
    request_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    observation_id: str
    xyz_m: tuple[float, float, float]
    pitch_deg: float
    roll_deg: float
    gripper_pct: float = Field(ge=0, le=100)
    rationale: str = Field(min_length=1, max_length=2000)
    expected_result: str = Field(min_length=1, max_length=2000)
