"""Append-only research evidence, with explicit unknowns and no retention pruning."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ZONE = ZoneInfo("Asia/Shanghai")


def versions():
    packages = {}
    for name in ("lerobot", "placo", "pin", "coal-library", "numpy", "pydantic", "opencv-python-headless", "mujoco"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    repo = Path(__file__).resolve().parents[1]
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False)
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages,
            "git_head": head.stdout.strip() if head.returncode == 0 else None,
            "source_binding": "sources.json includes the current working files, not only HEAD"}


def stamp():
    return datetime.now(ZONE).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    pending = path.with_name(path.name + ".pending")
    with pending.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


class Evidence:
    def __init__(self, config, mode):
        self.config = config
        self.run_id = datetime.now(ZONE).strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:12]
        self.root = config.evidence_root / self.run_id
        self.root.mkdir(parents=True, exist_ok=False)
        (self.root / "images").mkdir()
        (self.root / "videos").mkdir()
        self.lock = threading.RLock()
        self.mode = mode
        (self.root / "README.md").write_text(
            f"Created {stamp()}. Task: SO-101 VLM experiment evidence ({mode}). "
            "Keep all failures. Do not prune automatically. Removal requires operator acceptance and an independent evidence archive.\n")
        self.check_disk()
        atomic_json(self.root / "metadata.json", {
            "run_id": self.run_id, "mode": mode, "created_at": stamp(),
            "controller": "current_codex_session", "model_label": config.model_label,
            "model_label_source": config.model_label_source, "provider_revision": None,
            "config": config.model_dump(mode="json"), "config_sha256": config.digest,
            "policy_weights_loaded": False, "api_tokens": None, "api_cost": None,
            "physical_acceptance": "unverified", "hardware_exposure_timestamp": None,
            "versions": versions(),
        })
        self.event("run_created", mode=mode)

    def check_disk(self):
        if shutil.disk_usage(self.root).free < self.config.minimum_free_bytes:
            raise OSError("evidence_disk_reserve_exhausted")

    def event(self, event_type, **fields):
        with self.lock:
            self.check_disk()
            if "kind" in fields:
                fields["episode_kind"] = fields.pop("kind")
            record = {**fields, "kind": event_type, "wall_time": stamp(), "monotonic_s": time.monotonic()}
            with (self.root / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            return record

    def tick(self, **fields):
        with self.lock:
            self.check_disk()
            with (self.root / "ticks.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"monotonic_s": time.monotonic(), **fields}, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())

    def observation(self, observation_id, frames, state, **fields):
        import cv2
        folder = self.root / "images" / observation_id
        folder.mkdir()
        images = {}
        for name, item in frames.items():
            path = folder / (name + ".png")
            if not cv2.imwrite(str(path), item["image"]):
                raise OSError("image_write_failed")
            images[name] = {k: v for k, v in item.items() if k != "image"}
            images[name].update(path=str(path), sha256=sha256(path))
            # The annotation is a derivative; the original pixels remain separate.
            annotated = item["image"].copy()
            cv2.putText(annotated, f"{name} | {self.mode} | {observation_id[:8]}",
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 255), 1)
            marked = folder / (name + "_annotated.png")
            if not cv2.imwrite(str(marked), annotated):
                raise OSError("annotated_image_write_failed")
            images[name]["annotated_path"] = str(marked)
        payload = {"observation_id": observation_id, "mode": self.mode, "state": state,
                   "images": images, **fields}
        atomic_json(folder / "observation.json", payload)
        self.event("observation", **payload)
        return payload

    def close(self, status):
        self.event("run_closed", **status)
        atomic_json(self.root / "summary.json", status)


def source_manifest(config_path, config):
    repo = Path(__file__).resolve().parents[1]
    paths = list((repo / "VLM").glob("*.py")) + list((repo / "Cartesian").glob("*.py"))
    paths += [Path(config_path), config.model_dir / "so101_new_calib.urdf"]
    paths += list((config.model_dir / "assets").glob("*.stl"))
    paths += list(config.fixture_images.values())
    if config.sim_scene:
        paths += [config.sim_scene]
        paths += [p for p in (repo / "VLM/sim").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    if config.live:
        paths += [config.live.camera_config, config.live.geometry_file,
                  config.live.calibration_dir / (config.live.robot_id + ".json")]
    return {str(p.resolve()): sha256(p) for p in paths if p.is_file()}


def snapshot_sources(evidence, sources):
    """Preserve actual source/config/model bytes, including uncommitted files."""
    repo = Path(__file__).resolve().parents[1]
    entries = {}
    for name, digest in sources.items():
        evidence.check_disk()
        source = Path(name)
        if source.is_relative_to(repo):
            relative = Path("source_snapshot/repository") / source.relative_to(repo)
        else:
            identity = hashlib.sha256(str(source.parent).encode()).hexdigest()[:12]
            relative = Path("source_snapshot/external") / identity / source.name
        target = evidence.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if sha256(target) != digest or sha256(source) != digest:
            raise OSError("source_changed_during_snapshot:" + name)
        entries[name] = {"snapshot": relative.as_posix(), "sha256": digest}
    atomic_json(evidence.root / "source-snapshot.json", entries)
    return entries
