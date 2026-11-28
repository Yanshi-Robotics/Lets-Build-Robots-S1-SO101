"""Explicit static offline fixtures or continuously recorded live cameras.

No device is opened by import or by the fixture implementation.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time

from .evidence import stamp, atomic_json

CAMERA_ROLES = ("top", "wrist")
CAMERA_JOIN_SECONDS = 5.0  # Only a camera thread; the serial owner is joined without a timeout.


def rotate(cv2, frame, angle):
    codes = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, -90: cv2.ROTATE_90_COUNTERCLOCKWISE}
    return cv2.rotate(frame, codes[angle]) if angle else frame


class FixtureCapture:
    def __init__(self, paths):
        import cv2
        self.images = {}
        for name, path in paths.items():
            if name not in CAMERA_ROLES:
                raise ValueError("unknown fixture camera role")
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"unreadable offline fixture: {path}")
            self.images[name] = image

    def start(self):
        pass

    def snapshot(self, max_age_s):
        return {name: {"image": image.copy(), "source": "offline_static_fixture",
                       "host_received_monotonic_s": time.monotonic(), "host_received_at": stamp(),
                       "hardware_exposure_at": None, "original_capture_at": None,
                       "capture_age_s": None, "synchronized": False}
                for name, image in self.images.items()}

    def error(self):
        return None

    def stop(self):
        return {"mode": "offline_static_fixture", "videos": [], "closed": True}


class VideoRecorder:
    """Bounded MJPG chunks detect silent write failures by decoding closed files.

    OpenCV cannot acknowledge each encoded write. Detection occurs at chunk close,
    not necessarily on the first failed frame; this limitation is recorded.
    """
    def __init__(self, evidence, name, fps, segment_s):
        self.evidence, self.name, self.fps, self.segment_s = evidence, name, fps, segment_s
        self.writer = self.timestamps = None
        self.results = []

    def write(self, frame, meta):
        import cv2
        now = meta["host_received_monotonic_s"]
        if self.writer is not None and now - self.began >= self.segment_s:
            self.close_segment()
        if self.writer is None:
            self.path = self.evidence.root / "videos" / f"{self.name}_{len(self.results):05d}.avi"
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"MJPG"),
                                         self.fps, (frame.shape[1], frame.shape[0]))
            if not self.writer.isOpened():
                self.writer.release()
                self.writer = None
                raise RuntimeError("video_writer_open_failed:" + self.name)
            self.began, self.count = now, 0
            self.timestamps = self.path.with_suffix(".frames.jsonl").open("w", encoding="utf-8")
        self.evidence.check_disk()
        if not self.writer.isOpened():
            raise RuntimeError("video_writer_closed:" + self.name)
        self.writer.write(frame)
        self.timestamps.write(json.dumps(meta, allow_nan=False) + "\n")
        self.timestamps.flush()
        os.fsync(self.timestamps.fileno())
        self.count += 1

    def close_segment(self):
        import cv2
        if self.writer is None:
            return
        self.writer.release()
        self.writer = None
        if self.timestamps is not None:
            self.timestamps.close()
            self.timestamps = None
        reader = cv2.VideoCapture(str(self.path))
        decoded = 0
        try:
            while reader.read()[0]:
                decoded += 1
        finally:
            reader.release()
        result = {"path": str(self.path), "written_frames": self.count, "decoded_frames": decoded,
                  "verified": self.count > 0 and decoded == self.count,
                  "nominal_fps": self.fps, "time_base": "host_receive",
                  "hardware_exposure_at": None, "silent_failure_detection": "at_segment_close",
                  "segment_limit_s": self.segment_s}
        self.results.append(result)
        atomic_json(self.path.with_suffix(".json"), result)
        if not result["verified"]:
            raise RuntimeError("video_readback_failed:" + self.name)


class LiveCapture:
    def __init__(self, config_path, evidence, frame_age_s, segment_s):
        data = json.loads(config_path.read_text())
        if set(data) != set(CAMERA_ROLES):
            raise ValueError("exactly top and wrist are required")
        paths = [str(__import__('pathlib').Path(data[n]["index_or_path"]).resolve()) for n in CAMERA_ROLES]
        if len(set(paths)) != len(paths):
            raise ValueError("duplicate_camera_device")
        for n in CAMERA_ROLES:
            if data[n]["type"] != "opencv" or data[n].get("rotation", 0) not in (0, 90, 180, -90):
                raise ValueError("unsupported camera configuration")
            if any(type(data[n].get(k)) is not int or data[n][k] <= 0 for k in ("width", "height")):
                raise ValueError("positive integer camera size required")
            fps = data[n].get("fps")
            if not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
                raise ValueError("positive finite camera FPS required")
        self.data, self.evidence, self.max_age = data, evidence, frame_age_s
        self.segment_s = segment_s
        self.lock = threading.Lock()
        self.frames, self.results = {}, {}
        self.failure = None
        self.stopping = threading.Event()
        self.threads = []

    def start(self):
        for name in CAMERA_ROLES:
            thread = threading.Thread(target=self._run, args=(name,), name="vlm-camera-" + name, daemon=True)
            self.threads.append(thread)
            thread.start()
        deadline = time.monotonic() + CAMERA_JOIN_SECONDS
        while time.monotonic() < deadline:
            if self.error():
                raise RuntimeError(self.error())
            with self.lock:
                if len(self.frames) == len(CAMERA_ROLES):
                    return
            time.sleep(.02)
        raise RuntimeError("camera_startup_timeout")

    def _run(self, name):
        import cv2
        cfg = self.data[name]
        capture = None
        recorder = VideoRecorder(self.evidence, name, cfg["fps"], self.segment_s)
        count = 0
        began = time.monotonic()
        try:
            capture = cv2.VideoCapture(cfg["index_or_path"], cv2.CAP_V4L2)
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cfg.get("fourcc", "MJPG")))
            for key, prop in (("width", cv2.CAP_PROP_FRAME_WIDTH), ("height", cv2.CAP_PROP_FRAME_HEIGHT),
                              ("fps", cv2.CAP_PROP_FPS)):
                capture.set(prop, cfg[key])
            if not capture.isOpened():
                raise RuntimeError("camera_open_failed:" + name)
            while not self.stopping.is_set():
                ok, frame = capture.read()
                received = time.monotonic()
                if not ok:
                    raise RuntimeError("camera_read_failed:" + name)
                if frame.shape[:2] != (cfg["height"], cfg["width"]):
                    raise RuntimeError("camera_size_mismatch:" + name)
                frame = rotate(cv2, frame, cfg.get("rotation", 0))
                meta = {"source": "live_camera", "host_received_monotonic_s": received,
                        "host_received_at": stamp(), "hardware_exposure_at": None,
                        "original_capture_at": None, "synchronized": False, "frame_index": count}
                recorder.write(frame, meta)
                count += 1
                with self.lock:
                    self.frames[name] = {"image": frame.copy(), **meta}
        except Exception as exc:
            with self.lock:
                self.failure = f"{type(exc).__name__}:{exc}"
            self.stopping.set()
        finally:
            if capture is not None:
                capture.release()
            try:
                recorder.close_segment()
                if not recorder.results:
                    raise RuntimeError("no_recorded_frames:" + name)
            except Exception as exc:
                with self.lock:
                    self.failure = self.failure or f"video_close_failed:{exc}"
                self.stopping.set()
            with self.lock:
                self.results[name] = {"segments": recorder.results, "written_frames": count,
                                      "wall_seconds": time.monotonic() - began}

    def snapshot(self, max_age_s):
        with self.lock:
            if self.failure:
                raise RuntimeError(self.failure)
            if set(self.frames) != set(CAMERA_ROLES):
                raise RuntimeError("missing_camera")
            now = time.monotonic()
            out = {}
            for name, frame in self.frames.items():
                age = now - frame["host_received_monotonic_s"]
                if age > max_age_s:
                    raise RuntimeError("stale_camera:" + name)
                out[name] = {**frame, "image": frame["image"].copy(), "capture_age_s": age}
            return out

    def error(self):
        with self.lock:
            return self.failure

    def stop(self):
        self.stopping.set()
        for thread in self.threads:
            thread.join(CAMERA_JOIN_SECONDS)
        alive = [thread.name for thread in self.threads if thread.is_alive()]
        result = {"mode": "live_camera", "closed": not alive,
                  "unclosed_threads": alive, "videos": dict(self.results), "error": self.error()}
        if alive:
            result["error"] = "camera_thread_did_not_exit"
        return result
