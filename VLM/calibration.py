"""Measured planar mapping. No inference of height from a single RGB image."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import cv2
import numpy as np

from .evidence import atomic_json, sha256, stamp


def metadata(data):
    if data.get("camera") != "top" or data.get("camera_fixed") is not True:
        raise ValueError("only a fixed top camera supports the first planar mapping")
    if any(not isinstance(data.get(k), str) or not data[k].strip()
           for k in ("plane", "measured_by", "measured_at")):
        raise ValueError("plane and measurement provenance required")
    size = data.get("image_size")
    if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
        raise ValueError("positive integer image size required")
    if data.get("rotation") not in (0, 90, 180, -90):
        raise ValueError("invalid image rotation")
    for key in ("plane_z_m", "max_validation_error_m"):
        value = data.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("finite calibration field required: " + key)
    if data["max_validation_error_m"] <= 0:
        raise ValueError("positive validation error threshold required")
    if not isinstance(data.get("image_sha256"), str) or not re.fullmatch(r"[0-9a-fA-F]{64}", data["image_sha256"]):
        raise ValueError("calibration image SHA-256 required")


def mapping(path):
    data = json.loads(Path(path).read_text())
    metadata(data)
    if data.get("kind") != "measured_planar_homography":
        raise ValueError("measured planar calibration required")
    h = np.asarray(data["homography"], dtype=float)
    hull = np.asarray(data["pixel_hull"], dtype=float)
    if h.shape != (3, 3) or not np.isfinite(h).all() or np.linalg.cond(h) > 1e12:
        raise ValueError("invalid calibration homography")
    if hull.ndim != 2 or hull.shape[1:] != (2,) or len(hull) < 3 or not np.isfinite(hull).all():
        raise ValueError("invalid calibration hull")
    train, test = data["fit_points"], data["validation_points"]
    if len(train) < 8 or len(test) < 4:
        raise ValueError("held-out geometry validation required")
    pixels, xy = _arrays(test, data["image_size"])
    fit_pixels, _ = _arrays(train, data["image_size"])
    if set(map(tuple, pixels)) & set(map(tuple, fit_pixels)):
        raise ValueError("held-out pixels overlap fit pixels")
    predicted = cv2.perspectiveTransform(pixels.reshape(-1, 1, 2), h).reshape(-1, 2)
    measured_error = float(np.max(np.linalg.norm(predicted - xy, axis=1)))
    declared_error = data.get("validation_max_error_m")
    if (not isinstance(declared_error, (int, float)) or not math.isfinite(declared_error)
            or not math.isfinite(measured_error) or declared_error < 0
            or measured_error > data["max_validation_error_m"]
            or not math.isclose(declared_error, measured_error, abs_tol=np.finfo(float).eps * 100)):
        raise ValueError("held-out calibration error mismatch or too large")
    return data


def _arrays(points, size):
    pixels = np.array([p["pixel"] for p in points], dtype=float)
    xy = np.array([p["xy_m"] for p in points], dtype=float)
    if pixels.shape[1:] != (2,) or xy.shape[1:] != (2,) or not np.isfinite(pixels).all() or not np.isfinite(xy).all():
        raise ValueError("finite two-dimensional correspondences required")
    if np.any(pixels < 0) or np.any(pixels >= size):
        raise ValueError("calibration pixel outside image")
    if len(set(map(tuple, pixels))) != len(pixels):
        raise ValueError("duplicate correspondence pixels")
    return pixels, xy


def fit(input_path: Path, output_path: Path):
    """Fit >=8 measured correspondences; evaluate >=4 held-out points in metres."""
    data = json.loads(input_path.read_text())
    for key in ("camera", "plane", "plane_z_m", "image_size", "measured_by", "measured_at",
                "max_validation_error_m", "image_sha256", "rotation"):
        if key not in data:
            raise ValueError("missing calibration field: " + key)
    metadata(data)
    train, test = data["fit_points"], data["validation_points"]
    if len(train) < 8 or len(test) < 4:
        raise ValueError("need at least 8 fit and 4 independent validation correspondences")
    pixels, xy = _arrays(train, data["image_size"])
    test_pixels, test_xy = _arrays(test, data["image_size"])
    if set(map(tuple, pixels)) & set(map(tuple, test_pixels)):
        raise ValueError("held-out pixels overlap fit pixels")
    h, _ = cv2.findHomography(pixels, xy, method=0)
    if h is None or not np.isfinite(h).all() or np.linalg.cond(h) > 1e12:
        raise ValueError("degenerate planar calibration")
    predicted = cv2.perspectiveTransform(test_pixels.reshape(-1, 1, 2), h).reshape(-1, 2)
    errors = np.linalg.norm(predicted - test_xy, axis=1)
    threshold = float(data["max_validation_error_m"])
    if not np.isfinite(threshold) or threshold <= 0 or errors.max() > threshold:
        raise ValueError(f"held-out calibration error too large: {errors.max()}")
    result = {**{k: v for k, v in data.items() if k not in ("fit_points", "validation_points")},
              "kind": "measured_planar_homography", "homography": h.tolist(),
              "pixel_hull": cv2.convexHull(pixels.astype(np.float32)).reshape(-1, 2).tolist(),
              "fit_points": train, "validation_points": test,
              "validation_max_error_m": float(errors.max()), "validation_rms_error_m": float(np.sqrt(np.mean(errors ** 2))),
              "input_sha256": sha256(input_path), "created_at": stamp(),
              "limitation": "valid only on named measured plane; no depth, hand-eye or elevated-object guarantee"}
    atomic_json(output_path, result)
    return result


def locate(path: Path, camera, plane, pixel, frame_metadata):
    data = mapping(path)
    if data.get("kind") != "measured_planar_homography" or data["camera"] != camera or data["plane"] != plane:
        raise ValueError("calibration_camera_or_plane_mismatch")
    if frame_metadata.get("image_size") != data["image_size"] or frame_metadata.get("rotation") != data["rotation"]:
        raise ValueError("calibration_image_convention_mismatch")
    point = np.asarray(pixel, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError("finite pixel pair required")
    hull = np.asarray(data["pixel_hull"], dtype=np.float32)
    if cv2.pointPolygonTest(hull, tuple(point), False) < 0:
        raise ValueError("pixel_outside_calibrated_hull")
    h = np.array(data["homography"], dtype=float)
    projected = h @ np.r_[point, 1.0]
    if not np.isfinite(projected).all() or abs(projected[2]) < np.finfo(float).eps:
        raise ValueError("invalid_plane_projection")
    xy = projected[:2] / projected[2]
    return {"xyz_m": [*xy.tolist(), data["plane_z_m"]], "plane": plane,
            "validation_max_error_m": data["validation_max_error_m"],
            "calibration_sha256": sha256(path), "depth_estimated": False,
            "limitation": data["limitation"]}
