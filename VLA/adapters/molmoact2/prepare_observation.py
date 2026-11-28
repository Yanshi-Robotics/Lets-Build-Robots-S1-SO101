"""Extract a synchronized recorded observation without loading MolmoAct2.

All data remain in their recorded arm coordinates. This tool does not certify a
checkpoint's coordinate/normalization contract or provide robot execution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
from pathlib import Path

JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
VIEWS = ("top", "wrist")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect(root, recording_config, episode, frame):
    if type(episode) is not int or episode < 0 or type(frame) is not int or frame < 0:
        raise ValueError("Episode and episode-local frame must be nonnegative integers")
    recording_config = Path(recording_config).resolve()
    if not recording_config.is_file():
        raise ValueError("Local saved recording configuration is required")
    course = str(Path(__file__).resolve().parents[3])
    if course not in sys.path:
        sys.path.insert(0, course)
    from VLA.collection.record_config import load_recording_batch, validate_recording_config
    config = load_recording_batch(recording_config)
    saved_root = Path(config["dataset"]["root"])
    root = saved_root if root is None else Path(root).resolve()
    if root != saved_root:
        raise ValueError("Raw root differs from the saved recording dataset.root")
    info_path = root / "meta/info.json"
    if any(not (root / "meta" / name).is_file() for name in ("info.json", "stats.json", "tasks.parquet")):
        raise ValueError("Local LeRobot v3 info and tasks metadata are required; no download is attempted")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v3.0" or episode >= info.get("total_episodes", 0):
        raise ValueError("Require a local v3 dataset and an existing episode")
    features = info["features"]
    for key in ("observation.state", "action"):
        if features.get(key, {}).get("shape") != [6] or features[key].get("names") != JOINTS:
            raise ValueError(f"{key}: expected the actual SO101 six-field ordering")
    validate_recording_config(config, resume=True)
    if config["robot"].get("use_degrees") is not True or config["teleop"].get("use_degrees") is not True:
        raise ValueError("Require explicit matching degree-based recording; do not infer units from values")
    data = sorted((root / "data").rglob("*.parquet"))
    metadata = sorted((root / "meta").rglob("*.parquet"))
    if not data or not list((root / "meta/episodes").rglob("*.parquet")):
        raise ValueError("Missing local frames or episode metadata")
    sources = [info_path, root / "meta/stats.json", recording_config, *metadata, *data]
    for view in VIEWS:
        key = f"observation.images.{view}"
        if features.get(key, {}).get("dtype") != "video":
            raise ValueError(f"{key}: this extractor requires a local video-backed recording")
        videos = sorted((root / "videos" / key).rglob("*.mp4"))
        if not videos:
            raise ValueError(f"Missing local video for {view}; no fallback download")
        sources.extend(videos)
    import pyarrow.parquet as pq
    episode_metadata = [row for path in sorted((root / "meta/episodes").rglob("*.parquet"))
                        for row in pq.read_table(path).to_pylist() if row["episode_index"] == episode]
    if len(episode_metadata) != 1:
        raise ValueError("Requested episode metadata are absent or duplicate")
    saved = episode_metadata[0]
    episode_frames = []
    for path in data:
        table = pq.read_table(path, columns=["episode_index", "frame_index", "index", "timestamp"])
        episode_frames.extend(row for row in table.to_pylist() if row["episode_index"] == episode)
    episode_frames.sort(key=lambda row: row["frame_index"])
    if (not episode_frames or len(episode_frames) != saved["length"]
            or [row["frame_index"] for row in episode_frames] != list(range(saved["length"]))
            or [row["index"] for row in episode_frames] != list(range(saved["dataset_from_index"], saved["dataset_to_index"]))):
        raise ValueError("Requested episode local frame coverage is incomplete")
    previous = None
    for row in episode_frames:
        value = row["timestamp"]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or (previous is not None and value <= previous):
            raise ValueError("Requested episode has invalid frame timestamps")
        previous = value
    data_path = root / info["data_path"].format(chunk_index=saved["data/chunk_index"], file_index=saved["data/file_index"])
    if not data_path.resolve().is_relative_to(root) or not data_path.is_file():
        raise ValueError("Requested episode parquet reference is missing")
    for view in VIEWS:
        key = f"observation.images.{view}"
        video = root / info["video_path"].format(video_key=key, chunk_index=saved[f"videos/{key}/chunk_index"], file_index=saved[f"videos/{key}/file_index"])
        if not video.resolve().is_relative_to(root) or not video.is_file():
            raise ValueError(f"Requested episode video reference is missing: {view}")
    matches = [row for row in episode_frames if row["frame_index"] == frame]
    if len(matches) != 1:
        raise ValueError("Requested episode/frame must resolve to exactly one row")
    return {"root": root, "config": config, "info": info, "row": matches[0],
            "sources": [{"path": str(p), "sha256": sha256(p)} for p in dict.fromkeys(sources)]}


@contextmanager
def local_dataset_operations():
    from lerobot.datasets import lerobot_dataset, dataset_metadata
    def offline(*args, **kwargs):
        raise ValueError("Local dataset is incomplete; Hub downloads are disabled for this observation")
    with ExitStack() as stack:
        for module in (lerobot_dataset, dataset_metadata):
            stack.enter_context(patch.object(module, "get_safe_version", offline))
        stack.enter_context(patch.object(dataset_metadata.LeRobotDatasetMetadata, "_pull_from_repo", offline))
        stack.enter_context(patch.object(lerobot_dataset.LeRobotDataset, "_download", offline))
        yield


def extract(repo_id, root, recording_config, episode, frame, output=None, check_only=False):
    checked = inspect(root, recording_config, episode, frame)
    if repo_id is None:
        repo_id = checked["config"]["dataset"]["repo_id"]
    if not repo_id or "/" not in repo_id:
        raise ValueError("Provide the actual dataset repo ID")
    if checked["config"].get("dataset", {}).get("repo_id") != repo_id:
        raise ValueError("Dataset ID differs from the recording configuration")
    if not check_only and (output is None or Path(output).exists()):
        raise ValueError("Use a new output directory")
    result = {"schema_version": 1, "repo_id": repo_id, "episode": episode,
              "frame": frame, "timestamp_s": checked["row"]["timestamp"],
              "fields": JOINTS, "units": ["degree"] * 5 + ["percent_0_100"],
              "coordinate_convention": "recorded_lerobot_arm_frame", "image_order": list(VIEWS),
              "source_files": checked["sources"], "model_loaded": False, "hardware_dispatch": False,
              "checkpoint_compatibility": "unverified; compare the native checkpoint's joint coordinates and normalization first"}
    if check_only:
        return result
    from importlib.metadata import version
    if version("lerobot") != "0.6.1":
        raise RuntimeError("Use the recording environment with LeRobot 0.6.1")
    # Prevent Hugging Face fallback requests even if a local dataset is incomplete.
    previous = {key: os.environ.get(key) for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE")}
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        with local_dataset_operations():
            dataset = LeRobotDataset(repo_id, root=checked["root"], episodes=[episode], download_videos=False,
                                     video_backend="pyav", return_uint8=True)
        # Episode-local frame indices must not be mistaken for flattened dataset indices.
        raw = dataset.hf_dataset
        matching = [i for i in range(len(raw)) if int(raw[i]["frame_index"]) == frame]
        if len(matching) != 1:
            raise ValueError("Reader episode/frame identity differs from saved parquet")
        item = dataset[matching[0]]
        if int(item["episode_index"]) != episode or int(item["frame_index"]) != frame:
            raise ValueError("Decoded observation belongs to another episode/frame")
        state = item["observation.state"].detach().cpu().numpy()
        import numpy as np
        if state.shape != (6,) or not np.isfinite(state).all() or not 0 <= state[-1] <= 100:
            raise ValueError("Expected six finite recorded state values and a 0-100 gripper")
        if not isinstance(item.get("task"), str) or not item["task"].strip():
            raise ValueError("Frame task text is missing")
        if item["task"] != checked["config"]["dataset"]["single_task"]:
            raise ValueError("Frame task differs from recorded single_task")
        from PIL import Image
        images = []
        for view in VIEWS:
            image = item[f"observation.images.{view}"].detach().cpu().numpy()
            expected = checked["info"]["features"][f"observation.images.{view}"]["shape"]
            if image.shape != (3, expected[0], expected[1]) or image.dtype != np.uint8:
                raise ValueError(f"{view}: unexpected decoded image shape or dtype")
            images.append(Image.fromarray(image.transpose(1, 2, 0), mode="RGB"))
        target = Path(output)
        target.mkdir(parents=True)
        for view, image in zip(VIEWS, images):
            image.save(target / f"{view}.png")
        result.update(state=state.tolist(), task=item["task"],
                      images=[str((target / f"{view}.png").resolve()) for view in VIEWS],
                      image_sha256={view: sha256(target / f"{view}.png") for view in VIEWS})
        (target / "observation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return result
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", help="Optional cross-check against the saved batch repo ID")
    parser.add_argument("--root", type=Path, help="Optional cross-check against the saved batch root")
    parser.add_argument("--recording-config", type=Path, required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--frame", type=int, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(extract(args.repo_id, args.root, args.recording_config, args.episode, args.frame,
                             args.output, args.check_only), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
