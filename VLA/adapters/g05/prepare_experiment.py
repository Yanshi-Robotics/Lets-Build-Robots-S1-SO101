"""Prepare independent G0.5 0/1/5-demo branches, without a model or device.

The optional --apply phase exports local data and applies the fixed official
arm-to-model affine transform to state/actions and their measured statistics.
It never starts the official training script (including its misleading dry-run).
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import re
import subprocess
import sys
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
from pathlib import Path

REVISION = "89f2322b4ad016e192437adc1a2c253b05bab246"
CLIENT = "experiments/so100/so100_policy_client.py"
SOURCE_FILES = (CLIENT, "configs/task/so100.yaml", "configs/data/so100.yaml", "configs/train.yaml",
                "src/g05/data/so100_canonical_dataset.py", "src/g05/data/base_lerobot_dataset.py",
                "src/g05/data/base_lerobot_datasetV3.py", "src/g05/data/mixture_lerobot_dataset.py",
                "scripts/finetune.py")
JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_contract(upstream):
    root = Path(upstream).resolve()
    proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True)
    if proc.stdout.strip() != REVISION:
        raise ValueError(f"Use the fixed GalaxeaVLA revision {REVISION}")
    sources = {}
    for name in SOURCE_FILES:
        raw = subprocess.run(["git", "show", f"{REVISION}:{name}"], cwd=root, capture_output=True, check=True).stdout
        path = root / name
        if not path.is_file() or path.read_bytes() != raw:
            raise ValueError(f"Fixed source is missing or locally modified; preserve it: {name}")
        sources[name] = sha256(path)
    tree = ast.parse((root / CLIENT).read_text(encoding="utf-8"))
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ("_SIGNS", "_OFFSETS", "_MOTOR_NAMES"):
                    expression = node.value.args[0] if isinstance(node.value, ast.Call) else node.value
                    values[target.id] = ast.literal_eval(expression)
    if [name + ".pos" for name in values.get("_MOTOR_NAMES", [])] != JOINTS:
        raise ValueError("Official client field order differs from the course recording")
    signs, offsets = values.get("_SIGNS"), values.get("_OFFSETS")
    if not signs or not offsets or len(signs) != 6 or len(offsets) != 6 or signs[-1] != 1 or offsets[-1] != 0:
        raise ValueError("Official affine/gripper contract must be explicitly reviewed")
    return {"revision": REVISION, "source_sha256": sources, "signs": signs, "offsets": offsets,
            "units": ["degree"] * 5 + ["percent_0_100"]}


def transform(values, contract, inverse=False):
    import numpy as np
    array = np.asarray(values, dtype=np.float32)
    if array.ndim < 1 or array.shape[-1] != 6 or not np.isfinite(array).all():
        raise ValueError("Require six finite actual joint/action values")
    if (array[..., -1] < 0).any() or (array[..., -1] > 100).any():
        raise ValueError("Recorded gripper must use the explicit 0–100 scale")
    signs, offsets = np.asarray(contract["signs"]), np.asarray(contract["offsets"])
    result = (array - offsets) * signs if inverse else array * signs + offsets
    return result.astype(np.float32)


def transform_stats(stats, contract):
    """Affine push-forward of measured statistics, including quantile reversal."""
    import numpy as np
    result = copy.deepcopy(stats)
    signs, offsets = np.asarray(contract["signs"]), np.asarray(contract["offsets"])
    for key in ("observation.state", "action"):
        original = stats[key]
        for name, value in original.items():
            array = np.asarray(value)
            if name == "count":
                continue
            if array.shape != (6,) or not np.isfinite(array).all():
                raise ValueError(f"Unexpected measured statistic shape: {key}/{name}")
            if name == "mean":
                updated = array * signs + offsets
            elif name == "std":
                updated = array * np.abs(signs)
            elif name in ("min", "max"):
                other = "max" if name == "min" else "min"
                updated = np.where(signs > 0, array, np.asarray(original[other])) * signs + offsets
            elif re.fullmatch(r"q\d\d", name):
                counterpart = f"q{100 - int(name[1:]):02d}"
                if counterpart not in original:
                    raise ValueError(f"Missing complementary quantile {counterpart}")
                updated = np.where(signs > 0, array, np.asarray(original[counterpart])) * signs + offsets
            else:
                raise ValueError(f"Review new statistic before conversion: {name}")
            result[key][name] = updated.tolist()
    return result


def checked_recording(path):
    """Reuse the course's actual local, no-hardware recording preflight."""
    course = str(Path(__file__).resolve().parents[3])
    if course not in sys.path:
        sys.path.insert(0, course)
    from VLA.collection.record_config import check_recording_config
    check_recording_config(Path(path), resume=True)
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if cfg["robot"].get("use_degrees") is not True or cfg["teleop"].get("use_degrees") is not True:
        raise ValueError("Both recorded arms must explicitly use degrees")
    return cfg


@contextmanager
def local_dataset_operations():
    """Reject every LeRobot Hub fallback, including incomplete local metadata."""
    from lerobot.datasets import lerobot_dataset, dataset_metadata
    def offline(*args, **kwargs):
        raise ValueError("Local dataset is incomplete; Hub downloads are disabled for this export")
    with ExitStack() as stack:
        for module in (lerobot_dataset, dataset_metadata):
            stack.enter_context(patch.object(module, "get_safe_version", offline))
        stack.enter_context(patch.object(dataset_metadata.LeRobotDatasetMetadata, "_pull_from_repo", offline))
        stack.enter_context(patch.object(lerobot_dataset.LeRobotDataset, "_download", offline))
        yield


def local_dataset_files(root):
    """Verify all saved episode/frame references before a local reader is made."""
    import pyarrow.parquet as pq
    root = Path(root).resolve()
    required = [root / "meta" / name for name in ("info.json", "stats.json", "tasks.parquet")]
    if any(not p.is_file() for p in required):
        raise ValueError("Missing local info, statistics or task metadata; no download fallback")
    info = json.loads(required[0].read_text(encoding="utf-8"))
    metadata = sorted((root / "meta/episodes").rglob("*.parquet"))
    data = sorted((root / "data").rglob("*.parquet"))
    if not metadata or not data:
        raise ValueError("Missing local episode metadata or frame files; no download fallback")
    episodes = [row for path in metadata for row in pq.read_table(path).to_pylist()]
    count = info.get("total_episodes")
    if type(count) is not int or count < 1 or len(episodes) != count or sorted(row["episode_index"] for row in episodes) != list(range(count)):
        raise ValueError("Local episode metadata are incomplete or duplicate")
    features = info.get("features", {})
    images = [key for key, feature in features.items() if feature["dtype"] == "image"]
    videos = [key for key, feature in features.items() if feature["dtype"] == "video"]
    columns = ["episode_index", "frame_index", "index", "timestamp", "observation.state", "action"]
    frames = [row for path in data for row in pq.read_table(path, columns=columns).to_pylist()]
    if len(frames) != info.get("total_frames") or sorted(row["index"] for row in frames) != list(range(len(frames))):
        raise ValueError("Local frame count/indices differ from saved metadata")
    files = [*required, *metadata, *data]
    by_episode = {i: [] for i in range(count)}
    for row in frames:
        if row["episode_index"] not in by_episode:
            raise ValueError("Frame references an unknown episode")
        by_episode[row["episode_index"]].append(row)
        for key in ("observation.state", "action"):
            values = row[key]
            if len(values) != 6 or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
                raise ValueError("Frames require six finite named state/action values")
    # Inspect encoded images in bounded batches rather than retaining their bytes
    # in the full frame-index table for a 150-episode collection.
    for path in data:
        if not images:
            break
        for batch in pq.ParquetFile(path).iter_batches(columns=images, batch_size=64):
            for row in batch.to_pylist():
                for key in images:
                    image = row[key]
                    if not isinstance(image, dict) or not (image.get("bytes") or image.get("path")):
                        raise ValueError("Embedded local image frame is missing")
                    if not image.get("bytes"):
                        image_path = (root / image["path"]).resolve()
                        if not image_path.is_relative_to(root) or not image_path.is_file():
                            raise ValueError("Local image reference is missing or escapes the data root")
                        files.append(image_path)
    for row in episodes:
        number = row["episode_index"]
        selected = sorted(by_episode[number], key=lambda value: value["frame_index"])
        if type(row.get("length")) is not int or row["length"] < 1 or len(selected) != row["length"] or [r["frame_index"] for r in selected] != list(range(row["length"])):
            raise ValueError("Local episode frame coverage is incomplete")
        expected = list(range(row["dataset_from_index"], row["dataset_to_index"]))
        if [r["index"] for r in selected] != expected:
            raise ValueError("Frame identity differs from episode metadata")
        previous = None
        for frame in selected:
            value = frame["timestamp"]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or (previous is not None and value <= previous):
                raise ValueError("Episode timing is invalid")
            previous = value
        data_path = root / info["data_path"].format(chunk_index=row["data/chunk_index"], file_index=row["data/file_index"])
        if not data_path.resolve().is_relative_to(root) or not data_path.is_file():
            raise ValueError("Referenced local parquet is missing")
        for key in videos:
            path = root / info["video_path"].format(video_key=key, chunk_index=row[f"videos/{key}/chunk_index"], file_index=row[f"videos/{key}/file_index"])
            if not path.resolve().is_relative_to(root) or not path.is_file():
                raise ValueError(f"Referenced local video is missing: {key}")
            files.append(path)
    return info, list(dict.fromkeys(files))


def dataset_source(source):
    root = Path(source["root"]).resolve()
    info, files = local_dataset_files(root)
    recording = Path(source["recording_config"]).resolve()
    cfg = checked_recording(recording)
    raw_root = Path(cfg["dataset"]["root"]).resolve()
    if info.get("codebase_version") != "v3.0" or info.get("robot_type") not in ("so_follower", "so101_follower") or info.get("fps") != 30:
        raise ValueError("Require the course SO101 LeRobot v3 recording at 30 FPS")
    for key in ("observation.state", "action"):
        if info["features"].get(key, {}).get("shape") != [6] or info["features"][key].get("names") != JOINTS:
            raise ValueError("Actual state/action order differs from the official SO client")
    for key in ("observation.images.top", "observation.images.wrist"):
        feature = info["features"].get(key, {})
        if feature.get("dtype") not in ("video", "image") or feature.get("shape") != [480, 640, 3]:
            raise ValueError("Both recorded 640x480 camera streams are required")
    files.append(recording)
    if cfg["dataset"]["repo_id"] == source["repo_id"]:
        if root != raw_root:
            raise ValueError("Raw root differs from the original recording dataset.root")
        if not source.get("batch"):
            raise ValueError("Declare the real raw collection batch before selecting members")
        provenance = {i: {"root": str(root), "original_episode": i, "batch": source["batch"]}
                      for i in range(info["total_episodes"])}
    else:
        mapping_path = Path(source.get("episode_map", "")).resolve()
        split = source.get("split")
        if not mapping_path.is_file() or split not in ("train", "dev"):
            raise ValueError("Exported data require their actual EP17 episode_map and split")
        manifest_path = mapping_path.parent / "source-manifest.json"
        if not manifest_path.is_file():
            raise ValueError("Export root must be the frozen episode map's actual split directory")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        _proto = manifest.get("protocol")
        _dir_prefix = {"snack-bar-v1": "bar_", "dual-snack-sorting-sort-v1": "sort_", "dual-snack-sorting-v1": "dual_"}.get(_proto, "")
        expected_dir = _dir_prefix + split
        if root != mapping_path.parent / expected_dir:
            raise ValueError("Export root must be the frozen episode map's actual split directory")
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        if source["repo_id"] != manifest.get(split + "_repo_id"):
            raise ValueError("Export dataset ID differs from the source manifest")
        if mapping.get("recordingConvention", {}).get("use_degrees") is not True or mapping["recordingConvention"].get("gripper_scale") != "0-100":
            raise ValueError("Export provenance must establish degrees and the 0-100 gripper scale")
        if mapping.get("manifestSha256") != hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest():
            raise ValueError("Source manifest differs from the frozen export hash")
        hashes = {str(Path(x["path"]).resolve()): x["sha256"] for x in mapping.get("sourceMetadataHashes", [])}
        sources = {}
        bound_configs = set()
        entries = manifest.get("sources", [])
        if manifest.get("protocol") in {"handover-v3", "snack-bar-v1", "dual-snack-sorting-sort-v1", "dual-snack-sorting-v1"}:
            from VLA.collection.handover_v3 import check_membership
            from VLA.training.preparation_common import checked_partition_digest
            check_membership(manifest,mapping)
            checked_partition_digest(root,mapping)
            entries = [dict(s,batch=s["name"]+"-"+split,split=split,episodes=s["episodes"][split]) for s in entries]
        for entry in entries:
            if entry.get("split") != split:
                continue
            origin = Path(entry["root"]).resolve()
            path = Path(entry.get("recording_config", "")).resolve()
            actual = checked_recording(path)
            if (Path(actual["dataset"]["root"]).resolve() != origin or actual["dataset"]["repo_id"] != entry["repo_id"]
                    or hashes.get(str(path)) != sha256(path)):
                raise ValueError("Export recording hash/root/repo identity differs from the original source")
            from VLA.collection.record_config import DUAL_SORTING_TASKS, SNACK_BAR_TASKS, TASKS
            expected_tasks = (
                DUAL_SORTING_TASKS
                if manifest.get("protocol") in {"dual-snack-sorting-sort-v1", "dual-snack-sorting-v1"}
                else SNACK_BAR_TASKS
                if manifest.get("protocol") == "snack-bar-v1"
                else TASKS
            )
            if actual["dataset"]["single_task"] != expected_tasks.get(entry["snack"]):
                raise ValueError("Export task differs from the original fixed recording task")
            if str(origin) in sources:
                raise ValueError("Duplicate raw source identity in export provenance")
            sources[str(origin)] = entry
            bound_configs.add(path)
            files.append(path)
        if recording not in bound_configs:
            raise ValueError("Selected recording config is not bound to this export split")
        rows = [r for r in mapping["episodeMap"] if r["split"] == split]
        provenance = {}
        for row in rows:
            origin = str(Path(row["root"]).resolve())
            parent = sources.get(origin)
            if (parent is None or row["repoId"] != parent["repo_id"] or row["batch"] != parent["batch"]
                    or row["snack"] != parent["snack"] or row["originalEpisode"] not in parent["episodes"]
                    or row["exportedEpisode"] in provenance):
                raise ValueError("Episode map identity does not match its hashed source manifest")
            member = {"root": origin, "original_episode": row["originalEpisode"], "batch": row["batch"],
                      "snack": row["snack"]}
            if "reviews" in parent:
                reviewed = next((r for r in parent["reviews"] if r["episode_index"] == row["originalEpisode"]
                                 and r["qualified"] == "yes"), None)
                if reviewed is None or row.get("review", {}).get("condition") != reviewed["condition"]:
                    raise ValueError("Few-shot member condition differs from the frozen collection review")
                member["condition"] = reviewed["condition"]
            provenance[row["exportedEpisode"]] = member
        if sorted(provenance) != list(range(info["total_episodes"])):
            raise ValueError("Export mapping does not cover the actual source episodes")
        files.extend([mapping_path, manifest_path])
    return {"root": str(root), "repo_id": source["repo_id"], "info": info,
            "member_provenance": provenance,
            "source_files": [{"path": str(p), "sha256": sha256(p)} for p in dict.fromkeys(files)]}


def build_plan(manifest, upstream, output, contract):
    import yaml
    if manifest.get("schema_version") != 1:
        raise ValueError("Use schema_version=1")
    name = manifest.get("experiment_name", "")
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,48}", name):
        raise ValueError("Use a short lowercase experiment name")
    for key in ("steps", "batch"):
        if type(manifest.get(key)) is not int or manifest[key] < 1:
            raise ValueError(f"Declare a positive {key}; do not inherit a hidden recipe")
    checkpoint, stats = Path(manifest["checkpoint"]).resolve(), Path(manifest["base_stats"]).resolve()
    if not checkpoint.is_file() or not stats.is_file():
        raise ValueError("Provide the complete selected public checkpoint and paired statistics")
    if stats != checkpoint.parent.parent / "dataset_stats.json":
        raise ValueError("Official server expects the checkpoint's paired run/dataset_stats.json")
    raw_stats = json.loads(stats.read_text(encoding="utf-8"))
    if "state" not in raw_stats.get("so100", {}) or "action" not in raw_stats["so100"]:
        raise ValueError("Paired statistics do not contain the official so100 state/action contract")
    for kind in ("state", "action"):
        measured = raw_stats["so100"][kind].get("right_arm", {})
        for key in ("global_q01", "global_q99"):
            values = measured.get(key, [])
            if len(values) != 6 or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
                raise ValueError(f"Paired {kind} statistics require six finite right_arm/{key} values")
        if any(a > b for a, b in zip(measured["global_q01"], measured["global_q99"])):
            raise ValueError("Invalid quantile ordering in paired base statistics")
    train, dev = dataset_source(manifest["train"]), dataset_source(manifest["development"])
    train_members = manifest["train"].get("episodes", [])
    dev_members = manifest["development"].get("episodes", [])
    if len(train_members) != 5 or len(set(train_members)) != 5 or not dev_members or len(set(dev_members)) != len(dev_members):
        raise ValueError("Freeze exactly five ordered train episodes and nonempty independent development members")
    for source, members in ((train, train_members), (dev, dev_members)):
        if any(type(i) is not int or i < 0 or i >= source["info"]["total_episodes"] for i in members):
            raise ValueError("Episode membership is out of range")
    if train["root"] == dev["root"] and set(train_members) & set(dev_members):
        raise ValueError("Training/development episode membership overlaps")
    if train["root"] == dev["root"]:
        raise ValueError("Use the separately exported EP17 train/dev roots, including their batch isolation")
    train_originals = {(train["member_provenance"][i]["root"], train["member_provenance"][i]["original_episode"])
                       for i in train_members}
    dev_originals = {(dev["member_provenance"][i]["root"], dev["member_provenance"][i]["original_episode"])
                     for i in dev_members}
    if train_originals & dev_originals:
        raise ValueError("Original episode identity crosses training/development exports")
    if {train["member_provenance"][i]["batch"] for i in train_members} & {dev["member_provenance"][i]["batch"] for i in dev_members}:
        raise ValueError("Collection batches cross the few-shot training/development partitions")
    if train["info"]["features"] != dev["info"]["features"] or train["info"]["fps"] != dev["info"]["fps"]:
        raise ValueError("Train/development feature and frame-rate contracts differ")
    output, upstream = Path(output).resolve(), Path(upstream).resolve()
    if output.exists() or any(output == Path(s["root"]) or output.is_relative_to(Path(s["root"])) or Path(s["root"]).is_relative_to(output) for s in (train, dev)):
        raise ValueError("Use a new output outside the raw dataset roots")
    task = yaml.safe_load((upstream / "configs/task/so100.yaml").read_text(encoding="utf-8"))
    data = yaml.safe_load((upstream / "configs/data/so100.yaml").read_text(encoding="utf-8"))
    branches, configs = [], {}
    for count in (0, 1, 5):
        members = train_members[:count]
        branch = {"additional_demonstrations": count, "checkpoint_sha256": sha256(checkpoint),
                  "initial_checkpoint": str(checkpoint), "base_statistics_sha256": sha256(stats),
                  "members": [{"source": train["repo_id"], "episode": i, **train["member_provenance"][i]} for i in members],
                  "training_started": False,
                  "output_dir": str(output / "runs" / name / f"g05-{count}" / f"{name}-{count}")}
        if count:
            selected = copy.deepcopy(task)
            selected.update(seed=42, resume_ckpt=None, exp_name=f"{name}-{count}",
                            datastatics_path=None, logger={"type": None, "mode": "disabled"})
            selected["model"].update(pretrained_ckpt=str(checkpoint), use_pretrained_norm_stats=False,
                                     batch_size=manifest["batch"], max_steps=manifest["steps"], max_epochs=None)
            selected["data"] = {"val_set_proportion": 0.0, "embodiment_datasets": {"so100": {
                "type": "VLA.adapters.g05.dataset.CourseSO101Dataset", "random_drop_camera": False,
                "course_dev_dirs": [str(output / "datasets/dev")],
                "dataset_groups": [{"weight": 1.0, "dataset_dirs": [str(output / f"datasets/train-{count}")]}]}}}
            layout = copy.deepcopy(data["embodiment_datasets"]["so100"]["shape_meta"])
            for image in layout["images"]:
                view = {"exterior": "top", "wrist_right": "wrist"}.get(image["key"])
                if view:
                    h, w, _ = train["info"]["features"][f"observation.images.{view}"]["shape"]
                    image["raw_shape"] = [3, h, w]
            selected["data"]["embodiment_datasets"]["so100"]["shape_meta"] = layout
            relative = f"configs/task/{name}/g05-{count}.yaml"
            target = upstream / relative
            if target.exists():
                raise ValueError(f"Preserve existing upstream config and choose a new experiment name: {target}")
            configs[relative] = "# @package _global_\n" + yaml.safe_dump(selected, allow_unicode=True, sort_keys=False)
            branch.update(task_config=relative, stats_source="computed by the official processor from this branch's converted training members only")
        else:
            branch["stats_source"] = "fixed public checkpoint's paired statistics; no training"
        branches.append(branch)
    return {"schema_version": 1, "source_contract": contract, "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256(checkpoint), "base_stats": str(stats), "base_stats_sha256": sha256(stats),
            "train": train, "development": dev, "train_members": train_members,
            "development_members": dev_members, "branches": branches,
            "camera_slots": {"top": "exterior", "wrist": "wrist_right", "wrist_left": "official zero padding"},
            "environment": {"G05_OUTPUT_DIR": str(output / "runs"), "PYTHONPATH": "course repository root plus pinned GalaxeaVLA src"},
            "training_started": False, "model_loaded": False}, configs


def convert_subset(source, episodes, target, contract):
    """All references must exist locally; no metadata/video fallback may run."""
    info, _ = local_dataset_files(source["root"])
    if not episodes or len(set(episodes)) != len(episodes) or any(type(i) is not int or not 0 <= i < info["total_episodes"] for i in episodes):
        raise ValueError("Invalid local subset episode membership")
    if Path(target).exists():
        raise ValueError("Preserve existing conversion output")
    with local_dataset_operations():
        return _convert_subset_local(source, episodes, target, contract)


def _convert_subset_local(source, episodes, target, contract):
    """Use official selection first, then affine-transform only the new export."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from importlib.metadata import version
    if version("lerobot") != "0.6.1":
        raise RuntimeError("Export in the existing LeRobot 0.6.1 recording environment")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.dataset_tools import split_dataset
    raw = LeRobotDataset(source["repo_id"], root=source["root"], download_videos=False)
    output = Path(target)
    selected = split_dataset(raw, {output.name: sorted(episodes)}, output_dir=output.parent)[output.name]
    actual = selected.root
    for path in sorted((actual / "data").rglob("*.parquet")):
        table = pq.read_table(path)
        for key in ("observation.state", "action"):
            column = table.column(key)
            array = transform(column.to_pylist(), contract)
            table = table.set_column(table.schema.get_field_index(key), key, pa.array(array.tolist(), type=column.type))
        pq.write_table(table, path)
    stats_path = actual / "meta/stats.json"
    stats_path.write_text(json.dumps(transform_stats(json.loads(stats_path.read_text(encoding="utf-8")), contract), indent=2) + "\n", encoding="utf-8")
    for path in sorted((actual / "meta/episodes").rglob("*.parquet")):
        table = pq.read_table(path)
        rows = table.to_pylist()
        for row in rows:
            current = {key: {} for key in ("observation.state", "action")}
            for key in current:
                prefix = f"stats/{key}/"
                current[key] = {name[len(prefix):]: value for name, value in row.items() if name.startswith(prefix)}
            transformed = transform_stats(current, contract)
            for key, values in transformed.items():
                for stat, value in values.items():
                    row[f"stats/{key}/{stat}"] = value
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
    mapping = [{"original_episode": old, "exported_episode": i} for i, old in enumerate(sorted(episodes))]
    provenance = {"schema_version": 1, "source": source, "episode_map": mapping,
                  "coordinate_convention": "official_g05_so100_model_frame", "contract": contract,
                  "statistics": "affine push-forward of the official selected-member statistics; no development statistics copied to training"}
    (actual / "course-provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return str(actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Export data and write candidate YAML; never train")
    parser.add_argument("--install-configs", action="store_true", help="Install new YAML under the fixed upstream configs/task")
    args = parser.parse_args()
    if args.install_configs and not args.apply:
        parser.error("--install-configs requires --apply")
    contract = source_contract(args.upstream)
    plan, configs = build_plan(json.loads(args.plan.read_text(encoding="utf-8")), args.upstream, args.output, contract)
    if not args.apply:
        print(json.dumps({"plan": plan, "task_configs": configs, "data_exported": False}, ensure_ascii=False, indent=2))
        return
    args.output.mkdir(parents=True)
    (args.output / "preparation-plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    convert_subset(plan["development"], plan["development_members"], args.output / "datasets/dev", contract)
    for n in (1, 5):
        convert_subset(plan["train"], plan["train_members"][:n], args.output / f"datasets/train-{n}", contract)
    for relative, text in configs.items():
        candidate = args.output / relative
        candidate.parent.mkdir(parents=True, exist_ok=True)
        candidate.write_text(text, encoding="utf-8")
    if args.install_configs:
        # All targets were checked before any export; a concurrent writer still fails safely.
        for relative, text in configs.items():
            target = args.upstream / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("x", encoding="utf-8") as stream:
                stream.write(text)
    print(json.dumps({"output": str(args.output), "data_exported": True, "configs_installed": args.install_configs,
                      "training_started": False, "model_loaded": False}, indent=2))


if __name__ == "__main__":
    main()
