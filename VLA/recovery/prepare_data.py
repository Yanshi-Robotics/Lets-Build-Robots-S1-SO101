"""Export complete episodes from local sources; merge training partitions only.

Manifest v2 supports separately exported EP17 train/dev datasets and multiple
recovery recording batches. Original inputs and their episode-map lineage are
preserved. Dataset operations use pinned LeRobot 0.6.1 with Hub fallback disabled.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
from unittest.mock import patch

EXPECTED = {"old": {"train": 120, "dev": 30}, "new": {"train": 36, "dev": 12}}
JOINT_FIELDS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
                "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]


def json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")


def normalize_manifest(manifest: dict) -> dict:
    """Normalize legacy old/new objects without changing their episode meaning."""
    if manifest.get("schema_version", 1) not in (1, 2):
        raise ValueError("Unsupported recovery manifest schema_version")
    sources = manifest.get("sources")
    if isinstance(sources, dict):
        if set(sources) != {"old", "new"}:
            raise ValueError("Legacy manifest must contain old and new sources")
        entries = []
        for group in ("old", "new"):
            source = sources[group]
            for split in ("train", "dev"):
                entries.append({**{k: v for k, v in source.items() if k not in ("train", "dev")},
                                "id": f"{group}-{split}", "group": group,
                                "split": split, "episodes": source[split]})
        sources = entries
    if not isinstance(sources, list) or not sources:
        raise ValueError("sources must be a nonempty v2 list (or legacy old/new object)")
    if not isinstance(manifest.get("training_repo_id"), str) or not manifest["training_repo_id"].strip():
        raise ValueError("training_repo_id is required")
    normalized = {**manifest, "schema_version": 2, "sources": []}
    seen_ids, root_repos = set(), {}
    for source in sources:
        sid = source.get("id", "")
        if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", sid) or sid in seen_ids:
            raise ValueError("Source IDs must be unique safe names containing letters, digits, _ or -")
        seen_ids.add(sid)
        if source.get("group") not in EXPECTED or source.get("split") not in ("train", "dev"):
            raise ValueError(f"{sid}: group must be old/new and split must be train/dev")
        if not isinstance(source.get("root"), str) or not source["root"].strip():
            raise ValueError(f"{sid}: local root is required")
        if not isinstance(source.get("repo_id"), str) or not source["repo_id"].strip():
            raise ValueError(f"{sid}: repo_id is required")
        root = str(Path(source["root"]).expanduser().resolve())
        if root in root_repos and root_repos[root] != source["repo_id"]:
            raise ValueError("One physical dataset root cannot have conflicting repo IDs")
        root_repos[root] = source["repo_id"]
        episodes = source.get("episodes")
        if not isinstance(episodes, list) or not episodes:
            raise ValueError(f"{sid}: list the selected complete episodes explicitly")
        normalized["sources"].append({**source, "root": root})
    normalized["sources"].sort(key=lambda s: (("old", "new").index(s["group"]),
                                             ("train", "dev").index(s["split"]), s["id"]))
    return normalized


def source_lineage(source):
    """Read the EP17 map beside train/dev exports, or an explicit map path."""
    explicit = source.get("episode_map")
    path = Path(explicit).expanduser().resolve() if explicit else Path(source["root"]).parent / "episode-map.json"
    if not path.is_file():
        if explicit:
            raise ValueError(f"Missing source episode_map: {path}")
        return None
    data_bytes = path.read_bytes()
    data = json.loads(data_bytes)
    rows = data.get("episodeMap")
    if not isinstance(rows, list):
        raise ValueError(f"Invalid source episodeMap: {path}")
    # EP17 maps have raw root + originalEpisode + exportedEpisode. Do not guess
    # how to interpret a different exporter (for example a previous EP23 map).
    if any(not all(k in row for k in ("root", "originalEpisode", "exportedEpisode", "split", "batch"))
           for row in rows):
        raise ValueError(f"Source lineage must be an EP17 collection episode map: {path}")
    index = {}
    for row in rows:
        key = (row["split"], row["exportedEpisode"])
        if key in index:
            raise ValueError(f"Ambiguous source lineage: {key}")
        index[key] = row
    return {"path": str(path), "sha256": sha256(data_bytes).hexdigest(), "rows": index,
            "recordingConvention": data.get("recordingConvention"),
            "sourceMetadataHashes": data.get("sourceMetadataHashes"),
            "manifestSha256": data.get("manifestSha256")}


def validate_manifest(manifest: dict):
    manifest = normalize_manifest(manifest)
    counts = {group: {split: 0 for split in ("train", "dev")} for group in EXPECTED}
    seen, origins, batches, mappings = set(), set(), {}, []
    for source in manifest["sources"]:
        group, split, root = source["group"], source["split"], source["root"]
        lineage = source_lineage(source)
        rows = source["episodes"]
        for row in rows:
            if not isinstance(row, dict) or type(row.get("episode")) is not int or row["episode"] < 0:
                raise ValueError("Episode indices must be nonnegative integers")
        for local_index, row in enumerate(sorted(rows, key=lambda r: r["episode"])):
            episode, batch = row["episode"], row.get("batch")
            identity = (root, episode)
            if identity in seen:
                raise ValueError("Duplicate dataset root + episode, including across source aliases/partitions")
            seen.add(identity)
            if not isinstance(batch, str) or not batch.strip() or batches.get(batch, split) != split:
                raise ValueError("A collection batch ID cannot cross train/dev, including across sources")
            batches[batch] = split
            exported = counts[group][split]
            entry = {"source": group, "sourceId": source["id"], "root": root,
                     "repoId": source["repo_id"], "originalEpisode": episode,
                     "batch": batch, "split": split, "sourceExportedEpisode": local_index,
                     "exportedEpisode": exported,
                     "mergedTrainEpisode": exported + (120 if group == "new" else 0) if split == "train" else None}
            origin = identity
            if lineage:
                parent = lineage["rows"].get((split, episode))
                if parent is None or parent["batch"] != batch:
                    raise ValueError("Selected episode/batch does not match the EP17 lineage and partition")
                if type(parent["originalEpisode"]) is not int or parent["originalEpisode"] < 0:
                    raise ValueError("Invalid original episode in EP17 lineage")
                origin = (str(Path(parent["root"]).expanduser().resolve()), parent["originalEpisode"])
                entry["lineage"] = {k: v for k, v in lineage.items() if k != "rows"}
                entry["lineage"]["episode"] = parent
            if origin in origins:
                raise ValueError("One original episode is selected twice through different exports")
            origins.add(origin)
            counts[group][split] += 1
            mappings.append(entry)
    if counts != EXPECTED:
        raise ValueError(f"Requires complete episode counts {EXPECTED}; received {counts}")
    return mappings


def recording_provenance(source, dataset):
    """Verify saved units/camera evidence; never infer conventions from values."""
    from importlib.resources import files
    tasks = {row["id"]: row["instruction"] for row in json.loads(
        files("VLA.collection").joinpath("tasks.json").read_text(encoding="utf-8"))}
    meta = dataset.meta
    if meta.robot_type not in ("so_follower", "so101_follower") or meta.fps != 30:
        raise ValueError("Recovery sources must use saved SO-101 metadata at 30 FPS")
    for key in ("observation.state", "action"):
        feature = meta.features.get(key, {})
        if list(feature.get("shape", [])) != [6] or feature.get("names") != JOINT_FIELDS:
            raise ValueError("Recovery data must retain the actual six named SO-101 fields")
    camera_keys = {key for key, feature in meta.features.items() if feature.get("dtype") in ("image", "video")}
    if camera_keys != {"observation.images.top", "observation.images.wrist"}:
        raise ValueError("Recovery data requires exactly top and wrist camera fields")
    if any(list(meta.features[key].get("shape", [])) != [480, 640, 3] for key in camera_keys):
        raise ValueError("Recovery source cameras must retain 640x480 dimensions")
    if not set(meta.tasks.index) or not set(meta.tasks.index).issubset(tasks.values()):
        raise ValueError("Recovery source tasks must retain the fixed Chinese instructions")
    lineage = source_lineage(source)
    paths = source.get("recording_configs", [])
    if not isinstance(paths, list):
        raise ValueError("recording_configs must be a list of saved configuration paths")
    paths = list(paths)
    if source.get("recording_config"):
        paths.append(source["recording_config"])
    source_manifest = None
    if lineage:
        expected_convention = lineage.get("recordingConvention") or {}
        if type(expected_convention.get("use_degrees")) is not bool or expected_convention.get("gripper_scale") != "0-100":
            raise ValueError("EP17 lineage lacks explicit recording units/gripper scale")
        selected = [lineage["rows"][(source["split"], row["episode"])] for row in source["episodes"]]
        raw_roots = {str(Path(row["root"]).expanduser().resolve()) for row in selected}
        manifest_path = Path(lineage["path"]).parent / "source-manifest.json"
        if manifest_path.is_file():
            manifest_bytes = manifest_path.read_bytes()
            parent = json.loads(manifest_bytes)
            if not isinstance(parent.get("sources"), list):
                raise ValueError("EP17 source manifest must retain its raw-source list")
            source_manifest = {"path": str(manifest_path), "sha256": sha256(manifest_bytes).hexdigest()}
            if not paths:
                paths = [row["recording_config"] for row in parent["sources"]
                         if str(Path(row["root"]).expanduser().resolve()) in raw_roots and row.get("recording_config")]
        hashes = lineage.get("sourceMetadataHashes")
        if not isinstance(hashes, list) or not hashes:
            raise ValueError("EP17 lineage must retain hashed original recording-config evidence")
        recorded_hashes = {row.get("sha256") for row in hashes if isinstance(row, dict)}
    else:
        expected_convention, selected = None, None
        raw_roots, recorded_hashes = {source["root"]}, None
    if not paths or any(not isinstance(path, str) or not path.strip() for path in paths):
        raise ValueError("Supply saved recording_config for raw data, or recording_configs / EP17 source manifest for lineage")
    evidence, covered, conventions, camera_contracts = [], set(), [], []
    for path in sorted({str(Path(path).expanduser().resolve()) for path in paths}):
        config_path = Path(path)
        if not config_path.is_file():
            raise ValueError(f"Missing original recording config: {config_path}")
        config_bytes = config_path.read_bytes()
        digest = sha256(config_bytes).hexdigest()
        if recorded_hashes is not None and digest not in recorded_hashes:
            raise ValueError("Original recording config hash differs from EP17 lineage evidence")
        config = json.loads(config_bytes)
        robot, leader, recording_data = config.get("robot", {}), config.get("teleop", {}), config.get("dataset", {})
        if robot.get("type") != "so101_follower" or leader.get("type") != "so101_leader":
            raise ValueError("Saved recovery recording must identify the SO-101 Follower and Leader")
        if any(not section.get(key) for section in (robot, leader) for key in ("port", "id", "calibration_dir")):
            raise ValueError("Saved recording must retain both arm identities, ports and calibration directories")
        if type(robot.get("use_degrees")) is not bool or type(leader.get("use_degrees")) is not bool:
            raise ValueError("Explicit saved use_degrees is required; unknown old units cannot be inferred")
        if robot["use_degrees"] != leader["use_degrees"]:
            raise ValueError("Saved Leader/Follower unit conventions differ")
        root = str(Path(recording_data.get("root", "")).expanduser().resolve())
        if root not in raw_roots or not recording_data.get("repo_id"):
            raise ValueError("Saved recording dataset identity does not match the selected source")
        task = recording_data.get("single_task")
        if task not in tasks.values() or task not in meta.tasks.index or recording_data.get("fps") != 30:
            raise ValueError("Saved recording task/FPS differs from selected source metadata")
        if recording_data.get("push_to_hub") is not False:
            raise ValueError("Saved recording must explicitly disable push_to_hub")
        if lineage:
            for row in selected:
                if str(Path(row["root"]).expanduser().resolve()) != root:
                    continue
                if row.get("repoId") != recording_data["repo_id"] or (row.get("snack") and tasks.get(row["snack"]) != task):
                    raise ValueError("Saved recording repo/task differs from EP17 episode lineage")
        elif recording_data["repo_id"] != source["repo_id"] or list(meta.tasks.index) != [task]:
            raise ValueError("Raw source repo/task differs from its saved recording config")
        cameras = robot.get("cameras", {})
        if set(cameras) != {"top", "wrist"}:
            raise ValueError("Saved recovery cameras must be exactly top and wrist")
        camera_signature, devices = {}, []
        for name, camera in cameras.items():
            keys = ("type", "width", "height", "fps", "fourcc", "rotation")
            values = tuple(camera.get(key) for key in keys)
            if values[:5] != ("opencv", 640, 480, 30, "MJPG") or values[5] not in (0, 90, 180, 270):
                raise ValueError("Saved recovery cameras require explicit 640x480 MJPG 30 FPS and rotation")
            device = camera.get("index_or_path")
            if not isinstance(device, (str, int)) or isinstance(device, bool) or device == "":
                raise ValueError("Saved recovery camera identity is missing")
            devices.append(str(Path(device).expanduser().resolve()) if isinstance(device, str) else str(device))
            camera_signature[name] = dict(zip(keys, values))
        if len(set(devices)) != 2:
            raise ValueError("Saved top/wrist camera identities collide")
        convention = {"use_degrees": robot["use_degrees"], "gripper_scale": "0-100",
                      "features": "named state/action order from dataset"}
        if expected_convention and convention["use_degrees"] != expected_convention["use_degrees"]:
            raise ValueError("Saved recording units differ from EP17 lineage")
        covered.add(root)
        conventions.append(convention)
        camera_contracts.append(camera_signature)
        evidence.append({"path": path, "sha256": digest, "root": root,
                         "repoId": recording_data["repo_id"], "task": task})
    if covered != raw_roots:
        raise ValueError("Saved recording configs do not cover every selected original source root")
    if any(row != conventions[0] for row in conventions):
        raise ValueError("Recovery sources have mixed recording unit conventions")
    if any(row != camera_contracts[0] for row in camera_contracts):
        raise ValueError("Saved recovery camera conventions differ, including rotation")
    return {"kind": "ep17-lineage" if lineage else "saved-recording",
            "recordingConvention": conventions[0], "cameraConvention": camera_contracts[0],
            "recordingConfigs": evidence,
            "episodeMap": {"path": lineage["path"], "sha256": lineage["sha256"]} if lineage else None,
            "sourceManifest": source_manifest}


@contextmanager
def local_dataset_operations():
    """A missing local file must fail rather than trigger a Hub request."""
    from lerobot.datasets import lerobot_dataset, dataset_metadata

    def offline(*args, **kwargs):
        raise ValueError("Local dataset is incomplete; Hub downloads are disabled for this export")

    with ExitStack() as stack:
        for module in (lerobot_dataset, dataset_metadata):
            stack.enter_context(patch.object(module, "get_safe_version", offline))
        stack.enter_context(patch.object(dataset_metadata.LeRobotDatasetMetadata, "_pull_from_repo", offline))
        stack.enter_context(patch.object(lerobot_dataset.LeRobotDataset, "_download", offline))
        yield


def export(manifest: dict, output: Path, apply=False):
    normalized = normalize_manifest(manifest)
    mappings = validate_manifest(normalized)
    output = output.expanduser().resolve()
    if output.exists():
        raise ValueError("Use a new output directory; existing data is preserved")
    for source in normalized["sources"]:
        root = Path(source["root"])
        if output == root or output.is_relative_to(root):
            raise ValueError("Derived data must stay outside source datasets")
    result = {"schema_version": 2, "counts": EXPECTED, "training": 156,
              "development": {"old": 30, "new": 12}, "episodeMap": mappings,
              "manifestSha256": sha256(json_bytes(manifest)).hexdigest(),
              "normalizedManifestSha256": sha256(json_bytes(normalized)).hexdigest()}
    if not apply:
        return result
    if version("lerobot") != "0.6.1":
        raise RuntimeError("Use LeRobot 0.6.1")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.dataset_tools import split_dataset, merge_datasets

    with local_dataset_operations():
        loaded, metadata_hashes = {}, {}
        for source in normalized["sources"]:
            root = Path(source["root"])
            # Do not let LeRobot create an absent input directory before failure.
            for name in ("meta/info.json", "meta/stats.json", "meta/tasks.parquet"):
                if not (root / name).is_file():
                    raise ValueError(f"Missing local dataset file: {root / name}")
            key = (source["root"], source["repo_id"])
            if key not in loaded:
                loaded[key] = LeRobotDataset(repo_id=source["repo_id"], root=root)
            dataset = loaded[key]
            if any(row["episode"] >= dataset.meta.total_episodes for row in source["episodes"]):
                raise ValueError(f"Selected episode is outside local dataset: {source['id']}")
            metadata_hashes[source["id"]] = {
                str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest()
                for path in sorted((root / "meta").rglob("*")) if path.is_file()}
        provenance = {source["id"]: recording_provenance(source, loaded[(source["root"], source["repo_id"])])
                      for source in normalized["sources"]}
        conventions = [value["recordingConvention"] for value in provenance.values()]
        camera_conventions = [value["cameraConvention"] for value in provenance.values()]
        if any(value != conventions[0] for value in conventions):
            raise ValueError("Recovery sources have mixed recording unit conventions")
        if any(value != camera_conventions[0] for value in camera_conventions):
            raise ValueError("Recovery source camera conventions differ, including rotation")
        result["recordingConvention"] = conventions[0]
        result["recordingCameraConvention"] = camera_conventions[0]
        result["sourceRecordingProvenance"] = provenance
        result["derivedDatasets"] = {
            "train": {"root": str(output / "train"), "repo_id": normalized["training_repo_id"], "total_episodes": 156},
            **{f"{group}-{split}": {"root": str(output / group / split),
                                    "repo_id": f"{normalized['training_repo_id']}-{group}-{split}",
                                    "total_episodes": EXPECTED[group][split]}
               for group in ("old", "new") for split in ("train", "dev")}}
        reference = next(iter(loaded.values())).meta
        for dataset in loaded.values():
            for field in ("features", "fps", "robot_type"):
                if getattr(reference, field) != getattr(dataset.meta, field):
                    raise ValueError(f"Dataset {field} differs; inspect units/cameras/calibration before merging")
        # Validate every input before creating any derived output.
        output.mkdir(parents=True, exist_ok=False)
        groups = {group: {split: [] for split in ("train", "dev")} for group in EXPECTED}
        for source in normalized["sources"]:
            sid = source["id"]
            selected = split_dataset(loaded[(source["root"], source["repo_id"])],
                                     splits={sid: sorted(row["episode"] for row in source["episodes"])},
                                     output_dir=output / "parts")
            groups[source["group"]][source["split"]].append(selected[sid])
        exports = {}
        for group in ("old", "new"):
            exports[group] = {}
            for split in ("train", "dev"):
                subset = merge_datasets(groups[group][split],
                                        output_repo_id=f"{normalized['training_repo_id']}-{group}-{split}",
                                        output_dir=output / group / split)
                if subset.meta.total_episodes != EXPECTED[group][split] or not (subset.root / "meta/stats.json").is_file():
                    raise RuntimeError("Exported count/statistics differ from selected episodes")
                exports[group][split] = subset
        merged = merge_datasets([exports["old"]["train"], exports["new"]["train"]],
                                output_repo_id=normalized["training_repo_id"], output_dir=output / "train")
        if merged.meta.total_episodes != 156 or not (merged.root / "meta/stats.json").is_file():
            raise RuntimeError("Merged training export is incomplete")
        result["sourceMetadataHashes"] = metadata_hashes
        for name, value in (("episode-map.json", result), ("source-manifest.json", manifest),
                            ("normalized-source-manifest.json", normalized)):
            (output / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Export local data; omit for a structural/lineage plan only")
    args = parser.parse_args()
    result = export(json.loads(args.manifest.read_text(encoding="utf-8")), args.output, args.apply)
    print(json.dumps({key: value for key, value in result.items() if key != "episodeMap"}, indent=2))


if __name__ == "__main__":
    main()
