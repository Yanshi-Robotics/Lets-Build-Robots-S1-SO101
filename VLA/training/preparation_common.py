"""Local metadata contracts shared by configuration writers; never opens hardware."""
from __future__ import annotations

import hashlib
import json
import math
from importlib.metadata import version
from pathlib import Path

JOINT_FIELDS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
CAMERA_KEYS = {"observation.images.top", "observation.images.wrist"}
TASKS = {row["instruction"] for row in json.loads((Path(__file__).resolve().parents[1] / "collection/tasks.json").read_text(encoding="utf-8"))}
SNACK_BAR_TASKS = {row["instruction"] for row in json.loads((Path(__file__).resolve().parents[1] / "collection/snack_bar_tasks.json").read_text(encoding="utf-8"))}
_DUAL_ROWS = json.loads((Path(__file__).resolve().parents[1] / "collection/dual_snack_sorting_tasks.json").read_text(encoding="utf-8"))
DUAL_SORT_ONLY_TASKS = {row["instruction"] for row in _DUAL_ROWS if row["mode"] == "sort"}
DUAL_SORTING_TASKS = {row["instruction"] for row in _DUAL_ROWS}
DUAL_ABLATION_TASKS = {row["ablation_unified_instruction"] for row in _DUAL_ROWS if row.get("ablation_unified_instruction")}
ALL_TASKS = TASKS | SNACK_BAR_TASKS | DUAL_SORTING_TASKS
V3_PROTOCOLS = {"handover-v3", "snack-bar-v1", "snack-sorting-v1", "dual-snack-sorting-sort-v1", "dual-snack-sorting-v1"}
PROTOCOL_TASKS = {
    "handover-v2": TASKS,
    "handover-v3": TASKS,
    "snack-bar-v1": SNACK_BAR_TASKS,
    "snack-sorting-v1": DUAL_SORT_ONLY_TASKS,
    "dual-snack-sorting-sort-v1": DUAL_SORT_ONLY_TASKS,
    "dual-snack-sorting-v1": DUAL_SORTING_TASKS,
}
PROTOCOL_MIN_TASKS = {
    "handover-v2": 3,
    "handover-v3": 3,
    "snack-bar-v1": 3,
    "snack-sorting-v1": 3,
    "dual-snack-sorting-sort-v1": 3,
    "dual-snack-sorting-v1": 6,
}
PROTOCOL_TRAIN_DIRS = {
    "snack-bar-v1": "bar_train",
    "snack-sorting-v1": "sort_train",
    "dual-snack-sorting-sort-v1": "sort_train",
    "dual-snack-sorting-v1": "dual_train",
}
PROTOCOL_DEV_DIRS = {
    "snack-bar-v1": "bar_dev",
    "snack-sorting-v1": "sort_dev",
    "dual-snack-sorting-sort-v1": "sort_dev",
    "dual-snack-sorting-v1": "dual_dev",
}


def require_version():
    if version("lerobot") != "0.6.1":
        raise RuntimeError("Use LeRobot 0.6.1; configuration schemas are version-specific")


def photometric_image_transforms():
    """Enable photometric augmentation while disabling RandomAffine on fixed-camera grasps."""
    import draccus
    from lerobot.transforms.transforms import ImageTransformsConfig

    transforms = draccus.encode(ImageTransformsConfig(enable=True))
    if "affine" in transforms.get("tfs", {}):
        transforms["tfs"]["affine"]["weight"] = 0.0
    return transforms


def read_json(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Missing local file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_new_json(path, data):
    path = Path(path)
    if path.exists():
        raise ValueError(f"Use a new file; existing material is preserved: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n")


def _partition_digest_excluding(root: Path, excluded: set[str]) -> str:
    stamps = []
    for folder in ("data", "meta", "videos"):
        folder_path = root / folder
        if not folder_path.is_dir():
            continue
        for path in sorted(folder_path.rglob("*")):
            if path.is_file():
                rel = path.relative_to(root).as_posix()
                if rel not in excluded:
                    stamps.append([rel, file_sha256(path)])
    if not any(name.startswith("data/") for name, _ in stamps):
        raise ValueError("Partition data files are missing")
    return hashlib.sha256(json.dumps(stamps, ensure_ascii=False).encode()).hexdigest()


def resolve_provenance_parent(root: Path):
    """Resolve provenance parent for native exports or isolated pi05/ quantile-patched copies."""
    root = Path(root).expanduser().resolve()
    if (root.parent / "source-manifest.json").is_file() or (root.parent / "episode-map.json").is_file():
        return root.parent, root, None
    patch_file = root / "meta/global_quantiles_patch.json"
    if patch_file.is_file():
        patch = read_json(patch_file)
        if patch.get("patched_stats_sha256") != file_sha256(root / "meta/stats.json"):
            raise ValueError("Quantile-patched meta/stats.json differs from meta/global_quantiles_patch.json")
        source_root = Path(patch["source_root"]).expanduser().resolve()
        if not source_root.is_dir() or not (source_root / "meta/stats.json").is_file():
            raise ValueError(f"Quantile-patched source_root is missing: {source_root}")
        if patch.get("source_stats_sha256") != file_sha256(source_root / "meta/stats.json"):
            raise ValueError("Source dataset meta/stats.json changed after global quantile patching")
        excluded = {"meta/stats.json", "meta/global_quantiles_patch.json"}
        if _partition_digest_excluding(root, excluded) != _partition_digest_excluding(source_root, excluded):
            raise ValueError("Quantile-patched copy differs from its verified source outside meta/stats.json")
        return source_root.parent, source_root, patch
    return root.parent, root, None


def recording_contract(path):
    record = read_json(path)
    robot, leader = record.get("robot", {}), record.get("teleop", {})
    if robot.get("type") != "so101_follower" or leader.get("type") != "so101_leader":
        raise ValueError("Expected a saved SO-101 follower/leader recording config")
    if type(robot.get("use_degrees")) is not bool or type(leader.get("use_degrees")) is not bool:
        raise ValueError("Explicit use_degrees is required; never infer units from numeric ranges")
    if robot["use_degrees"] != leader["use_degrees"]:
        raise ValueError("Recording leader/follower unit settings differ")
    if set(robot.get("cameras", {})) != {"top", "wrist"}:
        raise ValueError("Recording must provide exactly top/wrist cameras")
    devices = []
    for name, camera in robot["cameras"].items():
        if (camera.get("type"), camera.get("width"), camera.get("height"), camera.get("fps"), camera.get("fourcc")) != ("opencv", 640, 480, 30, "MJPG"):
            raise ValueError(f"{name}: expected saved OpenCV 640x480 MJPG 30 FPS config")
        device = camera.get("index_or_path")
        if not isinstance(device, (str, int)) or isinstance(device, bool) or device == "":
            raise ValueError(f"{name}: camera device is missing")
        devices.append(str(Path(device).resolve()) if isinstance(device, str) else str(device))
        if camera.get("rotation") not in (0, 90, 180, 270):
            raise ValueError(f"{name}: an explicit camera rotation is required")
    if len(set(devices)) != 2:
        raise ValueError("top and wrist must not refer to one device")
    if not robot.get("port") or not robot.get("id") or not robot.get("calibration_dir"):
        raise ValueError("Saved follower port, identity and calibration directory are required")
    if record.get("dataset", {}).get("single_task") not in ALL_TASKS:
        raise ValueError("Recording task must match one of the protocol's distinct course instructions")
    if record["dataset"].get("fps") != 30:
        raise ValueError("Recording FPS differs from the EP17 contract")
    return record


def check_handover_membership(manifest, exported):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "collection"))
    try:
        if manifest.get("protocol") in V3_PROTOCOLS:
            from handover_v3 import check_membership
            return check_membership(manifest, exported)
        from handover_v2 import validate_reviews
        from recording_log import verify_sessions
    finally:
        sys.path.pop(0)
    if (manifest.get("protocol") != "handover-v2" or exported.get("recordingProtocol") != "handover-v2"
            or exported.get("protocolSha256") != manifest.get("protocol_sha256")):
        raise ValueError("The training export requires its original handover-v2 protocol")
    manifest_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if manifest_hash != exported.get("manifestSha256"):
        raise ValueError("The reviewed handover-v2 manifest hash changed")
    selected = validate_reviews(manifest)
    mapped = exported.get("episodeMap", [])
    if len(mapped) != len(selected):
        raise ValueError("A reviewed member is missing from the handover-v2 export")
    sources = {source["batch"]: source for source in manifest["sources"]}
    if any("recording_sessions" in source for source in sources.values()) and set(exported.get("derivedPartitionSha256", {})) != {"train", "dev"}:
        raise ValueError("Native export is missing its verified partition fingerprints")
    fingerprints = {Path(entry["path"]).resolve(): entry["sha256"] for entry in exported["sourceMetadataHashes"]}
    for source in sources.values():
        config = Path(source["recording_config"]).resolve()
        if file_sha256(config) != fingerprints.get(config):
            raise ValueError("Saved batch recording config differs from its export")
        if "recording_sessions" in source:
            verify_sessions(source, len(source["reviews"]))
            if any(fingerprints.get(Path(s["log"]).resolve()) != s["sha256"] for s in source["recording_sessions"]):
                raise ValueError("Native recording log hashes differ from the export")
        if any(camera.get("color_mode", "rgb") != "rgb" for camera in read_json(config)["robot"]["cameras"].values()):
            raise ValueError("Handover-v2 training requires RGB camera inputs")
    seen = set()
    for row in mapped:
        key = (row["batch"], row["originalEpisode"])
        review = selected.get(key)
        if key in seen or not review or row.get("review") != {k: v for k, v in review.items() if k != "episode_index"}:
            raise ValueError("Handover branch evidence differs from the reviewed member")
        seen.add(key)
        source = sources[row["batch"]]
        if (row["split"], row["snack"], row["repoId"], Path(row["root"]).resolve()) != (
                source["split"], source["snack"], source["repo_id"], Path(source["root"]).resolve()):
            raise ValueError("A reviewed source or split was changed")


def dataset_contract(
    root,
    *,
    recording_config=None,
    statistics=("mean", "std"),
    require_provenance=False,
    repo_id=None,
    allow_single_task_ablation=False,
):
    """Read metadata only. A valid schema does not establish real data/model readiness."""
    require_version()
    root = Path(root).expanduser().resolve()
    info, stats = read_json(root / "meta/info.json"), read_json(root / "meta/stats.json")
    if "codebase_version" in info and info["codebase_version"] != "v3.0":
        raise ValueError(f"Expected LeRobotDataset codebase_version 'v3.0', found {info['codebase_version']!r}")
    prov_parent, lineage_root, quantile_patch = resolve_provenance_parent(root)
    source_manifest = prov_parent / "source-manifest.json"
    manifest = read_json(source_manifest) if source_manifest.is_file() else {}
    if source_manifest.is_file() and repo_id is not None:
        identities = {manifest[key] for key in ("train_repo_id", "training_repo_id") if key in manifest}
        if identities != {repo_id}:
            raise ValueError("Training repo-id differs from the saved export identity")
    if info.get("robot_type") not in {"so_follower", "so101_follower"} or info.get("fps") != 30:
        raise ValueError("Expected SO-101 local dataset metadata at 30 FPS")
    for key in ("observation.state", "action"):
        feature = info.get("features", {}).get(key, {})
        if list(feature.get("shape", [])) != [6] or feature.get("names") != JOINT_FIELDS:
            raise ValueError(f"{key}: expected the six actual named SO-101 fields in the recorded order")
        for statistic in statistics:
            values = stats.get(key, {}).get(statistic, [])
            if len(values) != 6 or not all(isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) for v in values):
                raise ValueError(f"Expected six finite training statistics: {key}/{statistic}")
        if "std" in statistics and any(v < 0 for v in stats[key]["std"]):
            raise ValueError(f"Negative standard deviation: {key}")
        for low, high in (("q01", "q99"), ("min", "max")):
            if low in statistics and high in statistics and any(a > b for a, b in zip(stats[key][low], stats[key][high])):
                raise ValueError(f"Invalid statistics ordering: {key}/{low}/{high}")
    cameras = {k for k, v in info["features"].items() if v.get("dtype") in {"video", "image"}}
    if cameras != CAMERA_KEYS:
        raise ValueError("Expected exactly observation.images.top and observation.images.wrist")
    for key in cameras:
        if list(info["features"][key].get("shape", [])) != [480, 640, 3]:
            raise ValueError(f"{key}: recorded image dimensions differ")
    if not (root / "meta/tasks.parquet").is_file():
        raise ValueError("Local task metadata is required; task labels cannot be guessed")
    from lerobot.datasets.io_utils import load_tasks
    tasks = list(load_tasks(root).index)
    if "total_tasks" in info and info["total_tasks"] != len(tasks):
        raise ValueError(f"meta/info.json total_tasks ({info['total_tasks']}) differs from meta/tasks.parquet ({len(tasks)})")

    provenance = prov_parent / "episode-map.json"
    exported_preview = read_json(provenance) if provenance.is_file() else {}
    proto_id = manifest.get("protocol") or exported_preview.get("recordingProtocol")
    if proto_id in V3_PROTOCOLS and info.get("codebase_version") != "v3.0":
        raise ValueError(f"Protocol {proto_id} requires LeRobotDataset codebase_version 'v3.0', found {info.get('codebase_version')!r}")

    if proto_id in PROTOCOL_TASKS:
        min_tasks = PROTOCOL_MIN_TASKS[proto_id]
        if len(tasks) < min_tasks and not allow_single_task_ablation:
            raise ValueError(
                f"TASK_COLLAPSE: protocol {proto_id} requires >= {min_tasks} distinct tasks, "
                f"found {len(tasks)}: {tasks}"
            )
        allowed_task_set = PROTOCOL_TASKS[proto_id]
        if allow_single_task_ablation and (proto_id == "snack-sorting-v1" or proto_id.startswith("dual-snack-sorting")):
            allowed_task_set = allowed_task_set | DUAL_ABLATION_TASKS
        if not tasks or not set(tasks).issubset(allowed_task_set):
            raise ValueError(f"Dataset task metadata differs from protocol {proto_id} instructions: {tasks}")
    else:
        allowed_task_set = ALL_TASKS | (DUAL_ABLATION_TASKS if allow_single_task_ablation else set())
        if not tasks or not set(tasks).issubset(allowed_task_set):
            raise ValueError("Dataset task metadata differs from the course protocol instructions")
        unique_snacks = {s.get("snack") for s in manifest.get("sources", []) if isinstance(s, dict) and s.get("snack")}
        expected_min = len(unique_snacks) if len(unique_snacks) > 1 else 1
        if expected_min > 1 and len(tasks) < expected_min and not allow_single_task_ablation:
            raise ValueError(
                f"TASK_COLLAPSE: manifest lists {expected_min} distinct snacks, "
                f"but dataset has only {len(tasks)} task(s): {tasks}"
            )

    record, convention = None, None
    if recording_config is not None:
        record = recording_contract(recording_config)
        if record["dataset"]["single_task"] not in tasks:
            raise ValueError("Recording task is absent from dataset metadata")
        if provenance.is_file():
            exported = exported_preview
            convention = exported.get("recordingConvention")
            if not convention or type(convention.get("use_degrees")) is not bool:
                raise ValueError("Export is missing explicit recording units")
            if convention["use_degrees"] != record["robot"]["use_degrees"]:
                raise ValueError("Exported dataset and saved recording units differ")
            if convention.get("gripper_scale") != "0-100":
                raise ValueError("Expected the recorded gripper 0-100 scale")
            mapping = exported.get("episodeMap", [])
            if not isinstance(mapping, list) or not all(isinstance(row, dict) for row in mapping):
                raise ValueError("Export episodeMap must contain explicit episode rows")
            selected = [row for row in mapping if row.get("split") == "train"]
            expected_train_dir = PROTOCOL_TRAIN_DIRS.get(proto_id, "train")
            if lineage_root != prov_parent / expected_train_dir or len(selected) != info.get("total_episodes"):
                raise ValueError("Use the exported training partition only; membership/count mismatch")
            handovers = {"handover-v2"} | V3_PROTOCOLS
            if (repo_id in {"local/handover_v2_train", "local/vla_train", "local/bar_train", "local/sort_train", "local/dual_train"}
                    or manifest.get("protocol") in handovers
                    or exported.get("recordingProtocol") in handovers):
                check_handover_membership(manifest, exported)
                if "derivedPartitionSha256" in exported:
                    checked_partition_digest(lineage_root, exported)
            recovery = exported.get("schema_version") == 2
            if recovery:
                derived = exported.get("derivedDatasets", {}).get("train", {})
                if (not derived.get("root") or Path(derived["root"]).resolve() != lineage_root
                        or derived.get("repo_id") != repo_id
                        or derived.get("total_episodes") != info["total_episodes"]):
                    raise ValueError("Recovery v2 derived training identity/count does not match local metadata")
                source_provenance = exported.get("sourceRecordingProvenance", {})
                source_ids = {row.get("sourceId") for row in selected}
                if (not all(isinstance(sid, str) and sid for sid in source_ids)
                        or not isinstance(source_provenance, dict)
                        or not source_ids.issubset(source_provenance)
                        or any(not source_provenance[sid] for sid in source_ids)):
                    raise ValueError("Recovery v2 needs saved recording provenance for every training source")

            def identity(row, *, original=False):
                if original and recovery and row.get("lineage"):
                    row = row["lineage"].get("episode", {})
                source, episode = row.get("root"), row.get("originalEpisode")
                if not isinstance(source, str) or not source or type(episode) is not int or episode < 0:
                    raise ValueError("Invalid source root or original episode in export mapping")
                return str(Path(source).resolve()), episode

            identities = [identity(row) for row in selected]
            original_identities = [identity(row, original=True) for row in selected]
            index_key = "mergedTrainEpisode" if recovery else "exportedEpisode"
            indices = [row.get(index_key) for row in selected]
            if (len(set(identities)) != len(selected) or len(set(original_identities)) != len(selected)
                    or any(type(index) is not int for index in indices)
                    or set(indices) != set(range(info["total_episodes"]))):
                raise ValueError("Training mapping contains repeated source episodes or invalid exported indices")
            dev_identities = {identity(row, original=True) for row in mapping if row.get("split") == "dev"}
            if set(original_identities) & dev_identities:
                raise ValueError("An original episode crosses training/development partitions")
            raw_root = str(Path(record["dataset"]["root"]).resolve())
            if raw_root not in {source for source, _ in identities + original_identities}:
                raise ValueError("Recording config is not a source of this training export")
            if recovery:
                recorded_configs = [entry for sid in source_ids
                                    for entry in source_provenance[sid].get("recordingConfigs", [])
                                    if isinstance(entry, dict)]
                recorded_hashes = {entry.get("sha256") for entry in recorded_configs
                                   if entry.get("root") and Path(entry["root"]).resolve() == Path(raw_root)
                                   and entry.get("repoId") == record["dataset"].get("repo_id")}
            else:
                recorded_configs = exported.get("sourceMetadataHashes", [])
                recorded_hashes = {entry.get("sha256") for entry in recorded_configs if isinstance(entry, dict)}
            if file_sha256(recording_config) not in recorded_hashes:
                raise ValueError("Saved recording config hash differs from exported provenance; do not edit source device/calibration/camera settings")
            expected_cameras = exported.get("recordingCameraConvention")
            camera_fields = ("type", "width", "height", "fps", "fourcc", "rotation")
            actual_cameras = {name: {key: camera.get(key) for key in camera_fields}
                              for name, camera in record["robot"]["cameras"].items()}
            if (recovery and not expected_cameras) or (expected_cameras is not None and actual_cameras != expected_cameras):
                raise ValueError("Saved recording camera convention differs from export, including rotation")
        elif require_provenance:
            raise ValueError("Training export episode-map.json with recorded units is required")
        elif Path(record["dataset"]["root"]).resolve() != root:
            raise ValueError("Recording dataset identity differs and no export mapping exists")
    elif require_provenance:
        raise ValueError("Saved recording config is required to verify the unit convention")
    return {
        "root": root,
        "lineage_root": lineage_root,
        "info": info,
        "stats": stats,
        "recording": record,
        "convention": convention,
        "tasks": tasks,
        "total_tasks": len(tasks),
        "codebase_version": info.get("codebase_version"),
        "quantile_patch": quantile_patch,
        "statistics": list(statistics),
        "provenance": provenance if provenance.is_file() else None,
        "protocol": manifest.get("protocol") if record is not None and provenance.is_file() else None,
    }


def policy_features(contract):
    from lerobot.utils.feature_utils import dataset_to_policy_features
    from lerobot.configs import FeatureType
    features = dataset_to_policy_features(contract["info"]["features"])
    return ({k: v for k, v in features.items() if v.type != FeatureType.ACTION},
            {k: v for k, v in features.items() if v.type == FeatureType.ACTION})


def local_weights(path):
    path = Path(path).expanduser().resolve()
    read_json(path / "config.json")
    single = path / "model.safetensors"
    index = path / "model.safetensors.index.json"
    if single.is_file() and single.stat().st_size:
        return path
    if index.is_file():
        names = set(read_json(index).get("weight_map", {}).values())
        if names and all(not Path(n).is_absolute() and ".." not in Path(n).parts and (path / n).is_file() and (path / n).stat().st_size for n in names):
            return path
    raise ValueError("Missing local weights or an incomplete safetensors shard index")


def partition_digest(root):
    """Fingerprint the complete local LeRobot partition, independent of its directory name."""
    stamps = []
    for folder in ("data", "meta", "videos"):
        for path in sorted((root / folder).rglob("*")):
            if path.is_file():
                stamps.append([path.relative_to(root).as_posix(), file_sha256(path)])
    if not any(name.startswith("data/") for name, _ in stamps):
        raise ValueError("Partition data files are missing")
    return hashlib.sha256(json.dumps(stamps, ensure_ascii=False).encode()).hexdigest()


def checked_partition_digest(root, exported):
    digest = partition_digest(root)
    recorded = exported.get("derivedPartitionSha256")
    key = "train" if root.name in set(PROTOCOL_TRAIN_DIRS.values()) else "dev" if root.name in set(PROTOCOL_DEV_DIRS.values()) else root.name
    if recorded is not None and digest != recorded.get(key):
        raise ValueError("Derived partition bytes changed after export verification")
    return digest


def handover_training_identity(root, *, allow_single_task_ablation=False):
    """Capture dataset bytes seen at training time; no model or device access."""
    root = Path(root).expanduser().resolve()
    prov_parent, lineage_root, quantile_patch = resolve_provenance_parent(root)
    manifest_file = prov_parent / "source-manifest.json"
    mapping_file = prov_parent / "episode-map.json"
    manifest = read_json(manifest_file)
    exported = read_json(mapping_file)
    info = read_json(root / "meta/info.json")
    actual = info.get("total_episodes")
    protocol = manifest.get("protocol")
    expected_train_dir = PROTOCOL_TRAIN_DIRS.get(protocol, "train")
    if lineage_root.name != expected_train_dir or (protocol == "handover-v2" and actual != 120):
        raise ValueError("Use the reviewed train partition (the legacy v2 protocol requires the 120-episode train partition)")
    check_handover_membership(manifest, exported)
    from lerobot.datasets.io_utils import load_tasks
    tasks = list(load_tasks(root).index)
    min_tasks = PROTOCOL_MIN_TASKS.get(protocol, 1)
    if len(tasks) < min_tasks and not allow_single_task_ablation:
        raise ValueError(
            f"TASK_COLLAPSE in handover_training_identity: protocol {protocol} requires >= {min_tasks} distinct tasks, "
            f"found {len(tasks)}: {tasks}"
        )
    counts = {}
    if protocol in V3_PROTOCOLS:
        if actual != exported["counts"]["train"]:
            raise ValueError("Training dataset count differs from the reviewed whole episodes")
        counts = {"training_episodes": actual, "development_episodes": exported["counts"]["dev"]}
        if any("capture_evidence" in s for s in manifest["sources"]):
            counts["recording_settings_sources"] = {
                s["name"]: (s["capture_evidence"]["kind"] if "capture_evidence" in s else "native-recording-log")
                for s in manifest["sources"]
            }
    return {
        **counts,
        "protocol": protocol,
        "codebase_version": info.get("codebase_version"),
        "total_frames": info.get("total_frames"),
        "total_tasks": len(tasks),
        "task_vocabulary": tasks,
        "quantile_patched": quantile_patch is not None,
        "train_manifest_sha256": file_sha256(manifest_file),
        "episode_map_sha256": file_sha256(mapping_file),
        "train_info_sha256": file_sha256(root / "meta/info.json"),
        "data_sha256": checked_partition_digest(lineage_root, exported),
        "stats_sha256": file_sha256(root / "meta/stats.json"),
    }
