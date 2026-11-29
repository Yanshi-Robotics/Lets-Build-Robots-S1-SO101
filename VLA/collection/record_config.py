"""Write LeRobot 0.6.1 recording or Rest-only replay configs; never opens hardware."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

TASKS = {row["id"]:row["instruction"] for row in json.loads((Path(__file__).parent/"tasks.json").read_text(encoding="utf-8"))}
SNACK_BAR_TASKS = {row["id"]:row["instruction"] for row in json.loads((Path(__file__).parent/"snack_bar_tasks.json").read_text(encoding="utf-8"))}
_DUAL_TASK_ROWS = json.loads((Path(__file__).parent/"dual_snack_sorting_tasks.json").read_text(encoding="utf-8"))
DUAL_SORTING_TASKS = {row["id"]:row["instruction"] for row in _DUAL_TASK_ROWS}
DUAL_SORT_ONLY_TASKS = {row["id"]:row["instruction"] for row in _DUAL_TASK_ROWS if row["mode"] == "sort"}
ALL_TASK_INSTRUCTIONS = (
    set(TASKS.values())
    | set(SNACK_BAR_TASKS.values())
    | set(DUAL_SORTING_TASKS.values())
)

DIAGNOSTIC_TASK = "空夹爪从 Rest 出发再回到 Rest。"
# LeRobot 0.6.1 SO101Follower is an alias of SOFollower, whose recorded name is so_follower.
# Preserve the earlier explicit type label in existing datasets; never rewrite metadata.
RECORDED_ROBOT_TYPES = {"so101_follower": {"so101_follower", "so_follower"}}

JOINT_FIELDS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]

def load_recording_batch(path):
    """Read the batch identity with its raw root resolved against the course checkout."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    dataset = config["dataset"]
    repo_id = dataset["repo_id"]
    if not isinstance(repo_id, str) or not repo_id.strip() or any(c in repo_id for c in "\\<>"):
        raise ValueError("The batch JSON must carry an actual dataset repo_id")
    root = dataset["root"]
    if not isinstance(root, str) or not root.strip():
        raise ValueError("The batch JSON must carry a dataset root")
    dataset["root"] = str((Path(__file__).resolve().parents[2] / root).resolve())
    return config


def check_recording_config(path, resume=False, diagnostic=False):
    """Read config/metadata only. Never imports a robot or opens a device."""
    return validate_recording_config(json.loads(Path(path).read_text(encoding="utf-8")), resume, diagnostic)


def validate_recording_config(config, resume=False, diagnostic=False):
    """Check a complete recording JSON before it is written or passed to LeRobot."""
    robot, teleop, dataset = config["robot"], config["teleop"], config["dataset"]
    if robot.get("type") != "so101_follower" or teleop.get("type") != "so101_leader":
        raise ValueError("Expected the SO-101 Follower and Leader configuration")
    for name, section in [("Follower", robot), ("Leader", teleop)]:
        if type(section.get("use_degrees")) is not bool:
            raise ValueError(f"{name}: explicit boolean use_degrees is required; do not infer old units")
    if robot["use_degrees"] != teleop["use_degrees"]:
        raise ValueError("Leader/follower unit settings differ")
    cameras = robot.get("cameras", {})
    if set(cameras) != {"top", "wrist"}:
        raise ValueError("Exactly top and wrist cameras are required; exclude the person-facing camera")
    devices = []
    for name, camera in cameras.items():
        if str(dataset.get("repo_id", "")).startswith("local/handover-v2-") and camera.get("color_mode", "rgb") != "rgb":
            raise ValueError(f"{name}: handover-v2 uses RGB camera frames")
        if (camera.get("type"), camera.get("width"), camera.get("height"), camera.get("fps"), camera.get("fourcc")) != ("opencv", 640, 480, 30, "MJPG"):
            raise ValueError(f"{name}: expected OpenCV 640x480 MJPG at 30 FPS")
        if camera.get("rotation") not in (0, 90, 180, 270):
            raise ValueError(f"{name}: save an explicit supported rotation")
        device = camera.get("index_or_path")
        if not isinstance(device, (int, str)) or isinstance(device, bool) or device == "":
            raise ValueError(f"{name}: missing camera device")
        devices.append(str(Path(device).resolve()) if isinstance(device, str) and Path(device).exists() else str(device))
    if len(set(devices)) != 2:
        raise ValueError("top and wrist refer to the same device")
    allowed_tasks = {DIAGNOSTIC_TASK} if diagnostic else ALL_TASK_INSTRUCTIONS
    if dataset.get("single_task") not in allowed_tasks:
        raise ValueError("Use the exact independent Rest diagnostic task with --diagnostic" if diagnostic else "Task must exactly match one of the protocol's distinct course instructions; use --diagnostic for Rest-only data")
    if diagnostic and dataset.get("num_episodes") != 1:
        raise ValueError("The independent Rest diagnostic records one episode per invocation")
    declared = config.get("_source") == "native-dataset-and-operator-declaration"
    if declared and not resume:
        raise ValueError("Post-recording declarations are only for review of existing data")
    if dataset.get("fps") != 30 or (not declared and dataset.get("push_to_hub") is not False):
        raise ValueError("Expected 30 FPS and push_to_hub=false")
    root = Path(dataset["root"])
    if resume:
        info_path = root / "meta/info.json"
        if not info_path.is_file():
            raise ValueError("Resume requires existing local dataset metadata")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if info.get("robot_type") not in RECORDED_ROBOT_TYPES[robot["type"]] or info.get("fps") != dataset["fps"]:
            raise ValueError("Existing dataset robot type or FPS differs from the saved recording config")
        tasks_path = root / "meta/tasks.parquet"
        if not tasks_path.is_file():
            raise ValueError("Resume requires saved task metadata; do not infer the task")
        from lerobot.datasets.io_utils import load_tasks
        tasks = load_tasks(root)
        if list(tasks.index) != [dataset["single_task"]]:
            raise ValueError("Existing task text differs from the original recording config")
        features = info.get("features", {})
        for key in ("observation.state", "action"):
            feature = features.get(key, {})
            if feature.get("shape") != [6] or feature.get("names") != JOINT_FIELDS:
                raise ValueError(f"{key}: expected the same six named joints in the same order")
        for name in cameras:
            feature = features.get("observation.images." + name, {})
            if feature.get("shape") != [480, 640, 3] or feature.get("dtype") not in ("video", "image"):
                raise ValueError(f"{name}: existing dataset camera dimensions/key do not match")
    elif root.exists():
        raise ValueError("Dataset directory exists; inspect the original config and use the resume preflight")
    return {"mode": "resume" if resume else "new", "use_degrees": robot["use_degrees"], "joint_fields": JOINT_FIELDS, "cameras": list(cameras), "hardware_opened": False, "task": dataset["single_task"], "task_kind": "diagnostic" if diagnostic else "handover"}

def build(args):
    cameras = json.loads(args.cameras.read_text(encoding="utf-8"))
    if set(cameras) != {"top", "wrist"}:
        raise ValueError("Use two named cameras: top and wrist; inspect the saved camera config")
    for name, camera in cameras.items():
        if camera.get("fps", 30) != 30 or camera.get("width") != 640 or camera.get("height") != 480:
            raise ValueError(f"{name}: EP17 baseline uses 640x480 at 30 fps")
    if args.episodes < 1:
        raise ValueError("episodes is the positive number to record in this invocation")
    if any(x in args.repo_id for x in ("<", ">", "YOUR_")):
        raise ValueError("Fill in the actual dataset identifier")
    if args.root.exists() and not args.resume:
        raise ValueError("Dataset directory exists; use --resume to append, or choose a new batch")
    if args.resume and not (args.root / "meta/info.json").is_file():
        raise ValueError("Resume requires an existing complete dataset metadata file")
    if args.resume:
        original_path = getattr(args, "resume_config", None)
        if original_path is None:
            raise ValueError("Resume generation requires --resume-config from the original recording")
        check_recording_config(original_path, resume=True, diagnostic=getattr(args, "diagnostic", False))
        original = json.loads(Path(original_path).read_text(encoding="utf-8"))
        if original["robot"]["use_degrees"] != getattr(args, "use_degrees", False):
            raise ValueError("Requested unit convention differs from the original recording")
        if Path(original["dataset"]["root"]).resolve() != args.root.resolve() or original["dataset"]["repo_id"] != args.repo_id:
            raise ValueError("Resume dataset identity differs from the original config")
        if original["robot"]["cameras"] != cameras:
            raise ValueError("Camera configuration changed; use a new batch or inspect the original setup")
    if getattr(args, "diagnostic", False):
        if args.episodes != 1:
            raise ValueError("Use --episodes 1 for the independent Rest diagnostic")
        task = DIAGNOSTIC_TASK
    else:
        protocol = getattr(args, "protocol", "handover-v3")
        catalogs = {
            "handover-v3": TASKS,
            "snack-bar-v1": SNACK_BAR_TASKS,
            "snack-sorting-v1": DUAL_SORT_ONLY_TASKS,
            "dual-snack-sorting-sort-v1": DUAL_SORT_ONLY_TASKS,
            "dual-snack-sorting-v1": DUAL_SORTING_TASKS,
        }
        if protocol not in catalogs:
            raise ValueError(f"Unsupported recording protocol: {protocol}")
        catalog = catalogs[protocol]
        snack = getattr(args, "snack", None)
        if snack is None:
            requested_task = getattr(args, "task", None)
            for table in (catalog, DUAL_SORTING_TASKS, SNACK_BAR_TASKS, TASKS):
                snack = next((key for key, value in table.items() if value == requested_task), None)
                if snack is not None:
                    catalog = table
                    break
        if snack not in catalog:
            raise ValueError(f"Task/snack must exactly match one of the {protocol} instructions")
        task = catalog[snack]
    if args.resume and original["dataset"]["single_task"] != task:
        raise ValueError("Resume task differs from the original recording; use a new batch")
    if args.resume:
        for section, prefix, label in (("robot", "follower", "Follower"), ("teleop", "leader", "Leader")):
            for field, argument in (("port", "port"), ("id", "id"), ("calibration_dir", "calibration")):
                saved = original[section].get(field)
                requested = getattr(args, f"{prefix}_{argument}", None)
                if saved in (None, "") or requested in (None, ""):
                    raise ValueError(f"Resume {label} requires the original saved {field}")
                same = (Path(saved).expanduser().resolve() == Path(requested).expanduser().resolve()
                        if field == "calibration_dir" else str(saved) == str(requested))
                if not same:
                    raise ValueError(f"Resume {label} {field} differs from the original recording; preserve arm identity and calibration")
    return {
      "robot": {"type":"so101_follower", "port":args.follower_port, "id":args.follower_id,
                "calibration_dir":str(args.follower_calibration), "cameras":cameras, "use_degrees":getattr(args,"use_degrees",False)},
      "teleop": {"type":"so101_leader", "port":args.leader_port, "id":args.leader_id,
                 "calibration_dir":str(args.leader_calibration), "use_degrees":getattr(args,"use_degrees",False)},
      "dataset": {"repo_id":args.repo_id, "root":str(args.root), "single_task":task,
                  "fps":30, "episode_time_s":args.episode_seconds, "reset_time_s":getattr(args,"reset_seconds",60),
                  "num_episodes":args.episodes, "push_to_hub":False, "no_stamp":True},
      "display_data":False, "resume":args.resume,
    }

def build_replay(recording_path, episode):
    """Prepare a ReplayConfig from saved Rest-only data; never runs replay.

    Units, robot identity and camera settings come from the original recording
    configuration. Formal handover episodes are deliberately not accepted.
    """
    if type(episode) is not int or episode < 0:
        raise ValueError("Provide an explicit nonnegative diagnostic episode index")
    recording_path = Path(recording_path)
    saved_bytes = recording_path.read_bytes()
    check_recording_config(recording_path, resume=True, diagnostic=True)
    if recording_path.read_bytes() != saved_bytes:
        raise ValueError("Recording config changed during the check; inspect it and retry")
    recording = json.loads(saved_bytes)
    dataset = recording["dataset"]
    root = Path(dataset["root"]).expanduser().resolve()
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    total = info.get("total_episodes")
    if type(total) is not int or not 0 <= episode < total:
        raise ValueError("Requested episode is outside the saved local diagnostic dataset")
    if not (root / "meta/stats.json").is_file():
        raise ValueError("Diagnostic dataset is missing local statistics")
    metadata_paths = sorted((root / "meta/episodes").rglob("*.parquet"))
    frame_paths = sorted((root / "data").rglob("*.parquet"))
    if not metadata_paths or not frame_paths:
        raise ValueError("Diagnostic replay requires local episode metadata and frame parquet files")
    import pyarrow.parquet as pq
    metadata = pq.read_table(metadata_paths, columns=["episode_index", "length"],
                             filters=[("episode_index", "=", episode)]).to_pylist()
    if len(metadata) != 1 or type(metadata[0].get("length")) is not int or metadata[0]["length"] < 1:
        raise ValueError("Requested diagnostic episode is absent or ambiguous in local metadata")
    frames = pq.read_table(frame_paths, columns=["episode_index", "frame_index", "timestamp", "action"],
                           filters=[("episode_index", "=", episode)]).to_pylist()
    frames.sort(key=lambda frame: frame["frame_index"])
    if len(frames) != metadata[0]["length"] or [frame["frame_index"] for frame in frames] != list(range(len(frames))):
        raise ValueError("Diagnostic episode frames are incomplete or out of order")
    import math
    previous = None
    for frame in frames:
        timestamp, action = frame["timestamp"], frame["action"]
        if (not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp)
                or (previous is not None and timestamp <= previous)
                or not isinstance(action, list) or len(action) != 6
                or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in action)):
            raise ValueError("Diagnostic episode contains invalid timing or six-joint actions")
        previous = timestamp
    replay = {"robot": recording["robot"],
              "dataset": {"repo_id": dataset["repo_id"], "root": str(root), "episode": episode},
              "play_sounds": False}
    from importlib.metadata import version
    if version("lerobot") != "0.6.1":
        raise RuntimeError("Use the same pinned LeRobot 0.6.1 environment")
    import draccus
    from lerobot.scripts.lerobot_replay import ReplayConfig
    # Schema decoding instantiates configuration dataclasses only. It does not
    # call replay(), make_robot_from_config(), connect() or send_action().
    draccus.decode(ReplayConfig, replay)
    return replay


def prepare_replay(recording_path, episode, output):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("Choose a new replay config filename; existing files are preserved")
    config = build_replay(recording_path, episode)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    return config


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if any(arg == "--replay-from" or arg.startswith("--replay-from=") for arg in argv):
        p = argparse.ArgumentParser(description="Generate a Rest-only replay config; no replay or hardware connection")
        p.add_argument("--replay-from", type=Path, required=True, help="Original independent diagnostic recording config")
        p.add_argument("--episode", type=int, required=True, help="Explicit local diagnostic episode index; no default")
        p.add_argument("--output", type=Path, required=True, help="New ReplayConfig JSON filename")
        a = p.parse_args(argv)
        config = prepare_replay(a.replay_from, a.episode, a.output)
        print(json.dumps({"output": str(a.output), "episode": config["dataset"]["episode"],
                          "replay_executed": False, "hardware_opened": False}, indent=2))
        return
    if any(arg == "--check" or arg.startswith("--check=") for arg in argv):
        p=argparse.ArgumentParser(description="Read-only recording preflight; no device is opened")
        p.add_argument("--check",type=Path,required=True)
        p.add_argument("--resume",action="store_true")
        p.add_argument("--diagnostic",action="store_true",help="Check an independent empty-gripper Rest-to-Rest recording")
        a=p.parse_args(argv)
        print(json.dumps(check_recording_config(a.check,a.resume,a.diagnostic),ensure_ascii=False,indent=2))
        return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cameras",type=Path,default=Path("cameras.json"))
    for field in ("follower-port","leader-port","follower-id","leader-id","repo-id"):
        p.add_argument("--"+field,required=True)
    p.add_argument("--follower-calibration",type=Path,default=Path("calibration/follower"))
    p.add_argument("--leader-calibration",type=Path,default=Path("calibration/leader"))
    snack_choices = list(dict.fromkeys([*TASKS, *SNACK_BAR_TASKS, *DUAL_SORTING_TASKS]))
    g=p.add_mutually_exclusive_group(required=True);g.add_argument("--snack",choices=snack_choices);g.add_argument("--task");g.add_argument("--diagnostic",action="store_true",help="Independent empty-gripper Rest-to-Rest task; use --episodes 1")
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--protocol",choices=("handover-v3","snack-bar-v1","snack-sorting-v1","dual-snack-sorting-sort-v1","dual-snack-sorting-v1"),default="handover-v3")
    p.add_argument("--episodes",type=int,default=5)
    p.add_argument("--episode-seconds",type=float,default=None)
    p.add_argument("--reset-seconds",type=float,default=None)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--resume-config",type=Path,help="Original recording config; required when generating a resume config")
    p.add_argument("--use-degrees",action="store_true",help="Match an existing degrees-based ACT setup on both arms")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(argv)
    if a.episode_seconds is None:
        a.episode_seconds = 30 if a.protocol in ("snack-sorting-v1", "dual-snack-sorting-sort-v1", "dual-snack-sorting-v1") else 45 if a.protocol == "snack-bar-v1" else 60
    if a.reset_seconds is None:
        a.reset_seconds = 15 if a.protocol in ("snack-sorting-v1", "dual-snack-sorting-sort-v1", "dual-snack-sorting-v1") else 30 if a.protocol == "snack-bar-v1" else 60
    config=build(a)
    if a.output.exists(): raise ValueError("Choose a new config filename; existing files are preserved")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(config,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"Written {a.output}. This did not connect the robot or open a camera.")

if __name__=="__main__": main()
