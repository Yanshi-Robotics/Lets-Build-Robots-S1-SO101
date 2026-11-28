"""Build an offline EP17 kit and bind reviewed complete episodes to its schedule."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

PROTOCOL_PATH = Path(__file__).with_name("handover-protocol-v2.json")
PROTOCOL = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
CONDITIONS = PROTOCOL["conditions"]
SCHEDULE = {(row["batch"], row["slot"]): row for row in PROTOCOL["schedule"]}
REVIEW_FIELDS = (
    "batch", "slot", "planned_condition", "episode_index", "condition", "qualified",
    "session_group", "layout", "target_region", "hand_region", "direction",
    "start_region", "end_region", "start_depth", "end_depth", "cue_frame", "response_frame",
    "settled_frame", "support_frame", "release_frame", "clear_frame", "end_frame", "endpoint", "returned_rest", "visibility", "intervention", "reason",
)
INTEGER_FIELDS = ("slot", "episode_index", "cue_frame", "response_frame", "settled_frame",
                  "support_frame", "release_frame", "clear_frame", "end_frame")


def validate_protocol(protocol):
    """Validate the public plan itself, including the observable initial spatial grid."""
    regions = ("left", "middle", "right")
    depths = {"near", "far"}
    grid = set(product(regions, repeat=2))
    tokens = {snack:token for token, snack in protocol["layout_key"].items()}
    conditions = protocol["conditions"]
    batches = defaultdict(list)
    for row in protocol["schedule"]:
        batches[row["batch"]].append(row)
        layout = row["layout"]
        if sorted(layout) != sorted(tokens.values()) or row["target_region"] != regions[layout.index(tokens[row["snack"]])]:
            raise ValueError("Target position must describe the actual requested package")
        start, end = row["start_region"], row["end_region"]
        near, far = row["start_depth"], row["end_depth"]
        direction = row["direction"]
        if row["hand_region"] != start:
            raise ValueError("Hand region means the first visible empty palm")
        condition = row["condition"]
        if condition == "no_hand":
            if set((start, end, near, far, direction)) != {"none"}:
                raise ValueError("A no-hand trial has no palm location or motion")
            continue
        if not ({start, end} <= set(regions) and {near, far} <= depths):
            raise ValueError("Use independent lateral and depth coordinates")
        displacement = regions.index(end) - regions.index(start)
        if condition == "move_lateral":
            expected = "left_to_right" if displacement > 0 else "right_to_left"
            valid = abs(displacement) == 1 and near == far and direction == expected
        elif condition == "move_depth":
            valid = displacement == 0 and near != far and direction == f"{near}_to_{far}"
        else:
            valid = displacement == 0 and near == far and direction == "none"
        if not valid:
            raise ValueError("Condition, direction and visible palm endpoints disagree")
    expected_batches = {s["id"]+"-"+b["id"]:(s["id"], b["split"])
                        for s in protocol["snacks"] for b in protocol["batches"]}
    if batches.keys() != expected_batches.keys():
        raise ValueError("Schedule is missing a snack/batch")
    for batch, rows in batches.items():
        expected = {name:spec["per_batch"] for name,spec in conditions.items()}
        cells = [(row["target_region"],row["start_region"]) for row in rows if row["condition"] != "no_hand"]
        if (len(cells) != 9 or set(cells) != grid or sorted(row["slot"] for row in rows) != list(range(1,11))
                or Counter(row["condition"] for row in rows) != expected
                or any((row["snack"],row["split"]) != expected_batches[batch] for row in rows)):
            raise ValueError(f"{batch}: each of nine initial package/palm cells must appear once within its ten slots")


validate_protocol(PROTOCOL)


def protocol_hash():
    return hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest()


def write_new_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def write_csv(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def create_kit(directory, source_config):
    """Only copy device/calibration settings. Never open a port or fetch remote data."""
    if __package__:
        from .record_config import validate_recording_config
    else:
        from record_config import validate_recording_config
    base = json.loads(source_config.read_text(encoding="utf-8"))
    if base["robot"].get("use_degrees") is not True or base["teleop"].get("use_degrees") is not True:
        raise ValueError("This protocol requires saved degree settings on both arms")
    configs = {}
    manifest = dict(protocol=PROTOCOL["id"], protocol_sha256=protocol_hash(),
                    train_repo_id="local/handover_v2_train", dev_repo_id="local/handover_v2_dev",
                    sources=[])
    for snack in PROTOCOL["snacks"]:
        for batch in PROTOCOL["batches"]:
            name = f'{snack["id"]}-{batch["id"]}'
            cfg = copy.deepcopy(base)
            root = f"datasets/raw/handover-v2/{name}"
            repo = f"local/handover-v2-{name}"
            cfg["dataset"].update(root=root, repo_id=repo, single_task=snack["instruction"],
                                  num_episodes=5 if name == PROTOCOL["schedule"][0]["batch"] else 10,
                                  no_stamp=True, push_to_hub=False)
            cfg["resume"] = False
            path = directory / f"{name}.json"
            validate_recording_config(cfg)
            configs[path] = cfg
            manifest["sources"].append(dict(snack=snack["id"], batch=name, split=batch["split"],
                                            root=root, repo_id=repo, recording_config=str(path),
                                            episodes=[], reviews=[]))
    directory.mkdir(parents=True, exist_ok=False)
    for path, cfg in configs.items():
        write_new_json(path, cfg)
    write_new_json(directory / "manifest.draft.json", manifest)
    write_csv(directory / "schedule.csv", PROTOCOL["schedule"][0].keys(), PROTOCOL["schedule"])
    planned = (dict(batch=row["batch"], slot=row["slot"], planned_condition=row["condition"])
               for row in PROTOCOL["schedule"])
    write_csv(directory / "review.csv", REVIEW_FIELDS, planned)
    return manifest


def validate_reviews(manifest, *, complete=True):
    if manifest.get("protocol_sha256") != protocol_hash():
        raise ValueError("Review the versioned protocol used by this manifest")
    sources = manifest["sources"]
    if (len(sources) != len({row["batch"] for row in SCHEDULE.values()})
            or {s["batch"] for s in sources} != {row["batch"] for row in SCHEDULE.values()}):
        raise ValueError("Each scheduled batch must appear exactly once")
    selected = {}
    seen_groups = {}
    for source in sources:
        batch = source["batch"]
        seen_slots = set()
        seen_episodes = set()
        for review in source["reviews"]:
            slot = review["slot"]
            episode = review["episode_index"]
            if type(slot) is not int or (batch, slot) not in SCHEDULE:
                raise ValueError(f"{batch}: unknown schedule slot")
            plan = SCHEDULE[batch, slot]
            if (source["split"], source["snack"], review["planned_condition"]) != (
                    plan["split"], plan["snack"], plan["condition"]):
                raise ValueError(f"{batch}/{slot}: snack, split or planned condition changed")
            if type(episode) is not int or episode < 0 or episode in seen_episodes:
                raise ValueError(f"{batch}: invalid or duplicate reviewed episode index")
            seen_episodes.add(episode)
            if review["qualified"] == "no":
                if not review["reason"].strip():
                    raise ValueError("Retain a reason for each rejected attempt")
                continue
            if review["qualified"] != "yes" or slot in seen_slots:
                raise ValueError(f"{batch}/{slot}: require exactly one qualified attempt per slot")
            condition = review["condition"]
            if condition != plan["condition"]:
                raise ValueError(f"{batch}/{slot}: actual behavior differs from schedule")
            seen_slots.add(slot)
            for field in ("layout", "target_region", "direction", "hand_region",
                          "start_region", "end_region", "start_depth", "end_depth"):
                if review[field] != plan[field]:
                    raise ValueError(f"{batch}/{slot}: check actual {field} against planned scene")
            group = review["session_group"].strip()
            if not group or seen_groups.setdefault(group, source["split"]) != source["split"]:
                raise ValueError("Independent physical setup groups must not cross train/dev")
            if (review["endpoint"] != CONDITIONS[condition]["endpoint"]
                    or review["returned_rest"] != "yes" or review["visibility"] != "yes"
                    or review["intervention"] != "no"):
                raise ValueError(f"{batch}/{slot}: incomplete, obscured or assisted endpoint")
            keys = ["cue_frame", "response_frame"]
            if condition in ("move_lateral", "move_depth"):
                keys.append("settled_frame")
            if review["endpoint"] in ("delivered", "put_back"):
                keys.extend(["support_frame", "release_frame", "clear_frame"])
            keys.append("end_frame")
            frames = [review[k] for k in keys]
            if any(type(i) is not int or i < 0 for i in frames) or sorted(frames) != frames:
                raise ValueError(f"{batch}/{slot}: missing or out-of-order event frames: {keys}")
            if "release_frame" in keys and review["support_frame"] == review["release_frame"]:
                raise ValueError(f"{batch}/{slot}: support must be visible before the gripper releases")
            if any(review.get(k) is not None for k in set(INTEGER_FIELDS[2:]) - set(keys)):
                raise ValueError(f"{batch}/{slot}: unexpected event frame for this branch")
            selected[(batch, episode)] = review
        members = [e for b, e in selected if b == batch]
        if ((complete and seen_slots != {slot for b, slot in SCHEDULE if b == batch})
                or sorted(members) != sorted(source["episodes"])):
            raise ValueError(f"{batch}: qualified members must cover each planned slot")
    return selected


def read_reviews(directory, *, complete=True):
    if (directory / "manifest.draft.json").is_file():
        manifest = json.loads((directory / "manifest.draft.json").read_text(encoding="utf-8"))
    else:
        manifest = native_manifest(directory, complete)
    by_batch = {s["batch"]: s for s in manifest["sources"]}
    if any(s["episodes"] or s["reviews"] for s in by_batch.values()):
        raise ValueError("Expected the original empty membership template")
    review_path = directory / "review.csv"
    with review_path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if not row["episode_index"].strip():
                if any(row.get(k, "").strip() for k in REVIEW_FIELDS[4:]):
                    raise ValueError("Review contains measured fields without an episode index")
                continue
            if row["batch"] not in by_batch:
                raise ValueError(f'Unknown reviewed batch: {row["batch"]}')
            for key in INTEGER_FIELDS:
                row[key] = int(row[key]) if row[key].strip() else None
            source = by_batch[row.pop("batch")]
            if not (directory / "manifest.draft.json").is_file():
                sessions = source.get("recording_sessions", [])
                if not sessions or row["episode_index"] is None or not 0 <= row["episode_index"] < sessions[-1]["stop"]:
                    raise ValueError("Review an actual saved index from the registered recording log")
            source["reviews"].append(row)
            if row["qualified"] == "yes":
                source["episodes"].append(row["episode_index"])
    if complete:
        for source in manifest["sources"]:
            if "recording_sessions" in source and {row["episode_index"] for row in source["reviews"]} != set(range(source["recording_sessions"][-1]["stop"])):
                raise ValueError(f"{source['batch']}: review every saved index, including excluded attempts")
    validate_reviews(manifest, complete=complete)
    manifest["review_sha256"] = hashlib.sha256(review_path.read_bytes()).hexdigest()
    return manifest


def create_review(directory):
    """Create only the field schedule and review sheet for direct native CLI recordings."""
    directory.mkdir(parents=True, exist_ok=False)
    write_new_json(directory/"field-protocol.json", {"protocol":PROTOCOL["id"],"protocol_sha256":protocol_hash()})
    write_csv(directory / "schedule.csv", PROTOCOL["schedule"][0].keys(), PROTOCOL["schedule"])
    planned = (dict(batch=row["batch"],slot=row["slot"],planned_condition=row["condition"])
               for row in PROTOCOL["schedule"])
    write_csv(directory / "review.csv", REVIEW_FIELDS, planned)


def native_manifest(directory, complete):
    if __package__:
        from .recording_log import read_sessions, verify_sessions
    else:
        from recording_log import read_sessions, verify_sessions
    field = json.loads((directory/"field-protocol.json").read_text(encoding="utf-8"))
    if field != {"protocol":PROTOCOL["id"], "protocol_sha256":protocol_hash()}:
        raise ValueError("The review sheet belongs to another recording protocol")
    manifest = dict(protocol=PROTOCOL["id"], protocol_sha256=protocol_hash(),
                    train_repo_id="local/handover_v2_train", dev_repo_id="local/handover_v2_dev", sources=[])
    for snack in PROTOCOL["snacks"]:
        for batch in PROTOCOL["batches"]:
            name = f'{snack["id"]}-{batch["id"]}'
            source = dict(snack=snack["id"],batch=name,split=batch["split"],episodes=[],reviews=[])
            manifest["sources"].append(source)
            folder = directory.resolve() / "sources" / name
            sessions = read_sessions(folder)
            if not sessions and not complete:
                continue
            cfg_path = folder / "recording.json"
            if not cfg_path.is_file() or not sessions:
                raise ValueError(f"{name}: register the original native recording logs first")
            ds = json.loads(cfg_path.read_text(encoding="utf-8"))["dataset"]
            source.update(root=ds["root"],repo_id=ds["repo_id"],recording_config=str(cfg_path),recording_sessions=sessions)
            total = json.loads((Path(ds["root"])/"meta/info.json").read_text())["total_episodes"]
            verify_sessions(source,total)
    return manifest


def build_manifest(directory, output):
    write_new_json(output, read_reviews(directory))


def check_review(directory):
    manifest = read_reviews(directory, complete=False)
    reviewed = [r for s in manifest["sources"] for r in s["reviews"]]
    by_batch = {}
    for source in manifest["sources"]:
        if source["reviews"]:
            filled = {r["slot"] for r in source["reviews"] if r["qualified"] == "yes"}
            by_batch[source["batch"]] = {"qualified_slots": sorted(filled),
                "pending_slots": [n for b,n in SCHEDULE if b == source["batch"] and n not in filled]}
    return {"saved_rows_reviewed": len(reviewed), "reviewed_qualified": sum(len(s["episodes"]) for s in manifest["sources"]),
            "reviewed_excluded": sum(r["qualified"] == "no" for r in reviewed), "batches_reviewed": by_batch}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--create-kit", type=Path)
    mode.add_argument("--create-review", type=Path, help="Create a schedule and review sheet; no batch recording configs")
    mode.add_argument("--register-log", type=Path, help="Register a completed native lerobot-record terminal log")
    mode.add_argument("--build-manifest", type=Path)
    mode.add_argument("--check-review", type=Path, help="Read a partially filled review log without writing an export")
    parser.add_argument("--recording-config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch", help="Scheduled batch for the recorded log")
    parser.add_argument("--review-dir", type=Path)
    parser.add_argument("--recording-cwd", type=Path, default=Path.cwd(), help="Working directory of lerobot-record")
    args = parser.parse_args()
    if args.create_review:
        create_review(args.create_review)
    elif args.register_log:
        if not args.batch or not args.review_dir:
            parser.error("--register-log requires --batch and --review-dir")
        if __package__:
            from .recording_log import register
        else:
            from recording_log import register
        print(json.dumps(register(args.review_dir,args.batch,args.register_log,args.recording_cwd),ensure_ascii=False,indent=2))
    elif args.create_kit:
        if not args.recording_config:
            parser.error("--create-kit needs an existing complete --recording-config")
        create_kit(args.create_kit, args.recording_config)
    elif args.check_review:
        print(json.dumps(check_review(args.check_review), ensure_ascii=False, indent=2))
    else:
        if not args.output:
            parser.error("--build-manifest needs a new --output filename")
        build_manifest(args.build_manifest, args.output)


if __name__ == "__main__":
    main()
