"""Freeze EP21/EP23 evaluation plans or EP26 synchronous action-chunk contrasts.

This tool never loads a policy, communicates with hardware, or fills in outcomes.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

TASK_CATALOG = Path(__file__).resolve().parents[1] / "collection/tasks.json"
SNACK_BAR_TASK_CATALOG = Path(__file__).resolve().parents[1] / "collection/snack_bar_tasks.json"
DUAL_SORTING_TASK_CATALOG = Path(__file__).resolve().parents[1] / "collection/dual_snack_sorting_tasks.json"
TASKS = {entry["id"]: entry["instruction"] for entry in json.loads(TASK_CATALOG.read_text(encoding="utf-8"))}
SNACK_BAR_TASKS = {entry["id"]: entry["instruction"] for entry in json.loads(SNACK_BAR_TASK_CATALOG.read_text(encoding="utf-8"))}
DUAL_SORTING_TASKS = {entry["id"]: entry["instruction"] for entry in json.loads(DUAL_SORTING_TASK_CATALOG.read_text(encoding="utf-8"))}
ALL_TASK_INSTRUCTIONS = set(TASKS.values()) | set(SNACK_BAR_TASKS.values()) | set(DUAL_SORTING_TASKS.values())
METRICS = ("correct_delivery", "returned_rest", "full_success", "boundary_pass", "intervention", "timeout")
JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
FIELDS = ("trial_id", "model", "condition", "snack", "task", "started", *METRICS,
          "duration_s", "stop_reason", "failure_stage", "video", "notes")


PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "collection/handover-protocol-v2.json"
HANDOVER = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
SCENE_FIELDS = ("scene_id", "layout", "target_region", "hand_region", "direction",
                "start_region", "end_region", "start_depth", "end_depth")
BRANCH_METRICS = ("false_cancel", "continued_delivery", "followed_visible_palm",
                  "supported_release", "released_in_return_zone", "collision")


def fields_for(protocol):
    return (*FIELDS, *SCENE_FIELDS, "execution_source", *BRANCH_METRICS) if protocol == "handover66" else FIELDS


def handover_conditions():
    trials = []
    for snack, task in TASKS.items():
        for key, condition in HANDOVER["conditions"].items():
            trials.extend([(key, snack, task)] * condition["evaluation_per_snack"])
    # One reproducible order for all checkpoints, with the same scene per matched row.
    random.Random(17).shuffle(trials)
    return trials


def evaluation_scene(condition, snack, repetition, scene_number):
    """Hold the same fresh scene across policies, balancing initial positions within each snack."""
    regions = ("left", "middle", "right")
    snacks = list(TASKS)
    offset = snacks.index(snack)
    prior_hand_trials = 0
    for name, spec in HANDOVER["conditions"].items():
        if name == condition:
            break
        if name != "no_hand":
            prior_hand_trials += spec["evaluation_per_snack"]
    ordinal = prior_hand_trials + repetition
    x = (ordinal // 3 + ordinal % 3 + offset) % 3
    y = (ordinal + offset) % 3
    token = next(token for token, item in HANDOVER["layout_key"].items() if item == snack)
    layouts = sorted({row["layout"] for row in HANDOVER["schedule"] if row["layout"][x] == token})
    layout = layouts[(ordinal // 3 + repetition + offset) % len(layouts)]
    start = end = regions[y]
    begin = finish = ("near", "far")[(offset + repetition) % 2]
    direction = "none"
    if condition == "no_hand":
        start = end = begin = finish = "none"
    elif condition == "move_depth":
        finish = "near" if begin == "far" else "far"
        direction = f"{begin}_to_{finish}"
    elif condition == "move_lateral":
        destination = 1 if y != 1 else (2 if (offset + repetition // 2) % 2 == 0 else 0)
        end = regions[destination]
        direction = "left_to_right" if destination > y else "right_to_left"
    return dict(scene_id=f"eval-{scene_number:03d}",layout=layout,target_region=regions[x],
                hand_region=start,direction=direction,start_region=start,end_region=end,
                start_depth=begin,end_depth=finish)


def validate_handover_success(row):
    condition = row["condition"]
    endpoint = HANDOVER["conditions"][condition]["endpoint"]
    required = {"collision": "no"}
    if endpoint == "delivered":
        required.update(correct_delivery="yes", false_cancel="no", supported_release="yes")
        if condition in ("move_depth", "move_lateral"):
            required["followed_visible_palm"] = "yes"
    else:
        required["boundary_pass"] = "yes"
        if endpoint == "put_back":
            required.update(continued_delivery="no", released_in_return_zone="yes")
    if any(row.get(key) != value for key, value in required.items()):
        raise ValueError("Claimed branch success conflicts with its observed endpoint or collision check")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect_package(path):
    """Hash a complete local LeRobot package, without deserializing weights."""
    root = Path(path).resolve()
    required = ["config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"]
    for name in required:
        if not (root / name).is_file():
            raise ValueError(f"Incomplete policy package: {root / name}")
    for name in required[2:]:
        text = json.loads((root / name).read_text(encoding="utf-8"))
        if not isinstance(text, dict) or not isinstance(text.get("steps"), list):
            raise ValueError("Processor configuration must have an explicit steps list")
        for step in text["steps"]:
            if not isinstance(step, dict) or not (step.get("class") or step.get("registry_name")):
                raise ValueError("Processor step requires an actual class or registry_name")
            state = step.get("state_file")
            if state:
                resolved = (root / state).resolve()
                if not resolved.is_relative_to(root) or not resolved.is_file():
                    raise ValueError(f"Missing or escaping processor state: {state}")
    return {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*")) if p.is_file()}


def local_vlm_assets(package, policy):
    """Resolve the auxiliary models opened by native SmolVLA and its tokenizer."""
    model_path = Path(policy["vlm_model_name"]).expanduser().resolve()
    processor = json.loads((package / "policy_preprocessor.json").read_text(encoding="utf-8"))
    tokenizers = [Path(step["config"]["tokenizer_name"]).expanduser().resolve()
                  for step in processor["steps"] if step.get("registry_name") == "tokenizer_processor"]
    if not model_path.is_dir() or tokenizers != [model_path]:
        raise ValueError("Freeze the actual local SmolVLA backbone and tokenizer before handover66")
    paths = {path.name: path for path in model_path.iterdir()
             if path.is_file() and path.suffix in {".json", ".txt", ".model", ".tiktoken", ".safetensors"}}
    required = {"config.json", "tokenizer_config.json", "tokenizer.json", "preprocessor_config.json"}
    if not required.issubset(paths):
        raise ValueError("Local VLM config or tokenizer assets are incomplete")
    if policy.get("load_vlm_weights") and "model.safetensors" not in paths:
        index = paths.get("model.safetensors.index.json")
        if not index:
            raise ValueError("Local VLM weights are missing")
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards or not shards.issubset(paths):
            raise ValueError("Local VLM weight shards are incomplete")
    return paths


def check_execution(cfg, checkpoint=None):
    """Bind the actual synchronous executor to its finite, six-field package."""
    if cfg.get("return_to_initial_position") is not False:
        raise ValueError("Explicitly disable return_to_initial_position")
    duration = cfg.get("duration")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Execution requires a finite positive duration")
    if cfg.get("strategy", {}).get("type") != "base" or cfg.get("inference", {}).get("type") != "sync":
        raise ValueError("Only explicit base strategy and sync inference are supported")
    policy = cfg.get("policy", {})
    if policy.get("type") not in ("smolvla", "pi05", "groot"):
        raise ValueError("Use the pinned course LeRobot policy types")
    if policy.get("rtc_config") or policy.get("use_relative_actions") or policy.get("use_delta_joint_actions_aloha"):
        raise ValueError("This synchronous comparison has no RTC or relative-action adapter")
    inputs, outputs = policy.get("input_features", {}), policy.get("output_features", {})
    expected_inputs = {"observation.state": {"type": "STATE", "shape": [6]},
                       **{f"observation.images.{view}": {"type": "VISUAL", "shape": [3, 480, 640]} for view in ("top", "wrist")}}
    if inputs != expected_inputs or outputs != {"action": {"type": "ACTION", "shape": [6]}}:
        raise ValueError("Execution requires top/wrist 640x480 views and six state/action fields")
    if policy.get("action_feature_names", JOINTS) != JOINTS:
        raise ValueError("Execution six-joint field order differs from course recording")
    if cfg.get("task") not in ALL_TASK_INSTRUCTIONS:
        raise ValueError("Execution task must preserve one of the exact course protocol instructions")
    robot = cfg.get("robot", {})
    if robot.get("type") != "so101_follower" or robot.get("use_degrees") is not True:
        raise ValueError("Execution requires the explicit SO101 degree-based follower")
    cameras = robot.get("cameras", {})
    if set(cameras) != {"top", "wrist"}:
        raise ValueError("Execution requires the top/wrist camera mapping")
    devices = []
    for camera in cameras.values():
        if (camera.get("type"), camera.get("width"), camera.get("height"), camera.get("fps"), camera.get("fourcc")) != ("opencv", 640, 480, 30, "MJPG") or camera.get("rotation") not in (0, 90, 180, 270):
            raise ValueError("Execution camera parameters differ from the course recording convention")
        device = camera.get("index_or_path")
        if not isinstance(device, (str, int)) or isinstance(device, bool) or device == "":
            raise ValueError("Execution camera identity is missing")
        devices.append(str(Path(device).resolve()) if isinstance(device, str) and Path(device).exists() else str(device))
    if len(set(devices)) != 2:
        raise ValueError("Execution top/wrist point to the same camera")
    selected = policy.get("pretrained_path")
    if not isinstance(selected, str) or not selected or not Path(selected).is_dir():
        raise ValueError("Execution must select an actual local pretrained_path package")
    package = Path(selected).resolve()
    if checkpoint is not None and package != Path(checkpoint).resolve():
        raise ValueError("Execution pretrained_path differs from the frozen checkpoint package")
    files = inspect_package(package)
    saved = json.loads((package / "config.json").read_text(encoding="utf-8"))
    for key in ("type", "input_features", "output_features"):
        if saved.get(key) != policy.get(key):
            raise ValueError("Execution policy type/features differ from its selected package")
    return files


def freeze_plan(plan):
    if plan.get("schema_version") != 1 or plan.get("protocol") not in ("common48", "recovery60", "handover66", "snack_bar_v1", "dual_snack_sorting_v1"):
        raise ValueError("Use schema_version=1 and protocol common48, recovery60, handover66, snack_bar_v1 or dual_snack_sorting_v1")
    seconds = plan.get("max_duration_s")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Freeze a finite positive max_duration_s before evaluation")
    models = plan.get("models", [])
    names = [m.get("name") for m in models]
    if not names or any(not isinstance(n, str) or not n for n in names) or len(names) != len(set(names)):
        raise ValueError("Model names must be unique and nonempty")
    strict_protocols = ("handover66", "snack_bar_v1", "dual_snack_sorting_v1")
    if plan["protocol"] in strict_protocols and any(Path(name).name != name or name in {".", ".."} for name in names):
        raise ValueError(f"Use display names without path separators for {plan['protocol']} model IDs")
    if plan["protocol"] == "recovery60" and set(names) != {"C0", "C1"}:
        raise ValueError("Recovery evaluation requires C0 and C1")
    if not isinstance(plan.get("scene_protocol"), str) or not plan["scene_protocol"].strip():
        raise ValueError("Describe the frozen placements, receiving zone and stopping procedure")
    contracts, execution_configs = {}, {}
    for model_index, model in enumerate(models, 1):
        config = Path(model["execution_config"])
        cfg = json.loads(config.read_text(encoding="utf-8"))
        files = check_execution(cfg, model["checkpoint"])
        if plan["protocol"] in strict_protocols and any(
                camera.get("color_mode", "rgb") != "rgb" for camera in cfg["robot"]["cameras"].values()):
            raise ValueError(f"{plan['protocol']} requires RGB camera inputs")
        if cfg.get("duration") != seconds:
            raise ValueError(f"{model['name']}: execution duration differs from frozen protocol")
        active_tasks = (
            DUAL_SORTING_TASKS
            if plan["protocol"] == "dual_snack_sorting_v1"
            else SNACK_BAR_TASKS
            if plan["protocol"] == "snack_bar_v1"
            else TASKS
        )
        if len(set(active_tasks.values())) != len(active_tasks):
            raise ValueError(
                f"TASK_COLLAPSE: protocol {plan['protocol']} requires {len(active_tasks)} distinct task strings, "
                f"got {len(set(active_tasks.values()))}"
            )
        variants = {}
        for snack, task in active_tasks.items():
            effective = copy.deepcopy(cfg)
            effective["task"] = task
            relative = f"execution-configs/model-{model_index:03d}/{snack}.json"
            content = json.dumps(effective, ensure_ascii=False, indent=2) + "\n"
            variants[snack] = {"path": relative, "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(), "task": task}
            execution_configs[relative] = effective
        contracts[model["name"]] = {
            "execution_config_sha256": digest(config), "task_variants": variants,
            "package_files": files,
            "selected_package": str(Path(cfg["policy"]["pretrained_path"]).resolve()),
        }
        if plan["protocol"] in strict_protocols and cfg["policy"]["type"] == "smolvla":
            package = Path(model["checkpoint"]).resolve()
            assets = local_vlm_assets(package, cfg["policy"])
            contracts[model["name"]]["vlm_files"] = {name: digest(path) for name, path in sorted(assets.items())}
    conditions = []
    if plan["protocol"] == "dual_snack_sorting_v1":
        # 60 trials/model: 24 Serve (8x3) + 24 Sort (8x3) + 12 cross-bench continuity (2x3 Serve + 2x3 Sort)
        for snack in ("serve_mahua", "serve_nangua", "serve_guoren"):
            conditions.extend([("serve_normal", snack, DUAL_SORTING_TASKS[snack])] * 8)
        for snack in ("sort_mahua", "sort_nangua", "sort_guoren"):
            conditions.extend([("sort_normal", snack, DUAL_SORTING_TASKS[snack])] * 8)
        for snack in ("serve_mahua", "serve_nangua", "serve_guoren"):
            conditions.extend([("cross_bench_serve", snack, DUAL_SORTING_TASKS[snack])] * 2)
        for snack in ("sort_mahua", "sort_nangua", "sort_guoren"):
            conditions.extend([("cross_bench_sort", snack, DUAL_SORTING_TASKS[snack])] * 2)
    elif plan["protocol"] == "snack_bar_v1":
        for snack, task in SNACK_BAR_TASKS.items():
            conditions.extend([("normal", snack, task)] * 12)
        for condition in ("non_empty_tin_followup", "crowded_neighbor"):
            for snack, task in SNACK_BAR_TASKS.items():
                conditions.extend([(condition, snack, task)] * 2)
    else:
        for snack, task in TASKS.items():
            conditions.extend([("normal", snack, task)] * 12)
        for condition in ("no_hand", "withdraw_before_grasp"):
            for snack, task in TASKS.items():
                conditions.extend([(condition, snack, task)] * 2)
        if plan["protocol"] == "recovery60":
            for condition in ("withdraw_after_lift", "withdraw_during_transport"):
                for snack, task in TASKS.items():
                    conditions.extend([(condition, snack, task)] * 2)
        if plan["protocol"] == "handover66":
            conditions = handover_conditions()
    rows = []
    # Alternate models within each matched scene; no outcome-based reordering.
    occurrence = Counter()
    for index, (condition, snack, task) in enumerate(conditions):
        scene = {}
        if plan["protocol"] == "handover66":
            repetition = occurrence[condition, snack]
            occurrence[condition, snack] += 1
            scene = evaluation_scene(condition, snack, repetition, index + 1)
        order = models[index % len(models):] + models[:index % len(models)]
        for model in order:
            row = dict.fromkeys(fields_for(plan["protocol"]), "")
            row.update(trial_id=f"{model['name']}-{index + 1:03d}", model=model["name"],
                       condition=condition, snack=snack, task=task, **scene)
            rows.append(row)
    frozen = {"schema_version": 1, "plan": plan, "model_contracts": contracts,
              "trials_per_model": len(conditions), "total_planned_trials": len(rows),
              "outcomes": "unmeasured", "hardware_executed": False,
              "execution_configs": execution_configs}
    if plan["protocol"] == "handover66":
        frozen["protocol_sha256"] = digest(PROTOCOL_PATH)
        frozen["plan_sha256"] = hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    elif plan["protocol"] == "snack_bar_v1":
        snack_bar_spec = Path(__file__).resolve().parents[1] / "collection/snack-bar-protocol-v1.json"
        frozen["protocol_sha256"] = digest(snack_bar_spec)
        frozen["plan_sha256"] = hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    elif plan["protocol"] == "dual_snack_sorting_v1":
        dual_spec = Path(__file__).resolve().parents[1] / "collection/dual-snack-sorting-protocol-v1.json"
        frozen["protocol_sha256"] = digest(dual_spec)
        frozen["plan_sha256"] = hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    return frozen, rows


def summarize(frozen, rows, *, verified_plan=None):
    """Require all frozen identities; exclude only explicitly unstarted rows."""
    current, expected = verified_plan or freeze_plan(frozen["plan"])
    protocol = frozen["plan"]["protocol"]
    metrics = (*METRICS, *BRANCH_METRICS) if protocol == "handover66" else METRICS
    if protocol in ("handover66", "snack_bar_v1", "dual_snack_sorting_v1") and any(frozen.get(k) != current[k] for k in ("plan_sha256", "protocol_sha256", "model_contracts", "execution_configs")):
        raise ValueError(f"Frozen {protocol} evaluation protocol was changed")
    expected_by_id = {r["trial_id"]: r for r in expected}
    if len(rows) != len(expected) or {r["trial_id"] for r in rows} != set(expected_by_id):
        raise ValueError("Keep every planned row once; do not delete failures or unstarted trials")
    groups = {}
    seen = set()
    for row in rows:
        identity = row["trial_id"]
        if identity in seen:
            raise ValueError("Duplicate trial identity")
        seen.add(identity)
        fixed_fields = ("model", "condition", "snack", "task")
        if protocol == "handover66":
            fixed_fields += SCENE_FIELDS
        if any(row[k] != expected_by_id[identity][k] for k in fixed_fields):
            raise ValueError("Trial condition or task differs from frozen plan")
        if row["started"] not in ("", "yes", "no"):
            raise ValueError("started must be yes, no, or empty")
        group = groups.setdefault((row["model"], row["condition"]), Counter(planned=0, started=0, unmeasured=0))
        group["planned"] += 1
        if row["started"] != "yes":
            if any(row.get(m) for m in metrics):
                raise ValueError("Unstarted rows cannot contain measured outcomes")
            continue
        group["started"] += 1
        for metric in metrics:
            value = row.get(metric, "")
            if value not in ("", "yes", "no", "unknown"):
                raise ValueError(f"{metric}: expected yes/no/unknown or empty")
            group[f"{metric}_{value or 'unmeasured'}"] += 1
        if any(row[m] == "" for m in METRICS):
            group["unmeasured"] += 1
        if row["full_success"] == "yes" and (row["returned_rest"] != "yes" or row["intervention"] != "no" or row["timeout"] != "no"):
            raise ValueError("Full success requires learned Rest return without intervention or timeout")
        if row["condition"] == "normal" and row["full_success"] == "yes" and row["correct_delivery"] != "yes":
            raise ValueError("Normal full success requires correct delivery")
        if protocol == "handover66" and row["full_success"] == "yes":
            validate_handover_success(row)
        if protocol != "handover66" and row["condition"] != "normal" and row["full_success"] == "yes" and row["boundary_pass"] != "yes":
            raise ValueError("A boundary full success requires the condition-specific waiting/cancellation/recovery endpoint")
        if row["duration_s"]:
            seconds = float(row["duration_s"])
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError("Invalid measured duration")
    return {"groups": [{"model": m, "condition": c, **dict(counts)} for (m, c), counts in groups.items()],
            "denominator": "all started trials, including unknown outcomes and interventions"}


def account_for_launches(directory, rows):
    """Every reserved physical attempt must be acknowledged before summarizing a run."""
    for row in rows:
        launch = directory / "trial-runs" / (row["trial_id"] + ".launch.json")
        if not launch.is_file():
            continue
        if row["started"] != "yes" and not (row["started"] == "no" and row["stop_reason"].strip()):
            raise ValueError("Mark every launched trial as physically started or document why no physical start occurred")


def chunk_variants(config_path, lengths):
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    check_execution(cfg)
    policy = cfg.get("policy", {})
    if policy.get("type") not in ("smolvla", "pi05"):
        raise ValueError("Only pinned SmolVLA/pi05 synchronous n_action_steps is supported")
    chunk = policy.get("chunk_size")
    if type(chunk) is not int or chunk < 1:
        raise ValueError("Freeze the actual positive policy.chunk_size")
    duration = cfg.get("duration")
    if cfg.get("return_to_initial_position") is not False or isinstance(duration, bool) or not isinstance(duration, (float, int)) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Disable automatic return and set finite execution duration")
    if not lengths or len(lengths) != len(set(lengths)) or any(type(n) is not int or not 1 <= n <= chunk for n in lengths):
        raise ValueError("Provide distinct n_action_steps between 1 and the actual chunk_size")
    result = {}
    for n in lengths:
        current = copy.deepcopy(cfg)
        current["policy"]["n_action_steps"] = n
        result[f"n-action-steps-{n}.json"] = current
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", type=Path)
    mode.add_argument("--execution-config", type=Path)
    parser.add_argument("--n-action-steps", type=int, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--summarize", type=Path, help="CSV using the frozen plan's complete trial identities")
    args = parser.parse_args()
    if args.execution_config:
        if args.summarize:
            parser.error("--summarize requires --plan")
        files = chunk_variants(args.execution_config, args.n_action_steps)
        result = {"source_sha256": digest(args.execution_config), "files": files,
                  "method": "synchronous replanning; no RTC, cancellation, or control handover implementation"}
    else:
        document = json.loads(args.plan.read_text(encoding="utf-8"))
        stored = document if "model_contracts" in document else None
        result, rows = freeze_plan(document["plan"] if stored else document)
        files = {} if args.summarize else result["execution_configs"]
        if args.summarize:
            if stored is None or stored["model_contracts"] != result["model_contracts"]:
                raise ValueError("Summarize against the saved frozen-plan.json; package/config hashes must still match")
            with args.summarize.open(newline="", encoding="utf-8") as stream:
                measurements = list(csv.DictReader(stream))
            if stored["plan"]["protocol"] in ("handover66", "snack_bar_v1", "dual_snack_sorting_v1"):
                account_for_launches(args.plan.parent, measurements)
            result["summary"] = summarize(stored, measurements, verified_plan=(result, rows))
    if args.check_only:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if not args.output or args.output.exists():
        parser.error("Provide a new --output directory; existing evidence is never overwritten")
    args.output.mkdir(parents=True)
    (args.output / "frozen-plan.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, value in files.items():
        (args.output / name).parent.mkdir(parents=True, exist_ok=True)
        (args.output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.plan and not args.summarize:
        with (args.output / "trials.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields_for(result["plan"]["protocol"]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({"output": str(args.output), "hardware_executed": False}))


if __name__ == "__main__":
    main()
