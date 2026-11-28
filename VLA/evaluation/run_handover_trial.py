"""Operator entry point: run one actual LeRobot handover66 trial, retain its launch receipt."""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from . import prepare_evaluation as evaluation
else:
    import prepare_evaluation as evaluation


def trial_config(frozen, trial_id, run_directory):
    if frozen["plan"]["protocol"] != "handover66" or frozen["protocol_sha256"] != evaluation.digest(evaluation.PROTOCOL_PATH):
        raise ValueError("Use the frozen handover66 protocol")
    model, separator, sequence = trial_id.rpartition("-")
    if not model or Path(model).name != model or not separator or not re.fullmatch(r"[0-9]{3}", sequence) or not 1 <= int(sequence) <= 66:
        raise ValueError("Choose a trial_id from the frozen table")
    condition, snack, task = evaluation.handover_conditions()[int(sequence)-1]
    contract = frozen["model_contracts"][model]
    variant = contract["task_variants"][snack]
    path = (run_directory / variant["path"]).resolve(strict=True)
    fingerprint = evaluation.digest(path)
    if not path.is_relative_to(run_directory.resolve()) or fingerprint != variant["sha256"]:
        raise ValueError("Frozen per-task execution config was modified")
    cfg = json.loads(path.read_text())
    if cfg != frozen["execution_configs"][variant["path"]] or cfg["task"] != task:
        raise ValueError("Trial task differs from the frozen execution config")
    return path, cfg, dict(trial_id=trial_id, model=model, condition=condition, snack=snack,
                           checkpoint_sha256=contract["package_files"]["model.safetensors"],
                           execution_config_sha256=fingerprint)


def smolvla_execution(cfg):
    policy_device = cfg.get("device")
    if not isinstance(policy_device, str) or not policy_device or cfg["policy"].get("device") != policy_device:
        raise ValueError("Set the same explicit device on the frozen executor and SmolVLA policy")
    if type(cfg["policy"].get("use_amp")) is not bool:
        raise ValueError("Freeze the actual SmolVLA use_amp flag")
    return {"policy_device":policy_device, "use_amp":cfg["policy"]["use_amp"], "robot_type":"so_follower"}


def reserve(plan_path, trial_id, *, native=False):
    frozen = json.loads(plan_path.read_text())
    directory = plan_path.parent
    path, cfg, receipt = trial_config(frozen, trial_id, directory)
    contract = frozen["model_contracts"][receipt["model"]]
    checkpoint = Path(contract["selected_package"])
    if evaluation.check_execution(cfg, checkpoint) != contract["package_files"]:
        raise ValueError("The checkpoint differs from its frozen bytes")
    if cfg["policy"]["type"] == "smolvla":
        from importlib.metadata import version
        from lerobot.robots.so_follower.so_follower import SOFollower
        from lerobot.utils.device_utils import is_torch_device_available
        execution = smolvla_execution(cfg)
        if version("lerobot") != "0.6.1" or SOFollower.name != execution["robot_type"]:
            raise ValueError("Use the course LeRobot 0.6.1 SOFollower runtime")
        if not is_torch_device_available(execution["policy_device"]):
            raise ValueError("Evaluated execution device unavailable; refusing an automatic fallback")
        receipt.update(execution)
        assets = evaluation.local_vlm_assets(checkpoint, cfg["policy"])
        if {name:evaluation.digest(file) for name,file in assets.items()} != contract["vlm_files"]:
            raise ValueError("Auxiliary VLM differs from the frozen bytes")
    receipt["evaluation_plan_sha256"] = evaluation.digest(plan_path)
    receipt["launcher"] = "lerobot.scripts.lerobot_rollout"
    if native:
        receipt["mode"] = "native-cli"
    receipt["invoked_at"] = datetime.now(timezone.utc).isoformat()
    records = directory / "trial-runs"
    records.mkdir(exist_ok=True)
    # Reserve the immutable trial name before hardware startup, including on simultaneous invocations.
    prefix = records / (trial_id + ".launch.json")
    with prefix.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2)
    if native:
        # Unique argv for each trial, even when multiple trials request the same snack.
        native_path = records / (trial_id + ".config.json")
        with native_path.open("xb") as stream:
            stream.write(path.read_bytes())
        path = native_path.resolve()
    return path, receipt, prefix


def run(plan_path, trial_id):
    path, receipt, prefix = reserve(plan_path, trial_id)
    records = prefix.parent
    error = None
    interrupted = False
    try:
        process = subprocess.Popen([sys.executable, "-m", receipt["launcher"], "--config_path", str(path)])
    except OSError as exc:
        error = exc
        code = None
    else:
        while True:
            try:
                code = process.wait()
                break
            except KeyboardInterrupt:
                # The foreground terminal already signals the child. Wait for robot cleanup.
                interrupted = True
    receipt.update(ended_at=datetime.now(timezone.utc).isoformat(), returncode=code,
                   interrupted=interrupted, launch_sha256=evaluation.digest(prefix))
    if error is not None:
        receipt["launch_error"] = type(error).__name__
    with (records / (trial_id + ".json")).open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2)
    if error is not None:
        raise error
    return code


def native_outcome(text, config_path, receipt, exit_code, ended_at=None):
    """Bind shell-traced native argv and official run markers to the reserved trial."""
    commands = []
    for line in text.splitlines():
        if not re.match(r"^\++ ", line):
            continue
        argv = shlex.split(line.lstrip("+ "))
        if not argv:
            continue
        if Path(argv[0]).name == "lerobot-rollout":
            commands.append(argv[1:])
        elif len(argv) >= 3 and argv[1:3] == ["-m", "lerobot.scripts.lerobot_rollout"]:
            commands.append(argv[3:])
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    allowed = [config_args + task_args for config_args in
               (["--config_path="+str(config_path)], ["--config_path",str(config_path)])
               for task_args in ([], ["--task="+cfg["task"]], ["--task",cfg["task"]])]
    if len(commands) != 1 or commands[0] not in allowed:
        raise ValueError("Need exactly one traced native rollout command for the assigned absolute config, without overrides")
    timestamps = re.findall(r"(?m)^(?:INFO|WARNING|ERROR) (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) ", text)
    if timestamps:
        # Native output uses local wall time with whole-second precision.
        start = int(datetime.fromisoformat(receipt["invoked_at"]).timestamp())
        times = [int(datetime.strptime(t,"%Y-%m-%d %H:%M:%S").timestamp()) for t in timestamps]
        end = datetime.fromisoformat(ended_at).timestamp() if ended_at else datetime.now().timestamp()
        if min(times) < start or max(times) > end:
            raise ValueError("Native rollout log is outside this trial's reserved time interval")
    logged = re.findall(r"(?m)^INFO \d{4}-\d\d-\d\d \d\d:\d\d:\d\d\s+\S*rollout\.py:\d+\s+([^\n]+)", text)
    started = "Rollout setup complete, starting rollout..." in logged
    if started:
        from lerobot.robots import RobotConfig, so_follower
        # 0.6.1 registers SO-100 and SO-101 under the same class. Its printed
        # cfg.robot.type is the registry's first name, even for --robot.type=so101_follower.
        cls = RobotConfig.get_choice_class(cfg["robot"]["type"])
        robot = re.escape(RobotConfig.get_choice_name(cls))
        rate = f'{cfg["fps"]:.0f}'
        durations = [duration for line in logged for duration in
                     re.findall(rf"^Robot: {robot} \| FPS: {rate} \| Duration: ([0-9.]+)s$",line)]
        if (f'Rollout strategy: {cfg["strategy"]["type"]}' not in logged or len(durations) != 1
                or float(durations[0]) != cfg["duration"]):
            raise ValueError("Native rollout robot, frame rate, strategy or duration differs from the reserved configuration")
    interrupted = "Interrupted by user" in text or exit_code in (130,143)
    if exit_code == 0 and not interrupted and (not started or "Rollout finished" not in logged):
        raise ValueError("Clean exit requires the native rollout completion log")
    return {"native_started": started,"interrupted": interrupted}


def finish_native(plan_path, trial_id, log, exit_code):
    if not 0 <= exit_code <= 255:
        raise ValueError("Use the captured shell exit status")
    frozen = json.loads(plan_path.read_text())
    _, _, expected = trial_config(frozen, trial_id, plan_path.parent)
    records = plan_path.parent / "trial-runs"
    prefix = records / (trial_id+".launch.json")
    receipt = json.loads(prefix.read_text())
    config_path = (records / (trial_id+".config.json")).resolve(strict=True)
    if (receipt.get("mode") != "native-cli" or receipt["evaluation_plan_sha256"] != evaluation.digest(plan_path)
            or any(receipt.get(k) != v for k,v in expected.items())
            or evaluation.digest(config_path) != receipt["execution_config_sha256"]):
        raise ValueError("Native trial reservation or configuration changed")
    payload = log.read_bytes()
    outcome = native_outcome(payload.decode("utf-8-sig"), config_path, receipt, exit_code)
    kept = records / (trial_id+".terminal.log")
    file = records / (trial_id+".json")
    if file.exists():
        raise ValueError("This trial already has a terminal outcome")
    if not kept.exists():
        with kept.open("xb") as stream:
            stream.write(payload)
    if kept.read_bytes() != payload:
        raise ValueError("This trial already has a different terminal log")
    receipt.update(outcome, ended_at=datetime.now(timezone.utc).isoformat(),returncode=exit_code,
                   launch_sha256=evaluation.digest(prefix),terminal_sha256=evaluation.digest(kept))
    with file.open("x", encoding="utf-8") as stream:
        json.dump(receipt,stream,indent=2,ensure_ascii=False)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-plan", type=Path, required=True)
    parser.add_argument("--trial-id", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--begin-native", action="store_true")
    mode.add_argument("--finish-native", type=Path, metavar="TERMINAL_LOG")
    parser.add_argument("--exit-code", type=int)
    args = parser.parse_args()
    if args.finish_native:
        if args.exit_code is None:
            parser.error("--finish-native requires --exit-code")
        print(json.dumps(finish_native(args.frozen_plan,args.trial_id,args.finish_native,args.exit_code),ensure_ascii=False))
        return 0
    if args.begin_native:
        print(reserve(args.frozen_plan,args.trial_id,native=True)[0])
        return 0
    return run(args.frozen_plan, args.trial_id)


if __name__ == "__main__":
    sys.exit(main())
