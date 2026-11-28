"""Record or review an EP17 batch using the original recording JSON as its identity."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

if __package__:
    from .record_config import load_recording_batch, validate_recording_config
else:
    from record_config import load_recording_batch, validate_recording_config

REPOSITORY = Path(__file__).resolve().parents[2]
RECORDER = "lerobot.scripts.lerobot_record"
VIEWER = "lerobot.scripts.lerobot_dataset_viz"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("record", help="Preflight then start the official recorder")
    record.add_argument("--resume", action="store_true", help="Append to this existing batch")
    record.add_argument("--episodes", type=int, help="New episodes to collect in this invocation")
    view = commands.add_parser("view", help="Open synchronized recorded observations in Rerun")
    view.add_argument("--episode", type=int, required=True, help="Zero-based saved episode index")
    view.add_argument("--output-dir", type=Path, help="A new directory for this .rrd")
    view.add_argument("--save-only", action="store_true", help="Export .rrd without opening the viewer")
    for command in (record, view):
        command.add_argument("--config", type=Path, required=True, help="The batch's saved recording JSON")
        command.add_argument("--check-only", action="store_true", help="Check without writing or starting devices")
    return parser.parse_args(argv)


def run(args):
    if version("lerobot") != "0.6.1":
        raise ValueError("Use the course recording environment with LeRobot 0.6.1")
    config_path = args.config.resolve(strict=True)
    config = load_recording_batch(config_path)
    dataset = config["dataset"]
    root = Path(dataset["root"])
    repo_id = dataset["repo_id"]
    if dataset.get("no_stamp") is not True or config["robot"].get("use_degrees") is not True:
        raise ValueError("EP17 batches require no_stamp=true and degree-based joint positions")
    review = args.command == "view"
    existing = review or args.resume
    validate_recording_config(config, resume=existing)
    saved = 0
    if existing:
        saved = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))["total_episodes"]
        if type(saved) is not int or saved < 0:
            raise ValueError("Invalid total_episodes in local batch metadata")
    plan = {"mode": "view" if review else ("resume" if args.resume else "new"),
            "config": str(config_path), "repo_id": repo_id, "root": str(root),
            "task": dataset["single_task"], "saved_episodes": saved}

    if review:
        if not 0 <= args.episode < saved:
            raise ValueError(f"Saved episode index must be in 0..{saved - 1} for this batch")
        plan["episode"] = args.episode
        if args.output_dir and args.output_dir.exists():
            raise ValueError("Use a new output directory to preserve existing review files")
    else:
        count = args.episodes if args.episodes is not None else dataset.get("num_episodes")
        if type(count) is not int or count < 1:
            raise ValueError("Number of episodes to record in this invocation must be positive")
        plan.update(episodes_to_record=count, first_new_index=saved, last_new_index=saved+count-1)
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if args.check_only:
        return 0
    if not review:
        # Replace the wrapper on POSIX so Ctrl-C and the official recorder cleanup share one PID.
        command = [sys.executable, "-m", RECORDER, f"--config_path={config_path}",
                   f"--resume={str(args.resume).lower()}", f"--dataset.num_episodes={count}"]
        if os.name == "posix":
            os.chdir(REPOSITORY)
            return os.execv(sys.executable, command)
        return subprocess.run(command, cwd=REPOSITORY).returncode

    if args.output_dir:
        directory = args.output_dir.resolve()
        directory.mkdir(parents=True, exist_ok=False)
    else:
        base = REPOSITORY / "datasets/review/handover-v2" / config_path.stem
        base.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix=f"episode-{args.episode}-", dir=base))
    view_args = [sys.executable, "-m", VIEWER, "--repo-id", repo_id, "--root", str(root),
                 "--episode-index", str(args.episode), "--num-workers", "0",
                 "--save", "1", "--output-dir", str(directory)]
    offline = dict(os.environ, HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1")
    subprocess.run(view_args, cwd=REPOSITORY, env=offline, check=True)
    recording = directory / f"{repo_id.replace('/', '_')}_episode_{args.episode}.rrd"
    if not recording.is_file() or not recording.stat().st_size:
        raise ValueError("The official dataset viewer did not produce the episode recording")
    print(recording, flush=True)
    if args.save_only:
        return 0
    return subprocess.run([sys.executable, "-m", "rerun", str(recording)], cwd=REPOSITORY).returncode


def main(argv=None):
    try:
        return run(parse_args(argv))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"EP17: {exc}", file=sys.stderr)
        return exc.returncode if isinstance(exc, subprocess.CalledProcessError) else 1


if __name__ == "__main__":
    sys.exit(main())
