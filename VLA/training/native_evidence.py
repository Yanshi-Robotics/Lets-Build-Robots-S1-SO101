"""Bind a native LeRobot training run to its reviewed EP17 data and checkpoint."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import time
from pathlib import Path

if __package__:
    from .preparation_common import (
        file_sha256,
        handover_training_identity,
        read_json,
        resolve_provenance_parent,
        write_new_json,
    )
else:
    from preparation_common import (
        file_sha256,
        handover_training_identity,
        read_json,
        resolve_provenance_parent,
        write_new_json,
    )


def resolved(value, cwd):
    return (cwd / value).resolve()


def configuration(cfg, cwd):
    """Fields that determine the course run; the trainer fills in optimizer defaults."""
    policy = dict(cfg["policy"])
    for key in ("pretrained_path", "base_model_path", "vlm_model_name"):
        if policy.get(key):
            policy[key] = str(resolved(policy[key], cwd))
    if cfg["dataset"].get("episodes") is not None:
        raise ValueError("Use every member of the reviewed training partition")
    return {
        "repo_id": cfg["dataset"]["repo_id"], "root": str(resolved(cfg["dataset"]["root"], cwd)),
        "output": str(resolved(cfg["output_dir"], cwd)), "policy": policy,
        **{key: cfg[key] for key in ("steps", "seed", "batch_size", "save_freq")},
    }


def _checkpoint_weight_evidence(package: Path) -> tuple[list[Path], str]:
    """Return all weight files and a content digest for single or sharded safetensors checkpoints."""
    single = package / "model.safetensors"
    if single.is_file():
        return [single], file_sha256(single)
    index = package / "model.safetensors.index.json"
    if index.is_file():
        weight_map = read_json(index).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Missing, empty or pre-existing native checkpoint evidence")
        shard_names = sorted({str(name) for name in weight_map.values()})
        shards: list[Path] = []
        stamps: list[list[str]] = [[index.name, file_sha256(index)]]
        for name in shard_names:
            rel = Path(name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError("Missing, empty or pre-existing native checkpoint evidence")
            shard_path = package / rel
            if (
                not shard_path.is_file()
                or not shard_path.resolve().is_relative_to(package.resolve())
                or shard_path.stat().st_size == 0
            ):
                raise ValueError("Missing, empty or pre-existing native checkpoint evidence")
            shards.append(shard_path)
            stamps.append([rel.as_posix(), file_sha256(shard_path)])
        digest = hashlib.sha256(json.dumps(stamps, ensure_ascii=False).encode("utf-8")).hexdigest()
        return [index, *shards], digest
    raise ValueError("Missing, empty or pre-existing native checkpoint evidence")


def begin(config, receipt):
    cwd = Path.cwd()
    data = read_json(config)
    settings = configuration(data, cwd)
    output, root = Path(settings["output"]), Path(settings["root"])
    if data.get("resume") or output.exists() or Path(str(output) + ".log").exists():
        raise ValueError("Register a fresh formal run before starting the trainer")
    prov_parent, _, _ = resolve_provenance_parent(root)
    manifest = read_json(prov_parent / "source-manifest.json")
    identities = {manifest[key] for key in ("train_repo_id", "training_repo_id") if key in manifest}
    if settings["repo_id"] not in identities:
        raise ValueError("The dataset ID must match the selected export")
    evidence = {"schema": 1, "cwd": str(cwd), "config": str(config.resolve()),
                "config_sha256": file_sha256(config), "configuration": settings,
                "trainingData": handover_training_identity(root), "registered_ns": time.time_ns()}
    write_new_json(receipt, evidence)


LOG_HEADER = re.compile(r"^[^{}'\n]*?(\{'batch_size':)", re.M)


def logged_configurations(log):
    # LeRobot 0.6.1 logs pformat(cfg.to_dict()) with the batch_size field first.
    lines = log.splitlines()
    for index, line in enumerate(lines):
        match = LOG_HEADER.match(line)
        if match is None:
            continue
        start = match.start(1)
        end = index
        while end < len(lines) and not lines[end].rstrip().endswith("}"):
            end += 1
        # Nested dictionaries can also end a line. Extend until a whole dict parses.
        for last in range(end, min(len(lines), index + 3000)):
            if not lines[last].rstrip().endswith("}"):
                continue
            try:
                literal = "\n".join([line[start:], *lines[index+1:last+1]])
                # draccus leaves string enums in to_dict(); pprint emits their repr.
                literal = re.sub(r"<(?:NormalizationMode|FeatureType)\.[A-Z_]+: ('[A-Z_]+')>", r"\1", literal)
                yield ast.literal_eval(literal)
                break
            except (ValueError, SyntaxError):
                continue
        else:
            raise ValueError("Incomplete resolved configuration in the LeRobot log")


def checkpoint_evidence(package, train_root, receipt, log, length):
    package, root = package.resolve(), train_root.resolve()
    started = read_json(receipt)
    cfg = started["configuration"]
    output, cwd = Path(cfg["output"]), Path(started["cwd"])
    if (started.get("schema") != 1 or root != Path(cfg["root"]) or package.name != "pretrained_model"
            or package.parent.parent != output / "checkpoints" or log.resolve() != Path(str(output) + ".log")):
        raise ValueError("Checkpoint, log, and registration must belong to the same native training run")
    if file_sha256(started["config"]) != started["config_sha256"]:
        raise ValueError("The registered configuration was changed")
    identity = handover_training_identity(root)
    if identity != started["trainingData"]:
        raise ValueError("Training data changed after registration")
    saved = package / "train_config.json"
    def matches(data, prior_steps):
        actual = configuration(data, cwd)
        if data.get("resume"):
            path = Path(actual["policy"]["pretrained_path"]).resolve()
            if path.name != "pretrained_model" or path.parent.parent != output / "checkpoints":
                return False
            if read_json(path.parent / "training_state/training_step.json")["step"] not in prior_steps:
                return False
            actual["policy"]["pretrained_path"] = cfg["policy"].get("pretrained_path")
        return actual == cfg

    state = package.parent / "training_state"
    step = read_json(state / "training_step.json")["step"]
    if type(step) is not int or not 0 < step <= cfg["steps"]:
        raise ValueError("Invalid native training checkpoint step")
    with log.open("rb") as stream:
        recorded = stream.read(length)
    if len(recorded) != length:
        raise ValueError("Native training log was truncated")
    text = recorded.decode("utf-8")
    starts = [m.start() for m in LOG_HEADER.finditer(text)] + [len(text)]
    sections = (text[left:right] for left, right in zip(starts, starts[1:]))
    prior_steps = set()
    started_training = False
    for section in sections:
        for logged in logged_configurations(section):
            if not matches(logged, prior_steps) or not started_training and logged.get("resume"):
                raise ValueError("Native trainer did not log the registered configuration")
            started_training = True
        if started_training:
            prior_steps.update(int(v) for v in re.findall(r"\bCheckpoint policy after step (\d+)\s*$", section, re.M))
    if not started_training or step not in prior_steps or not matches(read_json(saved), prior_steps):
        raise ValueError("Missing matching native configuration or checkpoint save")
    weight_files, weight_digest = _checkpoint_weight_evidence(package)
    state_files = [
        state / "training_step.json",
        state / "optimizer_state.safetensors",
        state / "optimizer_param_groups.json",
        state / "rng_state.safetensors",
    ]
    files = [saved, *weight_files, *state_files]
    if any(not path.is_file() or path.stat().st_size == 0 or path.stat().st_mtime_ns < started["registered_ns"] for path in files):
        raise ValueError("Missing, empty or pre-existing native checkpoint evidence")
    return identity | {"checkpoint_sha256": weight_digest, "train_config_sha256": file_sha256(saved),
                       "checkpoint_step": step, "training_updates": step,
                       "log_sha256": hashlib.sha256(recorded).hexdigest(), "state_hashes": {p.name: file_sha256(p) for p in state_files}}


def finish(package, receipt, log):
    start = read_json(receipt)
    root = Path(start["configuration"]["root"])
    length = log.stat().st_size
    evidence = checkpoint_evidence(package, root, receipt, log, length)
    record = {"schema": 1, "receipt": str(receipt.resolve()), "receipt_sha256": file_sha256(receipt),
              "log": str(log.resolve()), "log_bytes": length, "evidence": evidence}
    write_new_json(package.resolve().parent / "native-training-receipt.json", record)


def verify_native_checkpoint(package, train_root):
    record = read_json(package.resolve().parent / "native-training-receipt.json")
    receipt, log = Path(record["receipt"]), Path(record["log"])
    if record.get("schema") != 1 or file_sha256(receipt) != record["receipt_sha256"]:
        raise ValueError("Native training receipt or log changed after checkpoint review")
    actual = checkpoint_evidence(package, train_root, receipt, log, record["log_bytes"])
    if actual != record["evidence"]:
        raise ValueError("Native checkpoint bytes differ from the registered evidence")
    return actual


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(required=True, dest="action")
    start = sub.add_parser("begin")
    start.add_argument("--config", type=Path, required=True)
    end = sub.add_parser("finish")
    end.add_argument("--checkpoint", type=Path, required=True)
    end.add_argument("--log", type=Path, required=True)
    for parser in (start, end):
        parser.add_argument("--receipt", type=Path, required=True)
    args = cli.parse_args()
    if args.action == "begin":
        begin(args.config, args.receipt)
    else:
        finish(args.checkpoint, args.receipt, args.log)


if __name__ == "__main__":
    main()
