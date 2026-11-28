"""EP23: a new supervised run from C0, using LeRobot 0.6.1's trainer.

This wrapper does not resume optimizer state, change installed packages, or run a
robot. Run --inspect-only before explicitly starting a training job.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
import tempfile

PINNED_VERSION = "0.6.1"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def checkpoint_inventory(root: Path) -> dict:
    root = root.resolve(strict=True)
    config = read_json(root / "config.json")
    if config.get("type") != "smolvla":
        raise ValueError("EP23 requires a SmolVLA checkpoint")
    files = {root / "config.json", root / "model.safetensors"}
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        path = root / name
        processor = read_json(path)
        files.add(path)
        expected = "normalizer_processor" if name == "policy_preprocessor.json" else "unnormalizer_processor"
        matching = [step for step in processor.get("steps", []) if step.get("registry_name") == expected]
        if len(matching) != 1 or not matching[0].get("state_file"):
            raise ValueError(f"EP23 requires the saved {expected} and its statistics state")
        for step in processor.get("steps", []):
            if step.get("state_file"):
                state = (root / step["state_file"]).resolve()
                if not state.is_relative_to(root):
                    raise ValueError("Processor state path escapes the checkpoint")
                files.add(state)
    result = {}
    for path in sorted(files):
        if not path.is_file():
            raise ValueError(f"Checkpoint package is incomplete: {path.name}")
        digest = sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        result[str(path.relative_to(root))] = digest.hexdigest()
    return {"path": str(root), "files": result, "policyType": "smolvla"}


def prepare_run(config: dict, checkpoint: Path) -> dict:
    cfg = deepcopy(config)
    if cfg.get("resume", False):
        raise ValueError("Continued fine-tuning starts a new run; resume must be false")
    if (cfg.get("job") or {}).get("target", "local") not in (None, "local"):
        raise ValueError("This entry point only runs in the explicitly selected local process")
    if (cfg.get("policy") or {}).get("type", "smolvla") != "smolvla":
        raise ValueError("Policy type must be smolvla")
    if not cfg.get("output_dir"):
        raise ValueError("A separate C1 output_dir is required")
    output = Path(cfg["output_dir"]).resolve()
    source = checkpoint.resolve()
    if output.exists() or output == source or output.is_relative_to(source):
        raise ValueError("C1 output must be a new directory outside C0")
    if not cfg.get("dataset", {}).get("repo_id"):
        raise ValueError("Specify the exported, merged training dataset")
    if cfg.get("dataset", {}).get("episodes") is not None:
        raise ValueError("Export the training subset first; do not filter episodes here")
    cfg["resume"] = False
    cfg["output_dir"] = str(output)
    cfg["wandb"] = {**(cfg.get("wandb") or {}), "enable": False}
    cfg["policy"] = {**(cfg.get("policy") or {}), "push_to_hub": False}
    cfg["eval_freq"] = 0  # this course evaluates new robot trials separately
    return cfg


def processor_arguments(kwargs: dict, stats_source: str) -> dict:
    if stats_source not in ("checkpoint", "dataset"):
        raise ValueError("Statistics source must be checkpoint or dataset")
    result = deepcopy(kwargs)
    if stats_source == "checkpoint":
        result.pop("dataset_stats", None)
        for key in ("preprocessor_overrides", "postprocessor_overrides"):
            for override in result.get(key, {}).values():
                if isinstance(override, dict):
                    override.pop("stats", None)
    return result


@contextmanager
def preserve_processor_statistics(trainer, checkpoint: Path, stats_source: str):
    """Replace only this process's imported factory reference; always restore it."""
    original = trainer.make_pre_post_processors
    def make_processors(*args, **kwargs):
        loaded = kwargs.get("pretrained_path")
        if loaded is None or Path(loaded).resolve() != checkpoint.resolve():
            raise ValueError("Trainer did not load the selected C0 processor package")
        return original(*args, **processor_arguments(kwargs, stats_source))
    trainer.make_pre_post_processors = make_processors
    try:
        yield
    finally:
        trainer.make_pre_post_processors = original


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stats-source", choices=("checkpoint", "dataset"), default="checkpoint")
    parser.add_argument("--episode-map", type=Path, required=True)
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args(argv)
    inventory = checkpoint_inventory(args.checkpoint)
    cfg = prepare_run(read_json(args.config), args.checkpoint)
    mapping = read_json(args.episode_map)["episodeMap"]
    train_map = [row for row in mapping if row["split"] == "train"]
    if len(train_map) != 156 or sorted(row["mergedTrainEpisode"] for row in train_map) != list(range(156)):
        raise ValueError("The episode map must describe the exported 156 training episodes")
    record = {"lerobot": PINNED_VERSION, "checkpoint": inventory,
              "statisticsSource": args.stats_source, "optimizer": "new",
              "scheduler": "new", "initialStep": 0, "resume": False,
              "output": cfg["output_dir"], "episodeMapSha256": sha256(args.episode_map.read_bytes()).hexdigest(),
              "configSha256": sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()}
    print(json.dumps(record, indent=2, ensure_ascii=False))
    if args.inspect_only:
        return record
    if version("lerobot") != PINNED_VERSION:
        raise RuntimeError(f"Use the isolated LeRobot {PINNED_VERSION} environment")
    from lerobot.scripts import lerobot_train as trainer
    from .observe_training import observe
    old_argv = sys.argv[:]
    # The official parser loads policy configuration from C0. It creates fresh
    # optimizer/scheduler state because the resolved run has resume=False.
    with tempfile.TemporaryDirectory(prefix="ep23-recipe-") as directory:
        recipe = Path(directory) / "train_config.json"
        recipe.write_text(json.dumps(cfg), encoding="utf-8")
        sys.argv = ["lerobot-train", f"--config_path={recipe}",
                    f"--policy.path={args.checkpoint.resolve()}", "--policy.push_to_hub=false"]
        try:
            with preserve_processor_statistics(trainer, args.checkpoint, args.stats_source), observe(trainer, cfg["output_dir"], mapping):
                trainer.main()
        finally:
            sys.argv = old_argv
            output = Path(cfg["output_dir"])
            if output.is_dir():
                (output / "course-provenance.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
                (output / "course-resolved-input.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return record


if __name__ == "__main__":
    main()
