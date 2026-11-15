"""ACT camera adaptation for LeRobot 0.6.1. No command connects to a robot.

prepare freezes local inputs; preview writes augmentation samples; train starts a
fresh supervised run; evaluate measures held-out action prediction, not success.
Run from the course repository. Keep the original checkpoint and dataset intact.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import csv
import hashlib
from importlib.metadata import version
import json
import logging
from pathlib import Path
import sys


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(root):
    root = Path(root)
    return {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*"))
            if p.is_file() and not p.name.startswith(".") and "__pycache__" not in p.parts}


def read_split(path, total, train_only_pilot=False):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    groups = {"train": [], "dev": []}
    seen = set()
    for row in rows:
        ep = int(row["episode_index"])
        if ep in seen or not 0 <= ep < total:
            raise ValueError(f"Duplicate or out-of-range episode: {ep}")
        seen.add(ep)
        if row["split"] not in groups or row["lighting"] not in ("A", "B"):
            raise ValueError("split must be train/dev; lighting must be A/B")
        if not row.get("layout_id", "").strip():
            raise ValueError("Every accepted episode needs a layout_id")
        groups[row["split"]].append(ep)
    if train_only_pilot:
        if not groups["train"] or groups["dev"] or len(groups["train"]) > 20:
            raise ValueError("Train-only pilot requires 1..20 train episodes and no dev episodes")
        return groups, rows
    if not all(groups.values()):
        raise ValueError("Both train and dev episodes are required")
    for split in groups:
        if {r["lighting"] for r in rows if r["split"] == split} != {"A", "B"}:
            raise ValueError(f"Both lighting conditions are required in {split}")
    if len(groups["train"]) > 20:
        raise ValueError("This experiment is limited to 20 accepted training episodes")
    return groups, rows


def validate_features(base, old_info, new_info):
    if base.get("type") != "act":
        raise ValueError("An ACT pretrained_model package is required")
    if old_info["fps"] != new_info["fps"] or old_info.get("robot_type") != new_info.get("robot_type"):
        raise ValueError("Robot type and recording fps must match the source dataset")
    for key, feature in {**base["input_features"], **base["output_features"]}.items():
        old = old_info["features"][key]
        new = new_info["features"][key]
        for field in ("shape", "names", "dtype"):
            if old.get(field) != new.get(field):
                raise ValueError(f"Incompatible {key}.{field}")
        shape = new["shape"]
        if feature["type"] == "VISUAL":
            shape = [shape[2], shape[0], shape[1]]
        if shape != feature["shape"]:
            raise ValueError(f"Checkpoint/dataset shape mismatch: {key}")


def check_package(path):
    path = Path(path)
    for name in ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
        if not (path / name).is_file():
            raise FileNotFoundError(path / name)
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        for step in read_json(path / name)["steps"]:
            if step.get("state_file") and not (path / step["state_file"]).is_file():
                raise FileNotFoundError(path / step["state_file"])


def prepare(args):
    base, root, source = args.base_policy.resolve(), args.dataset_root.resolve(), args.source_dataset_root.resolve()
    check_package(base)
    if root == source:
        raise ValueError("New environment demonstrations must use a separate dataset")
    old_info, info = read_json(source / "meta/info.json"), read_json(root / "meta/info.json")
    validate_features(read_json(base / "config.json"), old_info, info)
    split, rows = read_split(args.split_file, info["total_episodes"], args.train_only_pilot)
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    for frozen in (base, root, source):
        if args.config.resolve() == frozen or args.config.resolve().is_relative_to(frozen):
            raise ValueError("Experiment configuration must be outside frozen inputs")
    output = args.output_dir.resolve()
    if any(output == p or output.is_relative_to(p) or p.is_relative_to(output) for p in (base, root, source)):
        raise ValueError("Training output must be separate from source inputs")
    spec = dict(schema_version=1, base_policy=str(base), dataset_root=str(root),
                dataset_repo_id=args.dataset_repo_id, output_dir=str(output), split=split,
                episodes=rows, action_units=args.action_units, seed=1000, batch_size=8,
                steps=args.steps, save_freq=args.save_freq, log_freq=args.log_freq,
                experiment_mode="train_only_pilot" if args.train_only_pilot else "train_dev_ab",
                lr=3e-6, backbone_lr=1e-6,
                brightness=[0.9, 1.1], contrast=[0.9, 1.1],
                base_sha256=fingerprint(base), dataset_sha256=fingerprint(root),
                source_info_sha256=digest(source / "meta/info.json"),
                validation_status="not_trained_or_robot_tested")
    if min(args.steps, args.save_freq, args.log_freq) <= 0 or args.steps > 5000 or args.save_freq > args.steps:
        raise ValueError("Use 1..5000 steps and positive save/log intervals; save interval cannot exceed steps")
    write_json(args.config, spec)
    print(f"Prepared {len(split['train'])} train / {len(split['dev'])} dev episodes. No training started.")


def load_spec(path):
    spec = read_json(path)
    if spec["schema_version"] != 1:
        raise ValueError("Unsupported experiment schema")
    train, dev = spec["split"]["train"], spec["split"]["dev"]
    pilot = spec.get("experiment_mode") == "train_only_pilot"
    if not train or (not dev and not pilot) or (pilot and dev) or set(train) & set(dev) or len(set(train)) != len(train) or len(set(dev)) != len(dev):
        raise ValueError("Invalid or overlapping episode split")
    for root, expected in ((spec["base_policy"], spec["base_sha256"]), (spec["dataset_root"], spec["dataset_sha256"])):
        if fingerprint(root) != expected:
            raise ValueError(f"Frozen input changed: {root}; prepare a new experiment")
    if version("lerobot") != "0.6.1":
        raise RuntimeError("This adapter is checked against LeRobot 0.6.1")
    return spec


def make_config(spec, device):
    from lerobot.configs.default import DatasetConfig, WandBConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.transforms import ImageTransformConfig, ImageTransformsConfig
    policy = ACTConfig.from_pretrained(spec["base_policy"])
    policy.pretrained_path = Path(spec["base_policy"])
    policy.device = device
    policy.push_to_hub = False
    policy.optimizer_lr = spec["lr"]
    policy.optimizer_lr_backbone = spec["backbone_lr"]
    transforms = ImageTransformsConfig(enable=True, max_num_transforms=2, random_order=False, tfs={
        name: ImageTransformConfig(type="ColorJitter", kwargs={name: spec[name]})
        for name in ("brightness", "contrast")})
    return TrainPipelineConfig(
        policy=policy, dataset=DatasetConfig(repo_id=spec["dataset_repo_id"], root=spec["dataset_root"],
            episodes=spec["split"]["train"], image_transforms=transforms, video_backend="pyav"),
        output_dir=Path(spec["output_dir"]), job_name="act_camera_finetune", resume=False,
        steps=spec["steps"], save_freq=spec["save_freq"], batch_size=spec["batch_size"],
        seed=spec["seed"], num_workers=4, log_freq=spec.get("log_freq", 100), env_eval_freq=0, eval_steps=0,
        wandb=WandBConfig(enable=False))


def preserve_stats_kwargs(kwargs):
    """Keep device/features overrides, remove only replacement dataset statistics."""
    kwargs = copy.deepcopy(kwargs)
    kwargs.pop("dataset_stats", None)
    for key, step in (("preprocessor_overrides", "normalizer_processor"),
                      ("postprocessor_overrides", "unnormalizer_processor")):
        kwargs.get(key, {}).get(step, {}).pop("stats", None)
    return kwargs


@contextmanager
def source_processors(trainer, source):
    original = trainer.make_pre_post_processors
    def factory(*args, **kwargs):
        if Path(kwargs["pretrained_path"]).resolve() != Path(source).resolve():
            raise ValueError("Unexpected processor source")
        return original(*args, **preserve_stats_kwargs(kwargs))
    trainer.make_pre_post_processors = factory
    try:
        yield
    finally:
        trainer.make_pre_post_processors = original


def train(args):
    spec = load_spec(args.config)
    if Path(spec["output_dir"]).exists():
        raise FileExistsError("Choose a new output directory; this command never resumes or overwrites")
    from lerobot.scripts import lerobot_train as trainer
    from lerobot.utils.logging_utils import MetricsTracker
    from train_with_metrics import ExactMetricsHandler
    cfg = make_config(spec, args.device)
    original_init, handlers = trainer.init_logging, []
    def init(*a, **kw):
        original_init(*a, **kw)
        acc = kw.get("accelerator")
        if acc is None or acc.is_main_process:
            handler = ExactMetricsHandler(Path(spec["output_dir"]) / "metrics", MetricsTracker)
            logging.getLogger().addHandler(handler)
            handlers.append(handler)
            write_json(Path(spec["output_dir"]) / "camera_experiment.json", spec)
    trainer.init_logging = init
    argv = sys.argv
    sys.argv = [argv[0]]  # The upstream validator must not parse our subcommand arguments.
    try:
        with source_processors(trainer, spec["base_policy"]):
            trainer.train(cfg)
    finally:
        sys.argv = argv
        trainer.init_logging = original_init
        for handler in handlers:
            logging.getLogger().removeHandler(handler)
            handler.close()


def masked_errors(prediction, target, is_pad):
    import torch
    if prediction.shape != target.shape or is_pad.shape != target.shape[:-1]:
        raise ValueError("Prediction, target and padding mask shapes must agree")
    valid = ~is_pad.bool()
    if not valid.any():
        raise ValueError("No valid action targets")
    delta = (prediction - target).abs()[valid]
    if not torch.isfinite(delta).all():
        raise ValueError("Nonfinite action error")
    return delta.sum(dim=0), int(valid.sum())


def same_processor_stat(key, old, new):
    """LeRobot may serialize unused scalar bookkeeping as [] rather than [1]."""
    import torch
    if torch.equal(old, new):
        return True
    feature, stat = key.rsplit(".", 1)
    bookkeeping = stat == "count" or feature in {"timestamp", "index", "frame_index", "episode_index", "task_index"}
    return bookkeeping and old.numel() == new.numel() == 1 and torch.equal(old.reshape(()), new.reshape(()))


def assert_same_stats(source, candidate):
    import torch
    from safetensors.torch import load_file
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        def states(root):
            result = {}
            for step in read_json(Path(root) / name)["steps"]:
                if step.get("state_file"):
                    result[step["registry_name"]] = load_file(str(Path(root) / step["state_file"]))
            return result
        def settings(root):
            steps = copy.deepcopy(read_json(Path(root) / name)["steps"])
            for step in steps:
                step.pop("state_file", None)
                if step["registry_name"] == "device_processor":
                    step["config"].pop("device", None)
            return steps
        if settings(source) != settings(candidate):
            raise ValueError("Processor settings changed")
        old, new = states(source), states(candidate)
        if old.keys() != new.keys():
            raise ValueError("Processor state steps changed")
        for step in old:
            if old[step].keys() != new[step].keys() or any(not same_processor_stat(k, old[step][k], new[step][k]) for k in old[step]):
                raise ValueError("Processor statistics changed")


def evaluation_batch(batch, camera_keys, pre):
    """Match trainer image scaling; keep demonstrated actions out of inference."""
    import torch
    batch = dict(batch)
    for key in camera_keys:
        if batch[key].dtype == torch.uint8:
            batch[key] = batch[key].float() / 255.0
    target, is_pad = batch["action"].clone(), batch["action_is_pad"].clone()
    processed = pre(batch)
    observation = {k: v for k, v in processed.items() if k not in ("action", "action_is_pad")}
    return observation, processed["action"], target, is_pad


def evaluate(args):
    import torch
    from torch.utils.data import DataLoader
    from lerobot.datasets.factory import make_dataset
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    spec = load_spec(args.config)
    if not spec["split"]["dev"]:
        raise ValueError("This train-only pilot has no independent development episodes; evaluation ranking is unavailable")
    cfg = make_config(spec, args.device)
    cfg.dataset.episodes = spec["split"]["dev"]
    cfg.dataset.image_transforms.enable = False
    dataset = make_dataset(cfg)
    results = []
    for checkpoint in args.policy:
        check_package(checkpoint)
        assert_same_stats(spec["base_policy"], checkpoint)
        original = read_json(Path(spec["base_policy"]) / "config.json")
        candidate = read_json(checkpoint / "config.json")
        ignored = {"device", "pretrained_path", "optimizer_lr", "optimizer_lr_backbone", "push_to_hub"}
        if {k:v for k,v in original.items() if k not in ignored} != {k:v for k,v in candidate.items() if k not in ignored}:
            raise ValueError("Candidate architecture/execution configuration differs from source")
        cfg.policy.pretrained_path = checkpoint
        policy = make_policy(cfg.policy, ds_meta=dataset.meta).eval()
        pre, post = make_pre_post_processors(policy_cfg=cfg.policy, pretrained_path=checkpoint,
            preprocessor_overrides={"device_processor": {"device": args.device}})
        normalized_sum, physical_sum, count = None, None, 0
        with torch.inference_mode():
            for batch in DataLoader(dataset, batch_size=spec["batch_size"], shuffle=False, num_workers=0):
                observation, normalized_target, target, is_pad = evaluation_batch(batch, dataset.meta.camera_keys, pre)
                policy.reset()
                predicted = policy.predict_action_chunk(observation)
                nsum, n = masked_errors(predicted, normalized_target, is_pad.to(predicted.device))
                physical = post(predicted).cpu()
                psum, _ = masked_errors(physical, target.cpu(), is_pad.cpu())
                normalized_sum = nsum.cpu() if normalized_sum is None else normalized_sum + nsum.cpu()
                physical_sum = psum if physical_sum is None else physical_sum + psum
                count += n
        if not count:
            raise ValueError("Empty development dataset")
        results.append(dict(checkpoint=str(checkpoint), model_sha256=digest(checkpoint / "model.safetensors"),
            valid_action_rows=count, normalized_mae=(normalized_sum / count).mean().item(),
            per_joint_mae=(physical_sum / count).tolist(), action_units=spec["action_units"],
            gripper_units="0..100 scale", joint_names=dataset.meta.features["action"]["names"]))
        del policy
    results.sort(key=lambda row: row["normalized_mae"])
    write_json(args.output, dict(evaluation="open_loop_only", split=spec["split"]["dev"],
        config_sha256=digest(args.config), results=results, robot_success=None))
    print("Saved development ranking. This does not measure robot success.")


def preview(args):
    import torch
    from torchvision.utils import save_image
    from lerobot.datasets.factory import make_dataset
    from lerobot.transforms import ImageTransforms
    spec = load_spec(args.config)
    cfg = make_config(spec, "cpu")
    augmentation = ImageTransforms(cfg.dataset.image_transforms)
    cfg.dataset.image_transforms.enable = False
    ds = make_dataset(cfg)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(spec["seed"])
    episode_ids = [int(value) for value in ds.hf_dataset["episode_index"]]
    for lighting in sorted({r["lighting"] for r in spec["episodes"] if r["split"] == "train"}):
        episode = next(int(row["episode_index"]) for row in spec["episodes"]
                       if row["split"] == "train" and row["lighting"] == lighting)
        sample = ds[episode_ids.index(episode)]
        for key in ds.meta.camera_keys:
            original = sample[key]
            if original.dtype == torch.uint8:
                original = original.float() / 255
            save_image(torch.stack([original] + [augmentation(original.clone()) for _ in range(4)]),
                       args.output_dir / (lighting + "." + key + ".png"), nrow=5)
    print("Saved original + four augmented samples per camera for recorded training conditions. Review before training.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="Freeze local files and episode split; does not train")
    for name in ("base-policy", "source-dataset-root", "dataset-root", "split-file", "output-dir", "config"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--dataset-repo-id", required=True)
    p.add_argument("--action-units", required=True, choices=("degrees", "percent"))
    p.add_argument("--train-only-pilot", action="store_true", help="Explicit exploratory run without dev data; no validation ranking")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--save-freq", type=int, default=1000)
    p.add_argument("--log-freq", type=int, default=100)
    p.set_defaults(func=prepare)
    for name, func in (("train", train), ("evaluate", evaluate), ("preview", preview)):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True, type=Path)
        p.set_defaults(func=func)
        if name != "preview":
            p.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
        if name == "evaluate":
            p.add_argument("--policy", nargs="+", required=True, type=Path)
            p.add_argument("--output", required=True, type=Path)
        if name == "preview":
            p.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
