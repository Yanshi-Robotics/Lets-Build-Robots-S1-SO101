"""Resolve SmolVLA config without creating a model, training, or connecting a robot."""
from __future__ import annotations
import argparse, json, math
from tempfile import TemporaryDirectory
import draccus
from pathlib import Path


def prepare_local_processor_base(base, vlm, destination):
    """Bind the native processor to the pinned local tokenizer without changing the download."""
    base, vlm = Path(base).resolve(strict=True), Path(vlm).resolve(strict=True)
    destination = Path(destination).absolute()
    if not (vlm / "tokenizer.json").is_file() or not (vlm / "tokenizer_config.json").is_file():
        raise ValueError("The pinned local tokenizer is incomplete")
    name = "policy_preprocessor.json"
    processor = json.loads((base / name).read_text(encoding="utf-8"))
    steps = [step["config"] for step in processor["steps"] if step.get("registry_name") == "tokenizer_processor"]
    if len(steps) != 1 or steps[0].get("tokenizer_name") != "HuggingFaceTB/SmolVLM2-500M-Video-Instruct":
        raise ValueError("Unexpected tokenizer in the pinned SmolVLA base")
    steps[0]["tokenizer_name"] = str(vlm)
    links = {p.name: p for p in base.iterdir() if p.is_file() and p.suffix in {".json", ".safetensors"} and p.name != name}
    if not {"config.json", "model.safetensors", "policy_postprocessor.json"} <= links.keys():
        raise ValueError("The pinned base or its processor is incomplete")
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as tmp:
            stage = Path(tmp) / "base"
            stage.mkdir()
            for key, source in links.items():
                (stage / key).symlink_to(source)
            (stage / name).write_text(json.dumps(processor, indent=2) + "\n", encoding="utf-8")
            try:
                stage.rename(destination)
            except OSError:
                if not destination.exists():
                    raise
    if (not destination.is_dir() or destination.is_symlink()
            or {p.name for p in destination.iterdir()} != set(links) | {name}
            or any(not (destination / key).is_symlink() or (destination / key).resolve(strict=True) != source.resolve()
                   for key, source in links.items())
            or (destination / name).is_symlink()
            or json.loads((destination / name).read_text(encoding="utf-8")) != processor):
        raise ValueError(f"Existing local processor base differs: {destination}. Choose a new path.")
    return destination.resolve()


def prepare(
    base,
    repo_id,
    root,
    output,
    steps=20000,
    batch=16,
    vlm=None,
    recording_config=None,
    *,
    save_freq=None,
    allow_single_task_ablation=False,
    allow_undertrained=False,
):
    from importlib.metadata import version
    if version("lerobot") != "0.6.1":
        raise RuntimeError("Use LeRobot 0.6.1")
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.utils.feature_utils import dataset_to_policy_features
    from lerobot.configs import FeatureType
    if steps < 1 or batch < 1:
        raise ValueError("Steps and batch size must be positive")
    if save_freq is not None and save_freq < 1:
        raise ValueError("save_freq must be positive")
    base = Path(base).resolve()
    root = Path(root).resolve()
    for name in ("config.json", "model.safetensors"):
        if not (base / name).is_file():
            raise ValueError(f"Missing pinned checkpoint file: {name}")
    # Configuration preparation is local and must not fall back to Hub downloads.
    for name in ("info.json", "stats.json"):
        if not (root / "meta" / name).is_file():
            raise ValueError(f"Incomplete local training metadata: {name}")
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    stats = json.loads((root / "meta/stats.json").read_text(encoding="utf-8"))
    for key in ("action", "observation.state"):
        for statistic in ("mean", "std"):
            values = stats.get(key, {}).get(statistic, [])
            if len(values) != 6 or not all(math.isfinite(float(v)) for v in values):
                raise ValueError(f"Expected six finite training statistics: {key}/{statistic}")
    from preparation_common import V3_PROTOCOLS, dataset_contract, photometric_image_transforms
    contract = dataset_contract(
        root,
        recording_config=recording_config,
        require_provenance=recording_config is not None,
        repo_id=repo_id,
        allow_single_task_ablation=allow_single_task_ablation,
    )
    features = dataset_to_policy_features(contract["info"]["features"])
    cameras = {k for k, v in features.items() if v.type == FeatureType.VISUAL}
    if cameras != {"observation.images.top", "observation.images.wrist"}:
        raise ValueError("Expected top and wrist observations")
    if tuple(features["action"].shape) != (6,) or tuple(features["observation.state"].shape) != (6,):
        raise ValueError("Expected six actual state/action dimensions")
    total_frames = int(info.get("total_frames") or 0)
    if steps != 50 and total_frames > 0 and not allow_undertrained:
        effective_epochs = (steps * batch) / float(total_frames)
        if effective_epochs < 20.0:
            raise ValueError(
                f"Under-trained SmolVLA configuration: {steps} steps x batch {batch} / {total_frames} frames "
                f"= {effective_epochs:.2f} epochs (< 20.0 minimum; official parity is ~64 epochs / 1.28M sample-steps). "
                "Increase --batch or --steps, or pass --allow-undertrained for an explicit ablation."
            )
    cfg = SmolVLAConfig.from_pretrained(base)
    cfg.input_features = {k: v for k, v in features.items() if v.type != FeatureType.ACTION}
    cfg.output_features = {k: v for k, v in features.items() if v.type == FeatureType.ACTION}
    cfg.pretrained_path = base
    cfg.device = "cuda"
    cfg.push_to_hub = False
    if vlm is not None:
        vlm = Path(vlm).resolve()
        if not (vlm / "config.json").is_file() or not (vlm / "tokenizer_config.json").is_file():
            raise ValueError("Missing local VLM configuration/tokenizer assets")
        cfg.vlm_model_name = str(vlm)
    if steps != 50 and contract.get("protocol") not in V3_PROTOCOLS and info["total_episodes"] != 120:
        raise ValueError("Formal VLA training requires a verified course selection or the legacy 120-episode training set")
    cfg.freeze_vision_encoder = True
    cfg.train_expert_only = True
    cfg.train_state_proj = True
    cfg.scheduler_decay_steps = steps
    cfg.scheduler_warmup_steps = min(1500, max(5, round(steps * 0.05)))
    cfg.pretrained_revision = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
    from lerobot.configs.policies import PreTrainedConfig
    policy = draccus.encode(cfg, PreTrainedConfig)
    resolved_save_freq = save_freq if save_freq is not None else (50 if steps == 50 else 1000)
    result = {
        "policy": policy,
        "dataset": {"repo_id": repo_id, "root": str(root), "image_transforms": photometric_image_transforms()},
        "output_dir": str(output),
        "job_name": "smolvla-snacks-smoke" if steps == 50 else "smolvla-snacks-v1",
        "batch_size": batch,
        "steps": steps,
        "seed": 42,
        "num_workers": 2,
        "prefetch_factor": 2,
        "log_freq": 10,
        "save_checkpoint": True,
        "save_freq": resolved_save_freq,
        "wandb": {"enable": False},
        "env_eval_freq": 0,
        "resume": False,
        "save_checkpoint_to_hub": False,
    }
    from lerobot.configs.train import TrainPipelineConfig
    draccus.decode(TrainPipelineConfig, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--repo-id", required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument(
        "--save-freq",
        type=int,
        default=None,
        help="Checkpoint save interval (CLI defaults to 50 for smoke, else max(1, steps // 10) for ~10 checkpoints)",
    )
    p.add_argument("--vlm", type=Path)
    p.add_argument("--local-processor-base", type=Path, help="Derived base with a local tokenizer for native lerobot-train")
    p.add_argument("--recording-config", type=Path, required=True, help="EP17 source record for units and provenance")
    p.add_argument("--allow-single-task-ablation", action="store_true")
    p.add_argument("--allow-undertrained", action="store_true")
    a = p.parse_args()
    if a.config.exists() or a.output_dir.exists():
        raise ValueError("Use new config and output paths; do not overwrite")
    resolved_cli_save_freq = a.save_freq if a.save_freq is not None else (50 if a.steps == 50 else max(1, a.steps // 10))
    cfg = prepare(
        a.base,
        a.repo_id,
        a.root,
        a.output_dir,
        a.steps,
        a.batch,
        a.vlm,
        a.recording_config,
        save_freq=resolved_cli_save_freq,
        allow_single_task_ablation=a.allow_single_task_ablation,
        allow_undertrained=a.allow_undertrained,
    )
    if a.local_processor_base is not None:
        if a.vlm is None:
            raise ValueError("--local-processor-base needs the pinned --vlm directory")
        cfg["policy"]["pretrained_path"] = str(prepare_local_processor_base(a.base, a.vlm, a.local_processor_base))
    a.config.parent.mkdir(parents=True, exist_ok=True)
    a.config.write_text(json.dumps(cfg, indent=2, default=str) + "\n", encoding="utf-8")
    from preparation_common import dataset_contract
    contract = dataset_contract(
        a.root,
        recording_config=a.recording_config,
        require_provenance=True,
        repo_id=a.repo_id,
        allow_single_task_ablation=a.allow_single_task_ablation,
    )
    total_frames = int(contract["info"].get("total_frames") or 0)
    effective_epochs = round((a.steps * a.batch) / float(total_frames), 2) if total_frames > 0 else None
    print(json.dumps({
        "config": str(a.config),
        "codebase_version": contract["codebase_version"],
        "total_tasks": contract["total_tasks"],
        "tasks": contract["tasks"],
        "total_frames": total_frames,
        "steps": a.steps,
        "batch": a.batch,
        "sample_steps": a.steps * a.batch,
        "effective_epochs": effective_epochs,
        "save_freq": cfg["save_freq"],
        "scheduler_decay_steps": cfg["policy"]["scheduler_decay_steps"],
        "scheduler_warmup_steps": cfg["policy"]["scheduler_warmup_steps"],
        "cameras": list(cfg["policy"]["input_features"]),
        "statistics": "training dataset only",
        "model_created": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
