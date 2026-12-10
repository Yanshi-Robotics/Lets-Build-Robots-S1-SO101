"""Generate local pi05/GR00T training configs; no download, policy or processor creation."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import draccus
from preparation_common import V3_PROTOCOLS, dataset_contract, local_weights, photometric_image_transforms, policy_features, read_json, write_new_json


def recommended_save_freq(steps: int) -> int:
    """Keep ~10 evenly spaced checkpoints on formal runs to avoid ~700 GB disk overflow on 3B policies."""
    return 50 if steps == 50 else max(1, steps // 10)


def prepare(
    policy,
    base,
    base_revision,
    repo_id,
    root,
    output,
    recording_config,
    steps=20000,
    batch=4,
    device="cuda",
    *,
    save_freq=None,
    allow_single_task_ablation=False,
    train_expert_only=False,
    freeze_vision_encoder=False,
):
    if policy not in {"pi05", "groot"}:
        raise ValueError("Select pi05 or groot; SmolVLA keeps prepare_smolvla.py")
    if policy != "pi05" and (train_expert_only or freeze_vision_encoder):
        raise ValueError("--train-expert-only and --freeze-vision-encoder apply to --policy pi05 only")
    if not re.fullmatch(r"[0-9a-f]{40}", base_revision):
        raise ValueError("Pin --base-revision to a full 40-character commit")
    if steps < 1 or batch < 1:
        raise ValueError("Steps and batch must be positive")
    if save_freq is not None and save_freq < 1:
        raise ValueError("save_freq must be positive")
    required = ("mean", "std", "q01", "q99") if policy == "pi05" else ("mean", "std", "min", "max")
    data = dataset_contract(
        root,
        recording_config=recording_config,
        statistics=required,
        require_provenance=True,
        repo_id=repo_id,
        allow_single_task_ablation=allow_single_task_ablation,
    )
    if steps != 50 and data.get("protocol") not in V3_PROTOCOLS and data["info"]["total_episodes"] != 120:
        raise ValueError("Formal VLA training requires a verified course selection or the legacy 120-episode training partition")
    base = local_weights(base)
    raw = read_json(base / "config.json")
    if policy == "pi05":
        from lerobot.policies.pi05.configuration_pi05 import PI05Config
        if raw.get("type") != "pi05":
            raise ValueError("Use the local LeRobot pi05 base config, not an OpenPI/JAX checkpoint")
        from prepare_rollout import check_processors
        check_processors(base)
        cfg = draccus.decode(PI05Config, {k: v for k, v in raw.items() if k != "type"} | {"device": "cpu"})
        cfg.pretrained_path = base
        cfg.dtype = "bfloat16"
        cfg.gradient_checkpointing = True
        cfg.compile_model = False
        cfg.use_relative_actions = False
        cfg.train_expert_only = bool(train_expert_only)
        cfg.freeze_vision_encoder = bool(freeze_vision_encoder)
        cfg.scheduler_decay_steps = steps
        cfg.scheduler_warmup_steps = min(1000, max(5, round(steps * 0.05)))
        cfg.action_feature_names = data["info"]["features"]["action"]["names"]
    else:
        from lerobot.policies.groot.configuration_groot import GrootConfig, is_raw_groot_n1_7_checkpoint
        if not is_raw_groot_n1_7_checkpoint(base):
            raise ValueError("Use the raw local NVIDIA GR00T N1.7 base checkpoint")
        for name in ("processor_config.json", "statistics.json"):
            read_json(base / name)
        cfg = GrootConfig(
            base_model_path=str(base),
            device="cpu",
            embodiment_tag="new_embodiment",
            tune_llm=False,
            tune_visual=False,
            tune_vlln=True,
            tune_projector=True,
            tune_diffusion_model=True,
            use_flash_attention=False,
            use_relative_actions=False,
            action_decode_transform="none",
            max_steps=steps,
            report_to="none",
        )
        # Native NVIDIA checkpoints do not have the LeRobot `type`/processor contract.
        # GrootPolicy loads them via base_model_path; pretrained_path would select the wrong loader.
        cfg.pretrained_path = None
    cfg.input_features, cfg.output_features = policy_features(data)
    cfg.pretrained_revision = base_revision
    cfg.push_to_hub = False
    cfg.device = device
    cfg.validate_features()
    from lerobot.configs import PreTrainedConfig
    from lerobot.configs.train import TrainPipelineConfig
    resolved_save_freq = save_freq if save_freq is not None else recommended_save_freq(steps)
    result = {
        "policy": draccus.encode(cfg, PreTrainedConfig),
        "dataset": {"repo_id": repo_id, "root": str(data["root"]), "image_transforms": photometric_image_transforms()},
        "output_dir": str(Path(output).resolve()),
        "job_name": f"{policy}-snacks-{'smoke' if steps == 50 else 'v1'}",
        "batch_size": batch,
        "steps": steps,
        "seed": 42,
        "num_workers": 2,
        "prefetch_factor": 2,
        "log_freq": 10,
        "save_checkpoint": True,
        "save_freq": resolved_save_freq,
        "resume": False,
        "env_eval_freq": 0,
        "wandb": {"enable": False},
        "save_checkpoint_to_hub": False,
    }
    draccus.decode(TrainPipelineConfig, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", choices=["pi05", "groot"], required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--base-revision", required=True, help="Full fixed upstream commit; file hashes are verified separately")
    p.add_argument("--repo-id", required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--recording-config", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--save-freq", type=int, default=None, help="Defaults to 50 for smoke, else max(1, steps // 10) (~10 checkpoints)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--allow-single-task-ablation", action="store_true")
    p.add_argument(
        "--train-expert-only",
        action="store_true",
        help="(pi05 only) Freeze PaliGemma VLM and train only the 300M action expert (recommended for 24-48 GB GPUs; omit for 80 GB Full-FT)",
    )
    p.add_argument(
        "--freeze-vision-encoder",
        action="store_true",
        help="(pi05 only) Freeze SigLIP vision encoder (pair with --train-expert-only on 24-48 GB GPUs; omit for 80 GB Full-FT)",
    )
    a = p.parse_args()
    if a.config.exists() or a.output_dir.exists():
        raise ValueError("Use new config/output paths; existing material is preserved")
    cfg = prepare(
        a.policy,
        a.base,
        a.base_revision,
        a.repo_id,
        a.root,
        a.output_dir,
        a.recording_config,
        a.steps,
        a.batch,
        a.device,
        save_freq=a.save_freq,
        allow_single_task_ablation=a.allow_single_task_ablation,
        train_expert_only=a.train_expert_only,
        freeze_vision_encoder=a.freeze_vision_encoder,
    )
    write_new_json(a.config, cfg)
    data = dataset_contract(
        a.root,
        recording_config=a.recording_config,
        require_provenance=True,
        repo_id=a.repo_id,
        allow_single_task_ablation=a.allow_single_task_ablation,
    )
    policy_summary = (
        {
            "train_expert_only": cfg["policy"]["train_expert_only"],
            "freeze_vision_encoder": cfg["policy"]["freeze_vision_encoder"],
            "scheduler_decay_steps": cfg["policy"]["scheduler_decay_steps"],
        }
        if a.policy == "pi05"
        else {
            "tune_vlln": cfg["policy"]["tune_vlln"],
            "use_flash_attention": cfg["policy"]["use_flash_attention"],
            "max_steps": cfg["policy"]["max_steps"],
        }
    )
    print(json.dumps({
        "config": str(a.config),
        "policy": a.policy,
        "codebase_version": data["codebase_version"],
        "total_tasks": data["total_tasks"],
        "tasks": data["tasks"],
        "steps": cfg["steps"],
        "batch": cfg["batch_size"],
        "save_freq": cfg["save_freq"],
        **policy_summary,
        "revision_lock": a.base_revision,
        "revision_file_hashes_verified": False,
        "statistics_scope": "exported training members only",
        "processor_creation": "deferred to authorized training; save generated processors with checkpoint",
        "schema": "LeRobot 0.6.1 TrainPipelineConfig",
        "model_created": False,
        "training_run": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
