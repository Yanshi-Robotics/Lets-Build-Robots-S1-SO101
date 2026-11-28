"""Run the pinned official trainer and record actual update/resource telemetry.
This command performs training. Run only after checking the config and GPU queue.
"""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path

COURSE_TRAIN_REPO_IDS = {"local/handover_v2_train", "local/vla_train", "local/bar_train", "local/sort_train", "local/dual_train"}


def _import_preparation_common():
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import preparation_common
    return preparation_common


def preflight_training_config(config: dict) -> dict:
    """Pure-CPU pre-CUDA circuit breaker: block TASK_COLLAPSE / schema mismatch before GPU launch."""
    pc = _import_preparation_common()
    dataset = config.get("dataset", {})
    root_raw = dataset.get("root")
    if not root_raw:
        raise ValueError("PRE-FLIGHT BLOCKED: dataset.root is required for local training")
    root = Path(root_raw).expanduser().resolve()
    info = pc.read_json(root / "meta/info.json")
    if "codebase_version" in info and info["codebase_version"] != "v3.0":
        raise ValueError(f"PRE-FLIGHT BLOCKED: expected codebase_version 'v3.0', found {info['codebase_version']!r}")
    from lerobot.datasets.io_utils import load_tasks
    tasks = list(load_tasks(root).index)
    if "total_tasks" in info and info["total_tasks"] != len(tasks):
        raise ValueError(f"PRE-FLIGHT BLOCKED: info.total_tasks ({info['total_tasks']}) != tasks.parquet ({len(tasks)})")

    prov_parent, _, _ = pc.resolve_provenance_parent(root)
    manifest_path = prov_parent / "source-manifest.json"
    manifest = pc.read_json(manifest_path) if manifest_path.is_file() else {}
    protocol = manifest.get("protocol")
    allow_ablation = bool(config.get("allow_single_task_ablation", False))

    if manifest or dataset.get("repo_id") in COURSE_TRAIN_REPO_IDS:
        unique_snacks = {s.get("snack") for s in manifest.get("sources", []) if isinstance(s, dict) and s.get("snack")}
        min_tasks = pc.PROTOCOL_MIN_TASKS.get(protocol, len(unique_snacks) if len(unique_snacks) > 1 else 1)
        if min_tasks > 1 and len(tasks) < min_tasks and not allow_ablation:
            raise ValueError(
                f"PRE-FLIGHT BLOCKED (TASK_COLLAPSE): {root} has total_tasks={len(tasks)} ({tasks}) "
                f"but protocol={protocol!r} requires >= {min_tasks} distinct tasks."
            )

    total_frames = int(info.get("total_frames") or 0)
    steps = int(config.get("steps") or 0)
    batch_size = int(config.get("batch_size") or 0)
    sample_steps = steps * batch_size
    effective_epochs = round(sample_steps / float(total_frames), 2) if total_frames > 0 else None
    policy_cfg = config.get("policy", {})
    receipt = {
        "root": str(root),
        "repo_id": dataset.get("repo_id"),
        "protocol": protocol,
        "codebase_version": info.get("codebase_version"),
        "total_episodes": info.get("total_episodes"),
        "total_frames": total_frames,
        "total_tasks": len(tasks),
        "task_vocabulary": tasks,
        "policy_type": policy_cfg.get("type"),
        "batch_size": batch_size,
        "steps": steps,
        "sample_steps": sample_steps,
        "effective_epochs": effective_epochs,
        "scheduler_decay_steps": policy_cfg.get("scheduler_decay_steps"),
        "save_freq": config.get("save_freq"),
    }
    return receipt


def format_tensor_receipt(receipt: dict) -> str:
    """6-line Model-Facing Tensor Receipt printed before every GPU training launch."""
    return "\n".join([
        "=== MODEL-FACING TENSOR RECEIPT ===",
        f"1. dataset.root        : {receipt['root']} (repo_id={receipt['repo_id']}, format={receipt['codebase_version']})",
        f"2. episodes / frames   : {receipt['total_episodes']} eps / {receipt['total_frames']} frames (protocol={receipt['protocol']})",
        f"3. total_tasks / vocab : {receipt['total_tasks']} -> {receipt['task_vocabulary']}",
        f"4. policy / budget     : {receipt['policy_type']} | bs={receipt['batch_size']} x steps={receipt['steps']} = {receipt['sample_steps']:,} sample-steps ({receipt['effective_epochs']} epochs)",
        f"5. schedule / save_freq: decay_steps={receipt['scheduler_decay_steps']} | save_freq={receipt['save_freq']}",
        "===================================",
    ])


def main():
    from importlib.metadata import version
    if version("lerobot") != "0.6.1":
        raise RuntimeError("Use LeRobot 0.6.1")
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--config_path", required=True)
    args, _ = p.parse_known_args()
    config = json.loads(Path(args.config_path).read_text(encoding="utf-8"))
    output = Path(config["output_dir"])
    preflight = preflight_training_config(config)
    print(format_tensor_receipt(preflight), flush=True)

    import torch
    import psutil
    from lerobot.scripts import lerobot_train as trainer
    original = trainer.update_policy
    make_optim = trainer.make_optimizer_and_scheduler
    summary = {"updates": 0, "peakAllocatedBytes": 0, "peakReservedBytes": 0, "stableStepSeconds": [], "modelPerformance": "unmeasured"}
    references = {}
    previous_update_end = None
    original_save = trainer.save_checkpoint
    original_processors = trainer.make_pre_post_processors
    training_identity = None

    def optimizer(cfg, policy):
        nonlocal training_identity
        result = make_optim(cfg, policy)
        record = {
            "configuration": cfg.to_dict(),
            "preflightReceipt": preflight,
            "trainable": [{"name": n, "shape": list(t.shape), "count": t.numel()} for n, t in policy.named_parameters() if t.requires_grad],
        }
        pc = _import_preparation_common()
        prov_parent, _, _ = pc.resolve_provenance_parent(Path(cfg.dataset.root))
        if cfg.dataset.repo_id in COURSE_TRAIN_REPO_IDS or (prov_parent / "source-manifest.json").is_file():
            training_identity = pc.handover_training_identity(
                cfg.dataset.root,
                allow_single_task_ablation=bool(config.get("allow_single_task_ablation", False)),
            )
            record["trainingData"] = training_identity
        for trainable in (False, True):
            for name, t in policy.named_parameters():
                if t.requires_grad == trainable:
                    references[trainable] = (name, t, t.detach().reshape(-1)[:64].cpu().clone())
                    break
        output.mkdir(parents=True, exist_ok=True)
        (output / "course-effective-config.json").write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        return result

    def update(*a, **kw):
        nonlocal previous_update_end
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = original(*a, **kw)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.perf_counter()
        seconds = end - start
        full_step = None if previous_update_end is None else end - previous_update_end
        previous_update_end = end
        summary["updates"] += 1
        metric = result[0].loss
        loss = float(getattr(metric, "val", getattr(metric, "avg", metric)))
        if not math.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        allocated = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        reserved = torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0
        summary["peakAllocatedBytes"] = max(summary["peakAllocatedBytes"], allocated)
        summary["peakReservedBytes"] = max(summary["peakReservedBytes"], reserved)
        if summary["updates"] > 10:
            summary["stableStepSeconds"].append(seconds)
        row = {
            "updateInInvocation": summary["updates"],
            "loss": loss,
            "updateSeconds": seconds,
            "fullStepSeconds": full_step,
            "peakAllocatedBytes": allocated,
            "peakReservedBytes": reserved,
            "rssBytes": psutil.Process().memory_info().rss,
        }
        with (output / "course-updates.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return result

    def processors(**kwargs):
        policy = kwargs["policy_cfg"]
        if config["dataset"]["repo_id"] in COURSE_TRAIN_REPO_IDS and policy.type == "smolvla":
            backbone = Path(policy.vlm_model_name).resolve(strict=True)
            if not (backbone / "tokenizer_config.json").is_file():
                raise ValueError("Use the pinned local SmolVLA backbone and tokenizer")
            if kwargs.get("pretrained_path"):
                kwargs.setdefault("preprocessor_overrides", {})["tokenizer_processor"] = {"tokenizer_name": str(backbone)}
        return original_processors(**kwargs)

    def save_checkpoint(**kwargs):
        result = original_save(**kwargs)
        if training_identity is not None and kwargs["cfg"].policy.type in {"smolvla", "pi05", "groot"}:
            pc = _import_preparation_common()
            directory = Path(kwargs["checkpoint_dir"])
            model = directory / "pretrained_model"
            weight_file = model / "model.safetensors"
            if not weight_file.is_file():
                weight_file = model / "model.safetensors.index.json"
            receipt = training_identity | {
                "policy_type": kwargs["cfg"].policy.type,
                "checkpoint_step": kwargs["step"],
                "checkpoint_sha256": pc.file_sha256(weight_file) if weight_file.is_file() else None,
                "train_config_sha256": pc.file_sha256(model / "train_config.json"),
            }
            pc.write_new_json(directory / "course-training-receipt.json", receipt)
        return result

    trainer.make_pre_post_processors = processors
    trainer.save_checkpoint = save_checkpoint
    trainer.make_optimizer_and_scheduler = optimizer
    trainer.update_policy = update
    try:
        trainer.main()
    finally:
        trainer.make_pre_post_processors = original_processors
        trainer.save_checkpoint = original_save
        trainer.update_policy = original
        trainer.make_optimizer_and_scheduler = make_optim
        if output.is_dir():
            for trainable, (name, t, before) in references.items():
                summary["sampleTrainableChanged" if trainable else "sampleFrozenChanged"] = {
                    "name": name,
                    "changed": not torch.equal(before, t.detach().reshape(-1)[:64].cpu()),
                }
            times = summary.pop("stableStepSeconds")
            summary["meanStableStepSeconds"] = sum(times) / len(times) if times else None
            summary["preflightReceipt"] = preflight
            summary["memoryScope"] = (
                "CUDA allocator peaks through updates; sampled parameter-change checks only. "
                "Update time excludes loading; fullStepSeconds includes the interval since the previous update. "
                "Not all-process GPU memory or task success."
            )
            (output / "course-resource-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
