"""Fixed-window SmolVLA development loss; never drives hardware or updates weights.

Model execution is explicit (--run-model). The default only checks the plan.
This is a course candidate; CPU tests do not establish model runtime validity.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
from statistics import mean
from .continue_train import checkpoint_inventory

TIMES = (0.2, 0.5, 0.8)


def noise_seed(group, episode, frame, repeat, seed=42):
    raw = f"{seed}/{group}/{episode}/{frame}/{repeat}".encode()
    return int.from_bytes(sha256(raw).digest()[:4], "little")


def aggregate(rows):
    episodes = defaultdict(list)
    seen = set()
    for row in rows:
        key = (row["group"], row["episode"], row["frame"], row["repeat"])
        if key in seen or not math.isfinite(row["loss"]) or row["loss"] < 0:
            raise ValueError("Duplicate window or invalid loss")
        seen.add(key)
        episodes[key[:2]].append(row["loss"])
    result = {}
    for group, expected in (("old", 30), ("new", 12)):
        values = [mean(losses) for (name, _), losses in episodes.items() if name == group]
        if len(values) != expected:
            raise ValueError(f"Expected {expected} development episodes for {group}")
        result[group] = mean(values)
    return result


def rank_candidates(baseline, candidates):
    """Predeclared equal-group minimax loss ratio; tie: mean ratio, earlier step."""
    if not candidates:
        raise ValueError("No candidate scores")
    def ratio(value, reference):
        if value < 0 or reference < 0 or not math.isfinite(value + reference):
            raise ValueError("Loss must be finite and nonnegative")
        return value / reference if reference else (0 if value == 0 else math.inf)
    ranked = []
    for row in candidates:
        ratios = [ratio(row[group], baseline[group]) for group in ("old", "new")]
        ranked.append({**row, "worstRatio": max(ratios), "meanRatio": mean(ratios)})
    return sorted(ranked, key=lambda row: (row["worstRatio"], row["meanRatio"], row["step"]))


def evaluate(checkpoint, datasets, stride=10):
    import torch
    from lerobot.configs import PreTrainedConfig
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    cfg = PreTrainedConfig.from_pretrained(str(checkpoint))
    cfg.pretrained_path = str(checkpoint)
    rows = []
    policy = None
    for group in ("old", "new"):
        spec = datasets[group]
        meta = LeRobotDatasetMetadata(spec["repo_id"], root=Path(spec["root"]))
        if meta.total_episodes != (30 if group == "old" else 12):
            raise ValueError("Use the separately exported complete development subset")
        data = LeRobotDataset(spec["repo_id"], root=Path(spec["root"]),
                             delta_timestamps=resolve_delta_timestamps(cfg, meta))
        if policy is None:
            policy = make_policy(cfg=cfg, ds_meta=meta)
            policy.eval()
            pre, _ = make_pre_post_processors(policy_cfg=cfg, pretrained_path=str(checkpoint),
                       preprocessor_overrides={"device_processor": {"device": cfg.device}})
        for episode, (start, end) in enumerate(zip(meta.episodes["dataset_from_index"], meta.episodes["dataset_to_index"])):
            for frame in range(int(start), int(end), stride):
                sample = data[frame]
                # Use the standard collator to retain the batch dimension and text lists.
                batch = torch.utils.data.default_collate([sample])
                for repeat, time in enumerate(TIMES):
                    processed = pre({key: value.clone() if hasattr(value, "clone") else value
                                     for key, value in batch.items()})
                    seed = noise_seed(group, episode, frame - int(start), repeat)
                    generator = torch.Generator(device="cpu").manual_seed(seed)
                    noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=generator).to(cfg.device)
                    with torch.inference_mode():
                        losses, _ = policy.forward(processed, noise=noise,
                                      time=torch.tensor([time], device=cfg.device), reduction="none")
                    rows.append({"group": group, "episode": episode, "frame": frame-int(start),
                                 "repeat": repeat, "seed": seed, "time": time, "loss": float(losses[0])})
    return {"groups": aggregate(rows), "windows": rows, "stride": stride,
            "times": TIMES, "metric": "valid-action flow MSE; window mean within each episode, then equal episode mean"}



def validate_plan(plan):
    stride = plan.get("stride", 10)
    if type(stride) is not int or stride < 1:
        raise ValueError("stride must be a positive integer")
    candidates = plan.get("candidates", [])
    names = ["C0", *(row["name"] for row in candidates)]
    if not candidates or len(names) != len(set(names)):
        raise ValueError("Specify uniquely named saved candidates")
    if any(type(row["step"]) is not int or row["step"] <= 0 for row in candidates):
        raise ValueError("Candidate steps must be positive saved update counts")
    if set(plan.get("datasets", {})) != {"old", "new"}:
        raise ValueError("Keep old and new development exports separate")
    roots = [Path(spec["root"]).resolve() for spec in plan["datasets"].values()]
    if roots[0] == roots[1] or any(not spec.get("repo_id") for spec in plan["datasets"].values()):
        raise ValueError("Development exports need distinct roots and explicit repo IDs")
    return stride


def architecture_signature(checkpoint):
    config = json.loads((Path(checkpoint) / "config.json").read_text())
    # Deployment device and publication metadata can change without changing computation.
    ignored = {"device", "pretrained_path", "push_to_hub", "repo_id", "private", "tags", "license"}
    return {key: value for key, value in config.items() if key not in ignored}


def json_safe(value):
    """Keep an unbounded zero-baseline ratio explicit; never emit invalid JSON Infinity."""
    if isinstance(value, float) and math.isinf(value):
        return "unbounded (positive loss / zero baseline)"
    if isinstance(value, dict): return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [json_safe(item) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-model", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    validate_plan(plan)
    checkpoints = [{"name": "C0", "path": plan["baseline"], "step": 0}, *plan["candidates"]]
    if not plan["candidates"] or len({row["name"] for row in checkpoints}) != len(checkpoints):
        raise ValueError("Specify uniquely named saved candidates")
    if args.output.exists():
        raise ValueError("Use a new report path")
    packages = {row["name"]: checkpoint_inventory(Path(row["path"])) for row in checkpoints}
    signature = architecture_signature(plan["baseline"])
    for row in checkpoints:
        if architecture_signature(row["path"]) != signature:
            raise ValueError(f"{row['name']}: policy configuration differs from C0")
    base_processors = {name: digest for name, digest in packages["C0"]["files"].items()
                       if name not in ("model.safetensors", "config.json")}
    for name, package in packages.items():
        candidate = {key: value for key, value in package["files"].items() if key not in ("model.safetensors", "config.json")}
        if candidate != base_processors:
            raise ValueError(f"{name}: processor package differs from C0; inspect the comparison before running")
    print(json.dumps({"checkpoints": list(packages), "groups": ["old", "new"], "times": TIMES,
                      "stride": plan.get("stride", 10), "willRunModel": args.run_model}, indent=2))
    if not args.run_model:
        return
    if version("lerobot") != "0.6.1":
        raise RuntimeError("Use the isolated LeRobot 0.6.1 environment")
    scores = {row["name"]: evaluate(Path(row["path"]), plan["datasets"], plan.get("stride", 10)) for row in checkpoints}
    ranking = rank_candidates(scores["C0"]["groups"], [{"name": row["name"], "step": row["step"],
                        **scores[row["name"]]["groups"]} for row in plan["candidates"]])
    result = {"planSha256": sha256(args.plan.read_bytes()).hexdigest(), "packages": packages,
              "scores": scores, "ranking": ranking, "robotValidation": "not performed"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(json_safe(result), indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
