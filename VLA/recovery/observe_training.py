"""Observe the pinned trainer without replacing its sampler or update routine."""
from collections import Counter
from contextlib import contextmanager
import inspect
import json
import os
from pathlib import Path


def eligible_windows(starts, ends, drop_last=0):
    if len(starts) != len(ends) or drop_last < 0:
        raise ValueError("Invalid episode boundaries or dropped tail")
    return [max(0, int(end) - int(start) - drop_last) for start, end in zip(starts, ends)]


@contextmanager
def observe(trainer, output, episode_map):
    """Record actual batch membership and resolved parameter scope in this process."""
    mapping = {int(row["mergedTrainEpisode"]): row["source"] for row in episode_map
               if row["split"] == "train"}
    if len(mapping) != 156 or Counter(mapping.values()) != {"old": 120, "new": 36}:
        raise ValueError("Expected the exported 120 + 36 training episode map")
    originals = {name: getattr(trainer, name) for name in
                 ("make_train_eval_datasets", "make_optimizer_and_scheduler", "update_policy")}
    record = {"rank": os.environ.get("RANK", "0"), "pid": os.getpid(), "batches": 0,
              "sampledWindows": {"old": 0, "new": 0}, "missingEpisodeIndexBatches": 0}
    output = Path(output)
    def save():
        if output.is_dir():
            (output / f"course-sampling-rank-{record['rank']}.json").write_text(json.dumps(record, indent=2))
    def datasets(cfg):
        if cfg.dataset.streaming:
            raise ValueError("EP23 uses the explicitly exported non-streaming dataset")
        data, dev = originals["make_train_eval_datasets"](cfg)
        counts = eligible_windows(data.meta.episodes["dataset_from_index"],
                                  data.meta.episodes["dataset_to_index"],
                                  getattr(cfg.trainable_config, "drop_n_last_frames", 0))
        if len(counts) != len(mapping):
            raise ValueError("Training dataset does not match the exported episode map")
        record["eligibleWindowsBySource"] = {source: sum(counts[i] for i in mapping if mapping[i] == source)
                                               for source in ("old", "new")}
        record["eligibleWindowsByEpisode"] = counts
        record["samplingRule"] = "LeRobot 0.6.1 EpisodeAwareSampler; source counts do not set batch quotas"
        save()
        return data, dev
    def optimizer(cfg, policy):
        optimizer, scheduler = originals["make_optimizer_and_scheduler"](cfg, policy)
        record["trainableParameters"] = [{"name": n, "shape": list(p.shape), "count": p.numel()}
                                         for n, p in policy.named_parameters() if p.requires_grad]
        record["effectiveConfiguration"] = cfg.to_dict()
        record["initialOptimizerStateEntries"] = len(optimizer.state)
        record["optimizerClass"] = type(optimizer).__name__
        record["schedulerClass"] = type(scheduler).__name__ if scheduler else None
        save()
        return optimizer, scheduler
    signature = inspect.signature(originals["update_policy"])
    def update(*args, **kwargs):
        batch = signature.bind(*args, **kwargs).arguments["batch"]
        indices = batch.get("episode_index")
        counts = Counter()
        if indices is None:
            record["missingEpisodeIndexBatches"] += 1
        else:
            if hasattr(indices, "detach"):
                indices = indices.detach().cpu().reshape(-1).tolist()
            for index in indices:
                if int(index) not in mapping:
                    raise ValueError("A training batch contains an episode outside the training map")
                counts[mapping[int(index)]] += 1
        result = originals["update_policy"](*args, **kwargs)
        record["batches"] += 1
        for source, count in counts.items():
            record["sampledWindows"][source] += count
        if output.is_dir():
            with (output / f"course-batches-rank-{record['rank']}.jsonl").open("a") as stream:
                stream.write(json.dumps({"update": record["batches"], "sources": dict(counts),
                                         "episodeIndexAvailable": indices is not None}) + "\n")
        if record["batches"] % 100 == 0:
            save()
        return result
    trainer.make_train_eval_datasets = datasets
    trainer.make_optimizer_and_scheduler = optimizer
    trainer.update_policy = update
    try:
        yield record
    finally:
        for name, original in originals.items():
            setattr(trainer, name, original)
        save()
