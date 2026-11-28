"""Verify that native LeRobot split/merge outputs contain the reviewed members in order."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.io_utils import load_stats, load_tasks


@lru_cache(maxsize=2)
def frame_table(path):
    return pq.read_table(path)


def episode_table(root, info, row):
    path = root/info["data_path"].format(chunk_index=row["data/chunk_index"],file_index=row["data/file_index"])
    table = frame_table(path)
    return table.filter(pc.equal(table["episode_index"],row["episode_index"]))


def metadata(root):
    rows = [row for file in sorted((root/"meta/episodes").rglob("*.parquet")) for row in pq.read_table(file).to_pylist()]
    if sorted(row["episode_index"] for row in rows) != list(range(len(rows))):
        raise ValueError("Duplicate or incomplete native episode metadata")
    return sorted(rows,key=lambda row:row["episode_index"])


def nested_stats(row):
    result = {}
    for key, value in row.items():
        if key.startswith("stats/"):
            _, feature, metric = key.split("/",2)
            result.setdefault(feature,{})[metric] = np.atleast_1d(np.asarray(value))
    return result


def same_stats(left, right):
    if left.keys() != right.keys():
        return False
    for key, metrics in left.items():
        if metrics.keys() != right[key].keys():
            return False
        for metric, value in metrics.items():
            other = right[key][metric]
            if value.shape != other.shape or not np.allclose(value,other,rtol=1e-6,atol=1e-8):
                return False
    return True


@lru_cache(maxsize=6)
def video_frames(path):
    with av.open(str(path)) as reader:
        return [hashlib.sha256(frame.to_ndarray(format="rgb24")).digest() for frame in reader.decode(video=0)]


def video_span(root,info,row,key):
    pre = "videos/"+key+"/"
    path = root/info["video_path"].format(video_key=key,chunk_index=row[pre+"chunk_index"],file_index=row[pre+"file_index"])
    start,end = [round(row[pre+v]*info["fps"]) for v in ("from_timestamp","to_timestamp")]
    if start < 0 or end-start != row["length"]:
        raise ValueError("Video reference does not cover the complete episode")
    return path,start,end


def verify_video(source,info,rows,ordered,destination,out_info,out_rows,key):
    # When excluded and accepted episodes share an mp4, 0.6.1 re-encodes the retained
    # segments. Reproduce that file only, so the subsequent check needs no visual tolerance.
    from lerobot.datasets import dataset_tools
    groups = defaultdict(list)
    for row in rows:
        path,start,end = video_span(source,info,row,key)
        groups[path].append((row["episode_index"],start,end))
    for path, segments in groups.items():
        kept = [(i,s,e) for i,s,e in segments if i in ordered]
        if not kept:
            continue
        def compare(frames, spans):
            for i,start,end in spans:
                actual,lo,hi = video_span(destination,out_info,out_rows[ordered[i]],key)
                candidate = video_frames(actual)[lo:hi]
                if len(candidate) != hi-lo or frames[start:end] != candidate:
                    raise ValueError(f"Native merged camera frames differ from the reviewed source: {key}, episode {i}")
        if len(kept) == len(segments):
            compare(video_frames(path),kept)
        else:
            encoder = dataset_tools.encoder_config_from_video_info(info["features"][key].get("info"))
            with TemporaryDirectory() as tmp:
                target = Path(tmp)/"accepted.mp4"
                dataset_tools._keep_episodes_from_video_with_av(path,target,[(s,e) for _,s,e in kept],info["fps"],encoder)
                pos = 0
                spans = []
                for i,s,e in kept:
                    spans.append((i,pos,pos+e-s))
                    pos += e-s
                compare(video_frames(target),spans)


def verify_merge(manifest, directory, mapping, *, split_dirs=None, min_distinct_tasks=1):
    dirs = split_dirs or {"train": "train", "dev": "dev"}
    try:
        for split in ("train","dev"):
            target = directory/dirs[split]
            info = json.loads((target/"meta/info.json").read_text())
            if info.get("codebase_version") != "v3.0":
                raise ValueError(f"Expected LeRobotDataset v3.0 in merged {split}, found {info.get('codebase_version')!r}")
            out_rows = metadata(target)
            sources = [s for s in manifest["sources"] if s["split"]==split]
            if len(out_rows) != info["total_episodes"] or len(out_rows) != sum(len(s["episodes"]) for s in sources):
                raise ValueError("Native merged episode count differs from the reviewed members")
            out_tasks = load_tasks(target)
            if len(out_tasks.index) < min_distinct_tasks:
                raise ValueError(
                    f"TASK_COLLAPSE in merged {split}: expected >= {min_distinct_tasks} distinct tasks, "
                    f"found {len(out_tasks.index)} ({list(out_tasks.index)})"
                )
            if info.get("total_tasks") != len(out_tasks.index):
                raise ValueError(
                    f"Merged {split} info.total_tasks ({info.get('total_tasks')}) != tasks.parquet count ({len(out_tasks.index)})"
                )
            if sorted(int(i) for i in out_tasks["task_index"].tolist()) != list(range(len(out_tasks.index))):
                raise ValueError(f"Merged {split} task_index is not contiguous 0..{len(out_tasks.index) - 1}")
            expected_tasks = set()
            stats_by_batch = []
            dest = 0
            offset = 0
            for source in sources:
                raw = Path(source["root"]).resolve()
                original_info = json.loads((raw/"meta/info.json").read_text())
                if any(info.get(k) != original_info.get(k) for k in ("features","fps","robot_type","codebase_version")):
                    raise ValueError("Native merged data schema differs from reviewed sources")
                raw_tasks = load_tasks(raw)
                expected_tasks.update(raw_tasks.index)
                rows = metadata(raw)
                stats = []
                ordered = {}
                lookup = {r["originalEpisode"]:r for r in mapping if r["batch"] == source["batch"]}
                for idx in sorted(source["episodes"]):
                    before,after = rows[idx],out_rows[dest]
                    if before["length"] != after["length"] or before["tasks"] != after["tasks"]:
                        raise ValueError("Native merge order, task or episode length differs")
                    old,new = episode_table(raw,original_info,before),episode_table(target,info,after)
                    count = len(old)
                    times = np.asarray(old["timestamp"].to_pylist())
                    if (old["frame_index"].to_pylist() != list(range(count)) or not np.isfinite(times).all()
                            or (np.diff(times) <= 0).any()):
                        raise ValueError("Recorded frame indices or timestamps are invalid")
                    if (count != before["length"] or count != len(new) or new["index"].to_pylist() != list(range(offset,offset+count))
                            or after["dataset_from_index"] != offset or after["dataset_to_index"] != offset+count):
                        raise ValueError("Merged frames or episode offsets do not match")
                    ignore = {"episode_index","index","task_index"}
                    cols = [c for c in old.column_names if c not in ignore]
                    if set(old.column_names) != set(new.column_names) or old.select(cols).to_pydict() != new.select(cols).to_pydict():
                        raise ValueError("Merged actions, observations, timestamps or frame indices differ")
                    if ([raw_tasks.index[i] for i in old["task_index"].to_pylist()] !=
                            [out_tasks.index[i] for i in new["task_index"].to_pylist()]):
                        raise ValueError("Merged frame task assignments differ")
                    actual_stats = nested_stats(after)
                    raw_stats = nested_stats(before)
                    # Native merge relabels these three integer columns and their episode
                    # stats; their actual frame values and text mapping were checked above.
                    signal_stats = {k:v for k,v in raw_stats.items() if k not in ignore}
                    if not signal_stats or not same_stats(signal_stats,{k:v for k,v in actual_stats.items() if k not in ignore}):
                        raise ValueError("Merged per-episode statistics differ")
                    stats.append(raw_stats)
                    lookup[idx]["exportedEpisode"] = dest
                    ordered[idx] = dest
                    dest += 1
                    offset += count
                for key,spec in info["features"].items():
                    if spec["dtype"] == "video":
                        verify_video(raw,original_info,rows,ordered,target,info,out_rows,key)
                stats_by_batch.append(aggregate_stats(stats))
            if set(out_tasks.index) != expected_tasks or offset != info["total_frames"]:
                raise ValueError("Merged task vocabulary or frame count differs")
            data_files = sorted((target/"data").rglob("*.parquet"))
            if sum(pq.ParquetFile(p).metadata.num_rows for p in data_files) != offset:
                raise ValueError("Unexpected data rows in the adopted dataset")
            if not same_stats(aggregate_stats(stats_by_batch),load_stats(target) or {}):
                raise ValueError("Native partition statistics differ from the selected source members")
    finally:
        frame_table.cache_clear()
        video_frames.cache_clear()
