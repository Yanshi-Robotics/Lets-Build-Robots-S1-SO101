"""Validate an explicit EP17 episode manifest, then export train/dev datasets."""
from __future__ import annotations
import argparse, hashlib, json
from collections import Counter
from pathlib import Path
TASKS = {row["id"]:row["instruction"] for row in json.loads((Path(__file__).parent/"tasks.json").read_text())}

def fingerprint_partitions(output, split_dirs=None):
    if __package__:
        from ..training.preparation_common import partition_digest
    else:
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"training"))
        try:
            from preparation_common import partition_digest
        finally:
            sys.path.pop(0)
    dirs = split_dirs or {"train": "train", "dev": "dev"}
    return {split:partition_digest(output/dirs[split]) for split in ("train","dev")}

def validate(manifest, expected=None):
    expected=expected or {"train":40,"dev":10}
    counts=Counter();seen=set();roots=set();batches=set();rows=[]
    protocol=manifest.get("protocol")
    reviewed=None
    if protocol is not None:
        if protocol != "handover-v2":
            raise ValueError(f"Unknown recording protocol: {protocol}")
        if __package__:
            from .handover_v2 import validate_reviews
        else:
            from handover_v2 import validate_reviews
        reviewed=validate_reviews(manifest)
    for src in manifest["sources"]:
        snack,split=src["snack"],src["split"]
        if snack not in TASKS or split not in expected: raise ValueError("Unknown snack or split")
        root=str(Path(src["root"]).resolve())
        if root in roots or src["batch"] in batches: raise ValueError("A raw dataset/batch can appear only once")
        roots.add(root);batches.add(src["batch"])
        indices=src["episodes"]
        if not indices or len(indices)!=len(set(indices)): raise ValueError("Empty or duplicate episode list")
        for index in sorted(indices):
            if type(index) is not int or index<0: raise ValueError("Invalid original episode index")
            identity=(root,index)
            if identity in seen: raise ValueError("An episode crosses partitions")
            seen.add(identity);counts[snack,split]+=1
            rows.append({"root":root,"repoId":src["repo_id"],"batch":src["batch"],"snack":snack,"split":split,"originalEpisode":index})
    if reviewed is not None:
        for row in rows:
            evidence=reviewed[row["batch"],row["originalEpisode"]]
            row["review"]={key:value for key,value in evidence.items() if key!="episode_index"}
    for snack in TASKS:
        for split,count in expected.items():
            if counts[snack,split]!=count: raise ValueError(f"{snack}/{split}: expected {count}, got {counts[snack,split]}")
    return rows

def export(manifest,output,apply=False,expected=None,require_recording_configs=False,adopt_existing=False):
    rows=validate(manifest,expected);output=Path(output).resolve()
    if apply and adopt_existing: raise ValueError("Choose a new export or verify an existing native merge")
    if not adopt_existing and output.exists(): raise ValueError("Output already exists; preserve it and use a new version")
    if adopt_existing and not all((output/s/"meta/info.json").is_file() for s in ("train","dev")):
        raise ValueError("Both local native train/dev merges must exist before adoption")
    for src in manifest["sources"]:
        raw=Path(src["root"]).resolve()
        if output==raw or output.is_relative_to(raw) or raw.is_relative_to(output):
            raise ValueError("Derived and raw directories must be separate")
    result={"counts":dict(Counter(r["split"] for r in rows)),"episodeMap":rows,
            "manifestSha256":hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()}
    if manifest.get("protocol"):
        result["recordingProtocol"]=manifest["protocol"]
        result["protocolSha256"]=manifest["protocol_sha256"]
        result["reviewCounts"]=dict(Counter(row["review"]["condition"] for row in rows))
    from importlib.metadata import version
    if version("lerobot")!="0.6.1": raise RuntimeError("Use LeRobot 0.6.1")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.dataset_tools import split_dataset,merge_datasets
    loaded=[];contract=None;recording_convention=None;source_hashes=[]
    for src in manifest["sources"]:
        raw=Path(src["root"])
        info=raw/"meta/info.json"
        if not info.is_file() or not list((raw/"data").rglob("*.parquet")):
            raise ValueError("Missing local dataset metadata or frame files: "+str(raw))
        if require_recording_configs:
            config_path=Path(src.get("recording_config", ""))
            if not config_path.is_file(): raise ValueError("Provide each batch recording_config to preserve units and calibration provenance")
            config=json.loads(config_path.read_text())
            if config["dataset"]["single_task"]!=TASKS[src["snack"]]: raise ValueError("Recording task differs from manifest")
            robot,teleop=config["robot"],config["teleop"]
            if type(robot.get("use_degrees")) is not bool or type(teleop.get("use_degrees")) is not bool:
                raise ValueError("Explicit Leader/follower use_degrees is required; unknown old units cannot be inferred")
            convention={"use_degrees":robot["use_degrees"],"features":"named state/action order from dataset","gripper_scale":"0-100"}
            if robot["use_degrees"]!=teleop["use_degrees"]: raise ValueError("Leader/follower unit settings differ")
            if set(robot["cameras"])!={"top","wrist"}: raise ValueError("Recording must use top and wrist")
            if recording_convention is not None and convention!=recording_convention: raise ValueError("Unit conventions differ between batches")
            recording_convention=convention
            source_hashes.append({"path":str(config_path),"sha256":hashlib.sha256(config_path.read_bytes()).hexdigest()})
        if manifest.get("protocol") == "handover-v2":
            if __package__:
                from .record_config import check_recording_config
            else:
                from record_config import check_recording_config
            source_config=Path(src["recording_config"])
            recorded=json.loads(source_config.read_text())
            if (Path(recorded["dataset"]["root"]).resolve()!=raw.resolve()
                    or recorded["dataset"]["repo_id"]!=src["repo_id"]
                    or recorded["dataset"]["single_task"]!=TASKS[src["snack"]]):
                raise ValueError("Saved recording config must identify the selected local dataset")
            check_recording_config(source_config,resume=True)
            if not recorded["robot"]["use_degrees"]:
                raise ValueError("New handover-v2 recordings use explicit degree units")
            if any(camera.get("color_mode", "rgb") != "rgb" for camera in recorded["robot"]["cameras"].values()):
                raise ValueError("Handover-v2 requires RGB from both cameras")
            camera_fields=("type","width","height","fps","fourcc","rotation")
            camera_convention={n:{k:c[k] for k in camera_fields} for n,c in recorded["robot"]["cameras"].items()}
            if result.setdefault("recordingCameraConvention",camera_convention)!=camera_convention:
                raise ValueError("Camera conventions differ across selected batches")
        ds=LeRobotDataset(src["repo_id"],root=raw)
        if "recording_sessions" in src:
            if __package__:
                from .recording_log import verify_sessions
            else:
                from recording_log import verify_sessions
            verify_sessions(src,ds.meta.total_episodes)
            source_hashes.extend({"path":s["log"],"sha256":s["sha256"]} for s in src["recording_sessions"])
        current=(ds.meta.features,ds.meta.fps,ds.meta.robot_type)
        if contract is not None and current!=contract: raise ValueError("Camera/features/fps/robot mismatch between batches")
        contract=current
        if any(i>=ds.meta.total_episodes for i in src["episodes"]): raise ValueError("Episode does not exist")
        tasks=ds.meta.tasks
        if hasattr(tasks,"index") and TASKS[src["snack"]] not in tasks.index: raise ValueError("Expected task text is absent from the source dataset")
        for feature,spec in ds.meta.features.items():
            if spec["dtype"]=="video" and not list((raw/"videos"/feature).rglob("*.mp4")):
                raise ValueError("Missing local camera video: "+feature)
        import pyarrow.parquet as pq
        import numpy as np
        frame_tables=[pq.read_table(p,columns=["episode_index","frame_index","timestamp"]).to_pandas() for p in sorted((raw/"data").rglob("*.parquet"))]
        import pandas as pd
        frames=pd.concat(frame_tables,ignore_index=True)
        if len(frames)!=ds.meta.total_frames: raise ValueError("Frame count differs from saved metadata")
        if manifest.get("protocol") == "handover-v2":
            reviews=src["reviews"]
            if {r["episode_index"] for r in reviews}!=set(range(ds.meta.total_episodes)):
                raise ValueError("Review every saved episode, including excluded or incomplete attempts")
            lengths=frames.groupby("episode_index").size()
            for review in reviews:
                if review["qualified"]=="yes" and review["end_frame"]>=lengths[review["episode_index"]]:
                    raise ValueError("Review evidence frame outside its original episode")
        for episode in src["episodes"]:
            selected=frames[frames.episode_index==episode].sort_values("frame_index")
            if selected.empty or not np.isfinite(selected.timestamp).all() or (selected.timestamp.diff().dropna()<=0).any():
                raise ValueError("Missing episode or invalid frame timing")
        for source in [info,*sorted((raw/"data").rglob("*.parquet")),*sorted((raw/"videos").rglob("*.mp4"))]:
            with source.open("rb") as stream: digest=hashlib.file_digest(stream,"sha256").hexdigest()
            source_hashes.append({"path":str(source),"sha256":digest})
        loaded.append((src,ds))
    result["recordingConvention"]=recording_convention
    result["sourceMetadataHashes"]=source_hashes
    if adopt_existing:
        if __package__:
            from .verify_merge import verify_merge
        else:
            from verify_merge import verify_merge
        from filelock import FileLock
        from tempfile import TemporaryDirectory
        with FileLock(str(output/".handover-adopt.lock")):
            verify_merge(manifest,output,rows)
            result["derivedPartitionSha256"]=fingerprint_partitions(output)
            with TemporaryDirectory(dir=output) as tmp:
                for name,value in (("episode-map.json",result),("source-manifest.json",manifest)):
                    data=json.dumps(value,ensure_ascii=False,indent=2)+"\n"
                    path=output/name
                    if path.exists() and path.read_bytes()!=data.encode("utf-8"):
                        raise ValueError(f"An existing {name} belongs to a different export")
                    (Path(tmp)/name).write_bytes(data.encode("utf-8"))
                for name in ("episode-map.json","source-manifest.json"):
                    if not (output/name).exists(): (Path(tmp)/name).replace(output/name)
        return result
    if not apply: return result
    # Official split copies only selected episode statistics, and merge aggregates them.
    # No source-level stats.json is copied over a derived train/dev partition.
    parts={"train":[],"dev":[]};offset={"train":0,"dev":0}
    for number,(src,ds) in enumerate(loaded):
        selected=split_dataset(ds,{"selected":sorted(src["episodes"])},output_dir=output/"parts"/str(number))["selected"]
        parts[src["split"]].append(selected)
        batch_rows=[r for r in rows if r["root"]==str(Path(src["root"]).resolve())]
        for local,row in enumerate(batch_rows): row["exportedEpisode"]=offset[src["split"]]+local
        offset[src["split"]]+=len(batch_rows)
    for split in ("train","dev"):
        ds=merge_datasets(parts[split],output_repo_id=manifest[split+"_repo_id"],output_dir=output/split)
        if ds.meta.total_episodes!=result["counts"][split]: raise RuntimeError("Export count mismatch")
        if not (ds.root/"meta/stats.json").is_file(): raise RuntimeError("Derived statistics missing")
    result["derivedPartitionSha256"]=fingerprint_partitions(output)
    (output/"episode-map.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    (output/"source-manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path);p.add_argument("--output",type=Path);p.add_argument("--create-manifest",type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--apply",action="store_true")
    mode.add_argument("--adopt-existing",action="store_true",help="Verify existing native merge output, then write only the two provenance sidecars")
    a=p.parse_args()
    if a.create_manifest:
        if a.create_manifest.exists(): raise ValueError("Manifest exists; preserve your selections")
        a.create_manifest.parent.mkdir(parents=True,exist_ok=True)
        a.create_manifest.write_text((Path(__file__).parent/"manifest.example.json").read_text())
        print(f"Created {a.create_manifest}; inspect actual episode membership before export")
        return
    if not a.manifest or not a.output: p.error("Provide --manifest and --output")
    result=export(json.loads(a.manifest.read_text()),a.output,a.apply,require_recording_configs=True,adopt_existing=a.adopt_existing)
    print(json.dumps({k:v for k,v in result.items() if k!="episodeMap"},ensure_ascii=False,indent=2))
if __name__=="__main__": main()
