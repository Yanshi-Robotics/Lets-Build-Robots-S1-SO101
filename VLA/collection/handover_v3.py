"""Select whole episodes in three native snack datasets and verify their train/dev merge."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from filelock import FileLock

if __package__:
    from . import recording_declaration as declaration
    from .recording_log import read_recording, verify_sessions
    from .record_config import validate_recording_config
else:
    import recording_declaration as declaration
    from recording_log import read_recording, verify_sessions
    from record_config import validate_recording_config


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value, *, editable=False):
    payload = (json.dumps(value,indent=2,ensure_ascii=False)+"\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() == payload:
            return
        if not editable:
            raise ValueError(f"Existing evidence differs at {path}; choose another output directory")
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        tmp.write(payload)
    Path(tmp.name).replace(path)


PROTOCOL_PATH = Path(__file__).with_name("handover-protocol-v3.json")
SPEC = read(PROTOCOL_PATH)
TASKS = {row["id"]:row["instruction"] for row in read(Path(__file__).with_name("tasks.json"))}
SNACKS = {row["id"]:row["task_id"] for row in SPEC["snacks"]}
SPLITS = ("train","dev")
# The earlier v3 file defined the same three roots and held-out interval. Its exported
# membership receipts remain valid after documenting the native recorder's initial count.
ORIGINAL_V3_SHA256 = "fda0e7a809c0186de76607d3c4fac00245df2a3904b84e32ce409af45fa64ab7"
PRIOR_V3_SHA256 = {ORIGINAL_V3_SHA256, "f5447f84d171beccb4ddf97f542945a3f5ddef9942698275d2515914ad370a3d"}

SNACK_BAR_PROTOCOL_PATH = Path(__file__).with_name("snack-bar-protocol-v1.json")
SNACK_BAR_SPEC = read(SNACK_BAR_PROTOCOL_PATH)
SNACK_BAR_TASKS = {row["id"]:row["instruction"] for row in read(Path(__file__).with_name("snack_bar_tasks.json"))}
SNACK_BAR_SNACKS = {row["id"]:row["task_id"] for row in SNACK_BAR_SPEC["snacks"]}
SNACK_BAR_ALIASES = {row.get("snack_code", row["id"]): row["id"] for row in SNACK_BAR_SPEC["snacks"]} | {row["id"]: row["id"] for row in SNACK_BAR_SPEC["snacks"]}

SNACK_SORTING_PROTOCOL_PATH = Path(__file__).with_name("snack-sorting-protocol-v1.json")
SNACK_SORTING_SPEC = read(SNACK_SORTING_PROTOCOL_PATH)
SNACK_SORTING_SNACKS = {row["id"]:row["task_id"] for row in SNACK_SORTING_SPEC["snacks"]}
SNACK_SORTING_ALIASES = {row.get("snack_code", row["id"]): row["id"] for row in SNACK_SORTING_SPEC["snacks"]} | {row["id"]: row["id"] for row in SNACK_SORTING_SPEC["snacks"]}

DUAL_SORT_ONLY_PROTOCOL_PATH = Path(__file__).with_name("dual-snack-sorting-sort-protocol-v1.json")
DUAL_SORT_ONLY_SPEC = read(DUAL_SORT_ONLY_PROTOCOL_PATH)
DUAL_PROTOCOL_PATH = Path(__file__).with_name("dual-snack-sorting-protocol-v1.json")
DUAL_SPEC = read(DUAL_PROTOCOL_PATH)
DUAL_TASKS = {row["id"]:row["instruction"] for row in read(Path(__file__).with_name("dual_snack_sorting_tasks.json"))}
DUAL_SORT_ONLY_SNACKS = {row["id"]:row["task_id"] for row in DUAL_SORT_ONLY_SPEC["snacks"]}
DUAL_SORT_ONLY_ALIASES = {row.get("snack_code", row["id"]): row["id"] for row in DUAL_SORT_ONLY_SPEC["snacks"]} | {row["id"]: row["id"] for row in DUAL_SORT_ONLY_SPEC["snacks"]}
DUAL_SNACKS = {row["id"]:row["task_id"] for row in DUAL_SPEC["snacks"]}
DUAL_ALIASES = {row["id"]: row["id"] for row in DUAL_SPEC["snacks"]}

PROTOCOLS = ("handover-v3", "snack-bar-v1", "snack-sorting-v1", "dual-snack-sorting-sort-v1", "dual-snack-sorting-v1")


def protocol_context(protocol="handover-v3"):
    if protocol == "snack-sorting-v1":
        return {
            "id": "snack-sorting-v1",
            "path": SNACK_SORTING_PROTOCOL_PATH,
            "spec": SNACK_SORTING_SPEC,
            "tasks": DUAL_TASKS,
            "snacks": SNACK_SORTING_SNACKS,
            "aliases": SNACK_SORTING_ALIASES,
            "split_dirs": dict(SNACK_SORTING_SPEC.get("split_dirs", {"train": "sort_train", "dev": "sort_dev"})),
            "prior_hashes": set(),
            "selected_subdir": "selected-sort",
            "lock_name": ".snack-sorting-v1.lock",
        }
    if protocol == "dual-snack-sorting-v1":
        return {
            "id": "dual-snack-sorting-v1",
            "path": DUAL_PROTOCOL_PATH,
            "spec": DUAL_SPEC,
            "tasks": DUAL_TASKS,
            "snacks": DUAL_SNACKS,
            "aliases": DUAL_ALIASES,
            "split_dirs": dict(DUAL_SPEC.get("split_dirs", {"train": "dual_train", "dev": "dual_dev"})),
            "prior_hashes": set(),
            "selected_subdir": "selected-dual",
            "lock_name": ".dual-snack-sorting-v1.lock",
        }
    if protocol == "dual-snack-sorting-sort-v1":
        return {
            "id": "dual-snack-sorting-sort-v1",
            "path": DUAL_SORT_ONLY_PROTOCOL_PATH,
            "spec": DUAL_SORT_ONLY_SPEC,
            "tasks": DUAL_TASKS,
            "snacks": DUAL_SORT_ONLY_SNACKS,
            "aliases": DUAL_SORT_ONLY_ALIASES,
            "split_dirs": dict(DUAL_SORT_ONLY_SPEC.get("split_dirs", {"train": "sort_train", "dev": "sort_dev"})),
            "prior_hashes": set(),
            "selected_subdir": "selected-sort",
            "lock_name": ".dual-snack-sorting-sort-v1.lock",
        }
    if protocol == "snack-bar-v1":
        return {
            "id": "snack-bar-v1",
            "path": SNACK_BAR_PROTOCOL_PATH,
            "spec": SNACK_BAR_SPEC,
            "tasks": SNACK_BAR_TASKS,
            "snacks": SNACK_BAR_SNACKS,
            "aliases": SNACK_BAR_ALIASES,
            "split_dirs": dict(SNACK_BAR_SPEC.get("split_dirs", {"train": "bar_train", "dev": "bar_dev"})),
            "prior_hashes": set(),
            "selected_subdir": "selected-bar",
            "lock_name": ".snack-bar-v1.lock",
        }
    if protocol == "handover-v3":
        return {
            "id": "handover-v3",
            "path": PROTOCOL_PATH,
            "spec": SPEC,
            "tasks": TASKS,
            "snacks": SNACKS,
            "aliases": {k: k for k in SNACKS},
            "split_dirs": {"train": "train", "dev": "dev"},
            "prior_hashes": PRIOR_V3_SHA256,
            "selected_subdir": "selected",
            "lock_name": ".handover-v3.lock",
        }
    raise ValueError(f"Unsupported three-snack protocol: {protocol}")


def resolve_snack_name(snack, protocol="handover-v3"):
    ctx = protocol_context(protocol)
    if snack not in ctx["aliases"]:
        raise ValueError(f"Unknown snack {snack!r} for protocol {ctx['id']}")
    return ctx["aliases"][snack]


def native_logs(review, snack):
    prefix = snack+"-"
    return sorted(p for p in (review/"logs").glob(prefix+"*")
                  if p.is_file() and len(p.name) > len(prefix)
                  and (p.suffix.lower()==".log" or "." not in p.name[len(prefix):]))


def members(total, boundary, excluded, dev_end=None):
    if type(total) is not int or type(boundary) is not int or not 0 <= boundary < total:
        raise ValueError("dev-start must be the first saved index of the independent final setup, inside this dataset")
    if (len(set(excluded)) != len(excluded)
            or any(type(i) is not int or not 0 <= i < total for i in excluded)):
        raise ValueError("Excluded indices must be distinct saved episodes in this snack dataset")
    end = total if dev_end is None else dev_end
    if type(end) is not int or not boundary < end <= total:
        raise ValueError("dev-end must be after dev-start and at most the number of saved episodes")
    omitted = set(excluded)
    selected = {split:[] for split in SPLITS}
    for i in range(total):
        if i not in omitted:
            selected["dev" if boundary <= i < end else "train"].append(i)
    if not all(selected.values()):
        raise ValueError("Each snack needs qualified episodes from both training and the independent final setup")
    return selected


def capture_contract(cfg):
    """Duration, episode budgets and display options may change between invocations."""
    return (cfg["robot"], cfg["teleop"],
            {k:cfg["dataset"].get(k) for k in ("repo_id","root","single_task","fps","video")})


def select_declared(review,snack,dev_start,excluded,dev_end,root,repo_id,pointer,*,protocol="handover-v3"):
    if not pointer:
        raise ValueError("Run declare-settings after filming to confirm the actual arm units and camera setup")
    ctx = protocol_context(protocol)
    snack = resolve_snack_name(snack, protocol)
    from huggingface_hub.utils import validate_repo_id
    validate_repo_id(repo_id)
    if "/" not in repo_id:
        raise ValueError("Use the original namespace/dataset ID for this snack")
    cfg,info,evidence = declaration.capture(review,snack,root,repo_id,ctx["tasks"][ctx["snacks"][snack]],pointer)
    validate_recording_config(cfg,resume=True)
    if any(c.get("color_mode") != "rgb" for c in cfg["robot"]["cameras"].values()):
        raise ValueError("This course uses RGB on both cameras")
    count = info["total_episodes"]
    end = count if dev_end is None else dev_end
    selected = members(count,dev_start,excluded,end)
    folder = review/snack
    config_file = folder/"recording.json"
    source = {"snack":ctx["snacks"][snack],"name":snack,"root":str(root),"repo_id":repo_id,
              "total_episodes":count,"dev_start":dev_start,"dev_end":end,"excluded":sorted(excluded),
              "episodes":selected,"recording_config":str(config_file),"capture_evidence":evidence}
    with FileLock(str(folder/"selection.lock")):
        if config_file.exists():
            if not declaration.same_recording_setup(read(config_file),cfg):
                raise ValueError("Declaration differs from this snack's retained settings; check the original setup")
        else:
            write(config_file,cfg)
        write(folder/"selection.json",source,editable=True)
    return source


def select(review, snack, dev_start, excluded, logs=None, cwd=None, dev_end=None, *, source_mode="auto",root=None,repo_id=None,protocol="handover-v3"):
    ctx = protocol_context(protocol)
    snack = resolve_snack_name(snack, protocol)
    cwd = Path(cwd or Path.cwd()).resolve()
    review = Path(review).resolve()
    pointer = declaration.declaration_pointer(review,snack)
    if source_mode == "declared" or (source_mode=="auto" and pointer and logs is None):
        if logs is not None:
            raise ValueError("Choose the declared setup or explicit native logs")
        raw = (cwd/(root or Path(ctx["spec"]["raw_parent"])/snack)).resolve()
        return select_declared(review,snack,dev_start,excluded,dev_end,raw,repo_id or "local/"+snack,pointer,protocol=protocol)
    autodiscover = logs is None
    logs = native_logs(review,snack) if autodiscover else list(logs)
    if not logs:
        raise ValueError("Use declare-settings with the actual settings used on the bench, or provide existing native logs")
    parsed = []
    for log in logs:
        observed_run = read_recording(log,cwd,skip_unstarted=autodiscover)
        if observed_run is None:
            continue
        cfg, observed, digest = observed_run
        parsed.append((observed[0],Path(log).resolve(),cfg,digest))
    if not parsed:
        raise ValueError("No native recording episode start found in these logs")
    parsed.sort(key=lambda row:row[0])
    cfg = parsed[0][2]
    data = cfg["dataset"]
    if (root is not None and (cwd/root).resolve()!=Path(data["root"])) or (repo_id and repo_id!=data["repo_id"]):
        raise ValueError("Explicit dataset identity differs from the native recording log")
    root = Path(data["root"])
    if data["single_task"] != ctx["tasks"][ctx["snacks"][snack]]:
        raise ValueError("Native instruction does not match the selected snack")
    validate_recording_config(cfg,resume=True)
    if not cfg["robot"]["use_degrees"] or any(cam.get("color_mode") != "rgb" for cam in cfg["robot"]["cameras"].values()):
        raise ValueError("Expected explicit degree units and two RGB cameras")
    count = read(root/"meta/info.json")["total_episodes"]
    end = count if dev_end is None else dev_end
    selected = members(count,dev_start,excluded,end)
    folder = review/snack
    sessions = [{"first":first,"stop":parsed[i+1][0] if i+1<len(parsed) else count,
                 "log":str(log),"sha256":digest,"cwd":str(cwd)}
                for i,(first,log,_,digest) in enumerate(parsed)]
    source = {"snack":ctx["snacks"][snack],"name":snack,"root":str(root),"repo_id":data["repo_id"],
              "total_episodes":count,"dev_start":dev_start,"dev_end":end,"excluded":sorted(excluded),"episodes":selected,
              "recording_config":str(folder/"recording.json"),"recording_sessions":sessions}
    folder.mkdir(parents=True,exist_ok=True)
    with FileLock(str(folder/"selection.lock")):
        verify_sessions(source,count,recorded=cfg,identity=capture_contract)
        write(folder/"recording.json",cfg)
        write(folder/"selection.json",source,editable=True)
    return source


def check_sources(manifest, *, current=False):
    protocol = manifest.get("protocol")
    if protocol not in PROTOCOLS:
        raise ValueError("Unexpected three-snack protocol or output dataset IDs")
    ctx = protocol_context(protocol)
    spec = ctx["spec"]
    if (manifest.get("protocol_sha256") not in ctx["prior_hashes"] | {file_hash(ctx["path"])}
            or manifest.get("train_repo_id") != spec["training_repo_id"]
            or manifest.get("dev_repo_id") != spec["development_repo_id"]):
        raise ValueError("Unexpected three-snack protocol or output dataset IDs")
    sources = manifest["sources"]
    if [s["name"] for s in sources] != list(ctx["snacks"]):
        raise ValueError("Select all three snack datasets, in the course task order")
    roots = [Path(s["root"]).resolve() for s in sources]
    if len(set(roots)) != len(sources) or len({s["repo_id"] for s in sources}) != len(sources):
        raise ValueError("Each snack must use a distinct raw root and repo ID")
    cameras = None
    branch_tasks = {}
    for s in sources:
        cfg = read(s["recording_config"])
        if (s["snack"] != ctx["snacks"][s["name"]] or cfg["dataset"]["single_task"] != ctx["tasks"][s["snack"]]
                or s["root"] != cfg["dataset"]["root"] or s["repo_id"] != cfg["dataset"]["repo_id"]):
            raise ValueError("Snack, raw dataset or recording source changed")
        branch_tasks[s["name"]] = cfg["dataset"]["single_task"]
        if members(s["total_episodes"],s["dev_start"],s["excluded"],s["dev_end"]) != s["episodes"]:
            raise ValueError("Qualified members differ from the reviewed original indices and held-out setup")
        if current:
            info = read(Path(s["root"])/"meta/info.json")
            if spec.get("codebase_version") and info.get("codebase_version") != spec["codebase_version"]:
                raise ValueError(f"Expected LeRobotDataset {spec['codebase_version']}, found {info.get('codebase_version')!r}")
            if info["total_episodes"] != s["total_episodes"]:
                raise ValueError("The raw dataset grew after review; update its selection first")
            validate_recording_config(cfg,resume=True)
            expected_format = "video" if cfg["dataset"]["video"] else "image"
            if any(info["features"]["observation.images."+camera]["dtype"] != expected_format for camera in ("top","wrist")):
                raise ValueError("Raw camera storage differs from the video flag recorded by the native program")
        if (cfg["robot"]["use_degrees"] is not True or cfg["teleop"]["use_degrees"] is not True
                or any(c.get("color_mode") != "rgb" for c in cfg["robot"]["cameras"].values())):
            raise ValueError("Expected explicit degrees and RGB in all recording sources")
        fields = ("type","width","height","fps","fourcc","rotation")
        current_cameras = {name:{k:c[k] for k in fields} for name,c in cfg["robot"]["cameras"].items()}
        if cameras is not None and current_cameras != cameras:
            raise ValueError("The three snack datasets have different camera conventions")
        cameras = current_cameras
        if "recording_sessions" in s and "capture_evidence" not in s:
            verify_sessions(s,s["total_episodes"],identity=capture_contract)
        else:
            evidence = s.get("capture_evidence",{})
            if evidence.get("kind") != declaration.KIND or "recording_sessions" in s:
                raise ValueError("Expected original native logs or a separate post-recording declaration")
            expected,info = declaration.snapshot(evidence,s["root"],s["repo_id"],ctx["tasks"][s["snack"]],s["name"])
            if not declaration.same_recording_setup(cfg,expected) or info["total_episodes"]!=s["total_episodes"]:
                raise ValueError("Declared settings or original dataset metadata differ from the frozen selection")
            if current and any(file_hash(Path(s["root"])/"meta"/file)!=evidence[key]["sha256"] for file,key
                               in (("info.json","native_info"),("tasks.parquet","native_tasks"))):
                raise ValueError("Native dataset metadata changed after selection")
    if spec.get("require_distinct_branch_tasks", True):
        distinct_tasks = set(branch_tasks.values())
        min_tasks = int(spec.get("min_distinct_tasks", len(sources)))
        if len(distinct_tasks) < min_tasks or len(distinct_tasks) != len(sources):
            raise ValueError(
                f"TASK_COLLAPSE: protocol {protocol} requires {len(sources)} distinct branch task strings, "
                f"found {len(distinct_tasks)}: {branch_tasks}"
            )
    return cameras


def selections(review, *, protocol="handover-v3"):
    ctx = protocol_context(protocol)
    spec = ctx["spec"]
    manifest = {"protocol":spec["id"],"protocol_sha256":file_hash(ctx["path"]),
                "train_repo_id":spec["training_repo_id"],"dev_repo_id":spec["development_repo_id"],
                "sources":[read(review/name/"selection.json") for name in ctx["snacks"]]}
    check_sources(manifest,current=True)
    return manifest


def grouped(manifest):
    return [{"batch":s["name"]+"-"+split,"snack":s["snack"],"repo_id":s["repo_id"],
             "root":s["root"],"split":split,"episodes":s["episodes"][split]}
            for split in SPLITS for s in manifest["sources"]]


def mapping(manifest):
    rows = []
    offsets = Counter()
    for s in grouped(manifest):
        for original in s["episodes"]:
            split = s["split"]
            rows.append({"batch":s["batch"],"snack":s["snack"],"split":split,"root":s["root"],
                         "repoId":s["repo_id"],"originalEpisode":original,"exportedEpisode":offsets[split]})
            offsets[split] += 1
    return rows


def provenance(manifest):
    paths = []
    for source in manifest["sources"]:
        paths.append(source["recording_config"])
        if "recording_sessions" in source:
            paths.extend(s["log"] for s in source["recording_sessions"])
        else:
            evidence = source["capture_evidence"]
            paths.extend(evidence[k]["path"] for k in ("settings","native_info","native_tasks"))
    return [{"path":str(path),"sha256":file_hash(path)} for path in paths]


def check_membership(manifest, exported):
    ctx = protocol_context(manifest.get("protocol"))
    cams = check_sources(manifest)
    rows = mapping(manifest)
    digest = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    if (exported.get("recordingProtocol") != ctx["spec"]["id"] or exported.get("protocolSha256") != manifest["protocol_sha256"]
            or exported.get("manifestSha256") != digest or exported.get("episodeMap") != rows
            or exported.get("counts") != dict(Counter(r["split"] for r in rows))
            or exported.get("recordingCameraConvention") != cams
            or exported.get("sourceMetadataHashes") != provenance(manifest)
            or set(exported.get("derivedPartitionSha256", {})) != set(SPLITS)):
        raise ValueError("The three-snack export differs from the reviewed members or their recording evidence")


def selected_root(review,output,*,protocol="handover-v3"):
    # A revised export must not reuse intermediary splits from an older membership.
    ctx = protocol_context(protocol)
    base = review/ctx["selected_subdir"]
    if output.resolve() == Path(ctx["spec"]["raw_parent"]).resolve():
        return base
    return base/hashlib.sha256(os.fsencode(output.resolve())).hexdigest()[:20]


def check_roots(manifest, review, output):
    ctx = protocol_context(manifest.get("protocol"))
    raw = [Path(s["root"]).resolve() for s in manifest["sources"]]
    derived = [(output/ctx["split_dirs"][split]).resolve() for split in SPLITS] + [selected_root(review,output,protocol=ctx["id"]).resolve()]
    for i,path in enumerate(derived):
        if any(path == other or path.is_relative_to(other) or other.is_relative_to(path)
               for other in raw+derived[:i]):
            raise ValueError("Raw datasets, selected subsets and final train/dev datasets must be distinct")


def retained_manifest(manifest, output):
    ctx = protocol_context(manifest.get("protocol"))
    frozen = output/"source-manifest.json"
    if not frozen.exists():
        return manifest
    previous = read(frozen)
    if previous == manifest:
        return previous
    if (previous.get("protocol_sha256") not in ctx["prior_hashes"] or
            dict(previous,protocol_sha256=manifest["protocol_sha256"]) != manifest):
        raise ValueError("Existing output has a different reviewed membership; choose a new --output")
    return previous


def plan(manifest, review, output):
    ctx = protocol_context(manifest.get("protocol"))
    check_roots(manifest,review,output)
    retained_manifest(manifest,output)
    commands = []
    sel_root = selected_root(review,output,protocol=ctx["id"])
    for s in manifest["sources"]:
        dest = sel_root/s["name"]
        if dest.exists():
            if not all((dest/split/"meta/info.json").is_file() for split in SPLITS):
                raise ValueError(f"Partial selection at {dest}; preserve it and choose a new --output")
            continue
        commands.append(["lerobot-edit-dataset","--operation.type=split","--repo_id="+s["repo_id"],
                         "--root="+s["root"],"--new_root="+str(dest),
                         "--operation.splits="+json.dumps(s["episodes"],separators=(",",":"))])
    for split in SPLITS:
        target = output/ctx["split_dirs"][split]
        if target.exists():
            if not (target/"meta/info.json").is_file():
                raise ValueError(f"Partial merge at {target}; preserve it and choose a new --output")
            continue
        commands.append(["lerobot-edit-dataset","--operation.type=merge","--new_repo_id="+manifest[split+"_repo_id"],
                         "--new_root="+str(target),
                         "--operation.repo_ids="+json.dumps([s["repo_id"]+"_"+split for s in manifest["sources"]]),
                         "--operation.roots="+json.dumps([str(sel_root/s["name"]/split) for s in manifest["sources"]])])
    return commands


def render(command, shell):
    if shell == "bash":
        return shlex.join(command)
    # Use YAML flow collections with single quotes for Windows PowerShell 5.1's native
    # argument passing. Draccus parses the values with safe_load; double quotes would be stripped.
    def flow(value):
        if isinstance(value,str):
            return "'"+value.replace("'","''")+"'"
        if isinstance(value,list):
            return "["+", ".join(map(flow,value))+"]"
        if isinstance(value,dict):
            return "{"+", ".join(flow(k)+": "+flow(v) for k,v in value.items())+"}"
        return str(value)

    arguments = []
    for arg in command[1:]:
        key, value = arg.split("=",1)
        if key.startswith("--operation.") and key not in ("--operation.type",):
            value = flow(json.loads(value))
        arguments.append("'"+(key+"="+value).replace("'","''")+"'")
    return command[0]+" "+" ".join(arguments)


def verify(review, output, *, protocol="handover-v3"):
    from importlib.metadata import version
    if version("lerobot") != "0.6.1":
        raise ValueError("Verify with the same LeRobot 0.6.1 release used for collection")
    if __package__:
        from .prepare_data import fingerprint_partitions
        from .verify_merge import verify_merge
    else:
        from prepare_data import fingerprint_partitions
        from verify_merge import verify_merge
    ctx = protocol_context(protocol)
    manifest = retained_manifest(selections(review, protocol=protocol),output)
    check_roots(manifest,review,output)
    cams = check_sources(manifest)
    rows = mapping(manifest)
    for split in SPLITS:
        if not (output/ctx["split_dirs"][split]/"meta/info.json").is_file():
            raise ValueError("Run all three native splits and both merges before verifying")
    min_distinct = int(ctx["spec"].get("min_distinct_tasks", len(ctx["snacks"])))
    task_vocabulary = sorted({ctx["tasks"][s["snack"]] for s in manifest["sources"]})
    with FileLock(str(output/ctx["lock_name"])):
        verify_merge({"sources":grouped(manifest)},output,rows,split_dirs=ctx["split_dirs"],min_distinct_tasks=min_distinct)
        result = {"recordingProtocol":ctx["spec"]["id"],"protocolSha256":manifest["protocol_sha256"],
                  "manifestSha256":hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest(),
                  "counts":dict(Counter(r["split"] for r in rows)),"episodeMap":rows,
                  "distinctTaskCount":len(task_vocabulary),"taskVocabulary":task_vocabulary,
                  "recordingCameraConvention":cams,"sourceMetadataHashes":provenance(manifest),
                  "recordingConvention":{"use_degrees":True,"gripper_scale":"0-100",
                                         "features":"named state/action order from dataset"},
                  "derivedPartitionSha256":fingerprint_partitions(output,split_dirs=ctx["split_dirs"])}
        # Check both destinations before publishing either, making a retry after a partial write safe.
        for filename, data in (("episode-map.json",result),("source-manifest.json",manifest)):
            path = output/filename
            if path.exists() and read(path) != data:
                raise ValueError(f"Existing {filename} belongs to another export; select a new --output")
        write(output/"episode-map.json",result)
        write(output/"source-manifest.json",manifest)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action",required=True)
    all_snack_choices = list(dict.fromkeys(list(SNACKS) + list(SNACK_BAR_SNACKS) + list(DUAL_SNACKS)))
    declare = actions.add_parser("declare-settings",help="After recording, identify the equipment and units actually used")
    declare.add_argument("--snack",choices=all_snack_choices,help="Limit a declaration to this snack if setups differ")
    declare.add_argument("--cameras-file",type=Path,required=True)
    declare.add_argument("--use-degrees",action="store_true",required=True,help="Confirm both arms actually recorded degrees")
    for side in ("follower","leader"):
        for key in ("port","id","calibration"):
            declare.add_argument("--"+side+"-"+key,required=True)
    choose = actions.add_parser("select",help="Record the last independent setup and any excluded originals")
    choose.add_argument("--snack",choices=all_snack_choices,required=True)
    choose.add_argument("--dev-start",type=int,required=True)
    choose.add_argument("--dev-end",type=int,help="First index after the independent development setup; defaults to the current episode count")
    choose.add_argument("--exclude",nargs="*",type=int,default=[])
    choose.add_argument("--logs",nargs="+",type=Path,help="Explicit original logs instead of logs/SNACK-* (extensionless or .log)")
    choose.add_argument("--recording-cwd",type=Path,default=Path.cwd())
    choose.add_argument("--source",choices=("auto","declared","logs"),default="auto")
    choose.add_argument("--root",type=Path,help="Actual local snack dataset root")
    choose.add_argument("--repo-id",help="Original snack repo ID, including the namespace")
    commands = actions.add_parser("plan",help="Print all native split/merge commands in order")
    commands.add_argument("--shell",choices=("bash","powershell"),default="powershell" if os.name=="nt" else "bash")
    confirm = actions.add_parser("verify",help="Verify the results of the native merges and freeze provenance")
    for action in (declare,choose,commands,confirm):
        action.add_argument("--protocol",choices=PROTOCOLS,default="handover-v3")
        action.add_argument("--review-dir",type=Path,default=Path("records/vla"))
    for action in (commands,confirm):
        action.add_argument("--output",type=Path,default=None)
    args = parser.parse_args()
    if args.action == "declare-settings":
        def arm(side):
            return dict(port=getattr(args,side+"_port"),id=getattr(args,side+"_id"),
                        calibration_dir=getattr(args,side+"_calibration"))
        snack = resolve_snack_name(args.snack, args.protocol) if args.snack else None
        stored = declaration.settings(args.review_dir,args.cameras_file,arm("follower"),arm("leader"),
                                      use_degrees=args.use_degrees,snack=snack)
        print(stored["path"])
    elif args.action == "select":
        source = select(args.review_dir,args.snack,args.dev_start,args.exclude,args.logs,args.recording_cwd,args.dev_end,
                        source_mode=args.source,root=args.root,repo_id=args.repo_id,protocol=args.protocol)
        print(json.dumps(source["episodes"],ensure_ascii=False))
    elif args.action == "plan":
        output = args.output or Path(protocol_context(args.protocol)["spec"]["raw_parent"])
        commands = plan(selections(args.review_dir,protocol=args.protocol),args.review_dir,output)
        if not commands:
            print("# Both merges already exist. Run handover_v3.py verify with the same output.")
        for command in commands:
            print(render(command,args.shell))
    else:
        output = args.output or Path(protocol_context(args.protocol)["spec"]["raw_parent"])
        result = verify(args.review_dir,output,protocol=args.protocol)
        print(json.dumps(result["counts"]))


if __name__ == "__main__":
    main()
