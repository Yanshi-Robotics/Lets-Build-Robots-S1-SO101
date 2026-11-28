"""Retain post-recording operator settings beside native dataset metadata."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

KIND = "native-dataset-and-operator-declaration"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def retain(directory, payload, extension):
    digest = hashlib.sha256(payload).hexdigest()
    path = directory/(digest+extension)
    directory.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("Previously retained recording evidence changed")
    else:
        with NamedTemporaryFile(dir=directory,delete=False) as tmp:
            tmp.write(payload)
        Path(tmp.name).replace(path)
    return {"path":str(path.resolve()),"sha256":digest}


def evidence_bytes(item):
    payload = Path(item["path"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != item["sha256"]:
        raise ValueError("Saved metadata or operator declaration changed")
    return payload


def settings(review, cameras_file, robot, teleop, *, use_degrees, snack=None):
    if use_degrees is not True:
        raise ValueError("Confirm that both arms actually used degree units during recording")
    camera_bytes = cameras_file.read_bytes()
    cameras = json.loads(camera_bytes.decode("utf-8-sig"))
    if set(cameras) != {"top","wrist"} or any(not isinstance(v,dict) for v in cameras.values()):
        raise ValueError("Declare the actual top/wrist camera JSON used for this recording")
    for c in cameras.values():
        # The native 0.6.1 OpenCV default when the supplied JSON omits color_mode.
        c.setdefault("color_mode","rgb")
    arms = {}
    for key,values,kind in (("robot",robot,"so101_follower"),("teleop",teleop,"so101_leader")):
        if any(not isinstance(values.get(k),str) or not values[k].strip() for k in ("port","id","calibration_dir")):
            raise ValueError("Confirm the actual port, calibration directory and ID of both arms")
        arms[key] = dict(type=kind,port=values["port"],id=values["id"],
                         calibration_dir=str(Path(values["calibration_dir"]).expanduser().resolve()),use_degrees=True)
    if arms["robot"]["port"] == arms["teleop"]["port"]:
        raise ValueError("Leader and Follower require distinct physical ports")
    arms["robot"]["cameras"] = cameras
    declaration = {"kind":KIND,"scope":snack or "shared","robot":arms["robot"],"teleop":arms["teleop"],
                   "camera_file":str(cameras_file.resolve()),"camera_file_sha256":hashlib.sha256(camera_bytes).hexdigest()}
    review = review.resolve()
    pointer = retain(review/"declarations",json.dumps(declaration,ensure_ascii=False,indent=2).encode(),".json")
    link = (review/snack if snack else review)/"declared-settings.json"
    link.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=link.parent,delete=False) as tmp:
        tmp.write(json.dumps(pointer).encode())
    Path(tmp.name).replace(link)
    return pointer


def declaration_pointer(review,snack):
    specific = review/snack/"declared-settings.json"
    default = review/"declared-settings.json"
    path = specific if specific.exists() else default
    return read(path) if path.is_file() else None


def snapshot(evidence, root, repo_id, expected_task, name):
    declaration = json.loads(evidence_bytes(evidence["settings"]))
    info = json.loads(evidence_bytes(evidence["native_info"]))
    import io
    import pyarrow.parquet as pq
    tasks = list(pq.read_table(io.BytesIO(evidence_bytes(evidence["native_tasks"]))).to_pandas().index)
    if tasks != [expected_task]:
        raise ValueError("The original native tasks.parquet does not match this snack")
    if declaration.get("kind") != KIND or declaration["scope"] not in ("shared",name):
        raise ValueError("The post-recording declaration belongs to a different snack")
    formats = {info["features"]["observation.images."+k]["dtype"] for k in ("top","wrist")}
    if len(formats)!=1 or not formats.issubset({"video","image"}):
        raise ValueError("Expected matching top/wrist video or image data in the native dataset")
    return {"_source":KIND,"robot":declaration["robot"],"teleop":declaration["teleop"],
            "dataset":{"repo_id":repo_id,"root":str(root),"single_task":tasks[0],"fps":info["fps"],"video":"video" in formats}},info


def capture(review,snack,root,repo_id,task,pointer):
    directory = review/snack/"native-metadata"
    evidence = {"kind":KIND,"settings":pointer,
                "native_info":retain(directory,(root/"meta/info.json").read_bytes(),".json"),
                "native_tasks":retain(directory,(root/"meta/tasks.parquet").read_bytes(),".parquet")}
    cfg,info = snapshot(evidence,root,repo_id,task,snack)
    return cfg,info,evidence


def same_recording_setup(actual, declared):
    for section in ("robot","teleop"):
        for k,v in declared[section].items():
            if k != "cameras" and actual[section].get(k) != v:
                return False
    for name,fields in declared["robot"]["cameras"].items():
        previous = actual["robot"]["cameras"][name]
        for k,v in fields.items():
            if previous.get(k, "rgb" if k=="color_mode" else None) != v:
                return False
    return all(actual["dataset"].get(k)==v for k,v in declared["dataset"].items())
