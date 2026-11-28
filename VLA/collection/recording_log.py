"""Read the configuration and saved episode range of a native LeRobot 0.6.1 recording."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import re
import tempfile
from pathlib import Path

from filelock import FileLock


def read_terminal_log(path):
    raw = Path(path).read_bytes()
    # Windows PowerShell 5.1 Tee-Object uses UTF-16 with a BOM. PowerShell 7 uses UTF-8.
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", raw.decode(encoding))
    return text.replace("\r\n", "\n").replace("\r", "\n"), hashlib.sha256(raw).hexdigest()


class LoggedPaths(ast.NodeTransformer):
    def visit_Call(self, node):
        if (not isinstance(node.func, ast.Name) or node.func.id not in {"PosixPath", "WindowsPath"}
                or len(node.args) != 1 or node.keywords or not isinstance(node.args[0], ast.Constant)
                or not isinstance(node.args[0].value, str)):
            raise ValueError("Unexpected expression in the native recording log")
        return node.args[0]


def read_recording(path, cwd, *, skip_unstarted=False):
    text, fingerprint = read_terminal_log(path)
    episodes = [int(n) for n in re.findall(r"(?m)^INFO [^\n]*\sRecording episode (\d+)\s*$", text)]
    if skip_unstarted and not episodes:
        return None
    lines = text.splitlines()
    heads = [i for i,line in enumerate(lines) if re.search(r"\brecord\.py:\d+ +\{'dataset':|_record\.py:\d+ +\{'dataset':", line)]
    if len(heads) != 1:
        raise ValueError("Expect one complete native lerobot-record configuration in each log")
    first = heads[0]
    body = [lines[first][lines[first].index("{"):]]
    for line in lines[first+1:]:
        if not line.startswith((" ", "}")):
            break
        body.append(line)
    # pprint(asdict(cfg)) emits Python pathlib and Enum reprs, not JSON.
    expr = re.sub(r"<(?:ColorMode|Cv2Rotation|Cv2Backends)\.\w+: (-?\d+|'[a-z]+')>", r"\1", "\n".join(body))
    try:
        cfg = ast.literal_eval(LoggedPaths().visit(ast.parse(expr, mode="eval")))
    except (ValueError, SyntaxError) as exc:
        raise ValueError("Incomplete or unsupported native recording configuration") from exc
    def connected(device):
        if not re.search(r"^INFO [^\n]*\s" + re.escape(device) + r" connected\.\s*$", text, re.MULTILINE):
            raise ValueError(f"The recording log lacks the connection event for {device}")
    robot, leader, data = cfg["robot"], cfg["teleop"], cfg["dataset"]
    connected(f'{robot["id"]} SOFollower')
    connected(f'{leader["id"]} SOLeader')
    for arm in (robot, leader):
        if not arm.get("calibration_dir"):
            raise ValueError("Record the calibration directory for both the leader and follower")
        arm["calibration_dir"] = str((Path(cwd)/arm["calibration_dir"]).resolve())
    for camera in robot["cameras"].values():
        connected(f'OpenCVCamera({camera["index_or_path"]})')
        if isinstance(camera["index_or_path"], str):
            camera["index_or_path"] = str((Path(cwd)/camera["index_or_path"]).absolute())
        camera["type"] = "opencv"
    # The SO-100/101 aliases use the same registered classes in 0.6.1.
    robot["type"], leader["type"] = "so101_follower", "so101_leader"
    if not data.get("root") or data.get("no_stamp") is not True or data.get("push_to_hub") is not False:
        raise ValueError("A recorded explicit local dataset root, no_stamp=true and push_to_hub=false are required")
    data["root"] = str((Path(cwd)/data["root"]).resolve())
    if type(data.get("num_episodes")) is not int or data["num_episodes"] < 1 or type(cfg.get("resume")) is not bool:
        raise ValueError("Recording log lacks an explicit invocation mode and episode count")
    if not episodes or any(b not in (a,a+1) for a,b in zip(episodes,episodes[1:])):
        raise ValueError("Missing or discontinuous Recording episode events")
    return cfg, episodes, fingerprint


def recording_identity(cfg):
    cfg = copy.deepcopy(cfg)
    cfg["dataset"].pop("num_episodes")
    cfg.pop("resume")
    return cfg


def read_sessions(source_dir):
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(source_dir.glob("sessions/[0-9]*/receipt.json"))]


def verify_sessions(source, total=None, *, recorded=None, identity=recording_identity):
    sessions = source.get("recording_sessions")
    if sessions is None:
        return
    if not sessions:
        raise ValueError("Missing native recording receipts")
    saved = recorded if recorded is not None else json.loads(Path(source["recording_config"]).read_text(encoding="utf-8"))
    count = 0
    for i,session in enumerate(sessions):
        cfg, mentions, fingerprint = read_recording(Path(session["log"]), session["cwd"])
        first, stop = session["first"], session["stop"]
        if (fingerprint != session["sha256"] or (i == 0 and saved != cfg)
                or identity(saved) != identity(cfg)
                or cfg["resume"] != bool(i) or first != count or first != mentions[0]
                or not first < stop <= mentions[-1]+1 or stop < mentions[-1]
                or stop-first > cfg["dataset"]["num_episodes"]):
            raise ValueError("Recording sessions disagree with the log, raw member range or original configuration")
        count = stop
    if total is not None and count != total:
        raise ValueError("Saved episodes have not all been registered from native recording logs")


def register(directory, batch, log_path, cwd):
    if __package__:
        from .handover_v2 import SCHEDULE, PROTOCOL, create_review
        from .record_config import validate_recording_config
    else:
        from handover_v2 import SCHEDULE, PROTOCOL, create_review
        from record_config import validate_recording_config
    if (batch,1) not in SCHEDULE:
        raise ValueError("Unknown scheduled batch")
    directory, log_path, cwd = Path(directory).resolve(), Path(log_path).resolve(strict=True), Path(cwd).resolve(strict=True)
    cfg, episodes, fingerprint = read_recording(log_path,cwd)
    ds = cfg["dataset"]
    raw = Path(ds["root"])
    task = next(s["instruction"] for s in PROTOCOL["snacks"] if s["id"] == SCHEDULE[batch,1]["snack"])
    if ds["single_task"] != task or not ds.get("repo_id") or "/" not in ds["repo_id"]:
        raise ValueError("Recording task/repo_id differs from the selected batch")
    validate_recording_config(cfg,resume=True)
    if not cfg["robot"]["use_degrees"] or any(c.get("color_mode") != "rgb" for c in cfg["robot"]["cameras"].values()):
        raise ValueError("This protocol requires recorded degree units and RGB views")
    total = json.loads((raw/"meta/info.json").read_text())["total_episodes"]
    if type(total) is not int:
        raise ValueError("Invalid saved raw episode count")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory)+".lock"):
        if not directory.exists():
            create_review(directory)
        if not (directory/"review.csv").is_file() or (directory/"manifest.draft.json").exists():
            raise ValueError("Use a dedicated native review directory")
        source_dir = directory/"sources"/batch
        source_dir.mkdir(parents=True, exist_ok=True)
        record_path = source_dir/"recording.json"
        for other in directory.glob("sources/*/recording.json"):
            existing = json.loads(other.read_text(encoding="utf-8"))["dataset"]
            if other != record_path and (Path(existing["root"]) == raw or existing["repo_id"] == ds["repo_id"]):
                raise ValueError("Another batch already owns this raw root or repo ID")
        previous = read_sessions(source_dir)
        if previous:
            verify_sessions({"recording_config":record_path,"recording_sessions":previous})
            if any(row["sha256"] == fingerprint for row in previous):
                return next(row for row in previous if row["sha256"] == fingerprint)
        first = previous[-1]["stop"] if previous else 0
        if (episodes[0] != first or cfg["resume"] != bool(previous) or total <= first
                or total-first > ds["num_episodes"] or total not in (episodes[-1],episodes[-1]+1)):
            raise ValueError("Register each recording after it finishes, before the next resume; saved range must agree with the log")
        if record_path.exists():
            if recording_identity(json.loads(record_path.read_text())) != recording_identity(cfg):
                raise ValueError("Recording identity or device settings changed within the batch")
        root = source_dir/"sessions"
        root.mkdir(exist_ok=True)
        final = root/f"{len(previous):04d}"
        meta = {"first":first,"stop":total,"sha256":fingerprint,"cwd":str(cwd),"log":str(final/"terminal.log")}
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp)/"session"
            stage.mkdir()
            raw_log = log_path.read_bytes()
            if hashlib.sha256(raw_log).hexdigest() != fingerprint:
                raise ValueError("Recording log changed during registration")
            (stage/"terminal.log").write_bytes(raw_log)
            (stage/"receipt.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
            if not record_path.exists():
                snapshot = Path(tmp)/"recording.json"
                snapshot.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
                snapshot.replace(record_path)
            stage.rename(final)
        return meta
