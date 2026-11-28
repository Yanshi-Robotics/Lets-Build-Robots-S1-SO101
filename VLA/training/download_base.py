"""Fetch pinned public model files with verified, resumable, bounded downloads.

This prepares files only: no model is created and no inference or training runs.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import urllib.error
import urllib.request

BASE_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
BACKBONE = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_name(path.name + ".next")
    stage.write_text(json.dumps(value, indent=2) + "\n")
    stage.replace(path)

def file_digest(path, kind="sha256"):
    with Path(path).open("rb") as stream:
        if kind == "git-sha1":
            digest = hashlib.sha1(f"blob {Path(path).stat().st_size}\0".encode())
            while chunk := stream.read(1024 * 1024): digest.update(chunk)
            return digest.hexdigest()
        return hashlib.file_digest(stream, kind).hexdigest()

def verify(path, item):
    path = Path(path)
    if not path.is_file(): return False
    if path.stat().st_size != item["size"]: return False
    return file_digest(path, item["hashKind"]) == item["expectedHash"]

def retry(operation, deadline):
    for attempt in range(3):
        if time.monotonic() >= deadline: raise TimeoutError("Download round reached its ten-minute limit")
        try: return operation()
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
            if isinstance(error, urllib.error.HTTPError) and error.code not in (408, 429, 500, 502, 503, 504): raise
            if attempt == 2: raise
            time.sleep(min((2, 5)[attempt], max(0, deadline - time.monotonic())))

def repository_plan(repo, revision, path, deadline):
    url = f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
    def metadata():
        with urllib.request.urlopen(url, timeout=20) as response: return json.load(response)
    info = retry(metadata, deadline)
    files = []
    for row in info["siblings"]:
        name = row["rfilename"]
        if not name.endswith((".json", ".safetensors", ".txt", ".model", ".tiktoken")): continue
        if Path(name).is_absolute() or ".." in Path(name).parts: raise ValueError("Unsafe model file path")
        lfs = row.get("lfs")
        files.append({"name":name, "size":row.get("size", (lfs or {}).get("size")),
                      "hashKind":"sha256" if lfs else "git-sha1",
                      "expectedHash":lfs["sha256"] if lfs else row["blobId"], "status":"pending"})
    if not files or any(x["size"] is None for x in files): raise ValueError("Official file sizes or hashes are missing")
    return {"id":repo, "revision":info["sha"], "path":str(path), "files":files}

def download_one(repository, item, deadline):
    destination = Path(repository["path"]) / item["name"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not verify(destination, item): raise ValueError(f"Preserved mismatching file: {item['name']}; choose a new destination")
        return file_digest(destination)
    partial = destination.with_name(destination.name + ".partial")
    url = f"https://huggingface.co/{repository['id']}/resolve/{repository['revision']}/{item['name']}"
    def transfer():
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > item["size"]: raise ValueError("Preserved oversized partial file; choose a new destination")
        if offset == item["size"]: return
        request = urllib.request.Request(url, headers={"Range":f"bytes={offset}-"} if offset else {})
        with urllib.request.urlopen(request, timeout=60) as response:
            if offset and (response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")):
                raise ValueError("Server did not honor resume; the partial file was preserved")
            with partial.open("ab" if offset else "xb") as out:
                while chunk := response.read(1024 * 1024):
                    if time.monotonic() >= deadline: raise TimeoutError("Download round reached its ten-minute limit")
                    out.write(chunk)
    retry(transfer, deadline)
    if not verify(partial, item): raise ValueError(f"Downloaded hash or size mismatch: {item['name']}; partial preserved")
    if destination.exists(): raise ValueError("Destination appeared during download; preserved both files")
    partial.replace(destination)
    return file_digest(destination)

def inspect(plan):
    return {"complete":all(verify(Path(repo["path"]) / item["name"], item) for repo in plan["repositories"] for item in repo["files"]),
            "missingOrInvalid":[f"{repo['id']}:{item['name']}" for repo in plan["repositories"] for item in repo["files"] if not verify(Path(repo["path"]) / item["name"], item)],
            "model_created":False, "training_run":False}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("models/smolvla-base"))
    parser.add_argument("--backbone", type=Path, default=Path("models/smolvlm2-500m"))
    parser.add_argument("--manifest", type=Path, default=Path("models/smolvla-provenance.json"))
    parser.add_argument("--plan", type=Path, default=Path("models/smolvla-download-plan.json"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text()) if args.plan.exists() else None
    if plan:
        if plan["repositories"][0]["revision"] != BASE_REVISION: raise ValueError("Existing plan uses a different base revision")
        for repo, path in zip(plan["repositories"], (args.base, args.backbone)):
            if Path(repo["path"]).resolve() != path.resolve(): raise ValueError("Destination differs from the frozen download plan")
    if args.check_only:
        result = inspect(plan) if plan else {"complete":False, "reason":"No frozen file plan; metadata must be resolved first", "model_created":False, "training_run":False}
        print(json.dumps(result, indent=2))
        return 0 if result["complete"] else 2
    deadline = time.monotonic() + 600
    def timeout(_signum, _frame): raise TimeoutError("Download round reached its ten-minute limit; progress preserved")
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(600)
    if plan is None:
        previous = json.loads(args.manifest.read_text()) if args.manifest.exists() else None
        if previous and previous["base"]["revision"] != BASE_REVISION: raise ValueError("Existing provenance uses a different base revision")
        plan = {"schemaVersion":1, "status":"partial", "repositories":[], "model_created":False, "training_run":False}
        # Freeze both revisions before the first large transfer.
        plan["repositories"] = [repository_plan("lerobot/smolvla_base", BASE_REVISION, args.base, deadline),
                                repository_plan(BACKBONE, previous["backbone"]["revision"] if previous else "main", args.backbone, deadline)]
        atomic_json(args.plan, plan)
    try:
        for repo in plan["repositories"]:
            for item in repo["files"]:
                item["sha256"] = download_one(repo, item, deadline)
                item["status"] = "verified"
                atomic_json(args.plan, plan)
                print(json.dumps({"repository":repo["id"], "file":item["name"], "status":"verified"}), flush=True)
        result = inspect(plan)
        if not result["complete"]: raise ValueError("Model package remains incomplete")
        plan["status"] = "verified"
        atomic_json(args.plan, plan)
        provenance = {"base":{k:plan["repositories"][0][k] for k in ("id", "revision", "path")},
                      "backbone":{k:plan["repositories"][1][k] for k in ("id", "revision", "path")},
                      "filePlan":str(args.plan), "filePlanSha256":file_digest(args.plan), "model_created":False, "training_run":False}
        atomic_json(args.manifest, provenance)
        print(json.dumps(result, indent=2))
        return 0
    except Exception as error:
        plan["status"] = "partial"
        plan["lastErrorType"] = type(error).__name__
        atomic_json(args.plan, plan)
        raise
    finally:
        if hasattr(signal, "SIGALRM"): signal.alarm(0)

if __name__ == "__main__": raise SystemExit(main())
