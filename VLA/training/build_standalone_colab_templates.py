#!/usr/bin/env python3
"""Deterministically build the 3 standalone SO-101 V2 cross-cloud Colab notebooks.

Upgrades `smolvla_so101_train_template.ipynb`, `pi05_so101_colab_template.ipynb`,
and `groot_n17_so101_colab_template.ipynb` to full V2 engineering parity with
`vla_sorting_v2_serial_colab.ipynb`:
  - Embeds canonical repo V2 scripts (`run_smolvla_v2_train.py`,
    `run_pi05_v2_train.py`, `eval_dev_and_probe.py`) with gzip+base64 & SHA-256 locks.
  - Watchdog v2 (`600 s` normal / `1800 s` checkpoint upload silence window + 60 s heartbeat).
  - Two-tier DiskGuard v3 (`scheduler_state.json` atomic sentinel + Hub-verified rolling cleanup).
  - Schema v3 `eval_dev_and_probe.py --stream-hub-tags` evaluation & winner promotion
    (plus `--check-bf16-parity` for GR00T N1.7).
  - Native `lerobot-rollout` local pullback & hardware inference printout (zero `lerobot-record`).
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"

CANONICAL_SCRIPTS: dict[str, Path] = {
    "run_smolvla_v2_train.py": REPO_ROOT / "VLA" / "training" / "run_smolvla_v2_train.py",
    "run_pi05_v2_train.py": REPO_ROOT / "VLA" / "training" / "run_pi05_v2_train.py",
    "eval_dev_and_probe.py": REPO_ROOT / "VLA" / "evaluation" / "eval_dev_and_probe.py",
}


def _encode_script(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    gz = gzip.compress(raw, compresslevel=9, mtime=0)
    return base64.b64encode(gz).decode("ascii"), digest


def _to_lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def _make_nb(name: str, cells: list[tuple[str, str]]) -> dict[str, Any]:
    out_cells = []
    for kind, src in cells:
        cell: dict[str, Any] = {
            "cell_type": kind,
            "metadata": {},
            "source": _to_lines(src),
        }
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        out_cells.append(cell)
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "name": name,
                "provenance": [],
                "gpuType": "A100",
            },
            "accelerator": "GPU",
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "cells": out_cells,
    }


def _shared_cell3(embed_names: list[str], *, diverge_loss: float) -> str:
    b64_map: dict[str, str] = {}
    sha_map: dict[str, str] = {}
    for name in embed_names:
        b64, sha = _encode_script(CANONICAL_SCRIPTS[name])
        b64_map[name] = b64
        sha_map[name] = sha

    body = r'''#@title 3. 解包 SHA-256 锁定 V2 脚本 + Watchdog v2 + DiskGuard v3 + Schema v3 流式选优引擎
import base64
import gzip
import hashlib
import json
import math
import os
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

EMBEDDED_SCRIPTS_B64 = __B64__

EMBEDDED_SCRIPTS_SHA256 = __SHA__

RUNTIME_DIR = WORK_DIR / "v2_runtime"
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
for _fname, _b64 in EMBEDDED_SCRIPTS_B64.items():
    _raw = gzip.decompress(base64.b64decode(_b64.encode("ascii")))
    _digest = hashlib.sha256(_raw).hexdigest()
    if _digest != EMBEDDED_SCRIPTS_SHA256[_fname]:
        raise RuntimeError(f"Embedded script SHA-256 mismatch for {_fname}: {_digest} != {EMBEDDED_SCRIPTS_SHA256[_fname]}")
    (RUNTIME_DIR / _fname).write_bytes(_raw)

EVAL_V2_SCRIPT = RUNTIME_DIR / "eval_dev_and_probe.py"
SMOLVLA_V2_SCRIPT = RUNTIME_DIR / "run_smolvla_v2_train.py"
PI05_V2_SCRIPT = RUNTIME_DIR / "run_pi05_v2_train.py"
print(
    "[V2 Runtime SHA-256 PASS] "
    + ", ".join(f"{k}={v[:12]}" for k, v in sorted(EMBEDDED_SCRIPTS_SHA256.items()))
)

PHOTOMETRIC_ONLY_TFS = (
    '{"brightness":{"weight":1.0,"type":"ColorJitter","kwargs":{"brightness":[0.8,1.2]}},'
    '"contrast":{"weight":1.0,"type":"ColorJitter","kwargs":{"contrast":[0.8,1.2]}},'
    '"saturation":{"weight":1.0,"type":"ColorJitter","kwargs":{"saturation":[0.5,1.5]}},'
    '"hue":{"weight":1.0,"type":"ColorJitter","kwargs":{"hue":[-0.05,0.05]}},'
    '"sharpness":{"weight":1.0,"type":"SharpnessJitter","kwargs":{"sharpness":[0.5,1.5]}}}'
)

STEP_RE = re.compile(
    r"step:(?P<step>\d+(?:\.\d+)?[kKmM]?).*?"
    r"loss:(?P<loss>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|nan|inf|-inf)"
    r"(?:.*?grdn:(?P<grdn>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|nan|inf|-inf))?",
    re.IGNORECASE,
)


def _parse_step_num(raw: str) -> int:
    s = raw.strip().lower()
    if s.endswith("k"):
        return int(round(float(s[:-1]) * 1000))
    if s.endswith("m"):
        return int(round(float(s[:-1]) * 1_000_000))
    return int(float(s))


def _query_gpu_used_gib() -> float:
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        return float(q.stdout.strip().splitlines()[0].strip()) / 1024.0
    except Exception:
        return 0.0


def _terminate_proc_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=10)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()


def _fetch_remote_tags_safe(output_repo_id: str | None) -> set[str]:
    if not output_repo_id:
        return set()
    try:
        refs = HfApi().list_repo_refs(output_repo_id, repo_type="model")
        return {t.name for t in refs.tags}
    except Exception:
        return set()


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def run_disk_guard_v3(
    checkpoints_root: Path,
    remote_tags: set[str],
    *,
    work_dir: Path = WORK_DIR,
    max_local_ckpts: int = 2,
    low_disk_gb: float = 60.0,
) -> list[tuple[str, str, int]]:
    """Two-tier DiskGuard v3 guarded by atomic `training_state/scheduler_state.json` + HF Hub tags."""
    actions: list[tuple[str, str, int]] = []
    if not checkpoints_root.is_dir():
        return actions
    numeric_dirs = sorted(
        [d for d in checkpoints_root.iterdir() if d.is_dir() and d.name.isdigit()],
        key=lambda p: int(p.name),
    )
    if len(numeric_dirs) < 2:
        return actions
    newest = numeric_dirs[-1]
    if not (newest / "training_state" / "scheduler_state.json").is_file():
        return actions

    for old_dir in numeric_dirs[:-1]:
        if old_dir.name not in remote_tags:
            continue
        ts_dir = old_dir / "training_state"
        if ts_dir.is_dir():
            freed = _dir_size_bytes(ts_dir)
            shutil.rmtree(ts_dir, ignore_errors=True)
            actions.append((old_dir.name, "prune_training_state", freed))

    keep_n = max(1, int(max_local_ckpts))
    free_gb = shutil.disk_usage(work_dir).free / (1024 ** 3)
    if len(numeric_dirs) > keep_n or free_gb < low_disk_gb:
        candidates = numeric_dirs[:-keep_n] if len(numeric_dirs) > keep_n else numeric_dirs[:-1]
        for old_dir in candidates:
            if old_dir.name not in remote_tags:
                continue
            if old_dir.is_dir():
                freed = _dir_size_bytes(old_dir)
                shutil.rmtree(old_dir, ignore_errors=True)
                actions.append((old_dir.name, "prune_full_ckpt_hub_verified", freed))
    return actions


def run_train_with_watchdog(
    cmd: list[str],
    log_path: Path,
    *,
    checkpoints_root: Path | None = None,
    output_repo_id: str | None = None,
    max_local_ckpts: int = 2,
    max_idle_sec: float = 600.0,
    upload_idle_sec: float = 1800.0,
    diverge_step: int = 3000,
    diverge_loss: float = __DIVERGE_LOSS__,
    max_grad_norm: float = 100.0,
    grad_spike_patience: int = 20,
    is_smoke: bool = False,
) -> dict:
    """Watchdog v2: 600 s normal / 1800 s upload silence window + 60 s heartbeat + DiskGuard v3."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_XET_HIGH_PERFORMANCE"] = "1"
    print("执行命令:", shlex.join(cmd))
    print("-" * 80)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
        start_new_session=True,
    )
    q_lines: queue.Queue[str | None] = queue.Queue()

    def _reader() -> None:
        assert proc.stdout is not None
        for ln in proc.stdout:
            q_lines.put(ln)
        q_lines.put(None)

    threading.Thread(target=_reader, daemon=True).start()

    start_t = time.monotonic()
    last_out_t = start_t
    last_hb_t = start_t
    last_vram_t = start_t
    last_dg_t = start_t
    in_upload_window = False
    peak_vram_gib = _query_gpu_used_gib()
    loss_window: deque[float] = deque(maxlen=20)
    high_grad_streak = 0
    last_step = 0
    last_loss: float | None = None
    abort_reason: str | None = None

    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n{shlex.join(cmd)}\n")
        lf.flush()
        while True:
            now = time.monotonic()
            if now - last_vram_t >= (5.0 if is_smoke else 30.0):
                peak_vram_gib = max(peak_vram_gib, _query_gpu_used_gib())
                last_vram_t = now
            try:
                line = q_lines.get(timeout=5.0)
            except queue.Empty:
                now = time.monotonic()
                idle_limit = upload_idle_sec if in_upload_window else max_idle_sec
                idle_sec = now - last_out_t
                if now - last_hb_t >= 60.0:
                    free_gb = shutil.disk_usage(WORK_DIR).free / (1024 ** 3)
                    print(
                        f"[Watchdog v2 heartbeat] step={last_step} | idle={idle_sec:.0f}s/{idle_limit:.0f}s "
                        f"(upload_win={in_upload_window}) | peak_vram={peak_vram_gib:.1f} GiB | free_disk={free_gb:.1f} GB",
                        flush=True,
                    )
                    last_hb_t = now
                if checkpoints_root is not None and output_repo_id and (now - last_dg_t >= 60.0):
                    tags = _fetch_remote_tags_safe(output_repo_id)
                    for step_tag, act, freed in run_disk_guard_v3(checkpoints_root, tags, max_local_ckpts=max_local_ckpts):
                        print(f"[DiskGuard v3] {act} step={step_tag} freed={freed / (1024**3):.2f} GB", flush=True)
                    last_dg_t = now
                if idle_sec > idle_limit:
                    abort_reason = f"WATCHDOG_IDLE_TIMEOUT: {idle_sec:.0f}s > {idle_limit:.0f}s"
                    print(f"\n[熔断中止] {abort_reason}", flush=True)
                    _terminate_proc_group(proc)
                    break
                if proc.poll() is not None:
                    break
                continue

            if line is None:
                break
            last_out_t = time.monotonic()
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()

            low = line.lower()
            if "outofmemoryerror" in low or "cuda out of memory" in low or "cuda error: out of memory" in low:
                abort_reason = "WATCHDOG_CUDA_OOM"
                print(f"\n[熔断中止] {abort_reason}", flush=True)
                _terminate_proc_group(proc)
                break
            if any(k in low for k in ("checkpoint policy after step", "saving checkpoint", "pushing checkpoint", "upload_folder")):
                if not in_upload_window:
                    in_upload_window = True
                    print(f"[Watchdog v2] 进入检查点落盘/上传窗口 -> max_idle 放宽至 {upload_idle_sec:.0f} s", flush=True)

            m = STEP_RE.search(line)
            if m:
                in_upload_window = False
                last_step = _parse_step_num(m.group("step"))
                loss_raw = m.group("loss").lower()
                if loss_raw in ("nan", "inf", "-inf"):
                    abort_reason = f"WATCHDOG_NONFINITE_LOSS: step={last_step} loss={loss_raw}"
                    _terminate_proc_group(proc)
                    break
                last_loss = float(loss_raw)
                loss_window.append(last_loss)
                if not is_smoke and last_step >= diverge_step and len(loss_window) == loss_window.maxlen:
                    mean_l = sum(loss_window) / len(loss_window)
                    if mean_l > diverge_loss:
                        abort_reason = f"WATCHDOG_LOSS_DIVERGED: step={last_step} avg={mean_l:.4f} > {diverge_loss}"
                        _terminate_proc_group(proc)
                        break
                if m.group("grdn"):
                    grdn_raw = m.group("grdn").lower()
                    if grdn_raw in ("nan", "inf", "-inf"):
                        abort_reason = f"WATCHDOG_NONFINITE_GRAD: step={last_step} grdn={grdn_raw}"
                        _terminate_proc_group(proc)
                        break
                    if float(grdn_raw) > max_grad_norm:
                        high_grad_streak += 1
                        if high_grad_streak >= grad_spike_patience:
                            abort_reason = f"WATCHDOG_GRAD_EXPLOSION: {high_grad_streak}x > {max_grad_norm}"
                            _terminate_proc_group(proc)
                            break
                    else:
                        high_grad_streak = 0
                if checkpoints_root is not None and output_repo_id and (time.monotonic() - last_dg_t >= 45.0):
                    tags = _fetch_remote_tags_safe(output_repo_id)
                    for step_tag, act, freed in run_disk_guard_v3(checkpoints_root, tags, max_local_ckpts=max_local_ckpts):
                        print(f"[DiskGuard v3] {act} step={step_tag} freed={freed / (1024**3):.2f} GB", flush=True)
                    last_dg_t = time.monotonic()

    rc = proc.wait(timeout=30)
    peak_vram_gib = max(peak_vram_gib, _query_gpu_used_gib())
    elapsed_sec = round(time.monotonic() - start_t, 1)
    if abort_reason:
        raise RuntimeError(f"{abort_reason} (elapsed={elapsed_sec}s, last_step={last_step}, peak_vram={peak_vram_gib:.1f} GiB)")
    if rc != 0:
        raise RuntimeError(f"训练进程异常退出 rc={rc} (elapsed={elapsed_sec}s, last_step={last_step}, log={log_path})")
    return {"exit_code": rc, "elapsed_sec": elapsed_sec, "last_step": last_step, "last_loss": last_loss, "peak_vram_gib": round(peak_vram_gib, 2)}


def resolve_resume_state(output_repo_id: str, output_dir: Path, target_steps: int) -> dict:
    """Inspect HF Hub & local checkpoints (`scheduler_state.json`) to return fresh / resume / already_trained."""
    remote_step = 0
    if output_repo_id:
        try:
            from lerobot.common.train_utils import find_latest_hub_checkpoint

            latest_rel = find_latest_hub_checkpoint(output_repo_id)
            if latest_rel:
                tail = latest_rel.rstrip("/").split("/")[-1]
                if tail.isdigit():
                    remote_step = int(tail)
        except Exception:
            remote_step = 0

    local_step = 0
    local_cfg: Path | None = None
    ckpts_dir = output_dir / "checkpoints"
    if ckpts_dir.is_dir():
        nums = sorted([d for d in ckpts_dir.iterdir() if d.is_dir() and d.name.isdigit()], key=lambda p: int(p.name))
        for d in reversed(nums):
            cfg = d / "pretrained_model" / "train_config.json"
            sch = d / "training_state" / "scheduler_state.json"
            if cfg.is_file() and sch.is_file():
                local_step = int(d.name)
                local_cfg = cfg
                break

    if max(local_step, remote_step) >= int(target_steps):
        print(f"[续训] 已完成目标步数 ({max(local_step, remote_step)} >= {target_steps})，跳过重复训练直奔 Cell 6 选优。")
        return {"mode": "already_trained", "latest_step": max(local_step, remote_step), "resume_cfg": None}

    if local_cfg is not None and local_step >= remote_step:
        print(f"[续训] 检测到本地完整检查点：{local_step:06d}")
        return {"mode": "resume_local", "latest_step": local_step, "resume_cfg": local_cfg}

    if remote_step > 0 and output_repo_id:
        try:
            from lerobot.common.train_utils import resolve_resume_checkpoint

            ckpt_dir = resolve_resume_checkpoint(output_repo_id, output_dir)
            cfg_path = ckpt_dir / "pretrained_model" / "train_config.json"
            if cfg_path.is_file():
                print(f"[续训] 已从 HF Hub 拉回最新检查点：{ckpt_dir} (step={remote_step:06d})")
                return {"mode": "resume_hub", "latest_step": remote_step, "resume_cfg": cfg_path}
        except Exception as exc:
            print(f"[续训] HF Hub 拉回检查点失败（将从头开训）：{exc}")

    return {"mode": "fresh", "latest_step": 0, "resume_cfg": None}


def _materialize_best_pretrained_dir(output_dir: Path, output_repo_id: str, best_step: int, tmp_parent: Path) -> tuple[Path, Path | None]:
    tag = f"{best_step:06d}"
    local_cand = output_dir / "checkpoints" / tag / "pretrained_model"
    if (local_cand / "config.json").is_file() and (
        (local_cand / "model.safetensors").is_file() or (local_cand / "model.safetensors.index.json").is_file()
    ):
        return local_cand, None
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"best_{tag}_", dir=str(tmp_parent)))
    snapshot_download(
        repo_id=output_repo_id,
        repo_type="model",
        revision=tag,
        local_dir=str(tmp_dir),
        cache_dir=str(tmp_dir / ".hf_tmp_cache"),
        allow_patterns=[f"checkpoints/{tag}/pretrained_model/*", f"checkpoints/{tag}/pretrained_model/**"],
        ignore_patterns=["**/training_state/*", "training_state/*"],
    )
    return tmp_dir / "checkpoints" / tag / "pretrained_model", tmp_dir


def evaluate_checkpoints_v3_and_promote(
    checkpoints_root: Path,
    dev_repo_id: str,
    dev_revision: str | None,
    output_repo_id: str,
    private_repo: bool,
    out_dir: Path,
    *,
    seed: int = 42,
    push_best_to_hub: bool = True,
    stream_hub_tags: bool = True,
    bf16_inference: bool = False,
    check_bf16_parity: bool = False,
    copy_best_to: Path | None = None,
) -> dict:
    """Run canonical schema v3 `eval_dev_and_probe.py` across all checkpoints and promote best."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(EVAL_V2_SCRIPT),
        f"--checkpoints-root={checkpoints_root}",
        f"--dev-repo-id={dev_repo_id}",
        "--prompt-suite=sort_en3",
        f"--seed={seed}",
        "--num-seeds=3",
        f"--out-dir={out_dir}",
    ]
    if dev_revision:
        cmd.append(f"--dev-revision={dev_revision}")
    if output_repo_id and stream_hub_tags:
        cmd.extend([f"--hf-repo-id={output_repo_id}", "--stream-hub-tags"])
    if bf16_inference:
        cmd.append("--bf16-inference")
    print("[Schema v3 流式评测]", shlex.join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    curve_file = out_dir / "dev_curve.json"
    summary = json.loads(curve_file.read_text(encoding="utf-8"))
    best_step = summary.get("best_by_dev_mae")
    if best_step is None:
        return summary

    best_step_int = int(best_step)
    win_dir, tmp_win = _materialize_best_pretrained_dir(checkpoints_root.parent, output_repo_id, best_step_int, WORK_DIR)
    try:
        if check_bf16_parity:
            parity_dir = out_dir / "bf16_parity"
            p_cmd = [
                sys.executable,
                str(EVAL_V2_SCRIPT),
                f"--checkpoint={win_dir}",
                f"--dev-repo-id={dev_repo_id}",
                "--prompt-suite=sort_en3",
                f"--seed={seed}",
                "--num-seeds=1",
                "--check-bf16-parity",
                f"--out-dir={parity_dir}",
            ]
            if dev_revision:
                p_cmd.append(f"--dev-revision={dev_revision}")
            subprocess.run(p_cmd, check=True)

        if copy_best_to is not None and win_dir.is_dir():
            if copy_best_to.exists():
                shutil.rmtree(copy_best_to)
            copy_best_to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(win_dir, copy_best_to)

        if push_best_to_hub and output_repo_id:
            api = HfApi()
            api.create_repo(repo_id=output_repo_id, repo_type="model", private=private_repo, exist_ok=True)
            best_tag = f"best-step-{best_step_int:06d}"
            commit = api.upload_folder(
                folder_path=str(win_dir),
                repo_id=output_repo_id,
                repo_type="model",
                commit_message=f"Promote {best_tag} (V2 schema v3 sort_dev selection)",
            )
            api.upload_file(
                path_or_fileobj=str(curve_file),
                path_in_repo="dev_curve.json",
                repo_id=output_repo_id,
                repo_type="model",
                commit_message=f"Upload schema v3 dev_curve.json ({best_tag})",
            )
            api.create_tag(repo_id=output_repo_id, repo_type="model", tag=best_tag, revision=commit.oid, exist_ok=True)
            summary["promoted_hf_tag"] = best_tag
            summary["promoted_hf_commit"] = commit.oid
            summary["best_checkpoint_path"] = str(win_dir) if tmp_win is None else f"hf://{output_repo_id}@{best_tag}"
            curve_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"[HF 晋级 PASS] {output_repo_id}@{best_tag} (commit={commit.oid[:12]})", flush=True)
    finally:
        if tmp_win is not None and tmp_win.exists():
            shutil.rmtree(tmp_win, ignore_errors=True)
    return summary


def safe_disconnect_colab(auto_disconnect: bool, wait_sec: int = 60) -> None:
    if not (IS_COLAB and auto_disconnect):
        print("[提醒] 未启用自动断开；确认推仓/备份完成后请手动断开运行时止损 CU！")
        return
    print(f"[省 CU 自动止损] 全部产物已刷盘。将在 {wait_sec} 秒后自动调用 runtime.unassign()...")
    time.sleep(wait_sec)
    from google.colab import runtime
    runtime.unassign()
'''
    return (
        body.replace("__B64__", json.dumps(b64_map, indent=4, sort_keys=True))
        .replace("__SHA__", json.dumps(sha_map, indent=4, sort_keys=True))
        .replace("__DIVERGE_LOSS__", str(diverge_loss))
    )


def build_smolvla_template() -> dict[str, Any]:
    cell0 = """# 偃师造物 · EP20 SO-101 SmolVLA V2 跨云标准训练模板（LeRobot 0.6.1 · LeRobotDataset v3.0）

同一份 Notebook 零改代码支持 **Google Colab（A100 80/40 GB · G4 96 GB · L4 24 GB）**、**AutoDL（`/root/autodl-tmp`）** 与 **RunPod（`/workspace`）**。

- **V2 FP32 `lm_expert` 主权重修复**：Cell 3 内嵌带 SHA-256 校验锁的 `run_smolvla_v2_train.py`，在全新训练与 `--resume=true` 续训时均将全部可训练参数升为 FP32 主权重（冻结 VLM 维持 BF16，禁用 `--policy.use_amp=true` 规避 FP16 GradScaler 崩溃），彻底根治 V1 末期 `96.7%` BF16 梯度抹零。
- **数据吞吐与防坍缩**：`LeRobotDataset v3.0` + `MIN_DISTINCT_TASKS=3` + `--dataset.return_uint8=true` + `prefetch_factor=4` + `persistent_workers=true` + 5 项纯光度增强（禁用 `affine`），自动按显存档位匹配 `bs` 并同步 `scheduler_decay_steps == steps` 与 $\\sqrt{\\text{bs}}$ 学习率。
- **Watchdog v2 + DiskGuard v3 + Schema v3 选优**：正常 `600 s` / 检查点上传 `1800 s` 静默窗 + 60 s 心跳 + 两级滚动清盘 + `eval_dev_and_probe.py --stream-hub-tags` 10 档离线选优并晋级至 HF 根目录 + `runtime.unassign()` 自动停计 CU。
"""
    cell1 = """#@title 1. 顶部训练配置（填写自己的 HF 数据集仓与输出仓）
RUN_MODE = "my_hf_hub" #@param ["demo_no_token", "my_hf_hub"]
NETWORK_MODE = "auto" #@param ["auto", "direct", "autodl_turbo", "hf_mirror"]
DEMO_DATASET_REPO_ID = "yanshi-robotics/so101-snack-sorting-v2-train" #@param {type:"string"}
MY_DATASET_REPO_ID = "yanshi-robotics/so101-snack-sorting-v2-train" #@param {type:"string"}  # 默认指向公开 V2 数据集开箱复现；训自己数据请改为 <your-hf-user>/so101-my-dataset
DATASET_REVISION = "v2.0.0" #@param {type:"string"}
DEV_DATASET_REPO_ID = "yanshi-robotics/so101-snack-sorting-v2-dev" #@param {type:"string"}  # 留空则跳过云端 schema v3 选优
DEV_DATASET_REVISION = "v2.0.0" #@param {type:"string"}
OUTPUT_REPO_ID = "<your-hf-user>/so101-smolvla-sort-v2" #@param {type:"string"}  # 必填：改为你自己的 HF 用户名/模型仓名
PRIVATE_OUTPUT_REPO = False #@param {type:"boolean"}  # HF 默认 public（免费私有上限仅 100 GB）；设 private 须显式声明
BASE_POLICY_PATH = "lerobot/smolvla_base" #@param {type:"string"}
LEROBOT_VERSION = "0.6.1" #@param {type:"string"}
RUN_SMOKE_50_STEPS = False #@param {type:"boolean"}  # 强烈建议首次先勾 True 跑 50 步冒烟（核验 Step-0 trainable_bf16==0）
USE_FP32_EXPERT = True #@param {type:"boolean"}  # V2 核心修复：FP32 可训练主权重，彻底消除 96.7% BF16 抹零
BATCH_SIZE = "auto" #@param ["auto", "16", "32", "64", "128"]
TARGET_SAMPLE_STEPS = 3200000 #@param {type:"integer"}  # V2 80 GB 满载默认 128x25k=3.2M (~112.5 ep)；16/24 GB 轻基线可改为 1280000
CHECKPOINTS_COUNT = 10 #@param {type:"integer"}
MAX_LOCAL_CKPTS = 2 #@param {type:"integer"}
SAVE_CHECKPOINT_TO_HUB = True #@param {type:"boolean"}
ENABLE_PHOTOMETRIC_AUG = True #@param {type:"boolean"}
MIN_DISTINCT_TASKS = 3 #@param {type:"integer"}
CAMERA_RENAME_MAP = '{"observation.images.top":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}' #@param {type:"string"}
EMPTY_CAMERAS = 1 #@param {type:"integer"}
JOB_NAME = "so101_smolvla_sort_en3_v2" #@param {type:"string"}
SAVE_TO_DRIVE_BACKUP = True #@param {type:"boolean"}
AUTO_DISCONNECT_ON_FINISH = False #@param {type:"boolean"}
print(f"Config loaded: mode={RUN_MODE}, target_sample_steps={TARGET_SAMPLE_STEPS}, bs={BATCH_SIZE}, fp32_expert={USE_FP32_EXPERT}, smoke={RUN_SMOKE_50_STEPS}")
"""
    cell2 = """#@title 2. 自动探测平台/GPU/网络 + uv 锁版安装 LeRobot 0.6.1 (smolvla)
import math, os, shutil, subprocess, sys
from pathlib import Path

IS_COLAB = "google.colab" in sys.modules
IS_AUTODL = Path("/root/autodl-tmp").exists()
IS_RUNPOD = Path("/workspace").exists() and not IS_COLAB

if IS_COLAB:
    PLATFORM, WORK_DIR = "colab", Path("/content/work")
elif IS_AUTODL:
    PLATFORM, WORK_DIR = "autodl", Path("/root/autodl-tmp/work")
elif IS_RUNPOD:
    PLATFORM, WORK_DIR = "runpod", Path("/workspace/work")
else:
    PLATFORM, WORK_DIR = "generic", Path.cwd() / "work"

WORK_DIR.mkdir(parents=True, exist_ok=True)
HF_CACHE_DIR = WORK_DIR / "hf_cache"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

effective_net = ("autodl_turbo" if IS_AUTODL else "direct") if NETWORK_MODE == "auto" else NETWORK_MODE
if effective_net == "autodl_turbo":
    if Path("/etc/network_turbo").exists():
        res = subprocess.run(["bash", "-lc", "source /etc/network_turbo >/dev/null 2>&1 && env"], capture_output=True, text=True, check=False)
        for line in res.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                if k.lower() in {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}:
                    os.environ[k] = v
        print("[网络] 已启用 AutoDL 学术加速 (/etc/network_turbo)。")
    else:
        print("[网络] 未检测到 /etc/network_turbo，回退直连。")
elif effective_net == "hf_mirror":
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    print("[网络] 已启用国内镜像 HF_ENDPOINT=https://hf-mirror.com。")
else:
    os.environ.pop("HF_ENDPOINT", None)
    print("[网络] 使用直连模式 (direct)。")

gpu_name, gpu_vram_gb = "NONE", 0.0
try:
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    gpu_name, mem_mib = [x.strip() for x in q.stdout.strip().splitlines()[0].split(",", 1)]
    gpu_vram_gb = float(mem_mib) / 1024.0
except Exception as exc:
    raise RuntimeError(f"未检测到可用 NVIDIA GPU（{exc}）。请先切换 GPU 运行时！") from exc
free_gb = shutil.disk_usage(WORK_DIR).free / (1024 ** 3)
CPU_COUNT = os.cpu_count() or 4
DYN_WORKERS = min(8, max(2, CPU_COUNT - 2))
print(f"平台={PLATFORM} | GPU={gpu_name} ({gpu_vram_gb:.1f} GB) | CPU={CPU_COUNT} (workers={DYN_WORKERS}) | 可用盘={free_gb:.1f} GB")

OUTPUT_DIR = WORK_DIR / "outputs" / (f"{JOB_NAME}_smoke50" if RUN_SMOKE_50_STEPS else JOB_NAME)
if BATCH_SIZE == "auto":
    RESOLVED_BATCH_SIZE = 128 if gpu_vram_gb >= 70.0 else (64 if gpu_vram_gb >= 20.0 else (32 if gpu_vram_gb >= 15.0 else 16))
else:
    RESOLVED_BATCH_SIZE = int(BATCH_SIZE)
RESOLVED_LR = round(1e-4 * math.sqrt(RESOLVED_BATCH_SIZE / 64.0), 8)
EFFECTIVE_STEPS = 50 if RUN_SMOKE_50_STEPS else max(1000, round(int(TARGET_SAMPLE_STEPS) / RESOLVED_BATCH_SIZE))
EFFECTIVE_SAVE_FREQ = 50 if RUN_SMOKE_50_STEPS else max(500, EFFECTIVE_STEPS // max(1, int(CHECKPOINTS_COUNT)))
print(f"生效 BatchSize={RESOLVED_BATCH_SIZE} | lr={RESOLVED_LR:.2e} | steps={EFFECTIVE_STEPS} ({RESOLVED_BATCH_SIZE * EFFECTIVE_STEPS:,} 样本步) | save_freq={EFFECTIVE_SAVE_FREQ}")

if shutil.which("uv") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
subprocess.run(["uv", "pip", "install", "--python", sys.executable, f"lerobot[smolvla]=={LEROBOT_VERSION}", "hf_transfer"], check=True)
import torch, lerobot
print(f"PyTorch={torch.__version__}, CUDA={torch.cuda.is_available()}, LeRobot={getattr(lerobot, '__version__', LEROBOT_VERSION)}")
"""
    cell3 = _shared_cell3(["run_smolvla_v2_train.py", "eval_dev_and_probe.py"], diverge_loss=0.35)
    cell4 = """#@title 4. Hugging Face 认证 + v3.0 / 任务数 0-CU 体检（6 行张量回执）
import getpass, json, os
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download, login

ACTIVE_DATASET_REPO_ID = DEMO_DATASET_REPO_ID.strip() if RUN_MODE == "demo_no_token" else MY_DATASET_REPO_ID.strip()
PUSH_TO_HUB = (RUN_MODE == "my_hf_hub") and (not RUN_SMOKE_50_STEPS)

_PH_TOKENS = ("<hf-org>", "<your-hf-user>", "your-hf-user", "your_hf_user", "YYYYMMDD", "202611xx", "CHANGE_ME")
if any(ph.lower() in ACTIVE_DATASET_REPO_ID.lower() for ph in _PH_TOKENS):
    raise ValueError(f"请先在 Cell 1 填入真实数据集仓 ID：{ACTIVE_DATASET_REPO_ID}")
if PUSH_TO_HUB and any(ph.lower() in OUTPUT_REPO_ID.lower() for ph in _PH_TOKENS):
    raise ValueError(f"请先在 Cell 1 将 OUTPUT_REPO_ID 改为你自己的 HF 用户名/模型仓名：{OUTPUT_REPO_ID}")

if RUN_MODE == "my_hf_hub":
    hf_token = None
    if IS_COLAB:
        try:
            from google.colab import userdata
            hf_token = userdata.get("HF_TOKEN")
        except Exception:
            pass
    hf_token = hf_token or os.environ.get("HF_TOKEN") or getpass.getpass("HF_TOKEN (Write token，隐藏输入): ").strip()
    if not hf_token:
        raise RuntimeError("my_hf_hub 模式需要具写入权限的个人 HF_TOKEN")
    login(token=hf_token, add_to_git_credential=False)
    who = HfApi().whoami()
    user_name = str(who.get("name") or "").strip()
    writable_namespaces = ({user_name} if user_name else set()) | {
        str(o.get("name") or "").strip()
        for o in (who.get("orgs") or [])
        if o.get("name") and o.get("roleInOrg") in {"admin", "write", "contributor"}
    }
    print("HF 认证通过:", user_name, "| 可写命名空间:", sorted(writable_namespaces))
    if PUSH_TO_HUB:
        _out_rid = OUTPUT_REPO_ID.strip()
        if "/" not in _out_rid or len(_out_rid.split("/")) != 2 or not all(_out_rid.split("/")):
            raise ValueError(f"OUTPUT_REPO_ID 格式无效：{_out_rid!r}，请填写 '<你的HF用户名>/<模型仓名>'。")
        _out_owner = _out_rid.split("/", 1)[0]
        if writable_namespaces and _out_owner not in writable_namespaces:
            raise ValueError(
                f"[0-CU 拦截] 当前 HF_TOKEN 账号 '{user_name}' 对命名空间 '{_out_owner}' 无写权限"
                f"（可写：{sorted(writable_namespaces)}），请将 Cell 1 的 OUTPUT_REPO_ID 改为 '{user_name}/...'！"
            )

rev = DATASET_REVISION.strip() or None
info = json.loads(Path(hf_hub_download(ACTIVE_DATASET_REPO_ID, "meta/info.json", repo_type="dataset", revision=rev)).read_text(encoding="utf-8"))
tasks = list(pd.read_parquet(hf_hub_download(ACTIVE_DATASET_REPO_ID, "meta/tasks.parquet", repo_type="dataset", revision=rev)).index)
if info.get("codebase_version") != "v3.0":
    raise ValueError(f"仅支持 LeRobotDataset v3.0，当前为 {info.get('codebase_version')!r}")
if len(tasks) < int(MIN_DISTINCT_TASKS):
    raise ValueError(f"TASK_COLLAPSE 拦截：数据集仅有 {len(tasks)} 个任务（{tasks}），低于 MIN_DISTINCT_TASKS={MIN_DISTINCT_TASKS}！")
total_frames = int(info.get("total_frames") or 0)
eff_epochs = round((EFFECTIVE_STEPS * RESOLVED_BATCH_SIZE) / float(total_frames), 2) if total_frames > 0 else 0.0
print("=== MODEL-FACING TENSOR RECEIPT ===")
print(f"1. dataset.repo_id     : {ACTIVE_DATASET_REPO_ID} (rev={rev or 'HEAD'}, format={info.get('codebase_version')})")
print(f"2. episodes / frames   : {info.get('total_episodes')} eps / {total_frames} frames")
print(f"3. total_tasks / vocab : {len(tasks)} -> {tasks}")
print(f"4. policy / budget     : smolvla-v2 (fp32_expert={USE_FP32_EXPERT}) | bs={RESOLVED_BATCH_SIZE} x steps={EFFECTIVE_STEPS} ({eff_epochs} epochs)")
print(f"5. schedule / save_freq: lr={RESOLVED_LR:.2e} | decay_steps={EFFECTIVE_STEPS} | save_freq={EFFECTIVE_SAVE_FREQ} | hub_ckpt={PUSH_TO_HUB and SAVE_CHECKPOINT_TO_HUB}")
print(f"6. camera_remap        : {CAMERA_RENAME_MAP} (empty_cameras={EMPTY_CAMERAS})")
print("===================================")
"""
    cell5 = """#@title 5. 启动 SmolVLA V2 训练包装器（FP32 主权重 + Watchdog v2 + DiskGuard v3）
AUTO_RESUME_FROM_HUB = True #@param {type:"boolean"}

resume_state = resolve_resume_state(OUTPUT_REPO_ID.strip(), OUTPUT_DIR, EFFECTIVE_STEPS) if (AUTO_RESUME_FROM_HUB and PUSH_TO_HUB) else {"mode": "fresh", "latest_step": 0, "resume_cfg": None}
LOG_DIR = WORK_DIR / "logs" / OUTPUT_DIR.name
fp32_flag = "--smolvla-fp32-expert" if USE_FP32_EXPERT else "--no-smolvla-fp32-expert"
if resume_state["mode"] == "already_trained":
    run_stats = {"exit_code": 0, "skipped": True, "last_step": resume_state["latest_step"]}
else:
    if resume_state["resume_cfg"] is not None:
        cmd = [sys.executable, str(SMOLVLA_V2_SCRIPT), fp32_flag, f"--config_path={resume_state['resume_cfg']}", "--resume=true"]
    else:
        if OUTPUT_DIR.exists():
            shutil.rmtree(OUTPUT_DIR)
        warmup_steps = min(1000, max(5, round(EFFECTIVE_STEPS * 0.05)))
        cmd = [
            sys.executable,
            str(SMOLVLA_V2_SCRIPT),
            fp32_flag,
            f"--policy.path={BASE_POLICY_PATH}",
            "--policy.use_amp=false",
            f"--dataset.repo_id={ACTIVE_DATASET_REPO_ID}",
            "--dataset.return_uint8=true",
            f"--output_dir={OUTPUT_DIR}",
            f"--job_name={JOB_NAME}",
            f"--steps={EFFECTIVE_STEPS}",
            f"--batch_size={RESOLVED_BATCH_SIZE}",
            f"--num_workers={DYN_WORKERS}",
            "--prefetch_factor=4",
            "--persistent_workers=true",
            f"--save_freq={EFFECTIVE_SAVE_FREQ}",
            f"--log_freq={25 if RUN_SMOKE_50_STEPS else 100}",
            f"--policy.optimizer_lr={RESOLVED_LR}",
            f"--policy.scheduler_decay_steps={EFFECTIVE_STEPS}",
            f"--policy.scheduler_warmup_steps={warmup_steps}",
            "--policy.scheduler_decay_lr=2.5e-6",
            f"--policy.empty_cameras={int(EMPTY_CAMERAS)}",
            f"--policy.push_to_hub={'true' if PUSH_TO_HUB else 'false'}",
            f"--save_checkpoint_to_hub={'true' if (PUSH_TO_HUB and SAVE_CHECKPOINT_TO_HUB) else 'false'}",
        ]
        if CAMERA_RENAME_MAP.strip():
            cmd.append(f"--rename_map={CAMERA_RENAME_MAP.strip()}")
        if DATASET_REVISION.strip():
            cmd.append(f"--dataset.revision={DATASET_REVISION.strip()}")
        if ENABLE_PHOTOMETRIC_AUG:
            cmd.append("--dataset.image_transforms.enable=true")
            cmd.append(f"--dataset.image_transforms.tfs={PHOTOMETRIC_ONLY_TFS}")
        if PUSH_TO_HUB:
            cmd.append(f"--policy.repo_id={OUTPUT_REPO_ID.strip()}")
            cmd.append(f"--policy.private={'true' if PRIVATE_OUTPUT_REPO else 'false'}")

    run_stats = run_train_with_watchdog(
        cmd,
        LOG_DIR / "watchdog.log",
        checkpoints_root=(OUTPUT_DIR / "checkpoints") if (PUSH_TO_HUB and SAVE_CHECKPOINT_TO_HUB) else None,
        output_repo_id=OUTPUT_REPO_ID.strip() if (PUSH_TO_HUB and SAVE_CHECKPOINT_TO_HUB) else None,
        max_local_ckpts=MAX_LOCAL_CKPTS,
        is_smoke=RUN_SMOKE_50_STEPS,
    )
print("训练完成:", run_stats)
"""
    cell6 = """#@title 6. Schema v3 流式 U 曲线选优、晋级最优档、Drive 备份与本机 lerobot-rollout 命令
eval_summary = None
drive_dst_root = None
if IS_COLAB and SAVE_TO_DRIVE_BACKUP and not RUN_SMOKE_50_STEPS:
    from google.colab import drive
    drive.mount("/content/drive")
    drive_dst_root = Path("/content/drive/MyDrive/so101_colab_backups") / OUTPUT_DIR.name
    drive_dst_root.mkdir(parents=True, exist_ok=True)

if DEV_DATASET_REPO_ID.strip() and not RUN_SMOKE_50_STEPS and ((OUTPUT_DIR / "checkpoints").is_dir() or (PUSH_TO_HUB and SAVE_CHECKPOINT_TO_HUB)):
    eval_summary = evaluate_checkpoints_v3_and_promote(
        checkpoints_root=OUTPUT_DIR / "checkpoints",
        dev_repo_id=DEV_DATASET_REPO_ID.strip(),
        dev_revision=DEV_DATASET_REVISION.strip() or None,
        output_repo_id=OUTPUT_REPO_ID.strip() if PUSH_TO_HUB else "",
        private_repo=PRIVATE_OUTPUT_REPO,
        out_dir=OUTPUT_DIR / "eval",
        push_best_to_hub=PUSH_TO_HUB,
        stream_hub_tags=PUSH_TO_HUB and SAVE_CHECKPOINT_TO_HUB,
        copy_best_to=(drive_dst_root / "best_pretrained_model") if drive_dst_root is not None else None,
    )

if drive_dst_root is not None and (OUTPUT_DIR / "eval" / "dev_curve.json").is_file():
    shutil.copy2(OUTPUT_DIR / "eval" / "dev_curve.json", drive_dst_root / "dev_curve.json")
    print("已备份最优档与 dev_curve.json 到 Google Drive:", drive_dst_root)

if PUSH_TO_HUB:
    rename_arg = f" --rename_map='{CAMERA_RENAME_MAP.strip()}'" if CAMERA_RENAME_MAP.strip() else ""
    print("\\n1) 本机拉回纯推理权重（排除 checkpoints/* 避免下载训练器大状态）：")
    print(f'hf download {OUTPUT_REPO_ID.strip()} --exclude "checkpoints/*" --local-dir "models/{JOB_NAME}"')
    print("\\n2) 本机 SO-101 无头真机推理（使用 lerobot-rollout base/sync，关闭 Rerun --display_data=false）：")
    print(
        f'lerobot-rollout --policy.path="models/{JOB_NAME}" --policy.n_action_steps=10{rename_arg} '
        '--robot.type=so101_follower --robot.use_degrees=true '
        '--strategy.type=base --inference.type=sync --return_to_initial_position=false '
        '--display_data=false --duration=45 '
        '--task="Put the pumpkin seed crisp into the middle box."'
    )
safe_disconnect_colab(AUTO_DISCONNECT_ON_FINISH)
"""
    return _make_nb(
        "smolvla_so101_train_template.ipynb",
        [("markdown", cell0), ("code", cell1), ("code", cell2), ("code", cell3), ("code", cell4), ("code", cell5), ("code", cell6)],
    )


def build_pi05_template() -> dict[str, Any]:
    cell0 = """# 偃师造物 · EP20 SO-101 π₀.₅ V2 跨云微调模板（LeRobot 0.6.1 · LeRobotDataset v3.0）

同一份 Notebook 零改代码支持 **Google Colab（A100 80 GB / G4 96 GB / A100 40 GB）** 与 **AutoDL / RunPod（24–80 GB GPU）**。

- **完整集成 5 项 V2 根因修复（`run_pi05_v2_train.py`，零改动 site-packages）**：
  1. **FP32 可训练主权重 + BF16 Autocast**（导出保留 `dtype="bfloat16"` 供本地 ~8 GB 推理），Step-0 强断言 `trainable_bf16 == 0`，根治末期 BF16 更新抹零。
  2. **冻结 3 张死/大词表头**（`gemma_expert.lm_head` + PaliGemma `embed_tokens`/`lm_head`），立省 `19.6 GiB` 显存并防止英文词表漂移。
  3. **PyTorch 原生 SDPA + 全掩码对角保护**（Full-FT 峰值实测 `53.78 GiB`；Expert-Only 改用 `torch.no_grad()` + `DynamicCache` KV-cache 消除 `~128.9 GiB` 显存泄漏）。
  4. **P4 尾部填充动作掩码**（`~batch["action_is_pad"]` 排除无意义重复尾帧）。
  5. **P5 状态分位安全外扩 + `np.clip(0, 255)`**（`--resume=true` 零二次外扩，将 `"-1"` 越界帧归零至 `0 / 35,898`）。
- **双模式按显存选档**：`PI05_MODE="full_ft_32"`（80 GB+ 旗舰 `2.83B` Full-FT，`bs=32 × 30,000`）；`PI05_MODE="expert_only"`（24–48 GB 稳健动作专家档，支持 `bs=8/16/32/128` 避开 0.6.1 默认窄 LoRA `3.6%` SR 崩塌）。
- **Watchdog v2 + DiskGuard v3 + Schema v3 选优**：`600 s` / `1800 s` 上传静默窗 + 两级滚动清盘防 3B 10 档爆盘 + `eval_dev_and_probe.py --stream-hub-tags` 流式选优晋级。
"""
    cell1 = """#@title 1. 顶部配置（修改真实 HF 数据集仓、模式与输出仓）
NETWORK_MODE = "auto" #@param ["auto", "direct", "autodl_turbo", "hf_mirror"]
DATASET_REPO_ID = "yanshi-robotics/so101-snack-sorting-v2-train-pi05" #@param {type:"string"}  # 必须指向经 recompute_global_quantiles.py 派生的真全局 q01/q99 集
DATASET_REVISION = "v2.0.0" #@param {type:"string"}
DEV_DATASET_REPO_ID = "yanshi-robotics/so101-snack-sorting-v2-dev" #@param {type:"string"}  # 留空则跳过云端 schema v3 选优
DEV_DATASET_REVISION = "v2.0.0" #@param {type:"string"}
OUTPUT_REPO_ID = "<your-hf-user>/so101-pi05-sort-v2" #@param {type:"string"}  # 必填：改为你自己的 HF 用户名/模型仓名
PRIVATE_OUTPUT_REPO = False #@param {type:"boolean"}  # HF 默认 public（免费私有上限仅 100 GB，10 档 Full-FT 需 ~350-450 GB）
BASE_POLICY_PATH = "lerobot/pi05_base" #@param {type:"string"}
LEROBOT_VERSION = "0.6.1" #@param {type:"string"}
RUN_SMOKE_50_STEPS = False #@param {type:"boolean"}  # 强烈建议首次先勾 True 跑 50 步冒烟（核验 Step-0 trainable_bf16==0 与显存 <=90%）
PI05_MODE = "auto" #@param ["auto", "full_ft_32", "expert_only"]  # auto: >=70 GB 走旗舰 Full-FT 2.83B, 24-48 GB 走动作专家档
PI05_ATTN_IMPL = "sdpa" #@param ["sdpa", "eager"]
BATCH_SIZE = "auto" #@param ["auto", "8", "16", "32", "64", "128"]
TARGET_SAMPLE_STEPS = 960000 #@param {type:"integer"}  # V2 基准 32x30k=960,000 (~33.8 ep on 28.4k 帧)；随显存自动缩放 steps 并锁定 decay_steps==steps（24/40 GB 轻量试跑可改为 480000）
CHECKPOINTS_COUNT = 10 #@param {type:"integer"}
MAX_LOCAL_CKPTS = 2 #@param {type:"integer"}  # DiskGuard v3 滚动只保留最新 2 档防 3B 模型爆盘
SAVE_CHECKPOINT_TO_HUB = True #@param {type:"boolean"}
USE_MIN_MAX_FALLBACK = False #@param {type:"boolean"}  # 仅未做全局 q01/q99 修补时应急开启
ENABLE_PHOTOMETRIC_AUG = True #@param {type:"boolean"}
MIN_DISTINCT_TASKS = 3 #@param {type:"integer"}
JOB_NAME = "so101_pi05_sort_en3_v2" #@param {type:"string"}
SAVE_TO_DRIVE_BACKUP = True #@param {type:"boolean"}
AUTO_DISCONNECT_ON_FINISH = False #@param {type:"boolean"}
print(f"Config ready: {DATASET_REPO_ID} -> {OUTPUT_REPO_ID} | mode={PI05_MODE} | attn={PI05_ATTN_IMPL} | smoke={RUN_SMOKE_50_STEPS}")
"""
    cell2 = """#@title 2. 平台探测、显存分档与 uv 锁版安装 LeRobot 0.6.1 (pi)
import math, os, shutil, subprocess, sys
from pathlib import Path

IS_COLAB = "google.colab" in sys.modules
IS_AUTODL = Path("/root/autodl-tmp").exists()
IS_RUNPOD = Path("/workspace").exists() and not IS_COLAB

if IS_COLAB:
    PLATFORM, WORK_DIR = "colab", Path("/content/work")
elif IS_AUTODL:
    PLATFORM, WORK_DIR = "autodl", Path("/root/autodl-tmp/work")
elif IS_RUNPOD:
    PLATFORM, WORK_DIR = "runpod", Path("/workspace/work")
else:
    PLATFORM, WORK_DIR = "generic", Path.cwd() / "work"

WORK_DIR.mkdir(parents=True, exist_ok=True)
HF_CACHE_DIR = WORK_DIR / "hf_cache"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

effective_net = ("autodl_turbo" if IS_AUTODL else "direct") if NETWORK_MODE == "auto" else NETWORK_MODE
if effective_net == "autodl_turbo":
    if Path("/etc/network_turbo").exists():
        res = subprocess.run(["bash", "-lc", "source /etc/network_turbo >/dev/null 2>&1 && env"], capture_output=True, text=True, check=False)
        for line in res.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                if k.lower() in {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}:
                    os.environ[k] = v
        print("[网络] 已启用 AutoDL 学术加速 (/etc/network_turbo)。")
    else:
        print("[网络] 未检测到 /etc/network_turbo，回退直连。")
elif effective_net == "hf_mirror":
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    print("[网络] 已启用国内镜像 HF_ENDPOINT=https://hf-mirror.com。")
else:
    os.environ.pop("HF_ENDPOINT", None)
    print("[网络] 使用直连模式 (direct)。")

gpu_name, gpu_vram_gb = "NONE", 0.0
try:
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    gpu_name, mem_mib = [x.strip() for x in q.stdout.strip().splitlines()[0].split(",", 1)]
    gpu_vram_gb = float(mem_mib) / 1024.0
except Exception as exc:
    raise RuntimeError(f"未检测到可用 NVIDIA GPU（{exc}）。请先切换 GPU 运行时！") from exc
free_gb = shutil.disk_usage(WORK_DIR).free / (1024 ** 3)
CPU_COUNT = os.cpu_count() or 4
DYN_WORKERS = min(8, max(2, CPU_COUNT - 2))
print(f"平台={PLATFORM} | GPU={gpu_name} ({gpu_vram_gb:.1f} GB) | CPU={CPU_COUNT} (workers={DYN_WORKERS}) | 可用盘={free_gb:.1f} GB")

OUTPUT_DIR = WORK_DIR / "outputs" / (f"{JOB_NAME}_smoke50" if RUN_SMOKE_50_STEPS else JOB_NAME)
if gpu_vram_gb < 22.0:
    raise RuntimeError(f"显存不足（实测 {gpu_vram_gb:.1f} GB < 22 GB）；16 GB 显卡仅支持 BF16 推理，训练请用 24/40/80 GB GPU。")

RESOLVED_MODE = ("full_ft_32" if gpu_vram_gb >= 70.0 else "expert_only") if PI05_MODE == "auto" else PI05_MODE
if RESOLVED_MODE == "full_ft_32" and gpu_vram_gb < 70.0:
    raise RuntimeError(f"full_ft_32 需要 >=70 GB 显卡（当前 {gpu_vram_gb:.1f} GB）；请改选 PI05_MODE='expert_only'！")

TRAIN_EXPERT_ONLY = (RESOLVED_MODE == "expert_only")
USE_GRAD_CKPT = (not TRAIN_EXPERT_ONLY) or (gpu_vram_gb < 35.0)
if BATCH_SIZE == "auto":
    if not TRAIN_EXPERT_ONLY:
        RESOLVED_BATCH_SIZE = 32
    else:
        RESOLVED_BATCH_SIZE = 64 if gpu_vram_gb >= 70.0 else (16 if gpu_vram_gb >= 35.0 else 8)
else:
    RESOLVED_BATCH_SIZE = int(BATCH_SIZE)

RESOLVED_LR = round(2.5e-5 * math.sqrt(RESOLVED_BATCH_SIZE / 32.0), 8)
EFFECTIVE_STEPS = 50 if RUN_SMOKE_50_STEPS else max(1000, round(int(TARGET_SAMPLE_STEPS) / RESOLVED_BATCH_SIZE))
EFFECTIVE_SAVE_FREQ = 50 if RUN_SMOKE_50_STEPS else max(500, EFFECTIVE_STEPS // max(1, int(CHECKPOINTS_COUNT)))
print(
    f"生效模式={RESOLVED_MODE} (expert_only={TRAIN_EXPERT_ONLY}, grad_ckpt={USE_GRAD_CKPT}) | "
    f"bs={RESOLVED_BATCH_SIZE} | lr={RESOLVED_LR:.2e} | steps={EFFECTIVE_STEPS} ({RESOLVED_BATCH_SIZE * EFFECTIVE_STEPS:,} 样本步) | save_freq={EFFECTIVE_SAVE_FREQ}"
)

if shutil.which("uv") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
subprocess.run(["uv", "pip", "install", "--python", sys.executable, f"lerobot[pi]=={LEROBOT_VERSION}", "hf_transfer"], check=True)
import torch, lerobot
print(f"PyTorch={torch.__version__}, CUDA={torch.cuda.is_available()}, LeRobot={getattr(lerobot, '__version__', LEROBOT_VERSION)}")
"""
    cell3 = _shared_cell3(["run_pi05_v2_train.py", "eval_dev_and_probe.py"], diverge_loss=0.35)
    cell4 = """#@title 4. HF 认证 + PaliGemma 门控探针 + v3.0 / 任务数 / 真全局分位数 0-CU 体检
import getpass, json, os
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download, login

_PH_TOKENS = ("<hf-org>", "<your-hf-user>", "your-hf-user", "your_hf_user", "YYYYMMDD", "202611xx", "CHANGE_ME")
if any(ph.lower() in DATASET_REPO_ID.lower() for ph in _PH_TOKENS):
    raise ValueError(f"请先在 Cell 1 填入真实 DATASET_REPO_ID：{DATASET_REPO_ID}")
if not RUN_SMOKE_50_STEPS and any(ph.lower() in OUTPUT_REPO_ID.lower() for ph in _PH_TOKENS):
    raise ValueError(f"请先在 Cell 1 将 OUTPUT_REPO_ID 改为你自己的 HF 用户名/模型仓名：{OUTPUT_REPO_ID}")

hf_token = None
if IS_COLAB:
    try:
        from google.colab import userdata
        hf_token = userdata.get("HF_TOKEN")
    except Exception:
        pass
hf_token = hf_token or os.environ.get("HF_TOKEN") or getpass.getpass("HF_TOKEN (Write token，隐藏输入): ").strip()
if not hf_token:
    raise RuntimeError("需要有效 HF_TOKEN 校验门控基座 google/paligemma-3b-pt-224 与上传模型权重")
login(token=hf_token, add_to_git_credential=False)
who = HfApi().whoami()
user_name = str(who.get("name") or "").strip()
writable_namespaces = ({user_name} if user_name else set()) | {
    str(o.get("name") or "").strip()
    for o in (who.get("orgs") or [])
    if o.get("name") and o.get("roleInOrg") in {"admin", "write", "contributor"}
}
print("HF 认证通过:", user_name, "| 可写命名空间:", sorted(writable_namespaces))
if not RUN_SMOKE_50_STEPS:
    _out_rid = OUTPUT_REPO_ID.strip()
    if "/" not in _out_rid or len(_out_rid.split("/")) != 2 or not all(_out_rid.split("/")):
        raise ValueError(f"OUTPUT_REPO_ID 格式无效：{_out_rid!r}，请填写 '<你的HF用户名>/<模型仓名>'。")
    _out_owner = _out_rid.split("/", 1)[0]
    if writable_namespaces and _out_owner not in writable_namespaces:
        raise ValueError(
            f"[0-CU 拦截] 当前 HF_TOKEN 账号 '{user_name}' 对命名空间 '{_out_owner}' 无写权限"
            f"（可写：{sorted(writable_namespaces)}），请将 Cell 1 的 OUTPUT_REPO_ID 改为 '{user_name}/...'！"
        )

try:
    hf_hub_download("google/paligemma-3b-pt-224", "tokenizer_config.json", repo_type="model")
    print("[门控 PASS] google/paligemma-3b-pt-224 可访问。")
except Exception as exc:
    raise RuntimeError(
        "缺少 google/paligemma-3b-pt-224 门控权限！请先用当前 HF 账号在 "
        "https://huggingface.co/google/paligemma-3b-pt-224 同意协议后再运行。"
    ) from exc

rev = DATASET_REVISION.strip() or None
info = json.loads(Path(hf_hub_download(DATASET_REPO_ID, "meta/info.json", repo_type="dataset", revision=rev)).read_text(encoding="utf-8"))
tasks = list(pd.read_parquet(hf_hub_download(DATASET_REPO_ID, "meta/tasks.parquet", repo_type="dataset", revision=rev)).index)
stats = json.loads(Path(hf_hub_download(DATASET_REPO_ID, "meta/stats.json", repo_type="dataset", revision=rev)).read_text(encoding="utf-8"))

if info.get("codebase_version") != "v3.0":
    raise ValueError(f"仅支持 LeRobotDataset v3.0，当前为 {info.get('codebase_version')!r}")
if len(tasks) < int(MIN_DISTINCT_TASKS):
    raise ValueError(f"TASK_COLLAPSE 拦截：数据集仅有 {len(tasks)} 个任务（{tasks}），低于 MIN_DISTINCT_TASKS={MIN_DISTINCT_TASKS}！")
has_q = all("q01" in stats.get(k, {}) and "q99" in stats.get(k, {}) for k in ("observation.state", "action"))
if not has_q and not USE_MIN_MAX_FALLBACK:
    raise ValueError("meta/stats.json 缺少 q01/q99！请先运行 recompute_global_quantiles.py 或开启 USE_MIN_MAX_FALLBACK。")
patch_ok = False
try:
    hf_hub_download(DATASET_REPO_ID, "meta/global_quantiles_patch.json", repo_type="dataset", revision=rev)
    patch_ok = True
except Exception:
    if not USE_MIN_MAX_FALLBACK:
        print("[警告] 未找到 meta/global_quantiles_patch.json，请确认已在本地重算真全局分位数。")

total_frames = int(info.get("total_frames") or 0)
eff_epochs = round((EFFECTIVE_STEPS * RESOLVED_BATCH_SIZE) / float(total_frames), 2) if total_frames > 0 else 0.0
print("=== MODEL-FACING TENSOR RECEIPT ===")
print(f"1. dataset.repo_id     : {DATASET_REPO_ID} (rev={rev or 'HEAD'}, format={info.get('codebase_version')})")
print(f"2. episodes / frames   : {info.get('total_episodes')} eps / {total_frames} frames | quantiles_patched={patch_ok}")
print(f"3. total_tasks / vocab : {len(tasks)} -> {tasks}")
print(f"4. policy / budget     : pi05-v2 ({RESOLVED_MODE}, attn={PI05_ATTN_IMPL}) | bs={RESOLVED_BATCH_SIZE} x steps={EFFECTIVE_STEPS} ({eff_epochs} epochs)")
print(f"5. schedule / save_freq: lr={RESOLVED_LR:.2e} | decay_steps={EFFECTIVE_STEPS} | save_freq={EFFECTIVE_SAVE_FREQ} | hub_ckpt={(not RUN_SMOKE_50_STEPS) and SAVE_CHECKPOINT_TO_HUB}")
print("===================================")
"""
    cell5 = """#@title 5. 启动 π₀.₅ V2 训练包装器（5 项根因修复 + Watchdog v2 + DiskGuard v3）
AUTO_RESUME_FROM_HUB = True #@param {type:"boolean"}
push_hub = not RUN_SMOKE_50_STEPS

resume_state = resolve_resume_state(OUTPUT_REPO_ID.strip(), OUTPUT_DIR, EFFECTIVE_STEPS) if (AUTO_RESUME_FROM_HUB and push_hub) else {"mode": "fresh", "latest_step": 0, "resume_cfg": None}
LOG_DIR = WORK_DIR / "logs" / OUTPUT_DIR.name
v2_flags = [f"--pi05-attn={PI05_ATTN_IMPL}", "--pi05-freeze-vocab", "--pi05-mask-action-pad"]
if resume_state["mode"] == "already_trained":
    run_stats = {"exit_code": 0, "skipped": True, "last_step": resume_state["latest_step"]}
else:
    if resume_state["resume_cfg"] is not None:
        cmd = [sys.executable, str(PI05_V2_SCRIPT), *v2_flags, f"--config_path={resume_state['resume_cfg']}", "--resume=true"]
    else:
        if OUTPUT_DIR.exists():
            shutil.rmtree(OUTPUT_DIR)
        warmup_steps = min(1000, max(5, round(EFFECTIVE_STEPS * 0.05)))
        cmd = [
            sys.executable,
            str(PI05_V2_SCRIPT),
            *v2_flags,
            "--policy.type=pi05",
            f"--policy.pretrained_path={BASE_POLICY_PATH}",
            f"--dataset.repo_id={DATASET_REPO_ID.strip()}",
            "--dataset.return_uint8=true",
            f"--output_dir={OUTPUT_DIR}",
            f"--job_name={JOB_NAME}",
            f"--steps={EFFECTIVE_STEPS}",
            f"--batch_size={RESOLVED_BATCH_SIZE}",
            f"--num_workers={DYN_WORKERS}",
            "--prefetch_factor=4",
            "--persistent_workers=true",
            f"--save_freq={EFFECTIVE_SAVE_FREQ}",
            f"--log_freq={25 if RUN_SMOKE_50_STEPS else 100}",
            f"--policy.optimizer_lr={RESOLVED_LR}",
            f"--policy.scheduler_decay_steps={EFFECTIVE_STEPS}",
            f"--policy.scheduler_warmup_steps={warmup_steps}",
            "--policy.scheduler_decay_lr=2.5e-6",
            f"--policy.push_to_hub={'true' if push_hub else 'false'}",
            f"--save_checkpoint_to_hub={'true' if (push_hub and SAVE_CHECKPOINT_TO_HUB) else 'false'}",
            "--policy.dtype=bfloat16",
            f"--policy.gradient_checkpointing={'true' if USE_GRAD_CKPT else 'false'}",
            "--policy.compile_model=false",
            "--policy.use_relative_actions=false",
            f"--policy.train_expert_only={'true' if TRAIN_EXPERT_ONLY else 'false'}",
            f"--policy.freeze_vision_encoder={'true' if TRAIN_EXPERT_ONLY else 'false'}",
        ]
        if DATASET_REVISION.strip():
            cmd.append(f"--dataset.revision={DATASET_REVISION.strip()}")
        if push_hub:
            cmd.append(f"--policy.repo_id={OUTPUT_REPO_ID.strip()}")
            cmd.append(f"--policy.private={'true' if PRIVATE_OUTPUT_REPO else 'false'}")
        if USE_MIN_MAX_FALLBACK:
            cmd.append('--policy.normalization_mapping={"VISUAL":"IDENTITY","STATE":"MIN_MAX","ACTION":"MIN_MAX"}')
        if ENABLE_PHOTOMETRIC_AUG:
            cmd.append("--dataset.image_transforms.enable=true")
            cmd.append(f"--dataset.image_transforms.tfs={PHOTOMETRIC_ONLY_TFS}")

    run_stats = run_train_with_watchdog(
        cmd,
        LOG_DIR / "watchdog.log",
        checkpoints_root=(OUTPUT_DIR / "checkpoints") if (push_hub and SAVE_CHECKPOINT_TO_HUB) else None,
        output_repo_id=OUTPUT_REPO_ID.strip() if (push_hub and SAVE_CHECKPOINT_TO_HUB) else None,
        max_local_ckpts=MAX_LOCAL_CKPTS,
        is_smoke=RUN_SMOKE_50_STEPS,
    )
print("训练完成:", run_stats)
"""
    cell6 = """#@title 6. Schema v3 流式 U 曲线选优、晋级最优档、Drive 备份与本机 lerobot-rollout 命令
eval_summary = None
push_hub = not RUN_SMOKE_50_STEPS
if DEV_DATASET_REPO_ID.strip() and push_hub and ((OUTPUT_DIR / "checkpoints").is_dir() or SAVE_CHECKPOINT_TO_HUB):
    eval_summary = evaluate_checkpoints_v3_and_promote(
        checkpoints_root=OUTPUT_DIR / "checkpoints",
        dev_repo_id=DEV_DATASET_REPO_ID.strip(),
        dev_revision=DEV_DATASET_REVISION.strip() or None,
        output_repo_id=OUTPUT_REPO_ID.strip(),
        private_repo=PRIVATE_OUTPUT_REPO,
        out_dir=OUTPUT_DIR / "eval",
        push_best_to_hub=True,
        stream_hub_tags=SAVE_CHECKPOINT_TO_HUB,
        bf16_inference=True,
    )

if IS_COLAB and SAVE_TO_DRIVE_BACKUP and (OUTPUT_DIR / "eval" / "dev_curve.json").is_file():
    from google.colab import drive
    drive.mount("/content/drive")
    dst_root = Path("/content/drive/MyDrive/so101_colab_backups") / OUTPUT_DIR.name
    dst_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUTPUT_DIR / "eval" / "dev_curve.json", dst_root / "dev_curve.json")
    print("已备份 dev_curve.json 到 Google Drive:", dst_root)

if push_hub:
    print("\\n1) 本机拉回纯推理权重（排除 checkpoints/*，BF16 推理约占 7.7-8.0 GB 显存）：")
    print(f'hf download {OUTPUT_REPO_ID.strip()} --exclude "checkpoints/*" --local-dir "models/{JOB_NAME}"')
    print("\\n2) 本机无头真机推理（使用 lerobot-rollout，关闭 Rerun --display_data=false）：")
    print(
        f'lerobot-rollout --policy.path="models/{JOB_NAME}" --policy.n_action_steps=10 '
        '--robot.type=so101_follower --robot.use_degrees=true '
        '--strategy.type=base --inference.type=sync --return_to_initial_position=false '
        '--display_data=false --duration=45 '
        '--task="Put the pumpkin seed crisp into the middle box."'
    )
safe_disconnect_colab(AUTO_DISCONNECT_ON_FINISH)
"""
    return _make_nb(
        "pi05_so101_colab_template.ipynb",
        [("markdown", cell0), ("code", cell1), ("code", cell2), ("code", cell3), ("code", cell4), ("code", cell5), ("code", cell6)],
    )


def build_groot_template() -> dict[str, Any]:
    cell0 = """# 偃师造物 · EP20 SO-101 GR00T N1.7 V2 跨云微调模板（LeRobot 0.6.1 · LeRobotDataset v3.0）

同一份 Notebook 零改代码支持 **Google Colab（A100 80/40 GB · G4 96 GB）** 与 **AutoDL / RunPod（24–80 GB GPU）**。

- **原生 v3.0 与免编译 SDPA**：通过 `lerobot[groot]==0.6.1` 直读 `LeRobotDataset v3.0`，显式锁定 `--policy.use_flash_attention=false` 走 PyTorch SDPA（免去编译 `flash-attn`），`--dataset.return_uint8=true` + `prefetch_factor=4` 加速解码。
- **V2 推荐配方**：冻结 LLM/视觉主干（`tune_llm=false, tune_visual=false`）保住语言理解，微调 `tune_vlln=true, tune_projector=true, tune_diffusion_model=true`；锁定 `--policy.max_steps == steps`、`--policy.use_relative_actions=false`、`--policy.action_decode_transform=none`、`--policy.report_to=none`；80 GB 默认 `bs=64 × 25,000`（`56.3` 轮，10 档，按 $\\sqrt{\\text{bs}}$ 自动缩放 `lr`）。
- **Watchdog v2 + DiskGuard v3 + Schema v3 + FP32/BF16 对齐检验**：`600 s` / `1800 s` 上传静默窗 + 两级滚动清盘 + `eval_dev_and_probe.py --stream-hub-tags` 10 档选优与 `--check-bf16-parity` 检验。
"""
    cell1 = """#@title 1. 顶部配置（修改真实 HF 数据集仓与输出仓）
NETWORK_MODE = "auto" #@param ["auto", "direct", "autodl_turbo", "hf_mirror"]
DATASET_REPO_ID = "yanshi-robotics/so101-snack-sorting-v2-train" #@param {type:"string"}
DATASET_REVISION = "v2.0.0" #@param {type:"string"}
DEV_DATASET_REPO_ID = "yanshi-robotics/so101-snack-sorting-v2-dev" #@param {type:"string"}
DEV_DATASET_REVISION = "v2.0.0" #@param {type:"string"}
OUTPUT_REPO_ID = "<your-hf-user>/so101-groot-sort-v2" #@param {type:"string"}  # 必填：改为你自己的 HF 用户名/模型仓名
PRIVATE_OUTPUT_REPO = False #@param {type:"boolean"}  # HF 默认 public（免费私有上限仅 100 GB）；设 private 须显式声明
BASE_POLICY_PATH = "nvidia/GR00T-N1.7-3B" #@param {type:"string"}
LEROBOT_VERSION = "0.6.1" #@param {type:"string"}
RUN_SMOKE_50_STEPS = False #@param {type:"boolean"}
BATCH_SIZE = "auto" #@param ["auto", "8", "16", "32", "64"]
TARGET_SAMPLE_STEPS = 1600000 #@param {type:"integer"}  # V2 80 GB 默认 64x25k=1.6M (~56.3 ep)
CHECKPOINTS_COUNT = 10 #@param {type:"integer"}
MAX_LOCAL_CKPTS = 2 #@param {type:"integer"}
SAVE_CHECKPOINT_TO_HUB = True #@param {type:"boolean"}
ENABLE_PHOTOMETRIC_AUG = True #@param {type:"boolean"}
MIN_DISTINCT_TASKS = 3 #@param {type:"integer"}
JOB_NAME = "so101_groot_sort_en3_v2" #@param {type:"string"}
SAVE_TO_DRIVE_BACKUP = True #@param {type:"boolean"}
AUTO_DISCONNECT_ON_FINISH = False #@param {type:"boolean"}
print(f"Config ready: {DATASET_REPO_ID} -> {OUTPUT_REPO_ID} | target_sample_steps={TARGET_SAMPLE_STEPS} bs={BATCH_SIZE} smoke={RUN_SMOKE_50_STEPS}")
"""
    cell2 = """#@title 2. 平台探测、显存门禁与 uv 锁版安装 LeRobot 0.6.1 (groot)
import math, os, shutil, subprocess, sys
from pathlib import Path

IS_COLAB = "google.colab" in sys.modules
IS_AUTODL = Path("/root/autodl-tmp").exists()
IS_RUNPOD = Path("/workspace").exists() and not IS_COLAB

if IS_COLAB:
    PLATFORM, WORK_DIR = "colab", Path("/content/work")
elif IS_AUTODL:
    PLATFORM, WORK_DIR = "autodl", Path("/root/autodl-tmp/work")
elif IS_RUNPOD:
    PLATFORM, WORK_DIR = "runpod", Path("/workspace/work")
else:
    PLATFORM, WORK_DIR = "generic", Path.cwd() / "work"

WORK_DIR.mkdir(parents=True, exist_ok=True)
HF_CACHE_DIR = WORK_DIR / "hf_cache"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

effective_net = ("autodl_turbo" if IS_AUTODL else "direct") if NETWORK_MODE == "auto" else NETWORK_MODE
if effective_net == "autodl_turbo":
    if Path("/etc/network_turbo").exists():
        res = subprocess.run(["bash", "-lc", "source /etc/network_turbo >/dev/null 2>&1 && env"], capture_output=True, text=True, check=False)
        for line in res.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                if k.lower() in {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}:
                    os.environ[k] = v
        print("[网络] 已启用 AutoDL 学术加速 (/etc/network_turbo)。")
    else:
        print("[网络] 未检测到 /etc/network_turbo，回退直连。")
elif effective_net == "hf_mirror":
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    print("[网络] 已启用国内镜像 HF_ENDPOINT=https://hf-mirror.com。")
else:
    os.environ.pop("HF_ENDPOINT", None)
    print("[网络] 使用直连模式 (direct)。")

gpu_name, gpu_vram_gb = "NONE", 0.0
try:
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    gpu_name, mem_mib = [x.strip() for x in q.stdout.strip().splitlines()[0].split(",", 1)]
    gpu_vram_gb = float(mem_mib) / 1024.0
except Exception as exc:
    raise RuntimeError(f"未检测到可用 NVIDIA GPU（{exc}）。请先切换 GPU 运行时！") from exc
free_gb = shutil.disk_usage(WORK_DIR).free / (1024 ** 3)
CPU_COUNT = os.cpu_count() or 4
DYN_WORKERS = min(8, max(2, CPU_COUNT - 2))
print(f"平台={PLATFORM} | GPU={gpu_name} ({gpu_vram_gb:.1f} GB) | CPU={CPU_COUNT} (workers={DYN_WORKERS}) | 可用盘={free_gb:.1f} GB")

OUTPUT_DIR = WORK_DIR / "outputs" / (f"{JOB_NAME}_smoke50" if RUN_SMOKE_50_STEPS else JOB_NAME)
if gpu_vram_gb < 22.0:
    raise RuntimeError(f"显存不足（实测 {gpu_vram_gb:.1f} GB < 22 GB），请切换 A100 / 4090 GPU 运行时。")
if BATCH_SIZE == "auto":
    RESOLVED_BATCH_SIZE = 64 if gpu_vram_gb >= 70.0 else (32 if gpu_vram_gb >= 35.0 else 8)
else:
    RESOLVED_BATCH_SIZE = int(BATCH_SIZE)
RESOLVED_LR = round(1.0e-4 * math.sqrt(RESOLVED_BATCH_SIZE / 32.0), 8)
EFFECTIVE_STEPS = 50 if RUN_SMOKE_50_STEPS else max(1000, round(int(TARGET_SAMPLE_STEPS) / RESOLVED_BATCH_SIZE))
EFFECTIVE_SAVE_FREQ = 50 if RUN_SMOKE_50_STEPS else max(500, EFFECTIVE_STEPS // max(1, int(CHECKPOINTS_COUNT)))
print(f"生效 BatchSize={RESOLVED_BATCH_SIZE} | lr={RESOLVED_LR:.2e} | steps={EFFECTIVE_STEPS} | save_freq={EFFECTIVE_SAVE_FREQ}")

if shutil.which("uv") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
subprocess.run(["uv", "pip", "install", "--python", sys.executable, f"lerobot[groot]=={LEROBOT_VERSION}", "hf_transfer"], check=True)
import torch, lerobot
print(f"PyTorch={torch.__version__}, CUDA={torch.cuda.is_available()}, LeRobot={getattr(lerobot, '__version__', LEROBOT_VERSION)}")
"""
    cell3 = _shared_cell3(["eval_dev_and_probe.py"], diverge_loss=0.50)
    cell4 = """#@title 4. Hugging Face 认证 + 双门控仓探针 + v3.0 / 任务数 0-CU 体检
import getpass, json, os
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download, login

_PH_TOKENS = ("<hf-org>", "<your-hf-user>", "your-hf-user", "your_hf_user", "YYYYMMDD", "202611xx", "CHANGE_ME")
if any(ph.lower() in DATASET_REPO_ID.lower() for ph in _PH_TOKENS):
    raise ValueError(f"请先在 Cell 1 填入真实 DATASET_REPO_ID：{DATASET_REPO_ID}")
if not RUN_SMOKE_50_STEPS and any(ph.lower() in OUTPUT_REPO_ID.lower() for ph in _PH_TOKENS):
    raise ValueError(f"请先在 Cell 1 将 OUTPUT_REPO_ID 改为你自己的 HF 用户名/模型仓名：{OUTPUT_REPO_ID}")

hf_token = None
if IS_COLAB:
    try:
        from google.colab import userdata
        hf_token = userdata.get("HF_TOKEN")
    except Exception:
        pass
hf_token = hf_token or os.environ.get("HF_TOKEN") or getpass.getpass("HF_TOKEN (Write token，隐藏输入): ").strip()
if not hf_token:
    raise RuntimeError("需要有效 HF_TOKEN 校验 NVIDIA 门控基座与上传模型权重")
login(token=hf_token, add_to_git_credential=False)
who = HfApi().whoami()
user_name = str(who.get("name") or "").strip()
writable_namespaces = ({user_name} if user_name else set()) | {
    str(o.get("name") or "").strip()
    for o in (who.get("orgs") or [])
    if o.get("name") and o.get("roleInOrg") in {"admin", "write", "contributor"}
}
print("HF 认证通过:", user_name, "| 可写命名空间:", sorted(writable_namespaces))
if not RUN_SMOKE_50_STEPS:
    _out_rid = OUTPUT_REPO_ID.strip()
    if "/" not in _out_rid or len(_out_rid.split("/")) != 2 or not all(_out_rid.split("/")):
        raise ValueError(f"OUTPUT_REPO_ID 格式无效：{_out_rid!r}，请填写 '<你的HF用户名>/<模型仓名>'。")
    _out_owner = _out_rid.split("/", 1)[0]
    if writable_namespaces and _out_owner not in writable_namespaces:
        raise ValueError(
            f"[0-CU 拦截] 当前 HF_TOKEN 账号 '{user_name}' 对命名空间 '{_out_owner}' 无写权限"
            f"（可写：{sorted(writable_namespaces)}），请将 Cell 1 的 OUTPUT_REPO_ID 改为 '{user_name}/...'！"
        )

for gated_repo in (BASE_POLICY_PATH, "nvidia/Cosmos-Reason2-2B"):
    try:
        hf_hub_download(gated_repo, "config.json", repo_type="model")
        print(f"[门控 PASS] {gated_repo} 可访问")
    except Exception as exc:
        raise RuntimeError(
            f"缺少门控模型许可：{gated_repo}！请用同一 HF 账号打开 https://huggingface.co/{gated_repo} 点击 Agree/Submit 后重跑。"
        ) from exc

rev = DATASET_REVISION.strip() or None
info = json.loads(Path(hf_hub_download(DATASET_REPO_ID, "meta/info.json", repo_type="dataset", revision=rev)).read_text(encoding="utf-8"))
tasks = list(pd.read_parquet(hf_hub_download(DATASET_REPO_ID, "meta/tasks.parquet", repo_type="dataset", revision=rev)).index)
if info.get("codebase_version") != "v3.0":
    raise ValueError(f"仅支持 LeRobotDataset v3.0，当前为 {info.get('codebase_version')!r}")
if len(tasks) < int(MIN_DISTINCT_TASKS):
    raise ValueError(f"TASK_COLLAPSE 拦截：数据集仅有 {len(tasks)} 个任务（{tasks}），低于 MIN_DISTINCT_TASKS={MIN_DISTINCT_TASKS}！")
total_frames = int(info.get("total_frames") or 0)
eff_epochs = round((EFFECTIVE_STEPS * RESOLVED_BATCH_SIZE) / float(total_frames), 2) if total_frames > 0 else 0.0
print("=== MODEL-FACING TENSOR RECEIPT ===")
print(f"1. dataset.repo_id     : {DATASET_REPO_ID} (rev={rev or 'HEAD'}, format={info.get('codebase_version')})")
print(f"2. episodes / frames   : {info.get('total_episodes')} eps / {total_frames} frames")
print(f"3. total_tasks / vocab : {len(tasks)} -> {tasks}")
print(f"4. policy / budget     : groot-v2 ({BASE_POLICY_PATH}) | bs={RESOLVED_BATCH_SIZE} x steps={EFFECTIVE_STEPS} ({eff_epochs} epochs)")
print(f"5. schedule / save_freq: lr={RESOLVED_LR:.2e} | max_steps={EFFECTIVE_STEPS} | save_freq={EFFECTIVE_SAVE_FREQ} | hub_ckpt={(not RUN_SMOKE_50_STEPS) and SAVE_CHECKPOINT_TO_HUB}")
print("===================================")
"""
    cell5 = """#@title 5. 启动 GR00T N1.7 V2 训练（SDPA + Watchdog v2 + DiskGuard v3）
AUTO_RESUME_FROM_HUB = True #@param {type:"boolean"}
push_hub = not RUN_SMOKE_50_STEPS

resume_state = resolve_resume_state(OUTPUT_REPO_ID.strip(), OUTPUT_DIR, EFFECTIVE_STEPS) if (AUTO_RESUME_FROM_HUB and push_hub) else {"mode": "fresh", "latest_step": 0, "resume_cfg": None}
LOG_DIR = WORK_DIR / "logs" / OUTPUT_DIR.name
if resume_state["mode"] == "already_trained":
    run_stats = {"exit_code": 0, "skipped": True, "last_step": resume_state["latest_step"]}
else:
    if resume_state["resume_cfg"] is not None:
        cmd = ["lerobot-train", f"--config_path={resume_state['resume_cfg']}", "--resume=true"]
    else:
        if OUTPUT_DIR.exists():
            shutil.rmtree(OUTPUT_DIR)
        cmd = [
            "lerobot-train",
            f"--dataset.repo_id={DATASET_REPO_ID.strip()}",
            "--dataset.return_uint8=true",
            f"--output_dir={OUTPUT_DIR}",
            f"--job_name={JOB_NAME}",
            f"--steps={EFFECTIVE_STEPS}",
            f"--batch_size={RESOLVED_BATCH_SIZE}",
            f"--num_workers={DYN_WORKERS}",
            "--prefetch_factor=4",
            "--persistent_workers=true",
            f"--save_freq={EFFECTIVE_SAVE_FREQ}",
            f"--log_freq={25 if RUN_SMOKE_50_STEPS else 100}",
            f"--policy.push_to_hub={'true' if push_hub else 'false'}",
            f"--save_checkpoint_to_hub={'true' if (push_hub and SAVE_CHECKPOINT_TO_HUB) else 'false'}",
            "--policy.type=groot",
            f"--policy.base_model_path={BASE_POLICY_PATH}",
            f"--policy.optimizer_lr={RESOLVED_LR}",
            f"--policy.max_steps={EFFECTIVE_STEPS}",
            "--policy.embodiment_tag=new_embodiment",
            "--policy.tune_llm=false",
            "--policy.tune_visual=false",
            "--policy.tune_vlln=true",
            "--policy.tune_projector=true",
            "--policy.tune_diffusion_model=true",
            "--policy.use_flash_attention=false",
            "--policy.use_relative_actions=false",
            "--policy.action_decode_transform=none",
            "--policy.report_to=none",
        ]
        if DATASET_REVISION.strip():
            cmd.append(f"--dataset.revision={DATASET_REVISION.strip()}")
        if push_hub:
            cmd.append(f"--policy.repo_id={OUTPUT_REPO_ID.strip()}")
            cmd.append(f"--policy.private={'true' if PRIVATE_OUTPUT_REPO else 'false'}")
        if ENABLE_PHOTOMETRIC_AUG:
            cmd.append("--dataset.image_transforms.enable=true")
            cmd.append(f"--dataset.image_transforms.tfs={PHOTOMETRIC_ONLY_TFS}")

    run_stats = run_train_with_watchdog(
        cmd,
        LOG_DIR / "watchdog.log",
        checkpoints_root=(OUTPUT_DIR / "checkpoints") if (push_hub and SAVE_CHECKPOINT_TO_HUB) else None,
        output_repo_id=OUTPUT_REPO_ID.strip() if (push_hub and SAVE_CHECKPOINT_TO_HUB) else None,
        max_local_ckpts=MAX_LOCAL_CKPTS,
        is_smoke=RUN_SMOKE_50_STEPS,
    )
print("训练完成:", run_stats)
"""
    cell6 = """#@title 6. Schema v3 流式选优 + FP32/BF16 对齐检验 + Drive 备份与本机 lerobot-rollout 命令
eval_summary = None
push_hub = not RUN_SMOKE_50_STEPS
if DEV_DATASET_REPO_ID.strip() and push_hub and ((OUTPUT_DIR / "checkpoints").is_dir() or SAVE_CHECKPOINT_TO_HUB):
    eval_summary = evaluate_checkpoints_v3_and_promote(
        checkpoints_root=OUTPUT_DIR / "checkpoints",
        dev_repo_id=DEV_DATASET_REPO_ID.strip(),
        dev_revision=DEV_DATASET_REVISION.strip() or None,
        output_repo_id=OUTPUT_REPO_ID.strip(),
        private_repo=PRIVATE_OUTPUT_REPO,
        out_dir=OUTPUT_DIR / "eval",
        push_best_to_hub=True,
        stream_hub_tags=SAVE_CHECKPOINT_TO_HUB,
        check_bf16_parity=True,
    )

if IS_COLAB and SAVE_TO_DRIVE_BACKUP and (OUTPUT_DIR / "eval" / "dev_curve.json").is_file():
    from google.colab import drive
    drive.mount("/content/drive")
    dst_root = Path("/content/drive/MyDrive/so101_colab_backups") / OUTPUT_DIR.name
    dst_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUTPUT_DIR / "eval" / "dev_curve.json", dst_root / "dev_curve.json")
    print("已备份 dev_curve.json 到 Google Drive:", dst_root)

if push_hub:
    print("\\n1) 本机拉回纯推理权重（排除 checkpoints/*，推理约占 8.5 GB 显存）：")
    print(f'hf download {OUTPUT_REPO_ID.strip()} --exclude "checkpoints/*" --local-dir "models/{JOB_NAME}"')
    print("\\n2) 本机无头真机推理（使用 lerobot-rollout，关闭 Rerun --display_data=false）：")
    print(
        f'lerobot-rollout --policy.path="models/{JOB_NAME}" --policy.n_action_steps=10 '
        '--robot.type=so101_follower --robot.use_degrees=true '
        '--strategy.type=base --inference.type=sync --return_to_initial_position=false '
        '--display_data=false --duration=45 '
        '--task="Put the pumpkin seed crisp into the middle box."'
    )
safe_disconnect_colab(AUTO_DISCONNECT_ON_FINISH)
"""
    return _make_nb(
        "groot_n17_so101_colab_template.ipynb",
        [("markdown", cell0), ("code", cell1), ("code", cell2), ("code", cell3), ("code", cell4), ("code", cell5), ("code", cell6)],
    )


def main() -> None:
    targets = {
        "smolvla_so101_train_template.ipynb": build_smolvla_template(),
        "pi05_so101_colab_template.ipynb": build_pi05_template(),
        "groot_n17_so101_colab_template.ipynb": build_groot_template(),
    }
    for fname, nb in targets.items():
        path = NOTEBOOKS_DIR / fname
        payload = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
        path.write_text(payload, encoding="utf-8")
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        print(f"Wrote {path} ({len(payload)} bytes, sha256={digest[:16]}...)")


if __name__ == "__main__":
    main()
