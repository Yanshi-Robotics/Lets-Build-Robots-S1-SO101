#!/usr/bin/env python3
"""Standalone GR00T N1.7 cloud/local training runner for SO-101 dual-snack-sorting-v1 (sort_en3).

Remediates both root causes discovered in Run 2026-11-28-02:
  1. 0-CU preflight gate probe for BOTH `nvidia/GR00T-N1.7-3B` and the hidden tokenizer
     dependency `nvidia/Cosmos-Reason2-2B` (`processor_groot.py:1371`) before GPU allocation/training.
  2. Rolling cleanup of local `training_state/optimizer_state.safetensors` (~13 GB each) on
     strictly older checkpoints once their immutable tag is verified on Hugging Face Hub,
     preventing `6 x 25.5 GB = 153 GB` from exhausting Colab `/content` SSD while preserving
     all `pretrained_model/` folders for fast `sort_dev` U-curve selection.
"""
from __future__ import annotations

import argparse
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
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

GATED_GROOT_REPOS: tuple[str, ...] = (
    "nvidia/GR00T-N1.7-3B",
    "nvidia/Cosmos-Reason2-2B",
)

DEFAULT_DATASET_REPO = "yanshi-robotics/so101-dual-sort-en3-72ep-20261127"
DEFAULT_DATASET_REV = "v1.0-sort-en3-72ep"
DEFAULT_DEV_REPO = "yanshi-robotics/so101-dual-sort-en3-18ep-dev-20261127"
DEFAULT_DEV_REV = "v1.0-sort-en3-18ep-dev"
DEFAULT_OUTPUT_REPO = "yanshi-robotics/so101-groot-dual-sort-en3-72ep-12k-20261127"

PHOTOMETRIC_ONLY_TFS = (
    '{"brightness":{"weight":1.0,"type":"ColorJitter","kwargs":{"brightness":[0.8,1.2]}},'
    '"contrast":{"weight":1.0,"type":"ColorJitter","kwargs":{"contrast":[0.8,1.2]}},'
    '"saturation":{"weight":1.0,"type":"ColorJitter","kwargs":{"saturation":[0.5,1.5]}},'
    '"hue":{"weight":1.0,"type":"ColorJitter","kwargs":{"hue":[-0.05,0.05]}},'
    '"sharpness":{"weight":1.0,"type":"SharpnessJitter","kwargs":{"sharpness":[0.5,1.5]}}}'
)


def verify_gated_groot_repos(
    repos: tuple[str, ...] = GATED_GROOT_REPOS,
    download_fn: Callable[..., Any] | None = None,
) -> list[str]:
    """Probe gated Hugging Face repositories before training starts (0 wasted GPU time)."""
    if download_fn is None:
        from huggingface_hub import hf_hub_download

        download_fn = hf_hub_download

    verified: list[str] = []
    for repo_id in repos:
        try:
            download_fn(repo_id, "config.json", repo_type="model")
            verified.append(repo_id)
        except Exception as exc:
            raise RuntimeError(
                f"Gated model access missing for '{repo_id}' ({type(exc).__name__}). "
                f"Please sign in with the same HF_TOKEN account at https://huggingface.co/{repo_id} "
                f"and click Agree/Submit (gated=auto grants instant access), then rerun."
            ) from exc
    return verified


def prune_pushed_older_optimizer_states(
    checkpoints_root: Path,
    remote_tags: set[str],
) -> list[tuple[str, int]]:
    """Remove local `training_state/` from older checkpoints already backed up to HF Hub.

    Always preserves:
      - Every checkpoint's `pretrained_model/` (needed for 2-min cloud `sort_dev` evaluation)
      - The highest local checkpoint's `training_state/` (fast local resume anchor)
    """
    if not checkpoints_root.is_dir():
        return []

    numeric_dirs = sorted(
        (c for c in checkpoints_root.iterdir() if c.is_dir() and c.name.isdigit()),
        key=lambda p: int(p.name),
    )
    if len(numeric_dirs) <= 1:
        return []

    pruned: list[tuple[str, int]] = []
    older_dirs = numeric_dirs[:-1]
    for ckpt_dir in older_dirs:
        step_tag = ckpt_dir.name
        if step_tag not in remote_tags:
            continue
        tstate = ckpt_dir / "training_state"
        if not tstate.is_dir():
            continue
        reclaimed = sum(
            f.stat().st_size for f in tstate.rglob("*") if f.is_file() and not f.is_symlink()
        )
        shutil.rmtree(tstate)
        pruned.append((step_tag, reclaimed))
    return pruned


def build_groot_train_cmd(
    *,
    dataset_repo_id: str,
    dataset_revision: str | None,
    output_dir: Path,
    job_name: str,
    steps: int,
    batch_size: int,
    save_freq: int,
    base_model_path: str = "nvidia/GR00T-N1.7-3B",
    output_repo_id: str | None = None,
    private_repo: bool = True,
    push_to_hub: bool = True,
    save_checkpoint_to_hub: bool = True,
    enable_photometric_aug: bool = True,
    num_workers: int | None = None,
) -> list[str]:
    """Construct canonical LeRobot 0.6.1 `lerobot-train` CLI args for GR00T N1.7."""
    if steps <= 0 or batch_size <= 0 or save_freq <= 0:
        raise ValueError("steps, batch_size, and save_freq must all be positive integers")

    log_freq = 25 if steps <= 100 else 100
    cmd = [
        "lerobot-train",
        "--policy.type=groot",
        f"--policy.base_model_path={base_model_path}",
        f"--dataset.repo_id={dataset_repo_id}",
        f"--job_name={job_name}",
        f"--batch_size={batch_size}",
        f"--steps={steps}",
        f"--save_freq={save_freq}",
        f"--log_freq={log_freq}",
        f"--policy.max_steps={steps}",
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
        f"--output_dir={output_dir}",
        f"--policy.push_to_hub={'true' if push_to_hub else 'false'}",
        f"--save_checkpoint_to_hub={'true' if (push_to_hub and save_checkpoint_to_hub) else 'false'}",
    ]
    if dataset_revision:
        cmd.append(f"--dataset.revision={dataset_revision}")
    if num_workers is not None:
        cmd.append(f"--num_workers={num_workers}")
    if push_to_hub and output_repo_id:
        cmd.append(f"--policy.repo_id={output_repo_id}")
        cmd.append(f"--policy.private={'true' if private_repo else 'false'}")
    if enable_photometric_aug:
        cmd.append("--dataset.image_transforms.enable=true")
        cmd.append(f"--dataset.image_transforms.tfs={PHOTOMETRIC_ONLY_TFS}")
    return cmd


def _fetch_remote_tags_safe(output_repo_id: str | None) -> set[str]:
    if not output_repo_id:
        return set()
    try:
        from huggingface_hub import HfApi

        refs = HfApi().list_repo_refs(output_repo_id, repo_type="model")
        return {t.name for t in refs.tags}
    except Exception:
        return set()


def _terminate_proc_group(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        proc.terminate()
    for _ in range(10):
        if proc.poll() is not None:
            return
        time.sleep(0.5)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        proc.kill()


def run_train_with_watchdog(
    cmd: list[str],
    log_path: Path,
    *,
    checkpoints_root: Path | None = None,
    output_repo_id: str | None = None,
    prune_pushed_optimizers: bool = True,
    max_idle_sec: int = 300,
    max_grad_norm: float = 100.0,
    max_high_grad_streak: int = 20,
    diverge_step: int = 2000,
    diverge_loss: float = 0.50,
) -> dict[str, Any]:
    """Run `lerobot-train` with 4-layer crash/divergence abort and rolling disk pruning."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("Executing:", shlex.join(cmd), flush=True)

    line_q: queue.Queue[str | None] = queue.Queue()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )

    def _reader() -> None:
        assert proc.stdout is not None
        for ln in proc.stdout:
            line_q.put(ln)
        line_q.put(None)

    threading.Thread(target=_reader, daemon=True).start()

    step_re = re.compile(r"step[:=]\s*([0-9]+(?:\.[0-9]+)?[kK]?)")
    loss_re = re.compile(r"loss[:=]\s*([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|nan|inf|-inf)", re.I)
    grdn_re = re.compile(r"(?:grdn|grad_norm)[:=]\s*([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|nan|inf|-inf)", re.I)

    start_ts = time.monotonic()
    last_activity = start_ts
    last_prune_check = start_ts
    loss_window: deque[float] = deque(maxlen=20)
    high_grad_streak = 0
    last_step = 0
    last_loss: float | None = None
    abort_reason: str | None = None
    reclaimed_bytes_total = 0

    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n{shlex.join(cmd)}\n")
        lf.flush()
        while True:
            try:
                line = line_q.get(timeout=5.0)
            except queue.Empty:
                now = time.monotonic()
                if proc.poll() is not None:
                    break
                if now - last_activity > max_idle_sec:
                    abort_reason = f"WATCHDOG_IDLE_TIMEOUT: >{int(now - last_activity)}s without output"
                    lf.write(f"[ABORT] {abort_reason}\n")
                    _terminate_proc_group(proc)
                    break
                continue

            if line is None:
                break
            now = time.monotonic()
            last_activity = now
            print(line, end="", flush=True)
            lf.write(line)
            lf.flush()

            low = line.lower()
            if "outofmemoryerror" in low or "cuda out of memory" in low:
                abort_reason = "WATCHDOG_CUDA_OOM: GPU memory exhausted"
                _terminate_proc_group(proc)
                break

            sm = step_re.search(line)
            if sm:
                raw_s = sm.group(1).lower()
                last_step = int(float(raw_s[:-1]) * 1000) if raw_s.endswith("k") else int(float(raw_s))

            lm = loss_re.search(line)
            if lm:
                val = float(lm.group(1))
                last_loss = val
                if not math.isfinite(val):
                    abort_reason = f"WATCHDOG_NONFINITE_LOSS at step={last_step}: {val}"
                    _terminate_proc_group(proc)
                    break
                loss_window.append(val)
                if last_step >= diverge_step and len(loss_window) == loss_window.maxlen:
                    mean_l = sum(loss_window) / len(loss_window)
                    if mean_l > diverge_loss:
                        abort_reason = f"WATCHDOG_LOSS_DIVERGED at step={last_step}: mean_loss={mean_l:.4f} > {diverge_loss}"
                        _terminate_proc_group(proc)
                        break

            gm = grdn_re.search(line)
            if gm:
                gval = float(gm.group(1))
                if not math.isfinite(gval):
                    abort_reason = f"WATCHDOG_NONFINITE_GRAD at step={last_step}: {gval}"
                    _terminate_proc_group(proc)
                    break
                if gval > max_grad_norm:
                    high_grad_streak += 1
                    if high_grad_streak >= max_high_grad_streak:
                        abort_reason = f"WATCHDOG_GRAD_EXPLOSION: {high_grad_streak}x > {max_grad_norm}"
                        _terminate_proc_group(proc)
                        break
                else:
                    high_grad_streak = 0

            if (
                prune_pushed_optimizers
                and checkpoints_root is not None
                and output_repo_id
                and (now - last_prune_check >= 60.0 or "checkpoint" in low)
            ):
                last_prune_check = now
                tags = _fetch_remote_tags_safe(output_repo_id)
                for step_tag, freed in prune_pushed_older_optimizer_states(checkpoints_root, tags):
                    reclaimed_bytes_total += freed
                    msg = f"[DiskGuard] Pruned local training_state for Hub-synced tag {step_tag} (freed {freed / (1024**3):.2f} GiB)\n"
                    print(msg, end="", flush=True)
                    lf.write(msg)

    rc = proc.wait()
    elapsed_sec = round(time.monotonic() - start_ts, 1)
    if abort_reason:
        raise RuntimeError(f"{abort_reason} (elapsed={elapsed_sec}s, last_step={last_step}, log={log_path})")
    if rc != 0:
        raise RuntimeError(f"lerobot-train exited with rc={rc} (elapsed={elapsed_sec}s, last_step={last_step}, log={log_path})")
    return {
        "exit_code": rc,
        "elapsed_sec": elapsed_sec,
        "last_step": last_step,
        "last_loss": last_loss,
        "reclaimed_optimizer_gib": round(reclaimed_bytes_total / (1024**3), 2),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-repo-id", default=DEFAULT_DATASET_REPO)
    p.add_argument("--dataset-revision", default=DEFAULT_DATASET_REV)
    p.add_argument("--dev-repo-id", default=DEFAULT_DEV_REPO)
    p.add_argument("--dev-revision", default=DEFAULT_DEV_REV)
    p.add_argument("--output-repo-id", default=DEFAULT_OUTPUT_REPO)
    p.add_argument("--work-dir", type=Path, default=Path("./work_groot_standalone"))
    p.add_argument("--job-name", default="so101_groot_en3_a100_standalone")
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--save-freq", type=int, default=2000)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--skip-smoke", action="store_true")
    p.add_argument("--no-prune-pushed-optimizers", action="store_true")
    p.add_argument("--eval-after-train", action="store_true", default=True)
    p.add_argument("--dry-run", action="store_true", help="Verify CLI construction without touching HF or GPU")
    args = p.parse_args(argv)

    work_dir = args.work_dir.resolve()
    smoke_dir = work_dir / "outputs" / f"{args.job_name}_smoke50"
    out_dir = work_dir / "outputs" / args.job_name
    log_dir = work_dir / "outputs" / f"{args.job_name}_logs"

    smoke_cmd = build_groot_train_cmd(
        dataset_repo_id=args.dataset_repo_id,
        dataset_revision=args.dataset_revision,
        output_dir=smoke_dir,
        job_name=args.job_name,
        steps=50,
        batch_size=args.batch_size,
        save_freq=50,
        push_to_hub=False,
        save_checkpoint_to_hub=False,
        num_workers=args.num_workers,
    )
    full_cmd = build_groot_train_cmd(
        dataset_repo_id=args.dataset_repo_id,
        dataset_revision=args.dataset_revision,
        output_dir=out_dir,
        job_name=args.job_name,
        steps=args.steps,
        batch_size=args.batch_size,
        save_freq=args.save_freq,
        output_repo_id=args.output_repo_id,
        private_repo=True,
        push_to_hub=True,
        save_checkpoint_to_hub=True,
        num_workers=args.num_workers,
    )

    if args.dry_run:
        print(json.dumps({
            "gated_repos_to_probe": list(GATED_GROOT_REPOS),
            "smoke_cmd": smoke_cmd,
            "full_cmd": full_cmd,
            "rolling_optimizer_prune": not args.no_prune_pushed_optimizers,
        }, indent=2, ensure_ascii=False))
        return 0

    verified = verify_gated_groot_repos()
    print(f"[Gate PASS] Verified access to gated dependencies: {verified}", flush=True)

    if not args.skip_smoke:
        if smoke_dir.exists():
            shutil.rmtree(smoke_dir)
        run_train_with_watchdog(smoke_cmd, log_dir / "smoke_watchdog.log", diverge_step=999999)
        if smoke_dir.exists():
            shutil.rmtree(smoke_dir)
        if args.smoke_only:
            return 0

    if out_dir.exists():
        shutil.rmtree(out_dir)
    stats = run_train_with_watchdog(
        full_cmd,
        log_dir / "watchdog.log",
        checkpoints_root=out_dir / "checkpoints",
        output_repo_id=args.output_repo_id,
        prune_pushed_optimizers=not args.no_prune_pushed_optimizers,
    )
    print("Training completed:", json.dumps(stats, ensure_ascii=False), flush=True)

    if args.eval_after_train and (out_dir / "checkpoints").is_dir():
        eval_script = Path(__file__).resolve().parents[1] / "evaluation" / "eval_dev_and_probe.py"
        eval_cmd = [
            sys.executable,
            str(eval_script),
            f"--checkpoints-root={out_dir / 'checkpoints'}",
            f"--dev-repo-id={args.dev_repo_id}",
            f"--dev-revision={args.dev_revision}",
            f"--out-dir={out_dir / 'eval'}",
        ]
        subprocess.run(eval_cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
