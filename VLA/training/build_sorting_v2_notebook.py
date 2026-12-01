#!/usr/bin/env python3
"""Deterministically generate and 4-mirror sync `vla_sorting_v2_serial_colab.ipynb`.

Embeds the repository's canonical V2 runtime scripts (`run_smolvla_v2_train.py`,
`run_pi05_v2_train.py`, `eval_dev_and_probe.py`) as gzip+base64 payloads with
SHA-256 verification locks inside Cell 3 so single-file upload works on Google
Colab / AutoDL / RunPod with ZERO `git push` and ZERO code drift.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
S1_ROOT = REPO_ROOT.parents[1]

EMBEDDED_SOURCES: dict[str, Path] = {
    "run_smolvla_v2_train.py": REPO_ROOT / "VLA" / "training" / "run_smolvla_v2_train.py",
    "run_pi05_v2_train.py": REPO_ROOT / "VLA" / "training" / "run_pi05_v2_train.py",
    "eval_dev_and_probe.py": REPO_ROOT / "VLA" / "evaluation" / "eval_dev_and_probe.py",
}

MIRROR_PATHS: list[Path] = [
    S1_ROOT / "05-工具与云端训练" / "Google-Colab支持" / "templates" / "vla_sorting_v2_serial_colab.ipynb",
    REPO_ROOT / "notebooks" / "vla_sorting_v2_serial_colab.ipynb",
    S1_ROOT / "R1-Experiment" / "VLA-Sorting-Task-V2-2026-11-29" / "vla_sorting_v2_serial_colab.ipynb",
    (
        S1_ROOT
        / "R1-Experiment"
        / "VLA-Sorting-Task-V2-2026-11-29"
        / "trains"
        / "VLA-Sorting-Task-V2-Train1-Colab-A100-Serial-2026-11-29"
        / "code-snapshot"
        / "vla_sorting_v2_serial_colab.ipynb"
    ),
]


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _encode_payload(raw: bytes) -> str:
    # mtime=0 ensures deterministic gzip output across runs.
    gz = gzip.compress(raw, compresslevel=9, mtime=0)
    return base64.b64encode(gz).decode("ascii")


def _to_source_lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def build_notebook_dict(dataset_shas: dict[str, str] | None = None) -> dict[str, Any]:
    shas = dataset_shas or {}
    native_sha = shas.get("smolvla_groot_train", "670896e0463fd3f1c23a93e67bdea8b0ba4224f2")
    pi05_sha = shas.get("pi05_train", "ee6cad9f6cc56d349d40b0f523b5951ec2be615a")
    dev_sha = shas.get("shared_dev", "6cd69b56d7c4eb16eb1ca778b159816badbd60aa")

    embedded_b64: dict[str, str] = {}
    embedded_sha256: dict[str, str] = {}
    for name, src_path in EMBEDDED_SOURCES.items():
        if not src_path.is_file():
            raise FileNotFoundError(f"Canonical V2 runtime script missing: {src_path}")
        raw = src_path.read_bytes()
        embedded_b64[name] = _encode_payload(raw)
        embedded_sha256[name] = _sha256_bytes(raw)

    cell0_md = (
        "# SO-101 VLA Sorting Task V2 — 80 GB+ Serial 3-Model Cloud Training Template\n\n"
        "> **Season 1 VLA Sorting V2 通用三模型串行训练模板**（`LeRobot 0.6.1` · `LeRobotDataset v3.0` · 单文件自包含，支持 Colab `A100 80 GB` / `G4 96 GB` · AutoDL · RunPod）  \n"
        "> **串行三阶段**：`Stage 1 SmolVLA V2 (bs=128×25k · FP32 expert)` → `Stage 2 π₀.₅ V2 (Flagship 80 GB Full-FT 2.83B · bs=32×30k · SDPA)` → `Stage 3 GR00T N1.7 V2 (bs=64×25k · SDPA)`\n\n"
        "### 核心工程护栏\n"
        "1. **不限 24 h、80 GB+ 显存满载与充分训练优先**：不因单次会话时长上限妥协 batch size 或训练轮数；跨 24 h 断开后重开本 Notebook 点击 **Run all** 即可自动从最新 HF Hub Tag 与 Drive `stage_status.json` 无缝续训。\n"
        "2. **50 步冒烟显存门禁（`<= 74 GiB`）**：每阶段先跑 50 步验真 `trainable_bf16 == 0` 与峰值显存；若逼近 OOM 自动安全降一档 batch size 并按 $\\sqrt{\\text{bs}}$ 重算学习率。\n"
        "3. **Watchdog v2 + 全阶段 DiskGuard v3**：正常无输出门限 `600 s`，上传检查点自动放宽至 **`1800 s`** 并打印 60 s 心跳；`HF_XET_HIGH_PERFORMANCE=1` 全局拉满上传带宽；三阶段统一两级滚动清盘（绝不撑爆 Colab SSD）。\n"
        "4. **零漂移自包含评测与自动归档**：Cell 3 内嵌带 SHA-256 校验锁的仓内正本脚本；完训后自动流式评测全部 10 档 V2 `24ep dev` + 可选 V1 跨代对照 + GR00T FP32/BF16 对齐检验，自动落盘全部曲线与环境快照至 Drive `artifacts/`，并在 60 秒后调用 `runtime.unassign()` 停计 CU。\n\n"
        "### 启动前 3 项检查\n"
        "- 在 **Cell 1** 将 `OUTPUT_HF_NAMESPACE` 改为**你自己的 Hugging Face 用户名**（或你具写权限的组织名）；默认输入数据仓已指向公开的 `yanshi-robotics/so101-snack-sorting-v2-*@v2.0.0`（开箱免授权只读复现，也可替换为自己的数据集）。\n"
        "- Colab 左侧 **Secrets (钥匙图标)** 已写入你自己的写入权限 **`HF_TOKEN`**（Write token，开启 Notebook 访问权限；Cell 4 会在 0-CU 阶段自动核验你对目标输出命名空间的写权限）。\n"
        "- Hugging Face 账号已点击同意 3 个门控基座协议：`google/paligemma-3b-pt-224`、`nvidia/GR00T-N1.7-3B`、`nvidia/Cosmos-Reason2-2B`。\n"
        "- 选择 **A100 High-RAM (80 GB)** 或 **G4 (96 GB)** 运行时 → 点击 **Runtime → Run all** 即可合盖后台运行。\n"
    )

    cell1_code = f"""#@title 1. V2 三模型串行训练配置（通用模板 · 80 GB+ 满载 + 跨 24h 自动续训）
NETWORK_MODE = "auto" #@param ["auto", "direct", "autodl_turbo", "hf_mirror"]
LEROBOT_VERSION = "0.6.1" #@param {{type:"string"}}
REQUIRE_A100_80GB = True #@param {{type:"boolean"}}
SEED = 42 #@param {{type:"integer"}}

# --- 3 份 V2 官方公开只读数据仓（Apache-2.0 公开免 Token 只读，锁定不可变 v2.0.0 Tag；也可替换为你自己的 v3.0 数据集） ---
NATIVE_TRAIN_REPO = "yanshi-robotics/so101-snack-sorting-v2-train" #@param {{type:"string"}}
NATIVE_TRAIN_REV = "v2.0.0" #@param {{type:"string"}}
PI05_TRAIN_REPO = "yanshi-robotics/so101-snack-sorting-v2-train-pi05" #@param {{type:"string"}}
PI05_TRAIN_REV = "v2.0.0" #@param {{type:"string"}}
DEV_REPO = "yanshi-robotics/so101-snack-sorting-v2-dev" #@param {{type:"string"}}
DEV_REV = "v2.0.0" #@param {{type:"string"}}
V1_DEV_REPO = "yanshi-robotics/so101-dual-sort-en3-18ep-dev-20261127" #@param {{type:"string"}}
V1_DEV_REV = "v1.0-sort-en3-18ep-dev" #@param {{type:"string"}}
RUN_V1_DEV_REGRESSION = False #@param {{type:"boolean"}}  # 可选：开启后对最优档补跑 V1 18ep 跨代对比

LOCKED_V2_DATASET_SHAS = {{
    "smolvla_groot_train": "{native_sha}",
    "pi05_train": "{pi05_sha}",
    "shared_dev": "{dev_sha}",
}}

MIN_V2_TRAIN_EPISODES = 96
MIN_V2_TRAIN_FRAMES = 28000
MIN_V2_DEV_EPISODES = 24
MIN_DISTINCT_TASKS = 3

# --- 输出模型仓配置（必填：将 OUTPUT_HF_NAMESPACE 改为你自己的 HF 用户名或具写权限的组织名） ---
# Hugging Face 默认 public（免费私有上限仅 100 GB，三模型全 10 档需 ~450-520 GB）；设 private 须显式声明并确认配额
OUTPUT_HF_NAMESPACE = "<your-hf-user>" #@param {{type:"string"}}
RUN_TAG = "so101-sort-en3-v2" #@param {{type:"string"}}
SMOLVLA_OUT_REPO = "" #@param {{type:"string"}}  # 留空自动使用 {{OUTPUT_HF_NAMESPACE}}/{{RUN_TAG}}-smolvla
PI05_OUT_REPO = "" #@param {{type:"string"}}     # 留空自动使用 {{OUTPUT_HF_NAMESPACE}}/{{RUN_TAG}}-pi05
GROOT_OUT_REPO = "" #@param {{type:"string"}}    # 留空自动使用 {{OUTPUT_HF_NAMESPACE}}/{{RUN_TAG}}-groot
PRIVATE_OUTPUT_REPO = False #@param {{type:"boolean"}}

_out_ns = OUTPUT_HF_NAMESPACE.strip().strip("/")
_run_tag = RUN_TAG.strip().strip("/") or "so101-sort-en3-v2"
SMOLVLA_OUT_REPO = SMOLVLA_OUT_REPO.strip() or f"{{_out_ns}}/{{_run_tag}}-smolvla"
PI05_OUT_REPO = PI05_OUT_REPO.strip() or f"{{_out_ns}}/{{_run_tag}}-pi05"
GROOT_OUT_REPO = GROOT_OUT_REPO.strip() or f"{{_out_ns}}/{{_run_tag}}-groot"

# --- 阶段开关与 80 GB 满载充分训练超参（全 10 档完整 U 曲线） ---
RUN_STAGE_SMOLVLA = True #@param {{type:"boolean"}}
RUN_STAGE_PI05 = True #@param {{type:"boolean"}}
RUN_STAGE_GROOT = True #@param {{type:"boolean"}}
RUN_SMOKE_BEFORE_FULL = True #@param {{type:"boolean"}}

SMOLVLA_USE_FP32_EXPERT = True #@param {{type:"boolean"}}
PI05_MODE = "full_ft_32" #@param ["full_ft_32", "expert_128"]
PI05_ATTN_IMPL = "sdpa" #@param ["sdpa", "eager"]

# Stage 1: SmolVLA V2 (112.5 epochs on 28,434 frames; 10 ckpts)
SMOLVLA_BS = 128
SMOLVLA_STEPS = 25000
SMOLVLA_SAVE_FREQ = 2500
SMOLVLA_LR = 1.4e-4
SMOLVLA_WARMUP = 1000
SMOLVLA_DECAY_LR = 2.5e-6
SMOLVLA_BS_LADDER = [128, 96, 64]

# Stage 2: pi0.5 V2 (Flagship full_ft_32: 2.83B unfrozen FP32 master + vocab frozen BF16; 33.8 epochs; 10 ckpts)
if PI05_MODE == "full_ft_32":
    PI05_BS = 32
    PI05_STEPS = 30000
    PI05_SAVE_FREQ = 3000
    PI05_LR = 2.5e-5
    PI05_WARMUP = 1000
    PI05_DECAY_LR = 2.5e-6
    PI05_BS_LADDER = [32, 24, 16]
else:
    PI05_BS = 128
    PI05_STEPS = 15000
    PI05_SAVE_FREQ = 1500
    PI05_LR = 5.0e-5
    PI05_WARMUP = 750
    PI05_DECAY_LR = 2.5e-6
    PI05_BS_LADDER = [128, 96, 64]

# Stage 3: GR00T N1.7 V2 (56.3 epochs on 28,434 frames; 10 ckpts)
GROOT_BS = 64
GROOT_STEPS = 25000
GROOT_SAVE_FREQ = 2500
GROOT_LR = 1.4e-4
GROOT_WARMUP_RATIO = 0.05
GROOT_BS_LADDER = [64, 48, 32]

# --- 显存、磁盘与持久化安全护栏 ---
MAX_SMOKE_VRAM_GIB = 74.0 #@param {{type:"number"}}
MAX_LOCAL_CKPTS = 2 #@param {{type:"integer"}}
MIN_FREE_DISK_GB = 120.0 #@param {{type:"number"}}
MOUNT_GOOGLE_DRIVE = True #@param {{type:"boolean"}}
DRIVE_RUN_SUBDIR = "so101_vla_colab/v2_serial_run" #@param {{type:"string"}}
MIRROR_WEIGHTS_TO_DRIVE = False #@param {{type:"boolean"}}
PRUNE_LOCAL_CKPTS_BETWEEN_STAGES = True #@param {{type:"boolean"}}
AUTO_UNASSIGN_AFTER_RUN = True #@param {{type:"boolean"}}

print(
    f"[V2 Final Freeze Config] seed={{SEED}} | "
    f"SmolVLA={{RUN_STAGE_SMOLVLA}} (bs={{SMOLVLA_BS}}x{{SMOLVLA_STEPS}}, fp32_expert={{SMOLVLA_USE_FP32_EXPERT}}) | "
    f"pi0.5={{RUN_STAGE_PI05}} (mode={{PI05_MODE}}, attn={{PI05_ATTN_IMPL}}, bs={{PI05_BS}}x{{PI05_STEPS}}) | "
    f"GR00T={{RUN_STAGE_GROOT}} (bs={{GROOT_BS}}x{{GROOT_STEPS}})"
)
"""

    cell2_code = """#@title 2. 0-CU 硬件/磁盘门禁、Drive 挂载、依赖安装与云端环境快照采集
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import sys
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
        res = subprocess.run(
            ["bash", "-lc", "source /etc/network_turbo >/dev/null 2>&1 && env"],
            capture_output=True, text=True, check=False,
        )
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

gpu_name, gpu_vram_gb, driver_ver = "NONE", 0.0, "unknown"
try:
    q = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    parts = [x.strip() for x in q.stdout.strip().splitlines()[0].split(",")]
    gpu_name = parts[0]
    gpu_vram_gb = float(parts[1]) / 1024.0
    driver_ver = parts[2] if len(parts) > 2 else "unknown"
except Exception as exc:
    raise RuntimeError(f"未检测到可用 NVIDIA GPU（{exc}）。请先切换 A100 80 GB 运行时！") from exc

disk = shutil.disk_usage(WORK_DIR)
free_gb = disk.free / (1024 ** 3)
total_gb = disk.total / (1024 ** 3)
CPU_COUNT = os.cpu_count() or 4
DYN_WORKERS = min(8, max(2, CPU_COUNT - 2))
print(
    f"平台={PLATFORM} | GPU={gpu_name} ({gpu_vram_gb:.1f} GB, driver={driver_ver}) | "
    f"CPU={CPU_COUNT} (DYN_WORKERS={DYN_WORKERS}) | 磁盘={free_gb:.1f}/{total_gb:.1f} GB | WORK_DIR={WORK_DIR}"
)

if REQUIRE_A100_80GB and gpu_vram_gb < 75.0:
    raise RuntimeError(
        f"当前 GPU 为 {gpu_name} ({gpu_vram_gb:.1f} GB)，低于 75 GB 门禁！"
        "请切换 A100 High-RAM (80 GB) 运行时后重跑。"
    )
if free_gb < MIN_FREE_DISK_GB:
    raise RuntimeError(
        f"当前可用磁盘仅 {free_gb:.1f} GB (< {MIN_FREE_DISK_GB:.0f} GB 门禁)，请新建干净运行时释放 SSD。"
    )

if IS_COLAB and MOUNT_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE_ROOT = Path("/content/drive/MyDrive") / DRIVE_RUN_SUBDIR
else:
    DRIVE_ROOT = WORK_DIR / "state_backup"
DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR = DRIVE_ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
print(f"持久化目录: {DRIVE_ROOT} | 封版证据导出目录: {ARTIFACTS_DIR}")

if shutil.which("uv") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
subprocess.run(
    ["uv", "pip", "install", "--python", sys.executable, f"lerobot[smolvla,pi,groot]=={LEROBOT_VERSION}", "hf_transfer"],
    check=True,
)

import importlib.metadata as importlib_metadata
import torch

def _pkg_ver(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None

env_snapshot = {
    "schema_version": 1,
    "captured_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    "platform": PLATFORM,
    "os": platform.platform(),
    "python_version": platform.python_version(),
    "cpu_count": CPU_COUNT,
    "dyn_workers": DYN_WORKERS,
    "disk_total_gb": round(total_gb, 2),
    "disk_free_gb": round(free_gb, 2),
    "gpu": {
        "name": gpu_name,
        "vram_gb": round(gpu_vram_gb, 2),
        "driver_version": driver_ver,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "compute_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        "bf16_supported": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
    },
    "packages": {
        pkg: _pkg_ver(pkg)
        for pkg in (
            "lerobot",
            "torch",
            "torchvision",
            "transformers",
            "accelerate",
            "huggingface-hub",
            "safetensors",
            "peft",
            "av",
            "torchcodec",
            "datasets",
            "numpy",
            "scipy",
            "pandas",
        )
    },
    "env_flags": {
        "HF_XET_HIGH_PERFORMANCE": os.environ.get("HF_XET_HIGH_PERFORMANCE"),
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
    },
    "experiment_config": {
        "seed": SEED,
        "pi05_mode": PI05_MODE,
        "pi05_attn_impl": PI05_ATTN_IMPL,
        "smolvla_use_fp32_expert": SMOLVLA_USE_FP32_EXPERT,
    },
}
snap_path = ARTIFACTS_DIR / "colab_env_snapshot.json"
snap_path.write_text(json.dumps(env_snapshot, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
print(
    f"环境就绪: PyTorch={torch.__version__} | CUDA={torch.version.cuda} | "
    f"LeRobot={env_snapshot['packages']['lerobot']} | transformers={env_snapshot['packages']['transformers']} | "
    f"已保存环境快照 -> {snap_path}"
)
"""

    embedded_b64_literal = json.dumps(embedded_b64, indent=4, sort_keys=True)
    embedded_sha_literal = json.dumps(embedded_sha256, indent=4, sort_keys=True)

    cell3_code = (
        r'''#@title 3. 解包 SHA-256 锁定 V2 脚本 + Watchdog v2 + DiskGuard v3 + 冒烟显存门禁 + 流式 10 档选优引擎
import base64
import csv
import datetime as dt
import gzip
import hashlib
import json
import math
import os
import queue
import re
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

EMBEDDED_SCRIPTS_B64 = __EMBEDDED_SCRIPTS_B64__

EMBEDDED_SCRIPTS_SHA256 = __EMBEDDED_SCRIPTS_SHA256__

RUNTIME_DIR = WORK_DIR / "v2_runtime"
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
for _fname, _b64 in EMBEDDED_SCRIPTS_B64.items():
    _raw = gzip.decompress(base64.b64decode(_b64.encode("ascii")))
    _digest = hashlib.sha256(_raw).hexdigest()
    if _digest != EMBEDDED_SCRIPTS_SHA256[_fname]:
        raise RuntimeError(f"Embedded payload SHA-256 mismatch for {_fname}: {_digest} != {EMBEDDED_SCRIPTS_SHA256[_fname]}")
    (RUNTIME_DIR / _fname).write_bytes(_raw)

SMOLVLA_V2_SCRIPT = RUNTIME_DIR / "run_smolvla_v2_train.py"
PI05_V2_SCRIPT = RUNTIME_DIR / "run_pi05_v2_train.py"
EVAL_V2_SCRIPT = RUNTIME_DIR / "eval_dev_and_probe.py"
print(
    "[V2 Runtime 已解包并校验 SHA-256 PASS] "
    + ", ".join(f"{k}={v[:12]}" for k, v in sorted(EMBEDDED_SCRIPTS_SHA256.items()))
)

PHOTOMETRIC_ONLY_TFS = (
    '{"brightness":{"weight":1.0,"type":"ColorJitter","kwargs":{"brightness":[0.8,1.2]}},'
    '"contrast":{"weight":1.0,"type":"ColorJitter","kwargs":{"contrast":[0.8,1.2]}},'
    '"saturation":{"weight":1.0,"type":"ColorJitter","kwargs":{"saturation":[0.5,1.5]}},'
    '"hue":{"weight":1.0,"type":"ColorJitter","kwargs":{"hue":[-0.05,0.05]}},'
    '"sharpness":{"weight":1.0,"type":"SharpnessJitter","kwargs":{"sharpness":[0.5,1.5]}}}'
)
CAMERA_RENAME_MAP = '{"observation.images.top":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}'

STATUS_FILE = DRIVE_ROOT / "stage_status.json"


def load_status() -> dict:
    if STATUS_FILE.is_file():
        return json.loads(STATUS_FILE.read_text(encoding="utf-8"))
    return {
        "schema_version": 2,
        "experiment_id": "VLA-Sorting-Task-V2-2026-11-29",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "stages": {},
    }


def save_status(state: dict) -> None:
    state["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    tmp = STATUS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(STATUS_FILE)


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
    max_local_ckpts: int = MAX_LOCAL_CKPTS,
    low_disk_gb: float = 60.0,
) -> list[tuple[str, str, int]]:
    """Two-tier DiskGuard v3 active across ALL 3 stages.

    Tier 1: Once newest checkpoint's `training_state/scheduler_state.json` is atomically on disk,
            delete `training_state/` from strictly older Hub-verified checkpoints.
    Tier 2: When free disk < `low_disk_gb` OR local numeric checkpoints exceed `max_local_ckpts`,
            delete strictly older Hub-verified checkpoint directories (preserving newest `max_local_ckpts`);
            pruned checkpoints remain intact on HF Hub and are streamed one-by-one during evaluation.
    """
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

    # Tier 1: prune older training_state/ once verified on HF Hub.
    for old_dir in numeric_dirs[:-1]:
        if old_dir.name not in remote_tags:
            continue
        ts_dir = old_dir / "training_state"
        if ts_dir.is_dir():
            freed = _dir_size_bytes(ts_dir)
            shutil.rmtree(ts_dir, ignore_errors=True)
            actions.append((old_dir.name, "prune_training_state", freed))

    # Tier 2: prune strictly older pretrained_model dirs if disk tight or > max_local_ckpts.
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


STEP_RE = re.compile(
    r"step:(?P<step>\d+(?:\.\d+)?[kKmM]?).*?"
    r"loss:(?P<loss>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|nan|inf|-inf)"
    r"(?:.*?grdn:(?P<grdn>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|nan|inf|-inf))?"
    r"(?:.*?lr:(?P<lr>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?))?"
    r"(?:.*?updt_s:(?P<updt>\d+(?:\.\d+)?))?"
    r"(?:.*?data_s:(?P<data>\d+(?:\.\d+)?))?",
    re.IGNORECASE,
)


def _parse_step_num(raw: str) -> int:
    s = raw.strip().lower()
    if s.endswith("k"):
        return int(round(float(s[:-1]) * 1000))
    if s.endswith("m"):
        return int(round(float(s[:-1]) * 1_000_000))
    return int(float(s))


def parse_train_curve_csv(log_paths: list[Path], out_csv: Path) -> int:
    rows: list[dict] = []
    seen_steps: set[int] = set()
    for lp in log_paths:
        if not lp.is_file():
            continue
        for line in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = STEP_RE.search(line)
            if not m:
                continue
            step_i = _parse_step_num(m.group("step"))
            if step_i in seen_steps:
                continue
            seen_steps.add(step_i)
            rows.append({
                "step": step_i,
                "loss": m.group("loss"),
                "grad_norm": m.group("grdn") or "",
                "lr": m.group("lr") or "",
                "updt_s": m.group("updt") or "",
                "data_s": m.group("data") or "",
            })
    rows.sort(key=lambda r: r["step"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["step", "loss", "grad_norm", "lr", "updt_s", "data_s"])
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def run_train_with_watchdog(
    cmd: list[str],
    log_path: Path,
    *,
    stage_label: str,
    checkpoints_root: Path | None = None,
    output_repo_id: str | None = None,
    max_idle_sec: float = 600.0,
    upload_idle_sec: float = 1800.0,
    diverge_step: int = 3000,
    diverge_loss: float = 0.50,
    max_grad_norm: float = 100.0,
    grad_spike_patience: int = 20,
    is_smoke: bool = False,
) -> dict:
    """Watchdog v2: 600 s normal / 1800 s checkpoint upload window + 60 s heartbeat + DiskGuard v3."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_XET_HIGH_PERFORMANCE"] = "1"

    print(f"\n[Watchdog v2:{stage_label}] Launching: " + " ".join(cmd), flush=True)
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

    t_reader = threading.Thread(target=_reader, daemon=True)
    t_reader.start()

    start_t = time.monotonic()
    last_out_t = start_t
    last_hb_t = start_t
    last_vram_t = start_t
    last_dg_t = start_t
    in_upload_window = False
    peak_vram_gib = _query_gpu_used_gib()

    loss_window: deque[float] = deque(maxlen=10)
    high_grad_streak = 0
    last_step = 0
    last_loss: float | None = None
    abort_reason: str | None = None
    oom_detected = False

    with log_path.open("a", encoding="utf-8") as log_fh:
        log_fh.write(f"\n=== LAUNCH {dt.datetime.now(dt.timezone.utc).isoformat()} ===\n")
        log_fh.write("CMD: " + " ".join(cmd) + "\n")
        log_fh.flush()

        while True:
            now = time.monotonic()
            vram_interval = 5.0 if is_smoke else 30.0
            if now - last_vram_t >= vram_interval:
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
                        f"[Watchdog heartbeat:{stage_label}] step={last_step} | "
                        f"idle={idle_sec:.0f}s/{idle_limit:.0f}s (upload_win={in_upload_window}) | "
                        f"peak_vram={peak_vram_gib:.1f} GiB | free_disk={free_gb:.1f} GB",
                        flush=True,
                    )
                    last_hb_t = now

                if checkpoints_root is not None and output_repo_id and (now - last_dg_t >= 60.0):
                    tags = _fetch_remote_tags_safe(output_repo_id)
                    for step_tag, act, freed in run_disk_guard_v3(checkpoints_root, tags):
                        print(f"[DiskGuard v3:{stage_label}] {act} step={step_tag} freed={freed / (1024**3):.2f} GB", flush=True)
                    last_dg_t = now

                if idle_sec > idle_limit:
                    abort_reason = f"stdout_deadlock_idle_{idle_sec:.0f}s_gt_{idle_limit:.0f}s"
                    print(f"[Watchdog ABORT:{stage_label}] {abort_reason}", flush=True)
                    _terminate_proc_group(proc)
                    break
                if proc.poll() is not None:
                    break
                continue

            if line is None:
                break

            last_out_t = time.monotonic()
            log_fh.write(line)
            log_fh.flush()
            sys.stdout.write(line)
            sys.stdout.flush()

            low = line.lower()
            if "out of memory" in low or "cuda error: out of memory" in low:
                oom_detected = True
                abort_reason = "cuda_oom"
                print(f"[Watchdog ABORT:{stage_label}] CUDA OOM detected.", flush=True)
                _terminate_proc_group(proc)
                break

            if (
                "checkpoint policy after step" in low
                or "saving checkpoint" in low
                or "pushing checkpoint" in low
                or "upload_folder" in low
            ):
                if not in_upload_window:
                    in_upload_window = True
                    print(
                        f"[Watchdog v2:{stage_label}] 进入检查点落盘/上传静默窗 -> max_idle 放宽至 {upload_idle_sec:.0f} s",
                        flush=True,
                    )

            m = STEP_RE.search(line)
            if m:
                if in_upload_window:
                    in_upload_window = False
                last_step = _parse_step_num(m.group("step"))
                loss_raw = m.group("loss").lower()
                if loss_raw in ("nan", "inf", "-inf"):
                    abort_reason = f"non_finite_loss_{loss_raw}_at_step_{last_step}"
                    print(f"[Watchdog ABORT:{stage_label}] {abort_reason}", flush=True)
                    _terminate_proc_group(proc)
                    break
                last_loss = float(loss_raw)
                loss_window.append(last_loss)

                if m.group("grdn"):
                    grdn_raw = m.group("grdn").lower()
                    if grdn_raw in ("nan", "inf", "-inf"):
                        abort_reason = f"non_finite_grad_{grdn_raw}_at_step_{last_step}"
                        print(f"[Watchdog ABORT:{stage_label}] {abort_reason}", flush=True)
                        _terminate_proc_group(proc)
                        break
                    if float(grdn_raw) > max_grad_norm:
                        high_grad_streak += 1
                        if high_grad_streak >= grad_spike_patience:
                            abort_reason = f"sustained_grad_spike_gt_{max_grad_norm}_for_{high_grad_streak}_steps"
                            print(f"[Watchdog ABORT:{stage_label}] {abort_reason}", flush=True)
                            _terminate_proc_group(proc)
                            break
                    else:
                        high_grad_streak = 0

                if (
                    not is_smoke
                    and last_step >= diverge_step
                    and len(loss_window) == loss_window.maxlen
                    and (sum(loss_window) / len(loss_window)) > diverge_loss
                ):
                    avg_l = sum(loss_window) / len(loss_window)
                    abort_reason = f"post_warmup_loss_diverge_avg_{avg_l:.4f}_gt_{diverge_loss}_at_step_{last_step}"
                    print(f"[Watchdog ABORT:{stage_label}] {abort_reason}", flush=True)
                    _terminate_proc_group(proc)
                    break

                if checkpoints_root is not None and output_repo_id and (time.monotonic() - last_dg_t >= 45.0):
                    tags = _fetch_remote_tags_safe(output_repo_id)
                    for step_tag, act, freed in run_disk_guard_v3(checkpoints_root, tags):
                        print(f"[DiskGuard v3:{stage_label}] {act} step={step_tag} freed={freed / (1024**3):.2f} GB", flush=True)
                    last_dg_t = time.monotonic()

    rc = proc.wait(timeout=30)
    peak_vram_gib = max(peak_vram_gib, _query_gpu_used_gib())
    elapsed_sec = round(time.monotonic() - start_t, 1)
    return {
        "rc": rc,
        "elapsed_sec": elapsed_sec,
        "last_step": last_step,
        "last_loss": last_loss,
        "peak_vram_gib": round(peak_vram_gib, 2),
        "abort_reason": abort_reason,
        "oom_detected": oom_detected,
        "log_path": str(log_path),
    }


def resolve_stage_resume_state(output_repo_id: str, output_dir: Path, target_steps: int) -> dict:
    """Inspect HF Hub & local checkpoints to determine fresh / resume / already-trained state."""
    from lerobot.common.train_utils import find_latest_hub_checkpoint, resolve_resume_checkpoint

    remote_step = 0
    try:
        latest_rel = find_latest_hub_checkpoint(output_repo_id)
        if latest_rel:
            tail = latest_rel.rstrip("/").split("/")[-1]
            if tail.isdigit():
                remote_step = int(tail)
    except Exception:
        remote_step = 0

    if remote_step >= target_steps:
        return {"mode": "already_trained", "latest_step": remote_step, "resume_cfg": None}

    # Check local intact checkpoint first (if session didn't reset /content).
    local_ckpts_dir = output_dir / "checkpoints"
    if local_ckpts_dir.is_dir():
        local_nums = sorted(
            [d for d in local_ckpts_dir.iterdir() if d.is_dir() and d.name.isdigit()],
            key=lambda p: int(p.name),
        )
        for d in reversed(local_nums):
            cfg = d / "pretrained_model" / "train_config.json"
            sch = d / "training_state" / "scheduler_state.json"
            if cfg.is_file() and sch.is_file() and int(d.name) >= remote_step:
                return {"mode": "resume_local", "latest_step": int(d.name), "resume_cfg": cfg}

    if remote_step > 0:
        print(f"[跨会话续训] 从 HF Hub {output_repo_id} 拉回最新档 step={remote_step:06d} -> {output_dir}", flush=True)
        ckpt_dir = resolve_resume_checkpoint(output_repo_id, output_dir)
        cfg = ckpt_dir / "pretrained_model" / "train_config.json"
        if not cfg.is_file():
            raise FileNotFoundError(f"Hub checkpoint missing train_config.json: {cfg}")
        return {"mode": "resume_hub", "latest_step": remote_step, "resume_cfg": cfg}

    return {"mode": "fresh", "latest_step": 0, "resume_cfg": None}


def run_smoke_with_vram_guard(
    stage_key: str,
    bs_ladder: list[int],
    base_bs: int,
    base_lr: float,
    build_smoke_cmd,
    smoke_root_dir: Path,
    log_dir: Path,
    *,
    max_vram_gib: float = MAX_SMOKE_VRAM_GIB,
) -> tuple[int, float, dict]:
    """Run 50-step smoke gate with automatic safe batch step-down & sqrt(bs) LR rescaling."""
    last_err = None
    for bs in bs_ladder:
        scaled_lr = round(base_lr * math.sqrt(bs / base_bs), 8)
        smoke_dir = smoke_root_dir / f"bs{bs}"
        if smoke_dir.exists():
            shutil.rmtree(smoke_dir, ignore_errors=True)
        cmd = build_smoke_cmd(bs=bs, lr=scaled_lr, output_dir=smoke_dir)
        log_path = log_dir / f"{stage_key}_smoke50_bs{bs}.log"
        res = run_train_with_watchdog(
            cmd,
            log_path,
            stage_label=f"{stage_key}-smoke-bs{bs}",
            max_idle_sec=420.0,
            upload_idle_sec=600.0,
            is_smoke=True,
        )
        shutil.rmtree(smoke_dir, ignore_errors=True)

        if res["rc"] == 0 and not res["oom_detected"] and res["peak_vram_gib"] <= max_vram_gib:
            print(
                f"[冒烟门禁 PASS:{stage_key}] bs={bs}, lr={scaled_lr:.2e}, "
                f"peak_vram={res['peak_vram_gib']:.1f} GiB <= {max_vram_gib:.1f} GiB "
                f"(elapsed={res['elapsed_sec']}s)",
                flush=True,
            )
            return bs, scaled_lr, res

        last_err = (
            f"bs={bs} failed smoke gate (rc={res['rc']}, oom={res['oom_detected']}, "
            f"peak_vram={res['peak_vram_gib']:.1f} GiB, abort={res['abort_reason']})"
        )
        print(f"[冒烟降档:{stage_key}] {last_err} -> 尝试下一档安全 batch size...", flush=True)

    raise RuntimeError(f"[{stage_key}] 所有候选 batch size {bs_ladder} 均未通过冒烟显存门禁: {last_err}")


def _materialize_best_pretrained_dir(
    output_dir: Path,
    output_repo_id: str,
    best_step: int,
    tmp_parent: Path,
) -> tuple[Path, Path | None]:
    tag = f"{best_step:06d}"
    local_cand = output_dir / "checkpoints" / tag / "pretrained_model"
    if (local_cand / "config.json").is_file() and (local_cand / "model.safetensors").is_file():
        return local_cand, None
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"best_{tag}_", dir=str(tmp_parent)))
    snapshot_download(
        repo_id=output_repo_id,
        repo_type="model",
        revision=tag,
        local_dir=str(tmp_dir),
        cache_dir=str(tmp_dir / ".hf_tmp_cache"),
        allow_patterns=[
            f"checkpoints/{tag}/pretrained_model/*",
            f"checkpoints/{tag}/pretrained_model/**",
        ],
        ignore_patterns=["**/training_state/*", "training_state/*"],
    )
    return tmp_dir / "checkpoints" / tag / "pretrained_model", tmp_dir


def run_stage_evaluation_and_promote(
    stage_key: str,
    output_dir: Path,
    output_repo_id: str,
    eval_dir: Path,
    *,
    bf16_inference: bool = False,
    run_groot_bf16_parity: bool = False,
) -> dict:
    """Stream all 10 checkpoints on V2 24ep dev, run V1 18ep regression on winner, and promote to HF root."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    v2_cmd = [
        sys.executable,
        str(EVAL_V2_SCRIPT),
        f"--checkpoints-root={output_dir / 'checkpoints'}",
        f"--hf-repo-id={output_repo_id}",
        "--stream-hub-tags",
        f"--dev-repo-id={DEV_REPO}",
        f"--dev-revision={DEV_REV}",
        "--prompt-suite=sort_en3",
        f"--seed={SEED}",
        "--num-seeds=3",
        f"--out-dir={eval_dir}",
    ]
    if bf16_inference:
        v2_cmd.append("--bf16-inference")
    print(f"\n[V2 流式评测:{stage_key}] " + " ".join(v2_cmd), flush=True)
    subprocess.run(v2_cmd, check=True)

    dev_curve_path = eval_dir / "dev_curve.json"
    summary = json.loads(dev_curve_path.read_text(encoding="utf-8"))
    shutil.copy2(dev_curve_path, ARTIFACTS_DIR / f"dev_curve_{stage_key}.json")

    best_step = summary.get("best_by_dev_mae")
    if best_step is None:
        raise RuntimeError(f"[{stage_key}] dev_curve.json has no best_by_dev_mae!")

    best_step_int = int(best_step)
    best_tag = f"best-step-{best_step_int:06d}"
    win_dir, tmp_win = _materialize_best_pretrained_dir(output_dir, output_repo_id, best_step_int, WORK_DIR)
    v1_summary = None
    parity_summary = None
    try:
        # Cross-generation regression check on frozen V1 18ep dev set (auto-skipped if external token lacks private V1 access)
        if globals().get("V1_DEV_AVAILABLE", False):
            v1_eval_dir = eval_dir / "v1_dev_regression"
            v1_cmd = [
                sys.executable,
                str(EVAL_V2_SCRIPT),
                f"--checkpoint={win_dir}",
                f"--dev-repo-id={V1_DEV_REPO}",
                f"--dev-revision={V1_DEV_REV}",
                "--prompt-suite=sort_en3",
                f"--seed={SEED}",
                "--num-seeds=3",
                f"--out-dir={v1_eval_dir}",
            ]
            if bf16_inference:
                v1_cmd.append("--bf16-inference")
            if run_groot_bf16_parity:
                v1_cmd.append("--check-bf16-parity")
            print(f"\n[V1 跨代回归评测:{stage_key} @ {best_tag}] " + " ".join(v1_cmd), flush=True)
            subprocess.run(v1_cmd, check=True)
            v1_file = v1_eval_dir / "dev_curve.json"
            v1_summary = json.loads(v1_file.read_text(encoding="utf-8"))
            shutil.copy2(v1_file, ARTIFACTS_DIR / f"v1_dev_regression_{stage_key}.json")

            if run_groot_bf16_parity and v1_summary.get("checkpoints"):
                parity_summary = v1_summary["checkpoints"][0].get("bf16_parity")
                (ARTIFACTS_DIR / "groot_bf16_parity.json").write_text(
                    json.dumps(
                        {"stage": stage_key, "best_step": best_step_int, "bf16_parity": parity_summary},
                        ensure_ascii=False, indent=2,
                    ) + "\n",
                    encoding="utf-8",
                )
        elif run_groot_bf16_parity:
            # Even without private V1 access, still run GR00T FP32 vs BF16 parity on public V2 dev!
            parity_dir = eval_dir / "bf16_parity"
            p_cmd = [
                sys.executable,
                str(EVAL_V2_SCRIPT),
                f"--checkpoint={win_dir}",
                f"--dev-repo-id={DEV_REPO}",
                f"--dev-revision={DEV_REV}",
                "--prompt-suite=sort_en3",
                f"--seed={SEED}",
                "--num-seeds=1",
                "--check-bf16-parity",
                f"--out-dir={parity_dir}",
            ]
            subprocess.run(p_cmd, check=True)
            p_data = json.loads((parity_dir / "dev_curve.json").read_text(encoding="utf-8"))
            if p_data.get("checkpoints"):
                parity_summary = p_data["checkpoints"][0].get("bf16_parity")
                (ARTIFACTS_DIR / "groot_bf16_parity.json").write_text(
                    json.dumps(
                        {"stage": stage_key, "best_step": best_step_int, "bf16_parity": parity_summary},
                        ensure_ascii=False, indent=2,
                    ) + "\n",
                    encoding="utf-8",
                )

        # Promote winning pretrained_model to HF repo root + upload dev_curve.json + tag best-step-XXXXXX
        api = HfApi()
        api.create_repo(repo_id=output_repo_id, repo_type="model", private=PRIVATE_OUTPUT_REPO, exist_ok=True)
        commit = api.upload_folder(
            folder_path=str(win_dir),
            repo_id=output_repo_id,
            repo_type="model",
            path_in_repo="",
            commit_message=f"Promote {best_tag} (V2 24ep dev h15 selection)",
        )
        api.upload_file(
            path_or_fileobj=str(dev_curve_path),
            path_in_repo="dev_curve.json",
            repo_id=output_repo_id,
            repo_type="model",
            commit_message=f"Attach V2 dev_curve.json for {best_tag}",
        )
        api.create_tag(
            repo_id=output_repo_id,
            repo_type="model",
            tag=best_tag,
            revision=commit.oid,
            exist_ok=True,
        )
        print(f"[HF 晋级 PASS:{stage_key}] {output_repo_id}@{best_tag} (commit={commit.oid[:12]})", flush=True)
    finally:
        if tmp_win is not None and tmp_win.exists():
            shutil.rmtree(tmp_win, ignore_errors=True)

    return {
        "best_step": best_step_int,
        "best_tag": best_tag,
        "v2_dev_summary": summary,
        "v1_dev_regression": v1_summary,
        "bf16_parity": parity_summary,
    }


def ensure_free_disk_before_stage(min_gb: float = MIN_FREE_DISK_GB) -> float:
    free_gb = shutil.disk_usage(WORK_DIR).free / (1024 ** 3)
    if free_gb >= min_gb:
        return free_gb
    # Safe cleanup of HF Hub model download cache snapshots (base weights re-download fast if needed).
    hub_dir = HF_CACHE_DIR / "hub"
    if hub_dir.is_dir():
        for child in list(hub_dir.iterdir()):
            if child.name.startswith("models--"):
                shutil.rmtree(child, ignore_errors=True)
        free_gb = shutil.disk_usage(WORK_DIR).free / (1024 ** 3)
        print(f"[磁盘整理] 已清理旧基座 HF 缓存，当前可用盘={free_gb:.1f} GB", flush=True)
    if free_gb < min_gb:
        raise RuntimeError(f"阶段切换可用磁盘仅 {free_gb:.1f} GB (< {min_gb:.0f} GB 门禁)，停止启动下一阶段防爆盘！")
    return free_gb


def safe_disconnect_colab(auto_disconnect: bool, wait_sec: int = 60) -> None:
    if not auto_disconnect or not IS_COLAB:
        print("[收尾] 保持运行时存活（未启用自动断开或非 Colab 环境）。", flush=True)
        return
    print(f"[省 CU 自动止损] 全部产物已刷盘。将在 {wait_sec} 秒后自动调用 runtime.unassign() 销毁运行时（可点停止取消）...", flush=True)
    time.sleep(wait_sec)
    from google.colab import runtime
    runtime.unassign()


def run_v2_stage(
    *,
    stage_key: str,
    output_repo_id: str,
    target_steps: int,
    bs_ladder: list[int],
    base_bs: int,
    base_lr: float,
    build_smoke_cmd,
    build_full_cmd,
    build_resume_cmd,
    diverge_loss: float,
    bf16_inference: bool = False,
    run_groot_bf16_parity: bool = False,
) -> dict:
    state = load_status()
    prev = state["stages"].get(stage_key, {})
    if prev.get("status") == "completed_and_promoted":
        print(f"[跳过已完成阶段:{stage_key}] best={prev.get('best_tag')} @ {output_repo_id}", flush=True)
        return prev

    # Keep logs/eval in sibling dirs so fresh `output_dir` never exists before `lerobot-train`.
    output_dir = WORK_DIR / "outputs" / f"v2_{stage_key}"
    smoke_root_dir = WORK_DIR / "outputs" / f"v2_{stage_key}_smoke50"
    log_dir = WORK_DIR / "logs" / stage_key
    eval_dir = WORK_DIR / "eval" / stage_key
    log_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    resume_state = resolve_stage_resume_state(output_repo_id, output_dir, target_steps)
    print(f"[{stage_key}] 启动状态探测: {resume_state}", flush=True)

    eff_bs = int(prev.get("effective_bs") or base_bs)
    eff_lr = float(prev.get("effective_lr") or base_lr)
    smoke_info = prev.get("smoke_info")
    train_res = prev.get("train_res")

    if resume_state["mode"] == "already_trained":
        print(f"[{stage_key}] 远端 HF Hub 已满步 ({resume_state['latest_step']} >= {target_steps})，直奔流式 10 档评测！", flush=True)
    else:
        if resume_state["mode"] == "fresh":
            if output_dir.exists():
                shutil.rmtree(output_dir, ignore_errors=True)
            if RUN_SMOKE_BEFORE_FULL:
                eff_bs, eff_lr, smoke_info = run_smoke_with_vram_guard(
                    stage_key=stage_key,
                    bs_ladder=bs_ladder,
                    base_bs=base_bs,
                    base_lr=base_lr,
                    build_smoke_cmd=build_smoke_cmd,
                    smoke_root_dir=smoke_root_dir,
                    log_dir=log_dir,
                )
            active_cmd = build_full_cmd(bs=eff_bs, lr=eff_lr, output_dir=output_dir)
        else:
            resume_cfg = resume_state["resume_cfg"]
            assert resume_cfg is not None
            active_cmd = build_resume_cmd(resume_cfg=resume_cfg, output_dir=output_dir)

        state["stages"][stage_key] = {
            "status": "training",
            "output_repo_id": output_repo_id,
            "resume_mode": resume_state["mode"],
            "effective_bs": eff_bs,
            "effective_lr": eff_lr,
            "smoke_info": smoke_info,
            "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }
        save_status(state)

        train_log = log_dir / f"{stage_key}_train.log"
        train_res = run_train_with_watchdog(
            active_cmd,
            train_log,
            stage_label=f"{stage_key}-full",
            checkpoints_root=output_dir / "checkpoints",
            output_repo_id=output_repo_id,
            max_idle_sec=600.0,
            upload_idle_sec=1800.0,
            diverge_step=3000,
            diverge_loss=diverge_loss,
            is_smoke=False,
        )
        # Export training curve CSV & raw watchdog log to Drive artifacts immediately (even on failure).
        parse_train_curve_csv(sorted(log_dir.glob("*_train.log")), ARTIFACTS_DIR / f"train_curve_{stage_key}.csv")
        shutil.copy2(train_log, ARTIFACTS_DIR / f"{stage_key}_watchdog.log")

        if train_res["rc"] != 0 or train_res["abort_reason"] is not None:
            state["stages"][stage_key]["status"] = "aborted"
            state["stages"][stage_key]["train_res"] = train_res
            save_status(state)
            raise RuntimeError(
                f"[{stage_key}] 训练异常退出 rc={train_res['rc']}, abort={train_res['abort_reason']}, "
                f"last_step={train_res['last_step']}, peak_vram={train_res['peak_vram_gib']} GiB"
            )

    eval_out = run_stage_evaluation_and_promote(
        stage_key=stage_key,
        output_dir=output_dir,
        output_repo_id=output_repo_id,
        eval_dir=eval_dir,
        bf16_inference=bf16_inference,
        run_groot_bf16_parity=run_groot_bf16_parity,
    )

    if PRUNE_LOCAL_CKPTS_BETWEEN_STAGES and output_dir.exists():
        shutil.rmtree(output_dir, ignore_errors=True)
        print(f"[清盘:{stage_key}] 已清空本地 {output_dir}（全部 10 档与最优根目录权重均已安全落盘 HF Hub {output_repo_id}）。", flush=True)

    rec = {
        "status": "completed_and_promoted",
        "output_repo_id": output_repo_id,
        "effective_bs": eff_bs,
        "effective_lr": eff_lr,
        "smoke_info": smoke_info,
        "train_res": train_res,
        "best_step": eval_out["best_step"],
        "best_tag": eval_out["best_tag"],
        "v2_best_passed_all_gates": eval_out["v2_dev_summary"].get("best_passed_all_gates"),
        "v2_best_passed_language_gate": eval_out["v2_dev_summary"].get("best_passed_language_gate"),
        "bf16_parity": eval_out["bf16_parity"],
        "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    state["stages"][stage_key] = rec
    save_status(state)
    return rec


OUTPUT_PLACEHOLDER_TOKENS = (
    "<your-hf-user>",
    "<hf-org>",
    "your-hf-user",
    "your_hf_user",
    "YYYYMMDD",
    "202611xx",
    "CHANGE_ME",
)


def validate_output_repo_namespace(repo_id: str, who: dict, *, stage_label: str = "") -> str:
    """0-CU guard ensuring output repos never use placeholders or an org the active token cannot write to."""
    rid = (repo_id or "").strip()
    prefix = f"[{stage_label}] " if stage_label else ""
    if "/" not in rid or rid.startswith("/") or rid.endswith("/"):
        raise ValueError(
            f"{prefix}输出模型仓格式无效：{rid!r}。请填写 '<你的HF用户名>/<模型仓名>'。"
        )
    owner, repo_name = rid.split("/", 1)
    if not owner or not repo_name or "/" in repo_name:
        raise ValueError(f"{prefix}输出模型仓格式无效：{rid!r}（仅允许单级 'owner/repo'）。")
    for ph in OUTPUT_PLACEHOLDER_TOKENS:
        if ph.lower() in rid.lower():
            user_hint = (who or {}).get("name") or "<your-hf-username>"
            raise ValueError(
                f"{prefix}检测到占位符 {ph!r}（当前值：{rid!r}）。"
                f"请先在 Cell 1 将 OUTPUT_HF_NAMESPACE 改为你自己的 HF 用户名（如 '{user_hint}'）！"
            )
    user_name = str((who or {}).get("name") or "").strip()
    writable_orgs = {
        str(o.get("name") or "").strip()
        for o in ((who or {}).get("orgs") or [])
        if o.get("name") and o.get("roleInOrg") in {"admin", "write", "contributor"}
    }
    writable = ({user_name} if user_name else set()) | writable_orgs
    if writable and owner not in writable:
        raise ValueError(
            f"{prefix}当前 HF_TOKEN 账号 '{user_name}' 对命名空间 '{owner}' 无写权限"
            f"（可写命名空间：{sorted(writable)}），已于 0-CU 阶段拦截以防误读他人仓或推仓报 403！"
            f"请将 Cell 1 的 OUTPUT_HF_NAMESPACE 改为 '{user_name}'。"
        )
    return rid
'''
        .replace("__EMBEDDED_SCRIPTS_B64__", embedded_b64_literal)
        .replace("__EMBEDDED_SCRIPTS_SHA256__", embedded_sha_literal)
    )

    cell4_code = """#@title 4. 0-CU 鉴权、输出仓写权限校验、3 个门控基座预检与 V2 数据集完整体检
import getpass
import json
import os
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download, login

hf_token = os.environ.get("HF_TOKEN") or ""
if not hf_token and IS_COLAB:
    try:
        from google.colab import userdata
        hf_token = userdata.get("HF_TOKEN") or ""
    except Exception:
        hf_token = ""
if not hf_token:
    hf_token = getpass.getpass("请输入具写入权限的个人 HF_TOKEN (不会明文显示): ").strip()
if not hf_token:
    raise RuntimeError("HF_TOKEN 为空，无法通过门控基座校验或上传训练模型权重！")

login(token=hf_token, add_to_git_credential=False)
api = HfApi(token=hf_token)
who = api.whoami()
print(f"[HF 鉴权 PASS] user={who.get('name')} | orgs={[o.get('name') for o in who.get('orgs', [])]}")

# 0-CU output repo placeholder & write-namespace guard (prevents external learners hitting 403 or reading another org's repo)
_enabled_out_repos = []
if RUN_STAGE_SMOLVLA:
    _enabled_out_repos.append(("smolvla", SMOLVLA_OUT_REPO))
if RUN_STAGE_PI05:
    _enabled_out_repos.append(("pi05", PI05_OUT_REPO))
if RUN_STAGE_GROOT:
    _enabled_out_repos.append(("groot", GROOT_OUT_REPO))
for _stage_k, _out_rid in _enabled_out_repos:
    validate_output_repo_namespace(_out_rid, who, stage_label=_stage_k)
    print(f"[输出仓归属 PASS:{_stage_k}] {_out_rid} (private={PRIVATE_OUTPUT_REPO})")

# 0-CU 3-way gated model probe (fails in 1 second BEFORE burning any A100 CU)
gated_models = []
if RUN_STAGE_PI05:
    gated_models.append(("google/paligemma-3b-pt-224", "config.json"))
if RUN_STAGE_GROOT:
    gated_models.append(("nvidia/GR00T-N1.7-3B", "config.json"))
    gated_models.append(("nvidia/Cosmos-Reason2-2B", "config.json"))

for model_id, probe_file in gated_models:
    try:
        hf_hub_download(repo_id=model_id, filename=probe_file, repo_type="model", token=hf_token)
        print(f"[门控基座 PASS] {model_id}")
    except Exception as exc:
        raise RuntimeError(
            f"[0-CU 阻断] 无权访问门控模型 {model_id}（{exc}）。"
            f"请先在 https://huggingface.co/{model_id} 点击 Agree 后重新运行本 Cell！"
        ) from exc

# 0-CU V2 public frozen datasets + optional V1 private regression dataset integrity gate
ds_checks = [
    ("V2_native_train", NATIVE_TRAIN_REPO, NATIVE_TRAIN_REV, MIN_V2_TRAIN_EPISODES, MIN_V2_TRAIN_FRAMES, False, True),
    ("V2_pi05_train", PI05_TRAIN_REPO, PI05_TRAIN_REV, MIN_V2_TRAIN_EPISODES, MIN_V2_TRAIN_FRAMES, True, True),
    ("V2_shared_dev", DEV_REPO, DEV_REV, MIN_V2_DEV_EPISODES, 6000, False, True),
]
if RUN_V1_DEV_REGRESSION:
    ds_checks.append(("V1_frozen_dev_regression", V1_DEV_REPO, V1_DEV_REV, 18, 5000, False, False))

V1_DEV_AVAILABLE = False
preflight_report = {"datasets": {}}
for label, repo_id, rev, min_ep, min_fr, need_q, required in ds_checks:
    try:
        info = json.loads(Path(hf_hub_download(repo_id, "meta/info.json", repo_type="dataset", revision=rev, token=hf_token)).read_text())
        tasks_df = pd.read_parquet(hf_hub_download(repo_id, "meta/tasks.parquet", repo_type="dataset", revision=rev, token=hf_token))
    except Exception as exc:
        if not required:
            print(f"[可选对照跳过] {label} ({repo_id}@{rev}) 无权访问，已自动跳过 V1 跨代回归：{exc}")
            continue
        raise
    n_ep = int(info["total_episodes"])
    n_fr = int(info["total_frames"])
    n_tasks = len(tasks_df)
    cbv = info.get("codebase_version")
    assert cbv == "v3.0", f"{label} codebase_version={cbv} != v3.0"
    assert n_ep >= min_ep, f"{label} total_episodes={n_ep} < {min_ep}"
    assert n_fr >= min_fr, f"{label} total_frames={n_fr} < {min_fr}"
    assert n_tasks >= MIN_DISTINCT_TASKS, f"{label} total_tasks={n_tasks} < {MIN_DISTINCT_TASKS}"
    q_info = None
    if need_q:
        patch = json.loads(Path(hf_hub_download(repo_id, "meta/global_quantiles_patch.json", repo_type="dataset", revision=rev, token=hf_token)).read_text())
        q_info = patch.get("oob_pct_after") or patch
    if label == "V1_frozen_dev_regression":
        V1_DEV_AVAILABLE = True
    preflight_report["datasets"][label] = {
        "repo_id": repo_id,
        "revision": rev,
        "episodes": n_ep,
        "frames": n_fr,
        "tasks": n_tasks,
        "codebase_version": cbv,
        "quantiles_patch": q_info,
    }
    print(f"[封版数据仓 PASS] {label}: {repo_id}@{rev} | {n_ep} eps / {n_fr} frames | tasks={n_tasks} | {cbv}")

(ARTIFACTS_DIR / "preflight_report.json").write_text(
    json.dumps(preflight_report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8"
)
print("[0-CU 五联预检全部 PASS] 可以开始 80 GB 满载串行训练！")
"""

    cell5_code = """#@title 5. 一键执行三模型 80 GB 满载串行训练 -> 导出 Module 封版汇总 -> 60 秒后自动停计 CU（合盖安全）
FATAL_ERR = None
RUN_START_MONO = time.monotonic()
STAGE_RESULTS = {}

try:
    # =========================================================================
    # Stage 1: SmolVLA V2 (FP32 lm_expert master weights · bs=128 x 25k · 112.5 ep)
    # =========================================================================
    if RUN_STAGE_SMOLVLA:
        ensure_free_disk_before_stage(MIN_FREE_DISK_GB)

        def _smolvla_entry() -> list[str]:
            base = [sys.executable, str(SMOLVLA_V2_SCRIPT)]
            if not SMOLVLA_USE_FP32_EXPERT:
                base.append("--no-smolvla-fp32-expert")
            return base

        def _smolvla_common(bs: int, lr: float) -> list[str]:
            return _smolvla_entry() + [
                "--policy.path=lerobot/smolvla_base",
                f"--dataset.repo_id={NATIVE_TRAIN_REPO}",
                f"--dataset.revision={NATIVE_TRAIN_REV}",
                "--dataset.return_uint8=true",
                "--dataset.image_transforms.enable=true",
                f"--dataset.image_transforms.tfs={PHOTOMETRIC_ONLY_TFS}",
                "--job_name=so101_smolvla_sort_en3_v2_96ep",
                f"--batch_size={bs}",
                f"--seed={SEED}",
                f"--num_workers={DYN_WORKERS}",
                "--prefetch_factor=4",
                "--persistent_workers=true",
                "--policy.empty_cameras=1",
                f"--rename_map={CAMERA_RENAME_MAP}",
                "--policy.freeze_vision_encoder=true",
                "--policy.train_expert_only=true",
                "--policy.use_amp=false",
                f"--policy.optimizer_lr={lr}",
                f"--policy.scheduler_decay_lr={SMOLVLA_DECAY_LR}",
                "--wandb.enable=false",
            ]

        STAGE_RESULTS["smolvla"] = run_v2_stage(
            stage_key="smolvla",
            output_repo_id=SMOLVLA_OUT_REPO,
            target_steps=SMOLVLA_STEPS,
            bs_ladder=SMOLVLA_BS_LADDER,
            base_bs=SMOLVLA_BS,
            base_lr=SMOLVLA_LR,
            build_smoke_cmd=lambda bs, lr, output_dir: _smolvla_common(bs, lr) + [
                f"--output_dir={output_dir}",
                "--steps=50", "--save_freq=50", "--log_freq=10",
                "--policy.scheduler_warmup_steps=5",
                "--policy.scheduler_decay_steps=50",
                "--policy.push_to_hub=false",
                "--save_checkpoint_to_hub=false",
            ],
            build_full_cmd=lambda bs, lr, output_dir: _smolvla_common(bs, lr) + [
                f"--output_dir={output_dir}",
                f"--steps={SMOLVLA_STEPS}",
                f"--save_freq={SMOLVLA_SAVE_FREQ}",
                "--log_freq=100",
                f"--policy.scheduler_warmup_steps={SMOLVLA_WARMUP}",
                f"--policy.scheduler_decay_steps={SMOLVLA_STEPS}",
                "--policy.push_to_hub=true",
                "--save_checkpoint_to_hub=true",
                f"--policy.repo_id={SMOLVLA_OUT_REPO}",
                f"--policy.private={'true' if PRIVATE_OUTPUT_REPO else 'false'}",
            ],
            build_resume_cmd=lambda resume_cfg, output_dir: _smolvla_entry() + [
                f"--config_path={resume_cfg}",
                f"--output_dir={output_dir}",
                "--resume=true",
            ],
            diverge_loss=0.50,
            bf16_inference=False,
        )

    # =========================================================================
    # Stage 2: pi0.5 V2 (Flagship 80 GB Full-FT 2.83B · bs=32 x 30k · SDPA + 5 fixes)
    # =========================================================================
    if RUN_STAGE_PI05:
        ensure_free_disk_before_stage(MIN_FREE_DISK_GB)
        is_expert = PI05_MODE != "full_ft_32"
        exp_flag = "true" if is_expert else "false"
        gc_flag = "false" if is_expert else "true"

        def _pi05_entry() -> list[str]:
            return [sys.executable, str(PI05_V2_SCRIPT), f"--pi05-attn={PI05_ATTN_IMPL}"]

        def _pi05_common(bs: int, lr: float) -> list[str]:
            return _pi05_entry() + [
                "--policy.type=pi05",
                "--policy.pretrained_path=lerobot/pi05_base",
                f"--dataset.repo_id={PI05_TRAIN_REPO}",
                f"--dataset.revision={PI05_TRAIN_REV}",
                "--dataset.return_uint8=true",
                "--dataset.image_transforms.enable=true",
                f"--dataset.image_transforms.tfs={PHOTOMETRIC_ONLY_TFS}",
                f"--job_name=so101_pi05_sort_en3_v2_96ep_{PI05_MODE}",
                f"--batch_size={bs}",
                f"--seed={SEED}",
                f"--num_workers={DYN_WORKERS}",
                "--prefetch_factor=4",
                "--persistent_workers=true",
                "--policy.dtype=bfloat16",
                f"--policy.gradient_checkpointing={gc_flag}",
                "--policy.compile_model=false",
                "--policy.use_relative_actions=false",
                f"--policy.train_expert_only={exp_flag}",
                f"--policy.freeze_vision_encoder={exp_flag}",
                f"--policy.optimizer_lr={lr}",
                f"--policy.scheduler_decay_lr={PI05_DECAY_LR}",
                "--wandb.enable=false",
            ]

        STAGE_RESULTS["pi05"] = run_v2_stage(
            stage_key="pi05",
            output_repo_id=PI05_OUT_REPO,
            target_steps=PI05_STEPS,
            bs_ladder=PI05_BS_LADDER,
            base_bs=PI05_BS,
            base_lr=PI05_LR,
            build_smoke_cmd=lambda bs, lr, output_dir: _pi05_common(bs, lr) + [
                f"--output_dir={output_dir}",
                "--steps=50", "--save_freq=50", "--log_freq=10",
                "--policy.scheduler_warmup_steps=5",
                "--policy.scheduler_decay_steps=50",
                "--policy.push_to_hub=false",
                "--save_checkpoint_to_hub=false",
            ],
            build_full_cmd=lambda bs, lr, output_dir: _pi05_common(bs, lr) + [
                f"--output_dir={output_dir}",
                f"--steps={PI05_STEPS}",
                f"--save_freq={PI05_SAVE_FREQ}",
                "--log_freq=100",
                f"--policy.scheduler_warmup_steps={PI05_WARMUP}",
                f"--policy.scheduler_decay_steps={PI05_STEPS}",
                "--policy.push_to_hub=true",
                "--save_checkpoint_to_hub=true",
                f"--policy.repo_id={PI05_OUT_REPO}",
                f"--policy.private={'true' if PRIVATE_OUTPUT_REPO else 'false'}",
            ],
            build_resume_cmd=lambda resume_cfg, output_dir: _pi05_entry() + [
                f"--config_path={resume_cfg}",
                f"--output_dir={output_dir}",
                "--resume=true",
            ],
            diverge_loss=0.50,
            bf16_inference=True,
        )

    # =========================================================================
    # Stage 3: GR00T N1.7 V2 (bs=64 x 25k · 56.3 ep · SDPA + Watchdog v2 + DiskGuard v3)
    # =========================================================================
    if RUN_STAGE_GROOT:
        ensure_free_disk_before_stage(MIN_FREE_DISK_GB)

        def _groot_common(bs: int, lr: float) -> list[str]:
            return [
                "lerobot-train",
                "--policy.type=groot",
                "--policy.base_model_path=nvidia/GR00T-N1.7-3B",
                f"--dataset.repo_id={NATIVE_TRAIN_REPO}",
                f"--dataset.revision={NATIVE_TRAIN_REV}",
                "--dataset.return_uint8=true",
                "--dataset.image_transforms.enable=true",
                f"--dataset.image_transforms.tfs={PHOTOMETRIC_ONLY_TFS}",
                "--job_name=so101_groot_sort_en3_v2_96ep",
                f"--batch_size={bs}",
                f"--seed={SEED}",
                f"--num_workers={DYN_WORKERS}",
                "--prefetch_factor=4",
                "--persistent_workers=true",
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
                f"--policy.optimizer_lr={lr}",
                f"--policy.warmup_ratio={GROOT_WARMUP_RATIO}",
                "--wandb.enable=false",
            ]

        STAGE_RESULTS["groot"] = run_v2_stage(
            stage_key="groot",
            output_repo_id=GROOT_OUT_REPO,
            target_steps=GROOT_STEPS,
            bs_ladder=GROOT_BS_LADDER,
            base_bs=GROOT_BS,
            base_lr=GROOT_LR,
            build_smoke_cmd=lambda bs, lr, output_dir: _groot_common(bs, lr) + [
                f"--output_dir={output_dir}",
                "--steps=50", "--save_freq=50", "--log_freq=10",
                "--policy.max_steps=50",
                "--policy.push_to_hub=false",
                "--save_checkpoint_to_hub=false",
            ],
            build_full_cmd=lambda bs, lr, output_dir: _groot_common(bs, lr) + [
                f"--output_dir={output_dir}",
                f"--steps={GROOT_STEPS}",
                f"--save_freq={GROOT_SAVE_FREQ}",
                "--log_freq=100",
                f"--policy.max_steps={GROOT_STEPS}",
                "--policy.push_to_hub=true",
                "--save_checkpoint_to_hub=true",
                f"--policy.repo_id={GROOT_OUT_REPO}",
                f"--policy.private={'true' if PRIVATE_OUTPUT_REPO else 'false'}",
            ],
            build_resume_cmd=lambda resume_cfg, output_dir: [
                "lerobot-train",
                f"--config_path={resume_cfg}",
                f"--output_dir={output_dir}",
                "--resume=true",
            ],
            diverge_loss=0.80,
            bf16_inference=False,
            run_groot_bf16_parity=True,
        )

    # =========================================================================
    # Export Module Final Freeze Comparison Summary & Receipt
    # =========================================================================
    total_elapsed_h = round((time.monotonic() - RUN_START_MONO) / 3600.0, 2)
    final_state = load_status()
    md_lines = [
        "# VLA Sorting Task V2 — Module Final Freeze Cloud Training Summary",
        "",
        f"- Generated UTC: `{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}`",
        f"- Session elapsed: `{total_elapsed_h} h` | Seed: `{SEED}` | π₀.₅ mode: `{PI05_MODE}` (`{PI05_ATTN_IMPL}`)",
        f"- V2 Dev Repo: `{DEV_REPO}@{DEV_REV}` | V1 Regression Repo: `{V1_DEV_REPO}@{V1_DEV_REV}`",
        "",
        "| Stage | HF Output Repo | Effective BS / LR | Best Tag | All Gates | Lang Gate |",
        "|---|---|---|---|---|---|",
    ]
    for sk in ("smolvla", "pi05", "groot"):
        rec = final_state["stages"].get(sk)
        if not rec:
            continue
        md_lines.append(
            f"| `{sk}` | `{rec.get('output_repo_id')}` | `bs={rec.get('effective_bs')} / lr={rec.get('effective_lr')}` "
            f"| `{rec.get('best_tag')}` | `{rec.get('v2_best_passed_all_gates')}` | `{rec.get('v2_best_passed_language_gate')}` |"
        )
    md_lines.extend([
        "",
        '## Local Pullback Commands (`--exclude "checkpoints/*"`, Pure Inference Package)',
        "```bash",
        f'hf download {SMOLVLA_OUT_REPO} --exclude "checkpoints/*" --local-dir models/{_run_tag}-smolvla',
        f'hf download {PI05_OUT_REPO} --exclude "checkpoints/*" --local-dir models/{_run_tag}-pi05',
        f'hf download {GROOT_OUT_REPO} --exclude "checkpoints/*" --local-dir models/{_run_tag}-groot',
        "```",
    ])
    summary_md = "\\n".join(md_lines) + "\\n"
    (ARTIFACTS_DIR / "comparison_summary.md").write_text(summary_md, encoding="utf-8")
    (ARTIFACTS_DIR / "final_receipt.json").write_text(
        json.dumps(
            {
                "experiment_id": "VLA-Sorting-Task-V2-2026-11-29",
                "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "session_elapsed_hours": total_elapsed_h,
                "seed": SEED,
                "stages": final_state["stages"],
            },
            ensure_ascii=False, indent=2,
        ) + "\\n",
        encoding="utf-8",
    )
    print("\\n" + summary_md, flush=True)

except Exception as exc:
    FATAL_ERR = exc
    print(f"\\n[FATAL] 串行训练中途熔断: {exc}", flush=True)
    raise
finally:
    safe_disconnect_colab(AUTO_UNASSIGN_AFTER_RUN, wait_sec=60)
"""

    def _md_cell(cid: str, src: str) -> dict[str, Any]:
        return {"cell_type": "markdown", "id": cid, "metadata": {}, "source": _to_source_lines(src)}

    def _code_cell(cid: str, src: str) -> dict[str, Any]:
        return {
            "cell_type": "code",
            "id": cid,
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _to_source_lines(src),
        }

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "A100",
                "machine_shape": "hm",
                "provenance": [],
            },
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
        "cells": [
            _md_cell("v2-cell-0-overview", cell0_md),
            _code_cell("v2-cell-1-config", cell1_code),
            _code_cell("v2-cell-2-env", cell2_code),
            _code_cell("v2-cell-3-runtime", cell3_code),
            _code_cell("v2-cell-4-preflight", cell4_code),
            _code_cell("v2-cell-5-serial-run", cell5_code),
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--receipt",
        type=Path,
        default=None,
        help="Optional JSON receipt from V2 HF dataset upload to stamp exact 40-char commit SHAs into Cell 1.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify all 4 mirror notebooks match freshly built deterministic output (zero writes).",
    )
    args = parser.parse_args(argv)

    dataset_shas: dict[str, str] = {}
    if args.receipt is not None and args.receipt.is_file():
        rec = json.loads(args.receipt.read_text(encoding="utf-8"))
        for role, item in rec.items():
            if isinstance(item, dict) and item.get("main_commit_sha"):
                dataset_shas[role] = str(item["main_commit_sha"])

    nb = build_notebook_dict(dataset_shas=dataset_shas)
    rendered = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    rendered_bytes = rendered.encode("utf-8")
    digest = _sha256_bytes(rendered_bytes)

    if args.check:
        errs = []
        for mp in MIRROR_PATHS:
            if not mp.is_file():
                errs.append(f"MISSING: {mp}")
            else:
                got = _sha256_bytes(mp.read_bytes())
                if got != digest:
                    errs.append(f"DRIFT: {mp} ({got[:12]} != {digest[:12]})")
        if errs:
            for e in errs:
                print(e, file=sys.stderr)
            return 1
        print(f"OK: all {len(MIRROR_PATHS)} mirrors match SHA-256 {digest}")
        return 0

    for mp in MIRROR_PATHS:
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_bytes(rendered_bytes)
        print(f"Wrote {mp} ({len(rendered_bytes)} bytes, sha256={digest[:16]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
