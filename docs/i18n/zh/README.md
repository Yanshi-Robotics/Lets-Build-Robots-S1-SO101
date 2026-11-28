# 一起手搓机器人 · 第一季 · SO-101

[![CI](https://github.com/Yanshi-Robotics/Lets-Build-Robots-S1-SO101/actions/workflows/vla-and-oss-ci.yml/badge.svg)](https://github.com/Yanshi-Robotics/Lets-Build-Robots-S1-SO101/actions/workflows/vla-and-oss-ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-2ea44f?style=flat-square)](../../../LICENSE)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab?style=flat-square)
![LeRobot 0.6.1](https://img.shields.io/badge/LeRobot-0.6.1-ffcc4d?style=flat-square)
[![HF SmolVLA v1](https://img.shields.io/badge/HF_Model-SmolVLA_Sorting_v1-ff9d00?style=flat-square)](https://huggingface.co/yanshi-robotics/so101-smolvla-snack-sorting-v1)

<a href="../../../README.md"><img src="https://img.shields.io/badge/Language-English-2f81f7?style=flat-square" alt="English"></a>
<a href="README.md"><img src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-e67e22?style=flat-square" alt="简体中文"></a>

《一起手搓机器人》第一季（LeRobot SO-101）统一开源主仓：涵盖装机、遥操、运动学、ACT、VLA 训练笔记本与 System 2/1/0 零掉臂安全部署框架。当前版本：[v0.2.0](../../../CHANGELOG.md)。

---

## 概览

第一季从打印组装两只 SO-101 机械臂起步，一路推进到 ACT 模仿学习与语言条件 VLA 三品零食分拣（`SmolVLA`、`π₀.₅`、`GR00T N1.7`）。[偃师造物学习中心](https://www.yanshirobotics.com/learn/lets-build-robots/season-1)课程代码统一收敛在本主仓内；面向具体场景的独立应用（如 `alice-sorting-factory` 与后续服务交付应用）各自作为独立仓库维护。

本项目由 [Jeff Liu](https://github.com/jeffliulab) 主导维护，并与 **Antigravity (Google DeepMind)** 深度协作完成（数据诊断、反事实语言验证、Colab 串行基准与 System 2/1/0 零掉臂回位架构），同时包含 [Claude Code](https://github.com/claude) 与 [OpenAI Codex](https://github.com/codex) 的代码与文档贡献。全部 SO-101 真机实测均由 Jeff 亲手执行。

---

## 公开模型与 Colab 笔记本

首个公开纯推理 VLA 权重已以 `Apache-2.0` 发布于 [yanshi-robotics/so101-smolvla-snack-sorting-v1](https://huggingface.co/yanshi-robotics/so101-smolvla-snack-sorting-v1)（`v1.0.0-best-step-015000`，`864.75 MiB`，零优化器状态）。18 条留出 `sort_dev` 离线评估实测联合 MAE `2.413°`、反事实语言 L1 `17.650°`（`PASS >= 3.0°`）；SO-101 真机实测已通过三品英文指令分拣定性验收。

纯推理部署请使用官方 `lerobot-rollout`（切勿用 `lerobot-record` 代替纯策略推理），或结合本仓单句柄零掉臂 [System 2/1/0 安全回位框架](../../../VLA/rollout/README.md)：

```bash
lerobot-rollout --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=so101_follower --policy.path=yanshi-robotics/so101-smolvla-snack-sorting-v1 --policy.device=cuda --task="Put the brown macadamia snack into the left box." --duration_s=25
```

SmolVLA、π₀.₅、GR00T N1.7 与三模型 A100 串行基准四套 Colab 笔记本见 [notebooks/README.md](../../../notebooks/README.md)（含一键 Open in Colab 徽章）。

---

## 仓库内容

- **装配与基础控制**：`Bringup/`、`Teleop/`（Linux 安全卸力监督）、`Cartesian/`（`placo` 运动学）与 `Cameras/`。
- **ACT 模仿学习**：`ACT-1-Pick/`（训练、原始精度曲线、新机位微调）与 [autoDL](../../../autoDL/docs/zh/README.md)。
- **VLA 与安全部署**：[VLA/](../../../VLA/README.md)（`collection/`、`training/`、`evaluation/`、`adapters/`、`recovery/` 与 [rollout/](../../../VLA/rollout/README.md) 单句柄 System 0 零掉臂回位）、[notebooks/](../../../notebooks/README.md) 与 `VLM/`。
- **索引与开源治理**：[docs/course-map.md](../../../docs/course-map.md)、[CONTRIBUTING.md](../../../CONTRIBUTING.md)、[SECURITY.md](../../../SECURITY.md) 与 [CITATION.cff](../../../CITATION.cff)。

已发布课程路径保持稳定；本机校准（`calibration/`）、`cameras.json`、URDF 资产（`models/`）、原始数据与 `.venv/` 均不进入 Git。

---

## 安装

在仓库根目录创建 Python 3.12 虚拟环境并安装 LeRobot 0.6.1：

| 系统 | 建环境 | 激活 |
|---|---|---|
| Linux、macOS | `python3.12 -m venv .venv` | `source .venv/bin/activate` |
| Windows 11 | `py -3.12 -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |

为兼容 PowerShell，以下每条命令保持单行不折行：

```bash
python -m pip install --upgrade pip
python -m pip install "lerobot[feetech]==0.6.1"
python -m pip install "viser[urdf]==1.1.0" "lerobot[kinematics,feetech]==0.6.1" "cmeel-urdfdom==4.0.1" "cmeel-tinyxml2==10.0.0"
python -m pip install "lerobot[core_scripts,feetech]==0.6.1"
python -m pip check
```

macOS / Windows 第 9 课补装 `python -m pip install "lerobot[gamepad,feetech]==0.6.1"`；VLA 推理或训练补装 `python -m pip install "lerobot[smolvla,feetech]==0.6.1"`（或见 `requirements/`）。

两条平台说明：第 8 课 `placo` 仅提供 Linux/macOS wheel（无 Windows 版）；Windows 若 `torch.cuda.is_available()` 为 `False` 请改从 PyTorch CUDA 索引重装（[lerobot#4093](https://github.com/huggingface/lerobot/issues/4093)）。首次使用下载固定版本机械臂模型：

```bash
python Cartesian/fetch_model.py --model-dir models/so101
```

---

## 运行与测试

激活 `.venv` 后在仓库根目录运行：

```bash
python Cartesian/cartesian_control.py --model-dir models/so101 --model-only
python tests/test_bringup.py
python Cartesian/test_cartesian.py --model-dir models/so101
python -m unittest VLA/rollout/test_safe_episode_runner.py -v
python -m VLA.rollout.safe_episode_runner --mock --contract VLA/rollout/sorting_policy_contract.example.json
```

上述测试均不打开串口。GitHub Actions 每次推送均覆盖三系统安装、VLA/System 0 逻辑、Colab 笔记本语法与零泄漏体检；真机安全与效果仍须在 Linux 实机独立验证。

---

## 退出遥操与安全回位

Linux 遥操请使用 `Teleop/so101_shutdown_debug.py`（[退出说明](../../../docs/teleop-shutdown.md)），启停与卸力前务必用手托住机械臂；按一次 Ctrl+C 等待 `Evidence saved:`。手动卸力恢复：

```bash
python Teleop/so101_shutdown_debug.py release --from-run "$RUN_DIR"
```

VLA 部署途中切忌直接调用 `SOFollower.disconnect()`（会关闭舵机力矩导致掉臂），应通过单句柄 System 0 安全回位控制器（`VLA/rollout/system0_retract.py`）以 0 ms 失力窗口无扰接管并三步归位至 Rest。

---

## 许可

本项目以 [Apache License 2.0](../../../LICENSE) 开源。上游依赖 [huggingface/lerobot](https://github.com/huggingface/lerobot) 与 [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) 同样采用 Apache-2.0。
