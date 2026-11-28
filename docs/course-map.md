# Course programs / 课程程序索引

Run course tools from the SO-101 repository root after activating the environment named below. Upstream tools run from their own pinned repository root; changing directories does not carry an activated environment to a different Python installation.

课程工具在 SO-101 仓根目录、激活下表对应环境后执行。上游工具在各自固定版本的仓根目录执行；切换目录不能代替切换 Python 环境。CLI 或有实际功能的 Python 工具直接展示，简单调用不额外套 `.sh`；上游自己的 `.sh` 保留其官方身份。

| Lessons / 课程 | Tools / 工具 | Environment and directory / 环境与目录 | Inputs → outputs / 输入与产物 |
|---|---|---|---|
| EP1–6 assembly / 装配 | Print assets, `Bringup/so101_bus_check.py`, `so101_calibrate.py` | Recording `.venv`; course root / 采集环境、课程仓根 | Hardware identity and ranges → local calibration / 设备与范围→本机校准 |
| EP7 teleoperation / 遥操 | `Teleop/so101_shutdown_debug.py`, `so101_teleop_log.py` | Recording `.venv`; course root; Linux shutdown policy / 采集环境、课程仓根、Linux 退出策略 | User-operated arms → logs and manual recovery evidence / 用户操作→日志 |
| EP8–10 control / 控制 | `Cartesian/cartesian_control.py`, `Cartesian/fetch_model.py` | Control `.venv`; course root; solver platform limits in README / 控制环境与求解器平台限制见根 README | Fixed URDF and control inputs → model-only view or user-operated motion / 模型与输入→演示或用户操作 |
| EP11 cameras / 相机 | `Cameras/so101_camera_check.py`, `so101_policy_view.py` | Recording `.venv`; course root / 采集环境、课程仓根 | Enumerated views → ignored `cameras.json` / 实际相机→本机配置 |
| EP12–16 ACT | `ACT-1-Pick/`, `autoDL/` | Their domain README and the lesson / 各目录说明与正文 | Recorded task data → ACT experiments and evaluation / 任务数据→ACT 实验 |
| EP17 collection / 采集 | `lerobot-record`, `lerobot-dataset-viz`, `rerun`, `lerobot-edit-dataset`; course `handover_v3.py select/plan/verify` | Recording environment, repository root / 采集环境、课程仓根 | Three raw datasets, 50 saves per initial invocation, independent development setups → verified train/dev membership / 每种零食一个原始目录、一次起录 50 条，独立重摆的完整回合用于开发，按审核结果导出成员 |
| EP18 SmolVLA | `hf download`, `lerobot-train`, `lerobot-rollout`; `VLA/training/native_evidence.py` | Isolated SmolVLA environment, repository root / 独立模型环境、课程仓根 | Fixed local base + verified train split → checkpoint, configuration, native training receipt / 固定基座和训练集→权重、训练参数及回执 |
| EP19–20 π₀.₅ / GR00T | `VLA/training/prepare_policy.py`, `prepare_rollout.py` | Their isolated model environments; course root / 各模型独立环境、课程仓根 | Actual metadata, processors, local fixed base → validated train/rollout configs / 元信息、处理器与基座→配置 |
| EP21 comparison / 比较 | `VLA/evaluation/prepare_evaluation.py`, `run_handover_trial.py --begin-native / --finish-native`, `lerobot-rollout` | Selected model environment, repository root / 指定的模型环境、课程仓根 | Frozen 66-row table per model → operator-run trials, terminal and video evidence, scored rows; separate 1/8/16-step comparison / 每模型冻结 66 条，现场执行并留存终端、录像和逐条评分，另做执行段长对照 |
| EP22 principles / 原理 | Lesson figures / 正文课件 | Browser / 浏览器 | No runtime command is required / 不为原理课额外增加命令 |
| EP23 NERV voice handover / 语音递交 | `VLA/evaluation/package_handover.py`; NERV Operator toolbox | Offline ASR, checked native SmolVLA bundle and operator / 离线语音识别、经过评价的策略、现场操作者 | Confirm a canonical instruction, dispatch once, log outcome / 确认指令、派发一次、记录结果 |
| EP24 few-shot / 少样本 | `VLA/adapters/g05/`; pinned GalaxeaVLA official scripts | Export in recording `.venv`; training/server in separate G0.5 environment; official robot client in its own LeRobot 0.5.2 environment / 分离导出、模型和客户端环境 | Same base, five fixed train episodes, independent dev → converted 0/1/5 branch plan and task configs / 同基座、固定成员→分支配置 |
| EP25 zero-shot / 零样本 | `VLA/adapters/molmoact2/prepare_observation.py` | Recording `.venv` for extraction; separate native model environment / 采集环境提取、原生环境另行调用 | Actual same-frame top/wrist, state, task → observation package; checkpoint compatibility requires review / 同步真实记录→观察包，兼容另核 |
| EP26 reserved / 预留 | — | — | Moving-hand demonstrations are collected in EP17, synchronous 1/8/16-step comparisons are in EP21. / 动态示范在 EP17 采集，执行段长在 EP21 对照。 |
| EP27 WAM principles / 原理 | Lesson figures and sources / 课件与来源 | Browser / 浏览器 | Predicted video is not physical evidence / 预测画面不是真机证据 |
| EP28 LingBot / LIBERO | `WAM/lingbot/`; pinned official server and adapted client | Separate model/client environments, two terminals, pinned upstream root / 模型和客户端环境分开、两个终端、固定上游仓根 | Verified local checkpoint/config → separate connection probe and experiment output / 核验权重与配置→独立探测及实验输出 |

## Availability / 可获取状态

The root README's release describes the published baseline. VLA, VLM and WAM entries in this working checkout are local candidates, including files not yet tracked by Git. Do not describe a local file as downloadable from a published release. Verify the committed file, repository revision and remote link before publishing a lesson button. This index does not authorize pushing or publishing.

根 README 的版本描述已发布基线；当前工作副本中的 VLA、VLM、WAM 包含尚未纳入 Git 的本地候选。发布课程按钮前须核对提交、版本和远端文件，不能用“本机存在”代替公开可获取；本索引不授权推送或发布。

## Evidence / 证据边界

Preparing a config, selecting real dataset members, running CPU checks, loading a model, training, robot operation and publication are distinct stages. Keep failed raw materials and prior outputs. New output directories identify new attempts; never overwrite a result to make a rerun look like the original experiment. Current device IDs and paths belong only in ignored local configuration.

配置准备、真实成员导出、CPU 检查、模型加载、训练、机器人操作与发布分别登记。保留失败原始材料和既有输出；重跑使用新目录，不覆盖结果冒充同次实验。设备身份与路径只进入被忽略的本机配置。
