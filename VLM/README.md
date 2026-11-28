# SO-101 视觉抓放实验工具

这些工具让当前 Codex 会话读取图片和状态、提出有限动作，再检查执行结果。决策仍在会话中进行，程序没有独立模型调用、ACT、VLA、成功轨迹回放或完整抓放宏。

本轮选择的模型标签是 **GPT-6 Astra-high**，来源为用户在 2026-10-15 的选择。记录中的 `model_label_source` 为 `user_reported`，服务端修订版本、逐次 token 和费用保留为未知。该标签不保证抓放效果。

默认是离线模式：使用真实 URDF、明确标注的测试关节状态和可选的已有图片，不构造真实机器人，不打开相机或串口。离线动作到达只能验证工具链，不能记成真实抓放成功。

## 环境与启动

从 S1 仓库根运行，沿用现有 Python 3.12 环境、LeRobot 0.6.1、placo、Pinocchio／Coal、OpenCV、NumPy 和 Pydantic。无需新增 Python 包。进程间通信使用 Linux 本地抽象 Unix socket，不占 TCP 端口；没有声明 Windows 支持。

```bash
cp VLM/config.example.json VLM/config.local.json
.venv/bin/python -B VLM/cli.py serve --config VLM/config.local.json
```

示例配置中的姿态、范围和速度都是**离线测试条件**，不是现场安全参数。`live` 为 `null`，不能通过添加 `--mode live` 直接运行真机。配置路径相对于配置文件所在目录解析。

需要查看已有图片时，在本地配置的 `fixture_images` 中填入 `top` 和 `wrist` 图片路径。图片必须已经旋转到正确方向；离线图片的原始曝光时刻未知，不能把本次读取时间当成新的现场画面。没有图片时仍可检查状态与接口，无法开展视觉试验。

启动输出提供本次 `session.json` 和证据目录。将实际会话文件路径设置为 `SESSION`，后续命令连接该进程，不重新连接机械臂：

```bash
export SESSION="本次启动输出的 session.json 绝对路径"
.venv/bin/python -B VLM/cli.py state --session "$SESSION"
.venv/bin/python -B VLM/cli.py observe --session "$SESSION"
.venv/bin/python -B VLM/cli.py begin --session "$SESSION" --kind exploration --start-id fixed
```

`observe` 返回图片的绝对路径和观察编号。Codex 必须实际查看这些图片，再决定下一步；仅拿到路径不算观察完成。

## 提出、检查和执行动作

动作 JSON 包含下表字段。会话在本次主仓的 `temp/` 下保存动作文件，不把现场坐标写进程序。

| 字段 | 含义 |
|---|---|
| `request_id` | 本次动作的唯一编号，只含字母、数字、下划线或连接号 |
| `observation_id` | 决策实际使用的观察编号 |
| `xyz_m` | 基座坐标系末端位置，单位米 |
| `pitch_deg`、`roll_deg` | 与现有 Cartesian 约定一致的角度；没有独立 yaw 输入 |
| `gripper_pct` | 夹爪开度，0–100；不是力或电流 |
| `rationale` | 简短行动依据，说明参考了什么观察 |
| `expected_result` | 预计动作完成后会看到的变化 |

```bash
.venv/bin/python -B VLM/cli.py check --session "$SESSION" --action "$ACTION_FILE"
.venv/bin/python -B VLM/cli.py move --session "$SESSION" --action "$ACTION_FILE" --check-token "$CHECK_TOKEN"
.venv/bin/python -B VLM/cli.py receipt --session "$SESSION" --request-id "$REQUEST_ID"
```

`CHECK_TOKEN` 来自成功的 `check`。检查涵盖输入单位、单步幅度、关节限位、IK 收敛、位置和姿态误差，以及采样路径上的非相邻连杆、桌面和篮沿碰撞。不可达目标的近似解不会执行，目标也不会被静默截断。

控制循环还会对每个实际命令段重新采样，同时检查实测位置到下一命令、上一命令到下一命令的路径。检查包含夹爪活动网格；各电机的真实异步运动、连杆弹性和接触仍不在模型内。

`move` 返回运行中的回执，使用 `receipt` 查询完成状态。客户端超时后查询原编号，不自动重发。执行期间拒绝其他运动请求；重复编号、过期观察、姿态漂移、配置或源码变化都会拒绝下一动作。每段动作结束后重新观察，不能连续使用旧画面。

几何检查采用刚性模型和离散采样，不能证明连续路径没有碰撞，也不模拟零食袋变形、滑落或接触力。正常装配的同体与相邻体碰撞对会被排除，排除列表写入证据。新布置仍需现场检查。

## 标定与真机准备

首版用固定相机的平面映射提供坐标参照。人工测量至少 8 个拟合点与 4 个独立检验点，输入像素位置和基座平面 XY；不要重复使用拟合点作为检验点。

标定输入 JSON 需要 `camera: top`、`camera_fixed: true`、`plane`、`plane_z_m`、`image_size`、`rotation`、`measured_by`、`measured_at`、`image_sha256`、`max_validation_error_m`、`fit_points` 和 `validation_points`。每个点含 `pixel` 与 `xy_m`。图片指纹为 64 位 SHA-256，所有尺寸、误差门槛和坐标均来自实际测量。

```bash
.venv/bin/python -B VLM/cli.py calibrate --input "$MEASUREMENTS" --output "$GEOMETRY"
.venv/bin/python -B VLM/cli.py locate --session "$SESSION" --observation-id "$OBSERVATION_ID" --camera top --plane table --pixel "$U" "$V"
```

`locate` 只适用于固定 top 相机的指定平面、尺寸和旋转约定，在标定点包围区域外拒绝外推。桌面映射不提供篮沿、抬升物体或夹爪的任意三维位置；首版拒绝 wrist 平面定位，wrist 仅作视觉观察。袋体高度、篮沿高度和工具位置需要另外测量并记录。相机或基座移动后必须重新测量；程序不能自行证明固定安装没有变化。

真机配置的 `live` 对象需要 `port`、`robot_id`、`calibration_dir`、`camera_config`、`geometry_file`、`operator`、`measured_at`、`accepted`，以及固定的 `servo_p_coefficient: 16`。标定文件必须存在，环境几何必须含名为 `table` 的桌面和以 `basket_` 开头的篮体障碍盒；白篮应拆成底面和各侧壁，不使用填满篮内空间的大盒。只有桌面可以声明固定基座的装配接触。

现场必须核对模型零位、方向、TCP、相机角色、相机固定状态、工作区、速度、步幅、短程动作和退出行为，之后才填写已验收配置。相机配置沿用仓库的格式；两个角色解析到同一设备会拒绝。现场配置无法仅靠软件证明测量真实。

真机进程启动与首次解锁由操作者亲手执行：

```bash
.venv/bin/python -B VLM/cli.py serve --config VLM/live.local.json --mode live
.venv/bin/python -B VLM/cli.py unlock --session "$SESSION" --operator-confirmed --config-sha256 "$CONFIG_SHA256"
```

启动会检查串口占用、请求独占连接、核对已有电机标定并保持未解锁状态，不替用户重新标定。解锁先验证最新状态，把当前位置写为目标，再配置 P=16 并启用；配置发生异常或已收到停止／退出请求时，不会通过上下文退出额外启用扭矩。部分启用失败仍可能留下混合扭矩状态。

这套工具运行在同一可信用户账户下，不是抵御恶意本地程序的安全沙箱。现场确认标志用于记录操作者声明，不能证明按键的人是谁。模型不得通过修改执行代码、启动参数或配置绕过本轮约束。

测量项目、阶段条件与成功口径见[现场准备与实验协议](现场准备与实验协议.md)。这些现场事实不能由配置字段或离线测试自动证明。

## 记录结果与停止

探索最多 3 个回合，每回合 20 分钟或 60 个运动动作。固定位置连续成功 3 次之后，再冻结工具和方法，做 P1–P5 各 2 次的位置变化试验。人工复位、提示、递物与接管全部单独记录。

```bash
.venv/bin/python -B VLM/cli.py note --session "$SESSION" --source model --category correction --text "$OBSERVATION_AND_CORRECTION"
.venv/bin/python -B VLM/cli.py end --session "$SESSION" --result "$RESULT_FILE"
.venv/bin/python -B VLM/cli.py stop --session "$SESSION"
.venv/bin/python -B VLM/cli.py shutdown --session "$SESSION"
```

结果 JSON 分别以 `source: model` 和 `source: operator` 记录 `outcome: success|failure|uncertain`。成功还必须声明 `lifted`、`transferred`、`released`、`gripper_clear`、`inside_basket`、`no_handoff_or_takeover` 均为 true，提供 `observed_hold_s` 及同一回合的 `hold_start_observation`、`hold_end_observation`。两个空闲观察至少相隔 3 秒。软件只检查声明和时间是否完整，袋体是否确实留在篮内仍需实际看图和现场复核。离线模式禁止填写物理成功。

`stop` 取消此前排队的运动和解锁请求并进入停止状态。正常停止、动作超时与运动中退出时，会记录当前位置保持目标和动作终态；记录失败时不发送新的目标。恢复需要停止之后提交的显式确认。程序不自动归位或卸力，停止不等于物体不会掉落。`shutdown` 和 Ctrl+C 等待串口控制线程退出后关闭连接，保留扭矩状态；失败保留非零退出状态。支持好机械臂后再按已有人工恢复规程处理，不能在原进程仍占串口时启动第二个释放程序。

## 证据和报告

完整录像在真机模式下持续覆盖模型等待与运动，使用 MJPG/AVI，按 `video_segment_s` 分段。每段关闭后逐帧读回，记录写入帧数、解码帧数和主机时间。OpenCV 不返回逐帧编码成功状态，静默写入损坏到分段关闭时才能发现，不能宣称即时检测。相机、磁盘与显式编码异常会提前停止，读回失败同样使控制器退出。两路不是硬件同步；恒定帧率 AVI 的播放长度不代表真实墙钟，逐帧时间文件保留实际时间。离线图片不会被伪装成新的相机录像。

每次运行单独保存配置、源码、URDF 与网格的原始副本及指纹、依赖版本、事件、实际控制轨迹、原始图片、标注图片、动作前后观察与回执。`source_snapshot/` 保留当时未提交的执行代码，重放仍需匹配所记录的软件环境。原始图不被覆盖，旧研究证据不自动删除。记录、磁盘或相机故障会停止接受新动作。

配置指定原始证据和成品的目录。研究目录当前为“独立研究／VLM方法研究”；示例配置已采用该相对路径。关闭运行后导出：

```bash
.venv/bin/python -B VLM/cli.py report --run "$RUN_DIR" --output-root "$REPORT_ROOT"
```

生成 `report.md`、`timeline.html`、媒体副本及 SHA-256 清单。HTML 可直接浏览前后图片和动作记录；完整 AVI 录像通过链接在媒体播放器中打开。导出不覆盖已有报告，成品媒体不依赖临时目录。

自动导出是证据时间线。实验结束后，结合全部尝试编写详细分析，说明每种方法从何而来、失败怎样改变操作规则、最后流程能否重复，以及哪些改善仅存在于当前会话。没有新会话对照就不声称跨会话学习，没有参数更新就不声称训练了模型。

## 离线测试

```bash
.venv/bin/python -B -m unittest discover -s VLM/tests -v
```

测试使用真实 URDF、静态图片或明确标注的合成测试夹具，不打开物理相机或串口。软件通过与现场抓放通过分别记录；这次实现没有进行真机动作验收。

## 物理仿真

新增显式 `--mode sim`，场景包含 SO-101、黑色台面、白篮与刚性薄袋。物理在会话思考期间持续运行，使用双相机决策、侧面录像复核。安装、回合复位与仿真评价口径见[仿真说明](sim/README.md)。仿真结果与真实抓放分别记录。
