# Dobot X-Trainer 双臂接入

普通录制选择 `--robot.type=xtrainer` 和 `--teleop.type=xtrainer_leader`。远程 DAgger、RECAP 共用一份 `xtrainer/manual.json`。策略负责自主阶段，暂停时从臂保持实测姿态。操作者移动两只主手并请求接管，通用控制器逐项比较当下的主从位置，全部通过后才会向从臂发送第一条专家动作。[双臂 Robot](../../src/lerobot/robots/xtrainer/xtrainer.py) · [双主手 Teleoperator](../../src/lerobot/teleoperators/xtrainer_leader/xtrainer_leader.py) · [接管配置](../../src/lerobot/async_inference/client/interventions/xtrainer/manual.json)

### 关节与单位

动作依次为左侧 `left_joint1.pos` 至 `left_joint6.pos`、`left_gripper.pos`，再以相同顺序排列右侧七项。关节单位为弧度，夹爪用开度表示，0 为闭合，1 为全开。两侧分别校准。接管配置为每个关节设置 0.035 rad 容差，为每个夹爪设置 0.03 开度容差。控制器比较从臂反馈与同侧主手反馈，超出容差时保留暂停状态。

### 启动 Dobot 物理仿真

从仓库根目录运行。模型准备脚本按固定提交下载并校验五份 USD 文件，保留它们的相对引用。仿真侧使用 Python 3.11 和 Isaac Sim 5.0。LeRobot 的 Python 3.12 进程通过本机 Unix 套接字与仿真通信。两套环境可以独立安装。[Dobot 模型和驱动参数](https://github.com/Dobot-Edu/X-trainer-tube/blob/6b3fc97514a0f47fa17170603ceabbb4936aea8b/source/leisaac/leisaac/assets/robots/xtrainer.py) · [Dobot 发布的仿真环境](https://github.com/Dobot-Edu/X-trainer-tube/blob/6b3fc97514a0f47fa17170603ceabbb4936aea8b/environments/Dobot-Sim.yaml)

```bash
uv run --no-sync python examples/xtrainer/prepare_sim.py

# 如已有 Dobot 的 Isaac Sim 5.0 环境，直接用其 Python 执行下一段启动命令。
# 单独安装无界面物理运行时的 Linux 示例
uv venv --python 3.11 outputs/xtrainer/isaac-env
uv pip install --python outputs/xtrainer/isaac-env/bin/python \
  --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match \
  'isaacsim[extscache]==5.0.0.0'
uv pip install --python outputs/xtrainer/isaac-env/bin/python \
  --index https://pypi.nvidia.com --no-deps 'isaacsim-core==5.0.0.0'
```

启动后等到终端显示 `Dobot X-Trainer ready` 再连接，首次启动需要生成模型的碰撞缓存。Kit 首次启动会询问许可。如果已阅读并同意且希望仅为本次进程确认，可以在下面这一条启动命令前加 `OMNI_KIT_ACCEPT_EULA=yes`。[NVIDIA Omniverse 许可](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html)

```bash
outputs/xtrainer/isaac-env/bin/python examples/xtrainer/isaac_sim.py --socket /tmp/xtrainer.sock
```

该示例以 180 Hz 推进原始模型的 PhysX 关节。两台从臂使用 `J1_*`、`J2_*`，每侧的第 7、8 关节是可开合的滑动指节，夹爪开度取自这两指的实测位置。两只主手使用 `J3_*`、`J4_*`，各有六个可动转轴。官方 USD 将主手末端的手柄外形固定在第六连杆，未提供可独立开合的夹爪关节。手动示教时，每侧第七个输入值单独控制开度。实机驱动则从 `HAND_LEFT` 和 `HAND_RIGHT` 各自的 `gripper_config` 读取示教器编码器及开闭端点。[Dobot 实机示教器配置](https://github.com/Dobot-Arm/dobot_xtrainer/blob/04cbec5f57aee6355b70c3933d84962376029f1d/settings/dobot_config/dobot_settings.ini)

仿真主手对外读写同侧从臂坐标。以左底座为例，左从臂的正角绕桌面 −Z 轴旋转，左主手原生正角绕 +Z 轴旋转，因此仿真后端在读写左主手时都要变号。左右主手的第五轴还各有一个腕部零位偏移（+90°、−90°），使第六轴与同侧从臂的腕轴朝向一致。映射仅适用于上述固定版本 USD。主从连杆长度和腕部结构不同，关节同向转过相近角度时，两者末端移动的距离仍会不同。实机使用自己的编码器标定。[仿真坐标转换](../../examples/xtrainer/isaac_sim.py)

### 跑通三条流程

在 LeRobot 环境的另一个终端执行。使用仓库的 `test`、`async`、`core_scripts` 依赖。该命令会移动两台虚拟从臂和两只虚拟主手，请单独为本次验收启动一个仿真实例。

```bash
XTRAINER_SIM_SOCKET=/tmp/xtrainer.sock HF_HUB_OFFLINE=1 \
  uv run --no-sync python -m pytest -q examples/xtrainer/tests/test_workflows.py
```

普通录制通过 `lerobot-record` 的模块入口启动。两条远程用例分别启动实际的 DAgger 或 RECAP gRPC 服务端和客户端，在本机回环地址交换观测和 14 维脚本策略动作。测试回读三个 LeRobot 数据集，并在 pytest 的临时目录写入 `record.json` 或 `handover.json`。要保留在指定位置，可追加 `--basetemp=outputs/xtrainer/本次新目录`，为每次运行选用新目录。

| 验收 | 检查内容 |
| --- | --- |
| 普通录制 | 双臂实测位置向各自的主手目标移动，数据集中保存 14 维专家动作和对应观测。 |
| 远程 DAgger | 自主动作抵达从臂。暂停后双手未对齐、只对齐左手、只剩右夹爪未对齐三种情况均拒绝接管。对齐后保存专家纠正片段，复位后可再启动自主。 |
| 远程 RECAP | 使用同样的手动接管条件，保留整轮。暂停帧以当帧实测位置占位并置 `recap.action_valid=false`，专家帧有效，保存时包含整轮结果。 |

单轴用例从零位逐轴发出 0.20 rad 的动作，使用父子连杆的实测姿态，在桌面坐标系中比较十二对关节各自的转动方向，结果保存在 `world_axes.json`。另有两条用例为 DAgger 和 RECAP 各开启一次主手跟随，验证双侧往返运动、暂停释放、错位拒绝、手动对齐、接管和恢复自主。两条用例都保存带阶段标签的 `motion.npz`。验收用脚本策略输出可重复的关节轨迹。

### 在 Isaac 中测试本地部署

使用已启动的 X-Trainer 场景。在 LeRobot 测试环境中需要 PI05、pyzmq、usd-core 和 VTK 的 EGL 渲染支持。推理进程用 PhysX 关节反馈和场景相机的 RGB 图像作为观测。相机根据 Isaac 返回的刚体位姿渲染 Dobot 的 USD 网格，再通过本机 ZMQ 发布图像。

```bash
XTRAINER_SIM_SOCKET=/tmp/xtrainer.sock XTRAINER_POLICY_DEVICE=cuda:0 HF_HUB_OFFLINE=1 \
  uv run --no-sync python -m pytest -q examples/xtrainer/tests/test_local_deployment.py
```

五个用例覆盖 guided / trained RTC 的重规划、暂停和复位，DAgger 专家接管，RECAP 全轮采集，以及 RLT replay 和一次在线更新。每个用例使用独立生成的小型 PI05 测试权重，检查动作、传感器和数据落盘。运行后可在各用例的 pytest 临时目录读取 `measurements.json`、采集数据或 RLT checkpoint。要保留结果，可用 `--basetemp` 指定一个新目录。

### 手动操作

录制时，两个设备指向同一个仿真实例。使用新的数据集目录。

```bash
uv run --no-sync lerobot-record \
  --robot.type=xtrainer --robot.sim_socket=/tmp/xtrainer.sock \
  --teleop.type=xtrainer_leader --teleop.sim_socket=/tmp/xtrainer.sock \
  --dataset.repo_id=local/xtrainer_demo --dataset.single_task='move both arms' \
  --dataset.num_episodes=1 --dataset.episode_time_s=30 --dataset.fps=30 \
  --dataset.video=false --dataset.push_to_hub=false \
  --temperature_monitor=false --status_indicator.backend=none --play_sounds=false
```

手动跑远程时，在两端选择同一个 `workflow`，可取 `dagger` 或 `recap`。按异步部署文件夹同步时，机器人电脑上的 LeRobot 安装也需包含两个新设备包与设备注册，策略机运行原有服务端。[DAgger 双机启动](../dagger.md) · [RECAP 双机启动](recap.md#collection)

策略机运行对应服务端。

```bash
workflow=dagger
uv run --no-sync python -m "lerobot.async_inference.server.policy_server_${workflow}" \
  --host=0.0.0.0 --port=8080 --fps=30 --rtc.mode=guided
```

机器人电脑运行对应客户端。下面以 Pi05 为例，将地址、策略类型、服务端 checkpoint 路径和动作块长度换成实际配置。关节仿真实例需要能接受相应观测的策略。使用视觉策略时，给 `robot.cameras` 配置训练时的各路相机，并按需启用视频写入。使用未占用的数据目录开始新一轮采集。

```bash
workflow=dagger
uv run --no-sync python -m "lerobot.async_inference.client.robot_client_${workflow}" \
  --config_path=src/lerobot/async_inference/client/interventions/xtrainer/manual.json \
  --robot.sim_socket=/tmp/xtrainer.sock --intervention.teleop.sim_socket=/tmp/xtrainer.sock \
  --server_address=10.0.0.2:8080 --policy_type=pi05 --policy_device=cuda \
  --pretrained_name_or_path=/data/checkpoints/xtrainer/pretrained_model \
  --rtc_mode=guided --fps=30 --actions_per_chunk=50 --resize_images_on_client=false \
  --dagger_input_device=prompt --task='move both arms' \
  "--${workflow}_dataset_repo_id=local/xtrainer_${workflow}" \
  "--${workflow}_dataset_root=outputs/xtrainer/collections/${workflow}" \
  "--${workflow}_dataset_video=false"
```

如需让仿真或实机主手随策略运动，在上述客户端命令中加入 `--intervention.follow_during_autonomy=true`。两条远程流程使用同一个开关，默认关闭。开启后，每次下发策略动作，客户端读取两台从臂的**实测位置**，再驱动同侧主手。两路主手开度同时跟随各自从臂的实测开度。启动时若主从已错开，主手先平滑移向从臂。暂停会保持从臂、释放主手给操作者。请求人工接管时仍逐项检查十二个关节和两路开度。进入接管后，动作方向变为主手带动从臂。

1. 在远程客户端输入 `/start move both arms`，自主运行后输入 `/pause`。
2. 在另一个终端运行下面第一条命令。它分别显示实测的 `followers` 和 `hands`。根据从臂当前读数，分别给 `--left`、`--right` 输入六个弧度值和一个开度。第二条命令展示输入格式，数值应换成当时的实测值。可以分两次移动，也可以在同一条命令中指定双手。
3. 再次查看主从位置，回到远程客户端输入 `/correct`。任一轴超过容差会显示偏差，修正后可重试。进入纠正状态后，移动主手会带动对应从臂并形成专家记录。
4. DAgger 再次输入 `/correct` 保存纠正片段并复位。RECAP 再次输入 `/correct` 结束接管回到暂停，再用 `/success` 或 `/failure` 保存整轮。

```bash
uv run --no-sync python examples/xtrainer/hand.py --socket /tmp/xtrainer.sock
uv run --no-sync python examples/xtrainer/hand.py --socket /tmp/xtrainer.sock \
  --left 0.10 0.02 -0.03 0 0.01 0 0.70
```

### 录制仿真展示视频

要复现带字幕的完整接管过程，先运行上面的仿真验收命令，追加 `-k follow_during_inference --basetemp=outputs/xtrainer/本次新目录`。输出中可以分别找到 DAgger 和 RECAP 的 `motion.npz`。要录制自己的操作，在启动操作前打开另一个终端，指定时长和一个新文件。

```bash
uv run --no-sync python examples/xtrainer/record_motion.py \
  --socket /tmp/xtrainer.sock --seconds 20 --output outputs/xtrainer/manual-motion.npz
```

轨迹记录每个采样时刻 29 个刚体的实测位姿、双侧关节与夹爪读数，以及主手控制权。回放使用同一份 Dobot USD 的 CAD 网格。右侧的“底座转角”直接取自可见连杆相对首帧绕桌面 Z 轴的转动，四个数共用同一正方向。下方另显示夹爪开度与各侧最大关节差。自动验收的录像附带操作阶段，自由录制的录像根据仿真反馈显示主手处于跟随还是独立状态。展示 MP4 与 LeRobot 数据集中的相机观测分别生成。

在配有 FFmpeg、EGL 和中文字体的 Linux 主机上，使用独立的 Python 环境渲染。将 `--trace` 换成要展示的轨迹，若字体位置不同，用 `--font` 指定中文字体路径。

```bash
uv venv --python 3.12 outputs/xtrainer/video-env
uv pip install --python outputs/xtrainer/video-env/bin/python \
  'usd-core==26.11' 'vtk==9.5.2' numpy Pillow
outputs/xtrainer/video-env/bin/python examples/xtrainer/render_video.py \
  --trace outputs/xtrainer/manual-motion.npz --output outputs/xtrainer/manual-motion.mp4
```

### 切换到真机

在机器人电脑安装 `feetech` 和 `dynamixel` 两个 extra，按本机设备完成 Dobot 标定。将两个 `sim_socket` 参数分别换为 `--robot.settings_path=/绝对路径/dobot_settings.ini` 与 `--intervention.teleop.settings_path=/绝对路径/dobot_settings.ini`。普通录制第二个参数用 `--teleop.settings_path`。两台从臂分别使用 `ROBOT_LEFT/RIGHT` 的 IP 和 `GRIPPER_LEFT/RIGHT` 的串口、ID、标定端点，两只主手分别使用 `HAND_LEFT/RIGHT` 的串口、波特率、轴序、零偏、符号及夹爪端点。相机通过标准 `robot.cameras` 字段显式配置。[Dobot 实机设置示例](https://github.com/Dobot-Arm/dobot_xtrainer/blob/04cbec5f57aee6355b70c3933d84962376029f1d/settings/dobot_config/dobot_settings.ini)

#### Dobot 双主手标定工具

首次设置或重新安装舵机后，在机器人电脑上单独运行 Dobot 的双主手标定工具。先结束占用主手串口的程序，只需连接两只示教器。在 INI 里填写各自的串口、波特率、舵机 ID、六轴方向和参考姿态。`joint_signs` 决定每个轴的正负方向，请按这台设备的安装方向核对。[Dobot 标定工具源码](../../src/lerobot/teleoperators/xtrainer_leader/calibrate.py)

下面是 Dobot 示例轴序和参考姿态。串口路径需换成本机的实际设备。首次标定时可以省略 `joint_offsets`，`gripper_config` 只填扳机舵机 ID。

```ini
[HAND_LEFT]
port = /dev/ttyUSB0
baud_rate = 1000000
joint_ids = 1, 2, 4, 5, 6, 7
append_id = 3
joint_signs = 1, 1, -1, -1, -1, 1
start_joints = -1.57, 0, -1.57, 0, 1.57, 1.57
gripper_config = 8

[HAND_RIGHT]
port = /dev/ttyUSB3
baud_rate = 1000000
joint_ids = 11, 12, 14, 15, 16, 17
append_id = 13
joint_signs = 1, 1, -1, -1, -1, 1
start_joints = 1.57, 0, 1.57, 0, -1.57, -1.57
gripper_config = 18
```

```bash
uv run --no-sync python -m lerobot.teleoperators.xtrainer_leader.calibrate \
  --settings-path /绝对路径/dobot_settings.ini
```

1. 双手释放扭矩后，先摆左手。终端按 J1 到 J6 的顺序把 `start_joints` 从弧度换成度数显示。将主手摆到指定姿势，按回车采样。
2. 把左手扳机完全闭合，按回车，再完全打开，按回车。对右手重复这三个动作。工具用两次实测得到扳机的行程，按 Dobot 的整度格式向行程内取整。
3. 两只手都采集成功后，命令将各自的六个 `joint_offsets` 和 `gripper_config = ID, 闭合角度, 打开角度` 一次写回同一个 INI。在采集期间按 Ctrl-C 可以取消，原标定仍可使用。

每个关节的零偏（弧度）等于主手编码器角度减去 `joint_signs × start_joints`。普通录制、远程 DAgger 和 RECAP 在连接时读取这份 INI。若主手零偏或扳机端点缺失，连接会报错并提示运行上面的工具。暂停接管时，远程客户端会将换算后的主手角度和从臂实测角度逐轴比较。仿真直接使用模型内的标定。

Dobot 上游代码默认从寄存器 140 取位置。应按实际固件选择能反映手动移动的编码器读数。例如，采用标准 ROBOTIS XH430 控制表时，132 是实测位置，140 是规划轨迹。标定工具加 `--position-address 132`，普通录制用 `--teleop.position_address=132`，远程接管用 `--intervention.teleop.position_address=132`。各流程应使用同一个实测寄存器。[Dobot 上游地址定义](https://github.com/Dobot-Arm/dobot_xtrainer/blob/04cbec5f57aee6355b70c3933d84962376029f1d/dobot_control/dynamixel/driver.py#L22-L28) · [ROBOTIS 控制表](https://emanual.robotis.com/docs/en/dxl/x/xh430-v210/#present-position132)

#### 连接从臂与主动跟随

实机连接会启用两台从臂并释放双主手扭矩。普通录制和默认的远程手动接管均保持主手可手动移动。这里使用 Dobot V3 控制盒的 Dashboard 和运动端口，以及从手夹爪的 Feetech SMS/STS 寄存器布局。Dobot 对控制盒的版本要求为 3.5.8.1 至 4.0.0.0 之前。[Dobot 项目硬件说明](https://github.com/Dobot-Edu/X-Trainer-Pi0.5-JAX#132-follower-连接失败)

开启主动跟随后，主手驱动用每只手自己的 `joint_offsets`、`joint_signs` 和 `gripper_config` 反算舵机目标。位置读数与目标写入共用一份标定。例如，某轴零位是 90°、方向是 −1，从臂实测 +20° 时，该示教舵机的目标就是 70°。单圈舵机按已配置的行程检查目标，多圈舵机在当前编码器圈数附近跟随。每条命令相对主手实测位置最多前进 `--intervention.teleop.max_feedback_step_rad`，默认 0.17 rad，适用于六轴和夹爪扳机的舵机轴。

启用时先检查两侧舵机的位置模式（3、4、5），再把当下实测位置写为初始目标并核对回读。每只主手驱动六个关节 ID 和一个夹爪 ID，未配置独立位置目标的 `append_id` 保持释放。跟随时使用 Dynamixel Protocol 2 同步写目标寄存器 116 并回读每轴的目标。暂停、退出或通信失败时，两侧都会尝试关闭扭矩，并通过寄存器 64 确认释放。串口断连时软件可能无法确认失能。实机上仍需核对安装方向、夹爪开度以及暂停后手动移动的表现。[主手硬件实现](../../src/lerobot/teleoperators/xtrainer_leader/hardware.py) · [Dobot 官方舵机驱动](https://github.com/Dobot-Arm/dobot_xtrainer/blob/04cbec5f57aee6355b70c3933d84962376029f1d/dobot_control/dynamixel/driver.py#L191-L246)

在安装 `test`、`dynamixel` 和远程流程依赖的 Linux 环境，可以通过两条虚拟串口复验真机驱动的读写路径。这项测试用真实 Dynamixel SDK 与模拟的舵机寄存器交换数据。两条远程用例在本机启动 gRPC 策略服务，另行模拟从臂实测位置，并检查暂停后接管及专家动作落盘。

```bash
uv run --no-sync python -m pytest -q tests/teleoperators/test_xtrainer_leader.py
```
