# DAgger 人工纠正与再训练

[返回手册首页](README.md)

在模型自主执行时接管，保存人工纠正窗口，再合并数据进行下一轮训练。需要整轮轨迹与成功失败结果时使用 [RECAP](advanced/recap.md)。

选择远程或本地配方 → 自主执行并接管 → 保存纠正窗口 → [审核合并](datasets.md) → [再次训练](training.md)。

本页章节：[操作顺序、按键与保存规则](#start) · [远程 guided：双端完整命令](#guided) · [远程 trained：双端完整命令](#trained) · [单机本地 DAgger](#local) · [接管、CAN、记录与训练衔接排错](#problems)。

按需展开章节；命令中的路径、设备和模型名称均需按实际情况核对。

<a id="start"></a>

## 操作顺序、按键与保存规则

下方 Pi05 + Piper 双 CAN 配方在服务端使用 `uv sync --locked --inexact --extra pi05-server`，在机器人电脑上使用 `uv sync --locked --inexact --extra piper-client`。两端同机时同时选择这两个 extra。Panda 和 Reacher 使用[仿真环境](advanced/simulation.md)，其他机械臂使用各自的设备依赖。

DAgger 只保存人工纠正窗口，一次纠正对应一个 episode。需要完整任务的自主段、接管段及成功/失败标签时，使用 [RECAP](advanced/recap.md#collection)。

远端配方包含各自的路径、相机和服务端/客户端变量，可从新终端逐段执行。所有命令从仓库根目录运行。启动顺序是服务端 → [SSH 隧道](deployment.md#connection) → 客户端。Piper 双臂配方使用 `can_master` / `can_follower`，需先完成[设备绑定](setup.md#install)。

<a id="intervention"></a>

### 远程客户端选择接管控制器

`robot_client_dagger` 和 `robot_client_recap` 使用同一套接管配置。`--robot.type` 选择执行动作的机械臂，`--intervention.type` 选择接管方式，`--intervention.teleop.type` 选择提供专家动作的操作设备。键盘、踏板或命令行用 `--dagger_input_device` 选择，它们控制何时暂停、接管和复位。

操作设备的 `get_action()` 给出与从臂同名、同单位、同坐标的绝对关节目标时，指定 `intervention.teleop.type` 即可选中 `teleoperator` 后端，也可显式写 `--intervention.type=teleoperator`。以下是两关节 MuJoCo Reacher 的设备参数。策略、服务端地址和数据集仍使用原有的远程参数，策略输入和输出须匹配选定本体。

```bash
--robot.type=mujoco_reacher \
--intervention.teleop.type=scripted_reacher \
--intervention.alignment_tolerance='{"shoulder.pos":0.18,"elbow.pos":0.15}'
```

接管时先比较操作设备目标和从臂实测位置。容差可按动作键配置，也可用一个数覆盖所有关节，上例数值只用于 Reacher 的弧度坐标。超差会保持暂停，操作员可对齐后重试。进入纠正后，客户端每个控制步读取并发送专家目标，即使关闭录制也能操控。数据集保存最近一次成功下发的原始专家目标。从臂限幅后的指令和关节实测位置各有独立语义。

七轴 Franka Panda 使用同一个远程入口，选择 `mujoco_panda` 和 `scripted_panda`，七个臂关节按弧度设置容差，夹爪按开口米数设置。[Panda 仿真、接管参数与验证命令](advanced/simulation.md#panda)

使用 Piper 双 CAN 装置时，显式传入 `--robot.type=piper_follower --intervention.type=piper`。原来只指定从臂的命令和 JSON 需要补上接管类型。选中后，旧的 `dagger_master_can_name` 等硬件参数仍然有效。自定义主臂 CAN 口也可写 `--intervention.hardware.master_can_name=can_master`。仅指定机器人型号时，所有本体都会在连接前提示选择接管方式。

远程客户端的 `interventions/<本体>/` 集中存放专用实现和接管配置。下面的 JSON 都可通过 `--config_path=文件路径` 加载，策略、服务端地址和采集参数照常提供。

| 本体与设备 | 接管实现 | 机器人与接管配置 |
| --- | --- | --- |
| Piper 双 CAN 真机 | Piper 控制器切换主从模式，对齐夹爪并核验双臂反馈 | [piper/dual_can.json](../src/lerobot/async_inference/client/interventions/piper/dual_can.json) |
| Franka Panda（MuJoCo） | 通用位置示教，七轴及夹爪 | [panda/mujoco.json](../src/lerobot/async_inference/client/interventions/panda/mujoco.json) |
| 两台 Franka Panda（MuJoCo） | 自主时两臂跟随，暂停后对齐，接管时从臂跟踪主臂实测位置 | [panda/mujoco_pair.json](../src/lerobot/async_inference/client/interventions/panda/mujoco_pair.json) |
| Reacher（MuJoCo） | 通用位置示教，两轴 | [reacher/mujoco.json](../src/lerobot/async_inference/client/interventions/reacher/mujoco.json) |

新增本体时，能复用位置示教的设备可以在自己的目录放一份接管 JSON。需要专用交接流程时，在该目录实现 `InterventionController` 和 `InterventionConfig.make_controller()`，用 `@InterventionConfig.register_subclass("名称")` 注册配置，并在该目录的 `__init__.py` 中导入配置类。完整的驱动注册步骤和仿真验收命令见[新机械臂接入指南](robot-integration.md)。

<a id="start-操作流程"></a>

### 操作流程

默认右方向键每次推进一步：**准备 → 自主运行 → 暂停 → 人工纠正 → 保存并复位**。复位完成后恢复物块/夹具，再按右键开始下一轮。

| 输入 | 行为 |
| --- | --- |
| 右方向键 | 开始、暂停、进入纠正、保存当前纠正，按当前阶段执行一步 |
| 左方向键 | 放弃未保存窗口并复位；自主运行时先暂停 |
| Esc | 结束，默认丢弃尚未完成纠正窗口 |

保存/复位期间重复输入会被忽略，完成后需重新按键；不会自动开始下一轮。接管对齐未通过时保持暂停，重新对齐后重试；复位失败时先恢复并成功复位。完整状态边界见[DAgger 架构](development/inference.md#dagger)。

远端也可用 `--dagger_input_device=prompt`，支持 `/start [task]`、`/pause`、`/correct`（开始/结束纠正）、`/reset`、`/task`、`/status`、`/stop`。远端 prompt 保存是同步的，不能在同一输入路径保存时再读 `/stop`；键盘 Esc 可在保存期间带外触发退出。本地输入方式见[本地页](#local)。

<a id="start-指示灯"></a>

### 指示灯

DAgger 的绿闪表示自主运行，绿常亮表示人工纠正；同一个灯态在普通数采中可能含义不同。远端、本地 DAgger 的准备与复位提示也有差异，统一见[指示灯作用与配置](tools.md#light)。

<a id="start-数据存储与续录"></a>

### 数据存储与续录

远端使用 `dagger_dataset_*` 参数，本地使用 `dataset.*`。不要混用两套参数名。

- 远端 `dagger_dataset_repo_id` 未设置时只运行接管、不记录；本地对应 `dataset.repo_id`。
- 设置 `dagger_dataset_root`（本地 `dataset.root`）可以明确选择机器人电脑上的保存目录。
- 新建时 `dagger_dataset_resume=false`；续录需原 repo_id、显式 root 和 `dagger_dataset_resume=true`。已有目录不能作为新的采集目录重复创建。
- `dagger_num_episodes`（本地 `num_episodes`）统计本次运行成功保存的纠正数，不是数据集总数；0 表示不限。
- `dagger_dataset_fps=0` 继承 policy fps，不乘插值倍数；远端配方显式关闭 Hub 上传。
- 观测来自从臂，`action` 是专家给出的控制目标，`intervention=True`。Piper 的专家目标取自主臂的完整绝对控制帧。

<a id="start-采集后训练"></a>

### 采集后训练

1. [审查并合并数据](datasets.md#operations)：纠正数据保留 `intervention=True`，原始演示缺标记时补 False。
2. 选择[训练配方](training.md#train)，设置干预采样比例，并按需保留起始 checkpoint 的 processor 统计量。
3. 使用新 checkpoint 开启下一次部署连接。服务端不会在当前会话内自动监视磁盘更新。

远端完整配方保留 `reuse_last_policy=true`；如果训练会覆盖相同模型路径，改为 false 后重启服务。代码默认 false 可避免下一次连接复用旧权重。采集或保存报错时见[集中排错](#problems)，先检查数据完整性再续录。

<a id="guided"></a>

## 远程 guided：双端完整命令

<details>
<summary>展开远程 guided：双端完整命令</summary>

所有命令从对应机器的仓库根目录执行。顺序为 GPU 服务器 → 机器人电脑建立 SSH 隧道 → 机器人客户端。服务端与客户端使用同一代码版本和 RTC 模式，同一端口只启动一个服务。

<a id="guided-1-gpu-服务器s3"></a>

### 1. GPU 服务器（S3）

本终端先定义地址与日志目录，再运行下方服务。常规推理取消会改变 CUDA 时序的调试环境变量。模型由客户端指定，服务端读取。

```bash
SERVER_HOST='127.0.0.1'
SERVER_PORT=8080
FAULT_LOG_DIR='/home/yzh/具身智能/DEBUG日志/'

mkdir -p "$FAULT_LOG_DIR"
export PYTHONFAULTHANDLER=1
unset CUDA_LAUNCH_BLOCKING TORCH_SHOW_CPP_STACKTRACES
```

```bash
CUDA_VISIBLE_DEVICES=2 uv run --no-sync python -m lerobot.async_inference.server.policy_server_dagger \
  --host="$SERVER_HOST" \
  --port="$SERVER_PORT" \
  --fps=30 \
  --inference_latency=0 \
  --rtc.mode=guided \
  --rtc.execution_horizon=25 \
  --reuse_last_policy=true \
  --pi05_inference.warmup_timeout_s=1800 \
  --debug_rtc_diagnostics=false \
  --debug_cuda_sync=false \
  --rtc.debug=false \
  --fault_log_path="$FAULT_LOG_DIR/dagger_guided_crash.log"
```

本配方保留 `reuse_last_policy=true`。每轮训练若覆盖同一路径，应改成 `--reuse_last_policy=false` 后重启，以免重连继续使用旧权重；DAgger 代码默认值就是 false。同一连接内暂停、接管不会因此重复加载。

本配方未显式覆盖编译与精度参数，沿用所加载 checkpoint 的设置。

<a id="guided-2-机器人电脑c3"></a>

### 2. 机器人电脑（C3）

先按 [SSH 连接](deployment.md#connection)建立隧道（同机可跳过）。在客户端的新终端定义本页变量，然后启动。`MODEL_ROOT` 是服务器路径，`CAMERAS` 中的设备属于机器人电脑；相机名称、任务文本、模型子目录与 checkpoint 都要按实际训练结果核对。

```bash
SERVER_ADDRESS='127.0.0.1:8080'
TASK='Place the block on the shape-matching board.'

# 服务器上的模型基础目录；具体模型和 checkpoint 在执行命令中填写。
MODEL_ROOT='/home/yzh/具身智能/微调模型/Lerobot'

# DAgger 数据集命名空间；每轮采集的具体名称在执行命令中填写。
DAGGER_DATASET_NAMESPACE='block'

CAMERAS='{
  "top": {
    "type": "opencv",
    "index_or_path": "/dev/video_top",
    "width": 640,
    "height": 480,
    "fps": 30,
    "rotation": 0
  },
  "wrist": {
    "type": "opencv",
    "index_or_path": "/dev/video_wrist",
    "width": 640,
    "height": 480,
    "fps": 30,
    "rotation": 180
  }
}'
```

```bash
env \
  -u http_proxy \
  -u https_proxy \
  -u HTTP_PROXY \
  -u HTTPS_PROXY \
  -u all_proxy \
  -u ALL_PROXY \
  -u grpc_proxy \
  -u GRPC_PROXY \
uv run --no-sync python -m lerobot.async_inference.client.robot_client_dagger \
  --server_address="$SERVER_ADDRESS" \
  --robot.type=piper_follower \
  --intervention.type=piper \
  --robot.cameras="$CAMERAS" \
  --policy_type=pi05 \
  --pretrained_name_or_path="${MODEL_ROOT}/pi0.5_shapeMatching_b32_s20000_dagger_b32_s20000/checkpoints/005000/pretrained_model" \
  --policy_device=cuda \
  --actions_per_chunk=50 \
  --chunk_size_threshold=0.5 \
  --fps=30 \
  --interpolation_multiplier=2 \
  --adaptive_rtt_trigger=true \
  --rtt_trigger_margin_steps=5 \
  --robot.teleop_gripper_alpha=1.0 \
  --robot.teleop_joint_alpha=0.25 \
  --reset_to_initial_position=true \
  --reset_duration_s=3.0 \
  --reset_fps=50 \
  --rtc_mode=guided \
  --resize_images_on_client=true \
  --continuous_observation=true \
  --observation_max_age_s=0.1 \
  --startup_calibration_runs=3 \
  --startup_calibration_timeout_s=1800 \
  --latency_history_ttl_s=300 \
  --observation_capture_fps=30 \
  --debug_rtc_diagnostics=false \
  --log_rtc_timing=false \
  --debug_visualize_queue_size=false \
  --suppress_can_debug_logs=true \
  --task="$TASK" \
  --dagger_dataset_repo_id="${DAGGER_DATASET_NAMESPACE}/dagger_0-10" \
  --dagger_dataset_resume=false \
  --dagger_dataset_push_to_hub=false \
  --dagger_num_episodes=10 \
  --dagger_input_device=keyboard
```

命令只对当前客户端进程清除代理。客户端保持前台运行，策略频率 30 Hz，插值命令目标频率 60 Hz。

本配方使用默认 `lerobot_float32` 图像上传；如需 OpenPI PIL 缩放/补边，显式添加 `--image_transport_mode=openpi_uint8` 并保留 `--resize_images_on_client=true`，两端同步代码后重启。详见[部署配置](deployment.md#configuration)。

采集目录默认位于 LeRobot 数据目录下、以 `dagger_dataset_repo_id` 命名；要指定机器人电脑上的路径，添加 `--dagger_dataset_root=/absolute/path/to/dataset`。新建用 `dagger_dataset_resume=false`，已有目录请换名称，或确认续录时显式指定原 root、repo_id 并设为 true。当前命令关闭上传。本次成功保存 10 个纠正 episode 后退出；[按键与采集规则](#start-操作流程)见流程目录。

客户端的阶段提示、灯色和闪烁含义见[指示灯说明](tools.md#light)，不由服务端驱动灯。

</details>

<a id="trained"></a>

## 远程 trained：双端完整命令

<details>
<summary>展开远程 trained：双端完整命令</summary>

所有命令从对应机器的仓库根目录执行。顺序为 GPU 服务器 → 机器人电脑建立 SSH 隧道 → 机器人客户端。服务端与客户端使用同一代码版本和 RTC 模式，同一端口只启动一个服务。

<a id="trained-1-gpu-服务器s4"></a>

### 1. GPU 服务器（S4）

本终端先定义地址与日志目录，再运行下方服务。常规推理取消会改变 CUDA 时序的调试环境变量。模型由客户端指定，服务端读取。

```bash
SERVER_HOST='127.0.0.1'
SERVER_PORT=8080
FAULT_LOG_DIR='/home/yzh/具身智能/DEBUG日志/'

mkdir -p "$FAULT_LOG_DIR"
export PYTHONFAULTHANDLER=1
unset CUDA_LAUNCH_BLOCKING TORCH_SHOW_CPP_STACKTRACES
```

```bash
CUDA_VISIBLE_DEVICES=2 uv run --no-sync python -m lerobot.async_inference.server.policy_server_dagger \
  --host="$SERVER_HOST" \
  --port="$SERVER_PORT" \
  --fps=30 \
  --inference_latency=0 \
  --rtc.mode=trained \
  --trained.delay_steps=25 \
  --reuse_last_policy=true \
  --pi05_inference.warmup_timeout_s=1800 \
  --debug_rtc_diagnostics=false \
  --debug_cuda_sync=false \
  --rtc.debug=false \
  --fault_log_path="$FAULT_LOG_DIR/dagger_trained_crash.log"
```

本配方保留 `reuse_last_policy=true`。每轮训练若覆盖同一路径，应改成 `--reuse_last_policy=false` 后重启，以免重连继续使用旧权重；DAgger 代码默认值就是 false。同一连接内暂停、接管不会因此重复加载。

本配方未显式覆盖编译与精度参数，沿用所加载 checkpoint 的设置。

<a id="trained-2-机器人电脑c4"></a>

### 2. 机器人电脑（C4）

先按 [SSH 连接](deployment.md#connection)建立隧道（同机可跳过）。在客户端的新终端定义本页变量，然后启动。`MODEL_ROOT` 是服务器路径，`CAMERAS` 中的设备属于机器人电脑；相机名称、任务文本、模型子目录与 checkpoint 都要按实际训练结果核对。

```bash
SERVER_ADDRESS='127.0.0.1:8080'
TASK='Place the block on the shape-matching board.'

# 服务器上的模型基础目录；具体模型和 checkpoint 在执行命令中填写。
MODEL_ROOT='/home/yzh/具身智能/微调模型/Lerobot'

# DAgger 数据集命名空间；每轮采集的具体名称在执行命令中填写。
DAGGER_DATASET_NAMESPACE='block'

CAMERAS='{
  "top": {
    "type": "opencv",
    "index_or_path": "/dev/video_top",
    "width": 640,
    "height": 480,
    "fps": 30,
    "rotation": 0
  },
  "wrist": {
    "type": "opencv",
    "index_or_path": "/dev/video_wrist",
    "width": 640,
    "height": 480,
    "fps": 30,
    "rotation": 180
  }
}'
```

```bash
env \
  -u http_proxy \
  -u https_proxy \
  -u HTTP_PROXY \
  -u HTTPS_PROXY \
  -u all_proxy \
  -u ALL_PROXY \
  -u grpc_proxy \
  -u GRPC_PROXY \
uv run --no-sync python -m lerobot.async_inference.client.robot_client_dagger \
  --server_address="$SERVER_ADDRESS" \
  --robot.type=piper_follower \
  --intervention.type=piper \
  --robot.cameras="$CAMERAS" \
  --policy_type=pi05 \
  --pretrained_name_or_path="${MODEL_ROOT}/pi0.5_shapeMatching_b32_s20000_trainedRTC_delay25/checkpoints/020000/pretrained_model" \
  --policy_device=cuda \
  --actions_per_chunk=50 \
  --fps=30 \
  --interpolation_multiplier=2 \
  --robot.teleop_gripper_alpha=1.0 \
  --robot.teleop_joint_alpha=1.0 \
  --reset_to_initial_position=true \
  --reset_duration_s=3.0 \
  --reset_fps=50 \
  --rtc_mode=trained \
  --trained.queue_threshold=25 \
  --trained.replan_on_result=true \
  --resize_images_on_client=true \
  --continuous_observation=true \
  --observation_max_age_s=0.1 \
  --startup_calibration_runs=3 \
  --startup_calibration_timeout_s=1800 \
  --latency_history_ttl_s=300 \
  --observation_capture_fps=30 \
  --debug_rtc_diagnostics=false \
  --log_rtc_timing=false \
  --debug_visualize_queue_size=false \
  --suppress_can_debug_logs=true \
  --task="$TASK" \
  --dagger_dataset_repo_id="${DAGGER_DATASET_NAMESPACE}/dagger_trained_0-10" \
  --dagger_dataset_resume=false \
  --dagger_dataset_push_to_hub=false \
  --dagger_num_episodes=10 \
  --dagger_input_device=keyboard
```

命令只对当前客户端进程清除代理。客户端保持前台运行，策略频率 30 Hz，插值命令目标频率 60 Hz。

本配方使用默认 `lerobot_float32` 图像上传；如需 OpenPI PIL 缩放/补边，显式添加 `--image_transport_mode=openpi_uint8` 并保留 `--resize_images_on_client=true`，两端同步代码后重启。详见[部署配置](deployment.md#configuration)。

采集目录默认位于 LeRobot 数据目录下、以 `dagger_dataset_repo_id` 命名；要指定机器人电脑上的路径，添加 `--dagger_dataset_root=/absolute/path/to/dataset`。新建用 `dagger_dataset_resume=false`，已有目录请换名称，或确认续录时显式指定原 root、repo_id 并设为 true。当前命令关闭上传。本次成功保存 10 个纠正 episode 后退出；[按键与采集规则](#start-操作流程)见流程目录。

<a id="trained-trained-参数配套"></a>

### trained 参数配套

| 参数 | 本手册取值 | 要求 |
| --- | --- | --- |
| 训练 `policy.rtc_training_max_delay` | `25` | 模型必须实际在此设置下训练并保存 |
| 服务端 `trained.delay_steps` | `25` | 大于 0，且不超过训练最大前缀长度 |
| 客户端 `actions_per_chunk` | `50` | 至少是服务端 delay 的 2 倍，且不超过模型 chunk size |
| 客户端 `trained.queue_threshold` | `25` | 不小于服务端 delay，且小于动作块长度 |
| 客户端 `trained.replan_on_result` | `true` | 接纳结果后允许尽快发起下一次请求 |

trained 调度不使用 guided 的 `chunk_size_threshold`、`adaptive_rtt_trigger`、`rtt_trigger_margin_steps`。请加载真正训练过动作前缀条件的 checkpoint；[训练命令](training.md#train-trained-rtc)。

客户端的阶段提示、灯色和闪烁含义见[指示灯说明](tools.md#light)，不由服务端驱动灯。

</details>

<a id="local"></a>

## 单机本地 DAgger

<details>
<summary>展开单机本地 DAgger</summary>

所有命令从仓库根目录运行。下方 extra 与本地部署一致；按训练相机配置添加 `--robot.cameras`，默认硬件使用 `can_follower` 与三相机 `/dev/video_top`、`/dev/video_wrist`、`/dev/video_down`。本页没有远端服务和 SSH 步骤。

DAgger 使用同一个进程内推理核心：模型始终由一个推理线程持有，接管和复位会撤销旧动作代际，
接管期间返回的推理结果不会下发。采集和状态机位于本地包。Piper 的 CAN 桥、位置示教器和双 Panda 的交接逻辑由两种部署共用。
自主阶段主从两臂接收相同的平滑后控制命令；人工阶段关闭计算机动作流，由物理主臂的 CAN
控制帧直接驱动从臂，不经过 GPU 或 Python 动作插值。SocketCAN 的本机回环帧不会进入接管桥。

先执行 `uv sync --locked --inexact --extra pi --extra piper --extra dataset`，为本地推理和 DAgger 数据写入补齐依赖。

```bash
uv run --no-sync python -m lerobot.async_inference_local.scripts.dagger \
  --config_path=src/lerobot/async_inference_local/config/piper_pi05.json \
  --pretrained_name_or_path=/absolute/path/to/pretrained_model \
  --task="pick up the object" \
  --hardware.master_can_name=can_master \
  --hardware.follower_can_name=can_follower \
  --dataset.repo_id=your_name/local_dagger_corrections \
  --dataset.root=/absolute/path/to/new_corrections_dataset \
  --dataset.use_videos=true \
  --num_episodes=50 \
  --input_device=keyboard
```

默认接管为 `piper`，现有 `--hardware.*` 参数继续选择主从 CAN。使用位置示教器可指定 `--intervention.type=teleoperator`、`--intervention.teleop.type` 和各动作维度的 `--intervention.alignment_tolerance`。机械臂类型和示教器类型必须配对。例如在安装 XTrainer 对应驱动后，可直接读取只包含 robot 和 intervention 的接管配置。

```bash
uv run --no-sync python -m lerobot.async_inference_local.scripts.dagger \
  --config_path=src/lerobot/async_inference/client/interventions/xtrainer/manual.json \
  --pretrained_name_or_path=/absolute/path/to/xtrainer_pi05 --task="pick up the object" \
  --dataset.repo_id=your_name/xtrainer_corrections --dataset.root=/data/xtrainer_corrections \
  --input_device=prompt
```

`mujoco_panda_pair` 使用两台仿真 Panda 的实际位置完成交接。接管期间的软件示教会把新示教目标发送给从臂，采集线程独立记录已经下发的专家目标。Piper 的物理接管继续使用独立 CAN 桥。

checkpoint、相机名称/分辨率和 `fps` 的要求与[本地部署](deployment.md#local)相同。
`hardware.follower_can_name` 必须为现有 Piper 驱动固定使用的 `can_follower`；
主臂另接 `can_master`。默认要求主从固件版本相同且至少为 `1.8.9`，并确认主臂已使能。
连接时沿用驱动校准；主臂在自主阶段也会随从臂运动。

默认键盘流程如下，每次右键只执行一步：

| 当前状态 | 右键 | 左键 |
| --- | --- | --- |
| READY | 开始新的自主 rollout | 复位 |
| 自主运行 | 暂停，撤销旧推理及动作并对齐双臂 | 拒绝；先按右键暂停 |
| 暂停 | 校验主臂物理控制量与从臂姿态，再开始人工纠正 | 丢弃未保存片段并复位 |
| 人工纠正 | 停采、关闭接管桥、保存当前片段，再复位 | 丢弃当前片段并复位 |
| 采集/复位故障 | 拒绝继续采集，等待复位 | 尝试恢复并复位 |

复位完成后回到 READY，布置好下一次任务场景，再按右键开始。暂停后不能直接恢复旧 rollout。
主臂接管对齐未通过时保持暂停，可重新对齐后重试；记录或复位失败后必须先成功复位。
物理 CAN 接管桥故障时停止转发、停采并丢弃当前片段，主臂保持人工 leader 模式；
不会自动切回从臂模式并拉回从臂位置。按左键或 `/reset` 后才执行恢复和复位。
复位时先保留当前夹爪开度返回机械臂姿态，确认主从两臂的**新鲜物理反馈**稳定到位，
再打开夹爪；不会用 SDK 的旧缓存作为到位依据。

保存和复位期间重复按键会被丢弃，不会在完成后补执行。Esc 独立于普通操作队列请求退出；
保存视频时也能关闭接管桥、停止硬件，随后等待文件保存完成。Esc 是正常软件退出，
沿用受控回位流程；终止性推理/控制故障会对两臂保持电子停止，不启动新回位动作。
模型编译/启动阶段可以用 Ctrl+C 退出。

输入方式：

- `--input_device=prompt`：支持 `/start [task]`、`/pause`、`/correct`（开始/结束纠正）、
  `/reset`、`/task TEXT`、`/status`、`/stop`。换任务仅在 READY 允许；保存/复位期间
  `/status` 和 `/stop` 仍可使用。输入 EOF 也会退出。
- `--input_device=pedal`：使用通用踏板监听器，默认路径
  `/dev/input/by-id/usb-PCsensor_FootSwitch-event-kbd`，`KEY_A` 前进、`KEY_B` 丢弃并复位；
  用 `--pedal_device_path`、`--pedal_advance`、`--pedal_reset` 覆盖。需要 evdev 和设备读取权限。
  同时启用键盘 Esc 退出；没有可用键盘时用 Ctrl+C。
- 键盘映射由 `--advance_key`、`--reset_key`、`--stop_key` 配置。
  `--status_indicator.backend=none` 可关闭可选状态灯；本地阶段对应的颜色与闪烁见[指示灯说明](tools.md#light)。

数据语义与远端 DAgger 一致：仅人工纠正区间写入数据，一次纠正对应一个 episode；
观测取从臂，`action` 为主臂原始绝对控制命令，`intervention=[true]`。
自主动作、暂停、对齐、复位过程不写入。图像保留原始硬件特征名和像素；策略侧的
`rename_map`、resize、归一化和相对动作处理不会作用到采集标签上。
任务文本在纠正开始时固定，不能在窗口中途改写。

数据集参数：

- `dataset.repo_id` 不设置时不写数据，可验证接管流程；实际采集必须设置它。
  `dataset.root` 是新建数据集目录；追加已有数据需同时指定原 `repo_id`、`root` 和
  `--dataset.resume=true`。续录检查帧率、特征、形状、名称顺序和图片/视频类型。
- `dataset.fps=0` 默认继承策略 `fps`，也可显式指定正整数；采集 fps 要符合后续训练时基。
  `num_episodes` 只计算**本次进程成功保存的纠正片段数**，0 表示不限。
  达到目标后正常退出，不再额外执行一次双臂复位。
- 默认退出时丢弃尚未结束的纠正片段；`--save_partial_on_stop=true` 可在正常退出时保存。
  采集或保存失败的片段不会在退出时重试提交。
- 默认 `dataset.push_to_hub=false`，数据保存在本地；需要上传时显式开启该参数。
- `dataset.image_writer_processes` 必须为 0，因为本进程持有 CUDA 上下文和 CAN 读取线程。
  图像写入使用线程（`dataset.image_writer_threads_per_camera=4`），视频按相机依次编码，
  避免对当前 GPU/硬件进程执行 `fork`。编码期间不持有电机或采集锁。

`autostart=true` 会在模型预热和采集器就绪后自动开始第一次 rollout。
DAgger 中可选的 `duration_s` 限制从就绪开始的整个采集会话时长；默认不限时。
`/status` 包含当前阶段、保存状态、当前片段帧数、本次已保存数量及故障信息。
GPU 实际速度、USB/CAN 时序与任务成功率仍需在目标 4090 和双 Piper 上验证。

切换 trained RTC 时，使用实际训练过前缀条件的 checkpoint，将 `--rtc.mode=guided` 换成 `--rtc.mode=trained`，并按模型上限添加 `--trained_delay_steps=25`。本页动作块为 50，要求训练上限至少 25；完整条件见[本地部署](deployment.md#local-切换-trained-rtc-和检查输入)。

</details>

<a id="problems"></a>

## 接管、CAN、记录与训练衔接排错

<details>
<summary>展开接管、CAN、记录与训练衔接排错</summary>

这里集中现象与代码定位。共用请求/复位问题见 [部署排错](deployment.md#problems)，合并和数据工具问题见 [工具排错](tools.md#problems)，采样和归一化问题见 [训练排错](training.md#problems)。

<a id="problems-14-调试与代码阅读路线"></a>

<a id="problems-调试与代码阅读路线"></a>

### 调试与代码阅读路线

| 现象 | 对应函数 / 状态 |
| --- | --- |
| 右键不启动 | `start_rollout()`：必须 READY、非 FAULT、无保存/复位/停止信号 |
| 右键“丢了” | `submit_operator_event()` 的 busy 拒绝，或 `_handle_operator_event()` 的 generation/状态失配 |
| 暂停后旧动作仍返回 | 返回允许发生，检查 `pause_autonomy()` 的 generation 失效和结果接纳阶段检查 |
| 接管夹爪不对齐 | `enter_correction()`、`wait_for_master_alignment()`，区分可恢复拒绝与恢复失败 |
| 人在动主臂但从臂不跟 | CAN 桥 enabled/health、物理 `is_rx`、控制帧过滤及当前 `PiperControlMode` |
| 纠正动作有了但没数据 | `dagger_dataset_repo_id`、recorder active、`last_error`、窗口是否实际保存 |
| 模型似乎没学到纠正 | 合并标记、干预比例、实际训练步数、保存统计量、加载的 checkpoint 会话 |
| trained 连续拒绝 | `rtc_trained.py` 的预算和实际消耗，不调 guided 自适应参数 |
| 保存时很久没反应 | 视频编码/数据 finalize；先区分硬件是否已停，不等于 GPU 推理卡住 |
| 复位失败后无法开始 | `read_reset_feedback()` 双臂物理反馈、reset 容差和 settle 条件 |

<a id="problems-合并前先处理数据完整性"></a>

### 合并前先处理数据完整性

合并会先检查所有源数据的完整性，再创建输出目录。遇到 `Parquet has ... rows but metadata declares ... frames` 或 `interrupted episode save`，先定位异常源数据；调整采样比例或补 `intervention` 不能修复索引。原示范与纠正数据的其他特征、FPS 和机器人类型仍须兼容。

确认每次人工窗口实际保存后，再检查合并后的 `intervention` 标记、训练有效起点数、实际训练配置与部署加载的 checkpoint。只有 `dagger_dataset_repo_id` 已设置且记录器成功保存，接管动作才会成为训练数据。

</details>
