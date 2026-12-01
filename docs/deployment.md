# 模型部署与评估

[返回手册首页](README.md)

先选远程 GPU 或单机本地运行。远程默认从现有 JSON 开始，需要逐项调整时再展开对应 RTC 模式的完整命令。

[准备环境设备](setup.md) → 远程先建立 SSH 隧道 → 启动服务端和客户端 → 按相同条件评估 checkpoint。

本页章节：[现有 JSON 快速启动与运行操作](#start) · [远程连接、SSH 隧道与迁移](#connection) · [远程 guided：双端完整命令](#guided) · [远程 trained：双端完整命令](#trained) · [单机本地运行](#local) · [JSON 覆盖、GPU、图像与精度配置](#configuration) · [比较 checkpoint 的真机任务表现](#evaluation) · [连接、动作队列、复位与 CUDA 排错](#problems)。

按需展开章节；命令中的路径、设备和模型名称均需按实际情况核对。

<a id="start"></a>

## 现有 JSON 快速启动与运行操作

首次准备依赖：服务端执行 `uv sync --locked --inexact --extra pi05-server`；机器人电脑执行 `uv sync --locked --inexact --extra piper-client`；同机运行时同时选择这两个 extra。下方 `uv run --no-sync` 只运行已准备好的 `.venv`。

普通远端 / 本地 deployment 当前没有驱动 USB 状态灯。数采和 DAgger / RECAP 的灯态范围见[指示灯说明](tools.md#light)。

<a id="start-快速启动现有-guided-json"></a>

### 快速启动：现有 guided JSON

先完成[环境与设备准备](setup.md#install)，两端均在仓库根目录运行。使用前编辑以下 JSON，直接填实际值；JSON 不会展开 shell 变量。

| 配置 | 需要核对 |
| --- | --- |
| [服务端 JSON](../src/lerobot/async_inference/config/policy_server_deployment.json) | `host`、`port`、`cuda_visible_devices`、`fault_log_path` |
| [客户端 JSON](../src/lerobot/async_inference/config/robot_client_deployment.json) | `server_address`、`pretrained_name_or_path`、`robot.cameras`、`task` |

模型路径由服务器读取，相机设备路径属于机器人电脑。服务器 `rtc.mode` 与客户端 `rtc_mode` 必须一致。

**1. 在 GPU 服务器启动：**

```bash
uv run --no-sync python -m lerobot.async_inference.server.policy_server_deployment \
  --config_path=src/lerobot/async_inference/config/policy_server_deployment.json
```

**2. 在机器人电脑建立 [SSH 隧道](#connection-ssh-隧道)，然后启动客户端：**

```bash
uv run --no-sync python -m lerobot.async_inference.client.robot_client_deployment \
  --config_path=src/lerobot/async_inference/config/robot_client_deployment.json
```

当前 JSON 使用 GPU 6、guided RTC、客户端 `lerobot_float32` 图像上传、服务端 `lerobot` 精度档位及显式编译；客户端 `chunk_size_threshold=0.5`、关节和夹爪平滑系数均为 `1`。[完整 guided CLI 配方](#guided)使用 GPU 7 和 `openpi` 精度档位。两种入口分别保存自己的参数，不要把它们视为完全相同的一套配置。CLI 额外参数可以覆盖 JSON，详见[配置说明](#configuration)。

<a id="start-启动后的操作"></a>

### 启动后的操作

| 输入 | 作用 |
| --- | --- |
| `/start` | 使用配置任务开始运行 |
| `/task 新任务描述` | 修改任务描述 |
| `/reset` | 停止当前轮次、清空动作并按配置复位 |
| `/status` | 查看状态 |
| `/stop` | 断开并退出远端客户端 |

本地入口支持 `/stop` 和 `/quit`。使用 trained RTC 前先执行[对应训练](training.md#train-trained-rtc)，并核对训练上限、固定前缀预算和动作块长度。

<a id="connection"></a>

## 远程连接、SSH 隧道与迁移

<details>
<summary>展开远程连接、SSH 隧道与迁移</summary>

所有命令从对应机器的仓库根目录执行。先启动服务器，再在机器人电脑建立隧道，最后启动客户端。远端示例监听 `127.0.0.1:8080`，客户端经本地 `127.0.0.1:8080` 连接。

<a id="connection-ssh-隧道"></a>

### SSH 隧道

**SSH 隧道——跨机器连接时执行一次：**

```bash
env -u LD_LIBRARY_PATH ssh \
  -4 -fN \
  -o ExitOnForwardFailure=yes \
  -J jumper@cps.cslcqu.cn:6666 \
  -L 127.0.0.1:8080:127.0.0.1:8080 \
  -p 1143 \
  yzh@192.168.1.50
```

已建立隧道时不必重复执行。同机运行服务端和客户端时可以跳过。这里仅对 SSH 进程取消 `LD_LIBRARY_PATH`，当前终端的 Python 动态库设置继续保留。

跳板机、端口、用户名和目标主机是现有环境示例；迁移到其他机器时修改对应字段。SSH 的转发端口应与服务端 `port` 和客户端 `server_address` 一致。

<a id="connection-迁移服务端"></a>

### 迁移服务端

两台机器需先具备相同版本的 LeRobot 基础代码和各自所需依赖。这里划分的是 `async_inference` 子包，并非独立安装包；`policies/`、`processor/`、`transport/`、`utils/` 等目录仍来自 LeRobot。

升级旧部署时须一并更新 `src/lerobot/policies/rtc/` 和 `src/lerobot/policies/common/vla_utils.py`。本地与远端从这些文件加载 RTC 引导、延迟估计和 OpenPI 图像缩放。使用接管、RECAP 采集或 RLT 时也需同步对应的 `robots/intervention/`、`datasets/recap/`、`common/metadata_recap.py` 或 `rl/rlt/`。

首次迁移应携带完整仓库，包括 `pyproject.toml`、`uv.lock` 和 `.python-version`，然后在目标机器运行对应的 `uv sync --locked --extra ...`。不要搬运旧机器的 `.venv`。下面的增量复制仅适用于目标机器已有配套基础代码和环境的情况；依赖配置有变化时也需同步上述文件。

在仓库根目录运行下列命令，将主机名和目标仓库路径替换为实际值：

```bash
rsync -av --exclude='__pycache__/' \
  src/lerobot/async_inference/__init__.py \
  src/lerobot/async_inference/shared \
  src/lerobot/async_inference/server \
  user@server:/path/to/lerobot/src/lerobot/async_inference/
```

迁移客户端时，同样携带 `__init__.py` 和 `shared/`，将 `server/` 换为完整的 `client/`。机器人端运行入口、采集参数和内部实现的位置见[客户端导航](../src/lerobot/async_inference/client/README.md)。

使用上述 JSON 启动方式时，也需将 `config/` 中对应的配置文件复制到目标机器的 `src/lerobot/async_inference/config/`。

**此次目录调整需要两端同步更新并重启。** 通信字段和协议版本没有变化，但 pickle 会记录对象的完整 Python 模块路径；通信类型现在位于 `lerobot.async_inference.shared.*`。旧平铺目录进程与新目录进程不能混用。外部启动脚本、服务配置中的模块路径也应更新为上表路径。

<a id="connection-旧-rtc-命令迁移"></a>

### 旧 RTC 命令迁移

旧 RTC 迭代链的八个实现文件及六个专用测试文件已删除。当前 deployment / dagger / recap 不依赖它们；公共协议和仍适用的传输测试继续保留，并通过当前 deployment 入口验证。

| 旧入口 | 当前入口 |
| --- | --- |
| `policy_server_rtc`、`policy_server_rtc_resettable` | `server.policy_server_deployment` |
| `robot_client_rtc` 及 interpolated / filtered / resettable 变体 | `client.robot_client_deployment` |
| `policy_server_rtc_resettable_dagger` | `server.policy_server_dagger` |
| `robot_client_rtc_interpolated_filtered_resettable_dagger` | `client.robot_client_dagger` |

表中的模块路径均位于 `lerobot.async_inference.` 下。两端应成对切换；旧配置中的 `observation_similarity_atol`、`cooldown_margin_steps`、`aggregate_fn_name`（客户端）和 `obs_queue_timeout`（服务端）不适用于当前 deployment 入口，应移除。[部署流程](#start) 中的命令已同步迁移，其他外部脚本请按当前入口的 `--help` 检查参数。

</details>

<a id="guided"></a>

## 远程 guided：双端完整命令

<details>
<summary>展开远程 guided：双端完整命令</summary>

所有命令从对应机器的仓库根目录执行。顺序为 GPU 服务器 → 机器人电脑建立 SSH 隧道 → 机器人客户端。服务端与客户端使用同一代码版本和 RTC 模式，同一端口只启动一个服务。

<a id="guided-1-gpu-服务器s1"></a>

### 1. GPU 服务器（S1）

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
CUDA_VISIBLE_DEVICES=7 uv run --no-sync python -m lerobot.async_inference.server.policy_server_deployment \
  --host="$SERVER_HOST" \
  --port="$SERVER_PORT" \
  --fps=30 \
  --inference_latency=0 \
  --rtc.mode=guided \
  --rtc.execution_horizon=20 \
  --rtc.max_guidance_weight=10 \
  --rtc.prefix_attention_schedule=LINEAR \
  --reuse_last_policy=true \
  --pi05_inference.compile_mode=max-autotune \
  --pi05_inference.profile=openpi \
  --pi05_inference.warmup_timeout_s=1800 \
  --pi05_inference.compile_model=true \
  --debug_rtc_diagnostics=false \
  --debug_cuda_sync=false \
  --rtc.debug=false \
  --fault_log_path="$FAULT_LOG_DIR/deployment_guided_crash.log"
```

本完整 CLI 配方显式使用 `pi05_inference.profile=openpi` 和编译；[JSON 快速启动](#start)当前为 `lerobot` profile、GPU 6，两者不是同一份配置。当前 JSON 还使用 `chunk_size_threshold=0.5`、两项 alpha 为 `1`、`lerobot_float32`；下方 CLI 保留独立的实验参数，不是 JSON 的等价展开。

<a id="guided-2-机器人电脑c1"></a>

### 2. 机器人电脑（C1）

先按 [SSH 连接](#connection)建立隧道（同机可跳过）。在客户端的新终端定义本页变量，然后启动。`MODEL_ROOT` 是服务器路径，`CAMERAS` 中的设备属于机器人电脑；相机名称、任务文本、模型子目录与 checkpoint 都要按实际训练结果核对。

```bash
SERVER_ADDRESS='127.0.0.1:8080'
TASK='Place the block on the shape-matching board.'

# 服务器上的模型基础目录；具体模型和 checkpoint 在执行命令中填写。
MODEL_ROOT='/home/yzh/具身智能/微调模型/Lerobot'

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
uv run --no-sync python -m lerobot.async_inference.client.robot_client_deployment \
  --server_address="$SERVER_ADDRESS" \
  --robot.type=piper_follower \
  --robot.cameras="$CAMERAS" \
  --policy_type=pi05 \
  --pretrained_name_or_path="${MODEL_ROOT}/pi0.5_shapeMatching_b32_s20000/checkpoints/020000/pretrained_model" \
  --policy_device=cuda \
  --actions_per_chunk=50 \
  --chunk_size_threshold=1.0 \
  --fps=30 \
  --interpolation_multiplier=2 \
  --adaptive_rtt_trigger=true \
  --rtt_trigger_margin_steps=5 \
  --robot.teleop_gripper_alpha=0.25 \
  --robot.teleop_joint_alpha=0.25 \
  --reset_to_initial_position=true \
  --reset_duration_s=3.0 \
  --reset_fps=50 \
  --rtc_mode=guided \
  --resize_images_on_client=true \
  --image_transport_mode=openpi_uint8 \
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
  --task="$TASK"
```

命令只对当前客户端进程清除代理。客户端保持前台运行，策略频率 30 Hz，插值命令目标频率 60 Hz。

本配方使用 `openpi_uint8` 图像上传；其他配方默认 `lerobot_float32`。两种模式像素值不完全相同，选择规则见[配置说明](#configuration)。

启动后使用 `/start` 开始，`/task 新任务` 改任务，`/reset` 停止当前轮次并复位，`/status` 查看状态，`/stop` 退出。

</details>

<a id="trained"></a>

## 远程 trained：双端完整命令

<details>
<summary>展开远程 trained：双端完整命令</summary>

所有命令从对应机器的仓库根目录执行。顺序为 GPU 服务器 → 机器人电脑建立 SSH 隧道 → 机器人客户端。服务端与客户端使用同一代码版本和 RTC 模式，同一端口只启动一个服务。

<a id="trained-1-gpu-服务器s2"></a>

### 1. GPU 服务器（S2）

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
CUDA_VISIBLE_DEVICES=7 uv run --no-sync python -m lerobot.async_inference.server.policy_server_deployment \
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
  --fault_log_path="$FAULT_LOG_DIR/deployment_trained_crash.log"
```

本配方未显式覆盖编译与精度参数，沿用所加载 checkpoint 的设置。

<a id="trained-2-机器人电脑c2"></a>

### 2. 机器人电脑（C2）

先按 [SSH 连接](#connection)建立隧道（同机可跳过）。在客户端的新终端定义本页变量，然后启动。`MODEL_ROOT` 是服务器路径，`CAMERAS` 中的设备属于机器人电脑；相机名称、任务文本、模型子目录与 checkpoint 都要按实际训练结果核对。

```bash
SERVER_ADDRESS='127.0.0.1:8080'
TASK='Place the block on the shape-matching board.'

# 服务器上的模型基础目录；具体模型和 checkpoint 在执行命令中填写。
MODEL_ROOT='/home/yzh/具身智能/微调模型/Lerobot'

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
uv run --no-sync python -m lerobot.async_inference.client.robot_client_deployment \
  --server_address="$SERVER_ADDRESS" \
  --robot.type=piper_follower \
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
  --task="$TASK"
```

命令只对当前客户端进程清除代理。客户端保持前台运行，策略频率 30 Hz，插值命令目标频率 60 Hz。

本配方使用默认 `lerobot_float32` 图像上传；如需 OpenPI PIL 缩放/补边，显式添加 `--image_transport_mode=openpi_uint8` 并保留 `--resize_images_on_client=true`，两端同步代码后重启。详见[部署配置](#configuration)。

启动后使用 `/start` 开始，`/task 新任务` 改任务，`/reset` 停止当前轮次并复位，`/status` 查看状态，`/stop` 退出。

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

</details>

<a id="local"></a>

## 单机本地运行

<details>
<summary>展开单机本地运行</summary>

适用于 GPU、机械臂和相机在同一机器的 PI05 部署。以下命令从仓库根目录运行。RECAP 条件策略通过独立的 `lerobot.async_inference_local.scripts.deploy_recap` 入口加载。单机采集和在线学习分别见 [DAgger 人工纠正](dagger.md#local)、[RECAP 整轮记录](advanced/recap.md#local-collection) 和 [RLT 执行与学习](advanced/rlt.md#local-rlt)。

<a id="local-启动"></a>

### 启动

在目标设备使用主仓库的完整当前代码、`pyproject.toml`、`uv.lock` 和 checkpoint。
如果当前实现包含未提交文件，仅复制 Git 提交不能完整迁移。
Piper 和 OpenCV 相机使用 `uv sync --locked --inexact --extra pi --extra piper`。准备好 checkpoint 后，可以用一个本地配置启动原远端双相机配方。[环境准备](setup.md#install)

```bash
uv run --no-sync python -m lerobot.async_inference_local \
  --config_path=src/lerobot/async_inference_local/config/piper_pi05.json \
  --pretrained_name_or_path=/absolute/path/to/pretrained_model
```

这个配方使用 top 0°、wrist 180°、30 Hz 策略、60 Hz 控制，以及远端 JSON 对应的 LeRobot 精度和图像预处理。把模型路径换成本机路径，核对相机和任务描述。出现 ready 后输入 `/start`。[本地配置](../src/lerobot/async_inference_local/config/piper_pi05.json)

使用本地 OpenPI 精度与图像预处理时，也可以显式指定参数。

```bash
uv run --no-sync python -m lerobot.async_inference_local \
  --robot.type=piper_follower \
  --pretrained_name_or_path=/absolute/path/to/pretrained_model \
  --task="pick up the object" \
  --inference.device=cuda:0 \
  --inference.precision_profile=openpi \
  --inference.compile_model=true \
  --inference.compile_mode=max-autotune \
  --inference.image_mode=openpi_uint8 \
  --rtc.mode=guided \
  --rtc.execution_horizon=20 \
  --actions_per_chunk=50 \
  --fps=30 \
  --interpolation_multiplier=2
```

替换 checkpoint 路径和任务描述，并按 checkpoint 的相机名称、图像设置及动作时基配置。
`empty_cameras` 声明的占位图像交由 PI05 补零，其余图像特征必须匹配真实相机。
相机参数仍通过 `--robot.cameras` 配置；`--rename_map` 可以映射观测图像特征名。
现有 Piper 驱动使用 `can_follower`，默认相机设备是 `/dev/video_top`、
`/dev/video_wrist`、`/dev/video_down`，默认旋转分别为 90°、0°、0°。这与远端双相机配方不同；不要直接沿用错误的相机集合或旋转，应通过 `--robot.cameras` 显式匹配训练数据。

启动时加载模型并在实际推理线程预热 ordinary/RTC 两种调用形态，预热结果不会进入动作计划。
首次编译可能较慢，`--startup_timeout_s` 默认 1800 秒；编译开启时要求至少两次预热。
仅保留每种形态首轮之后的预热时延用于初始延迟估计。
默认等待 `/start`；可使用 `--autostart=true --duration_s=60` 自动运行指定时长。

连接及正常退出沿用现有 Piper 驱动：连接可能执行校准，正常退出会回安全位并失能。
`autostart=false` 只阻止策略自主动作，不改变驱动连接行为。
故障退出不会调用会触发回位的 Piper `disconnect()`，而是发送 SDK 电子停止并关闭相机，
不自动解除电子停止；之后需要操作者处理机械臂状态。
硬件线程退出后即执行硬件清理，不等待已取消的 GPU 调用；并发退出只执行一次断开操作。

离线运行需提前准备权重、处理器 JSON/统计文件和 tokenizer。
保存的 tokenizer 路径不可用时，可通过 `--inference.tokenizer_path=/absolute/path/to/tokenizer` 覆盖。
当前入口要求普通或已合并的 PI05 权重，不直接加载 PEFT adapter。

<a id="local-交互与生命周期"></a>

### 交互与生命周期

| 命令 | 行为 |
| --- | --- |
| `/start`、`/resume` | 从当前实测姿态和全新观测开始自主运行 |
| `/pause` | 撤销队列和未完成的推理结果，停止下发新的策略动作 |
| `/reset` | 撤销旧结果，持握回位、实测确认后再打开夹爪，验证完成后进入 ready |
| `/task 新任务` | 更换任务并撤销旧任务的计划，等待全新观测 |
| `/status` | 查看状态、剩余动作、故障及 P50/P95/P99 时延 |
| `/stop`、`/quit`、Ctrl-C | 撤销动作、停止线程并执行退出清理 |

暂停/重置会使旧的推理结果失效；线程与动作代际机制见[本地架构](development/inference.md#local)。
复位在独立的临时线程中执行，期间仍可用 `/status` 查看进度、`/quit` 取消并退出；
`/start`、`/pause`、`/reset` 和 `/task` 在复位结束前会被拒绝，不会排队后自动执行。
`/reset` 与远端 Deployment 使用相同的持握回位顺序：先以实测开度保持夹爪，
关节稳定到位后再张开夹爪。Piper 默认张开到 0.07 m；可用
`--reset_gripper_open_position` 调整，或用 `--reset_open_gripper=false` 恢复目标姿态中的夹爪位置。
关节容差默认 0.02 rad，夹爪张开后的容差默认 0.001 m；每阶段需稳定
`--reset_settle_s=0.1` 秒，超时由 `--reset_settle_timeout_s=5` 控制。
持握阶段只以关节到位决定何时释放，但所有反馈仍须有限、完整。
`--reset_to_initial_position=false` 且没有显式 `reset_pose` 时，保持当前关节姿态并完成相同的
稳定确认和夹爪释放流程；显式 `reset_pose` 优先，保存的目标不会被夹爪释放参数改写。
故障状态不允许继续 `/start`，需要退出后创建新的运行实例。

<a id="local-切换-trained-rtc-和检查输入"></a>

### 切换 trained RTC 和检查输入

上述命令是 guided。使用实际训练过前缀条件的 checkpoint 时，将 `--rtc.mode=guided` 换成 `--rtc.mode=trained`，并显式添加 `--trained_delay_steps=25`；该本地参数与远端 `trained.delay_steps` 名称不同。训练上限 `D`、固定前缀 `B`、动作块 `C` 必须满足 `0 < B <= D`、`2*B <= C <= chunk_size`。本页 `C=50`，因此 `B=25` 要求 `D>=25`。没有显式设置本地 delay 时使用 checkpoint 训练上限。

`inference.image_mode=openpi_uint8` 要求图像归一化为 identity；非 identity checkpoint 应用 `--inference.image_mode=lerobot_float32`。相机图像名称、相对动作配置、策略 fps 应与训练一致。模式细节见[本地推理架构](development/inference.md#local)。

默认有新观测且推理线程空闲就重规划。设置 `--refill_threshold_steps=25` 后，剩余动作降至 25 步才启动下一次推理。配合 `--continuous_observation=false` 时，推理线程在补充动作前直接读取传感器，随后快照仍待执行的动作。trained 模式的阈值至少要覆盖固定前缀预算。

使用 `/status` 检查 P50/P95/P99 推理与控制时延。动作预测时域必须覆盖两轮推理消耗及余量；仅增大超时不会增加动作块覆盖时长。目标 GPU、摄像头和 CAN 的性能需在实际设备测量；[统计与验证范围](development/inference.md#local)。

</details>

<a id="configuration"></a>

## JSON 覆盖、GPU、图像与精度配置

<details>
<summary>展开JSON 覆盖、GPU、图像与精度配置</summary>

以下命令均从仓库根目录执行。`--config_path` 加载 JSON，额外 CLI 参数覆盖同名字段。

<a id="configuration-客户端"></a>

### 客户端

在仓库根目录运行：

```bash
uv run --no-sync python -m lerobot.async_inference.client.robot_client_deployment \
  --config_path=src/lerobot/async_inference/config/robot_client_deployment.json
```

配置文件：[config/robot_client_deployment.json](../src/lerobot/async_inference/config/robot_client_deployment.json)。其中保存了 Piper / Pi05 guided-RTC 的完整启动参数，使用前按实际 checkpoint 修改 `pretrained_name_or_path`。当前客户端 JSON 使用 `image_transport_mode=lerobot_float32`、`chunk_size_threshold=0.5`，两项 `teleop_*_alpha` 都为 `1`；完整 CLI 配方是独立示例，参数可能不同。

`server_address`、模型路径、`robot.cameras` 和 `task` 按当前部署机器填写。使用前按实际环境修改这四处；模型路径由服务端读取，相机设备路径属于客户端。JSON 中直接填写实际值，无需再设置 `SERVER_ADDRESS`、`MODEL_ROOT`、`CAMERAS`、`TASK`，也不会展开 `$变量` 或 `${变量}`。

`disable_proxy: true` 会在创建机器人连接和 gRPC 通道前，清除当前客户端进程中的 `http_proxy`、`https_proxy`、`all_proxy`、`grpc_proxy` 及其大写形式，因此无需保留原命令开头的八个 `env -u`。此配置不影响父 shell 和独立执行的 `uv sync` 依赖安装；如需让 uv 下载依赖也绕过代理，仍需在 uv 前使用 `env -u`。该选项在未指定时默认为 `false`。

`--config_path` 后必须给出文件路径，支持 `--config_path=路径` 和 `--config_path 路径`，也支持绝对路径。命令行上额外指定的参数会覆盖 JSON 中对应的值，例如临时修改任务和关节平滑系数：

```bash
uv run --no-sync python -m lerobot.async_inference.client.robot_client_deployment \
  --config_path=src/lerobot/async_inference/config/robot_client_deployment.json \
  --task="Pick up the red block." \
  --robot.teleop_joint_alpha=0.5
```

<a id="configuration-服务端"></a>

### 服务端

在 GPU 服务器的仓库根目录运行：

```bash
uv run --no-sync python -m lerobot.async_inference.server.policy_server_deployment \
  --config_path=src/lerobot/async_inference/config/policy_server_deployment.json
```

配置文件：[config/policy_server_deployment.json](../src/lerobot/async_inference/config/policy_server_deployment.json)。其中保存了 guided-RTC 窗口 20、最大引导权重 10、LINEAR 调度、模型复用，以及 `pi05_inference.profile=lerobot`、`compile_model=true`、`compile_mode=max-autotune` 和 1800 秒预热超时等参数。显式的编译设置会覆盖 profile 的默认编译设置。

`host=127.0.0.1`、`port=8080` 和故障日志路径 `/home/yzh/具身智能/DEBUG日志/deployment_guided_crash.log` 使用仓库当前示例值，适用于通过 SSH 隧道连接的用法。按实际部署修改 JSON 中的 `host`、`port` 和 `fault_log_path`，无需再定义 `SERVER_HOST`、`SERVER_PORT`、`FAULT_LOG_DIR`；JSON 不展开 shell 变量。模型路径仍由客户端指定。

JSON 中的 `"cuda_visible_devices": "6"` 选择 GPU 6，无需再在命令前设置 `CUDA_VISIBLE_DEVICES`。服务端会在创建推理服务、加载模型和初始化 CUDA 前设置该环境变量。该配置会覆盖当前进程已有的同名环境变量；省略此字段或设为 `null` 则保留原环境。使用其他 GPU 时直接修改字符串，也可写成 `"4,5"`。客户端的 `policy_device=cuda`（或 `cuda:0`）对应所选可见 GPU 中的第一张。若 CUDA 已初始化且配置要求更换 GPU，服务端会报错并要求重新启动进程。

服务端同样支持 `--config_path 路径` 和额外命令行参数覆盖，例如临时修改端口或 RTC 窗口：

```bash
uv run --no-sync python -m lerobot.async_inference.server.policy_server_deployment \
  --config_path=src/lerobot/async_inference/config/policy_server_deployment.json \
  --port=8081 \
  --rtc.execution_horizon=25
```

临时换卡可追加 `--cuda_visible_devices=5`，覆盖 JSON 中的设置。

三种客户端均可通过 `--image_transport_mode=lerobot_float32`（默认）或 `--image_transport_mode=openpi_uint8` 选择 π0.5 图像上传方式，需启用 `--resize_images_on_client=true`（默认）。前者保留原有 float32 缩放与无损压缩，后者匹配 OpenPI 的 PIL 等比例缩放/补边并上传 RGB uint8；服务端仍转换为浮点模型输入。新模式需两端同步更新 `shared/` 及各自入口代码，无需修改服务端启动参数；细节见 [Pi0.5 图像与精度说明](development/inference.md#pi05)。

依赖安装与 extra 选择统一见[环境准备](setup.md#install)，训练与下载见[训练目录](training.md#train)，完整运行命令见[部署目录](#start)。

</details>

<a id="evaluation"></a>

## 比较 checkpoint 的真机任务表现

<details>
<summary>展开比较 checkpoint 的真机任务表现</summary>

本页用于比较 Piper 上不同 checkpoint 的任务表现。启动命令统一使用部署或 RECAP 流程中的配方。

<a id="evaluation-选择评估方式"></a>

### 选择评估方式

| 需要什么 | 使用流程 | 记录方式 |
| --- | --- | --- |
| 运行模型，人工观察和统计完成情况 | [远程 / 单机部署](#start) | 操作者记录每次任务结果、接管和异常 |
| 保存完整尝试、成功失败标签和模型身份 | [RECAP](advanced/recap.md#collection) | 按 S/F 确认结果，保存完整 episode 与 sidecar |
| 在失败阶段接管，采集再训练用的纠正片段 | [DAgger](dagger.md#start) | 仅记录人工纠正窗口，不能单独用其 episode 数当总评估次数 |

<a id="evaluation-按相同条件比较-checkpoint"></a>

### 按相同条件比较 checkpoint

1. 先确认 [设备绑定](setup.md#devices) 与训练时的相机名字、视角、动作频率一致；两相机旧配方和当前三相机配置不能混用。
2. 在部署配方中指定待评估的 checkpoint，记录其完整路径、RTC 模式和本次配置。远程模式的模型路径由服务器读取。
3. 使用同一任务描述、物体布置规则和判定标准，按对应流程启动、复位并开始下一次尝试。
4. 分别记录自主成功、人工辅助成功、失败及因设备异常而中断的次数，注明总尝试数。普通部署不会自动判断任务成功。
5. 更换 checkpoint 后重复相同条件，再比较成功率和常见失败阶段。需要可追溯的数据时使用 RECAP 的模型身份记录。

RECAP 的 `success` 表示整轮任务成功；人工辅助后成功也可以标为 `success`，自主与人工辅助必须结合 `intervention` 区分。未确认结果的中断任务按 [RECAP 规则](advanced/recap.md#collection)处理，不能据保存的 episode 数推断全部尝试次数。

<a id="evaluation-评估之后"></a>

### 评估之后

- 补充示范或纠正片段后，先 [检查数据](datasets.md#operations)，再进入 [训练](training.md#train)。
- RECAP 的 sidecar 尚未接入普通合并 / 编辑 / 训练流程，按其专用文档处理。
- 时延、接管、复位或保存异常见 [问题排查](README.md#遇到问题)。

</details>

<a id="problems"></a>

## 连接、动作队列、复位与 CUDA 排错

<details>
<summary>展开连接、动作队列、复位与 CUDA 排错</summary>

先按现象定位，再只开启需要的诊断。下文的重连/CUDA 记录保留 2026-10-16 的证据与未验证范围，不表示已经确认根因或解决所有重连问题。延迟与编译测速另见 [PI05 性能排查](archive/diagnostics.md#performance)。

<a id="problems-13-从现象定位代码"></a>

<a id="problems-从现象定位代码"></a>

### 从现象定位代码

| 现象 / 问题 | 先看哪里 |
| --- | --- |
| 为什么暂时不发新请求 | `rollout_state` → 请求槽 → `_request_observation_if_ready()` 的队列阈值 |
| 图像采集比预期慢 | `RTC OBS SNAPSHOT` 的 sensor/camera/cache age，以及 `RTC RPC PHASES` 的 observation wait/capture 时间 |
| 收到结果却没执行 | generation/retired ID → `_handle_action_chunk()` → guided 迟到检查或 trained `accept()` |
| 队列经常空 | RTT、`actions_per_chunk`、触发阈值、被丢弃原因；`RTC STARVATION` 是诊断，不会补造动作 |
| chunk 衔接跳变 | `RTC ALIGN`（服务端生成对齐）、`RTC MERGE LIVE` / splice、`RTC COMMAND ANOMALY` 三层分开看 |
| 原始动作连续但实体落后 | 插值目标、`send_action()` 返回值、实际关节反馈、EMA 分别比较 |
| 复位后不能开始 | `/status`、`reset_error`、位置反馈和 settle 条件 |
| 修改 checkpoint 文件却仍用旧模型 | deployment 的 `reuse_last_policy` 以引用/路径匹配；关闭复用并重连或使用新 checkpoint 路径 |

代码阅读可配合现有回归测试：

- [客户端生命周期与调度](../tests/async_inference/test_robot_client_deployment.py)
- [服务器缓存、前缀及重试](../tests/async_inference/test_policy_server_deployment.py)
- [trained 隔离、硬前缀和拒绝规则](../tests/async_inference/test_trained_rtc_deployment.py)
- [请求生命周期、历史绘图、废弃配置](../tests/async_inference/test_deployment_request_lifecycle.py)
- [复位、异常和传输回归](../tests/async_inference/test_deployment_p2_regressions.py)

这些测试帮助理解实现的行为边界，不能替代在目标模型、网络和机器人上的延迟及轨迹验证。

<a id="problems-19-重连时的段错误与-cuda-非法内存访问"></a>

<a id="problems-重连时的段错误与-cuda-非法内存访问"></a>

### 重连时的段错误与 CUDA 非法内存访问

服务端默认将连接、模型加载/复用、线程退出/启动、PI05 预热进度、校准结果和错误写入 `logs/policy_server_deployment_fault_<PID>.log`，路径相对于服务端启动目录，启动时会打印绝对路径。DAgger 和 RECAP 入口使用各自的文件名前缀。日志同时记录 PyTorch/CUDA/gRPC 版本、编译开关和相关环境变量。

详细的 `RTC PHASE begin/end` 跟踪仅在 `--debug_rtc_diagnostics=true` 或 `--debug_cuda_sync=true` 时开启，包含 session 编号、进程/线程 ID、模型对象 ID 和设备；`begin` 后没有对应 `end` 的阶段可帮助缩小崩溃范围。只需要阶段日志时使用 `debug_rtc_diagnostics`；需要额外 CUDA 同步时再使用 `debug_cuda_sync`。两者均关闭时跳过这些阶段的计时和元数据采集，实际失败仍会记录并检查是否需要重启服务端。

该文件还接收 `faulthandler` 在 SIGSEGV、SIGABRT 等致命信号发生时输出的所有 Python 线程堆栈，普通阶段日志逐条刷新。Python 3.12 的这些堆栈用于定位调用位置，不是完整的 C/CUDA 原生堆栈；必要时还需结合 core dump。参见 [Python faulthandler](https://docs.python.org/3.12/library/faulthandler.html)。需要固定文件名时，在原服务端命令后追加 `--fault_log_path=logs/deployment_crash.log`（追加写入；并行运行的服务应使用不同文件）。

排查复现时，在**启动服务端的同一终端**先设置：

```bash
export PYTHONFAULTHANDLER=1
export CUDA_LAUNCH_BLOCKING=1
export TORCH_SHOW_CPP_STACKTRACES=1
```

然后在原服务端启动命令后追加：

```bash
--debug_cuda_sync=true
```

这会在加载、预热、校准、推理等阶段的边界记录并同步 CUDA，额外打印 guided 预处理、预测和后处理的细分阶段。`CUDA_LAUNCH_BLOCKING=1` 让异步错误更接近触发它的操作暴露；`TORCH_SHOW_CPP_STACKTRACES=1` 用于 PyTorch C++ 异常，不能代替段错误堆栈。诊断会改变执行时序并增加延迟，不要用这次运行测稳态 RTT；完成后关闭 `debug_cuda_sync` 并取消这些环境变量。参见 [PyTorch CUDA 异步执行说明](https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution)和 [C++ 异常堆栈开关](https://docs.pytorch.org/docs/2.14/debugging_environment_variables.html)。

2026-10-16 提供的旧日志在 guided RTC 预热的编译路径中报告 `CUDA error: an illegal memory access was encountered`，随后 RNG 状态恢复又报告同一错误。CUDA 异步执行意味着 `set_rng_state` 可能只是发现错误的位置，不能据此断言 RNG 恢复是根因，也不能仅凭 `Segmentation fault` 认定两次故障同源。

非法内存访问、device-side assert 等致命 CUDA 错误会让当前进程的 CUDA 状态不可继续使用。服务端现在保留首次错误，停止推理重试，并让新连接收到 `FAILED_PRECONDITION` 和 `restart the server process`；`Ready`、重新加载权重或清空缓存都不会清除该状态。必须重启**服务端进程**后再连接客户端。普通输入错误及 OOM 不被自动归入这类不可恢复错误。参见 [NVIDIA CUDA 错误定义](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html)。

如果需要缩小编译/重连相关范围，每组实验都从全新的服务端进程开始，一次只改变一项，并比较多次客户端连接：

| 实验 | 修改原服务端参数 | 用途 |
| --- | --- | --- |
| 禁用 CUDA Graphs，保留编译 | `--pi05_inference.compile_model=true --pi05_inference.compile_mode=max-autotune-no-cudagraphs` | 比较 CUDA Graphs 相关路径 |
| 禁用编译 | `--pi05_inference.compile_model=false` | 比较 eager 路径 |
| 禁用重连时的权重复用 | `--reuse_last_policy=false` | 比较保留模型运行时是否与故障相关 |

这些是定位手段，不代表已确认根因或修复段错误。下一次复现时保留 fault 日志、终端 stderr（编译器/原生库输出可能只在这里）、完整启动命令，以及第几次客户端连接触发崩溃。

<a id="problems-20-正常推理时关闭诊断开销"></a>

<a id="problems-正常推理时关闭诊断开销"></a>

### 正常推理时关闭诊断开销

以下适用于 canonical deployment 以及继承它的 DAgger / RECAP 入口。正常运行默认关闭逐请求/逐控制周期的可选诊断；旧启动命令若显式传了 `true`，需删除或改为 `false`。

| 开关 | 位置 / 默认值 | 开启的工作；关闭后的行为 |
| --- | --- | --- |
| `debug_rtc_diagnostics` | 两端分别设置 / `false` | 客户端动作差分、反向/时序告警、观测跟踪、缺动作统计、合并对比、控制频率统计；服务端逐块对齐、启动/推理阶段跟踪和传输日志。关闭后跳过这些计算及诊断张量复制；服务端阶段跟踪还需同时关闭 `debug_cuda_sync` |
| `log_rtc_timing` | 客户端 / `false` | 可单独收集/打印 `RTC RPC PHASES`、观测年龄和图像上传统计；关闭它及 `debug_rtc_diagnostics` 后不采集可选子阶段时间，也不逐块打印这些日志 |
| `debug_visualize_queue_size` | 客户端 / `false` | 逐 tick 保存队列长度，退出时画图；关闭后不收集历史 |
| `debug_cuda_sync` | 服务端 / `false` | GPU 阶段边界的诊断同步及日志；关闭后不增加这些同步点 |
| `rtc.debug` | 服务端 / `false` | 模型 RTC 去噪轨迹跟踪，会保存中间张量；平时保持关闭 |
| `enable_fault_handler` | 服务端 / `true` | 保存额外 fault 日志并注册致命信号堆栈处理；不轮询、不逐步复制张量、不调用 CUDA 同步。可用 `false` 关闭这份日志/处理器，不会取消致命 CUDA 错误后的重启要求 |
| `suppress_can_debug_logs` | 客户端 / `true` | 保持开启可抑制 python-can 的原始 CAN 帧 DEBUG 日志 |

两端启动入口默认将进程日志级别设为 INFO，`debug_rtc_diagnostics=true` 才启用 DEBUG 文件记录。相机读帧计时只在相机日志器允许 DEBUG 时计算，DAgger 双臂命令耗时跟随客户端 `debug_rtc_diagnostics`。启停、重连和实际错误的日志仍可用。`PI05 warmup ordinary/rtc ... starting`、每轮预热耗时以及简洁的 `RTC calibration warmup/measure/ready` 结果默认保留；`RTC PHASE begin/end` 和每次接收的 `Starting receiver` 在服务端两个诊断开关均关闭时不再输出，也不采集对应的可选阶段计时、线程元数据和接收分块统计。

明确指定正常配置时，在各自原命令后使用：

```bash
# 服务端
--debug_rtc_diagnostics=false --debug_cuda_sync=false --rtc.debug=false

# 客户端
--debug_rtc_diagnostics=false --log_rtc_timing=false --debug_visualize_queue_size=false --suppress_can_debug_logs=true
```

如果此前按[重连时的段错误与 CUDA 非法内存访问](#problems-19-重连时的段错误与-cuda-非法内存访问)开启过环境变量，在**服务端启动终端**取消后再启动新进程：

```bash
unset CUDA_LAUNCH_BLOCKING TORCH_SHOW_CPP_STACKTRACES TORCH_LOGS TORCH_COMPILE_DEBUG
```

`debug_cuda_sync=false` 无法抵消进程外设置的 `CUDA_LAUNCH_BLOCKING=1`。若还希望关闭全部 Python 致命信号处理，除 `--enable_fault_handler=false` 外，也要取消外部设置的 `PYTHONFAULTHANDLER`；通常没有必要为稳态推理速度关闭信号处理。

仍保留请求总耗时、快照单调时钟和服务端推理耗时，因为它们参与 RTC 延迟估计与请求超时；观测时间戳参与过期拒收。动作有限值/形状检查、前缀缓存、输出搬到 CPU 及插值所需复制也属于执行逻辑。RECAP 还需记录实际下发动作、来源和时间，其必要快照会保留，但 debug 关闭时不计算差分、反向或异常指标。

预热与启动校准只在连接阶段运行，其中的同步用于在允许正式执行前确认结果完成和有效，不会插入每个稳态请求。不要为了关闭诊断而取消必要预热；需要调整启动成本时，单独使用已有 `pi05_inference.warmup_runs` / `startup_calibration_runs` 设置。

</details>
