# MuJoCo 机械臂仿真

[返回手册首页](../README.md)

Panda 和 Reacher 使用独立项目 `examples/mujoco_sim`，其中包含标准录制与远程异步客户端所需的依赖。Piper 的抓取场景、ACT 短训练和真实主臂另由 `examples/piper_sim` 提供。

准备独立环境和模型资源 → 短流程验证 → 正式采集或训练。仿真结果与真机验证分别记录。

[Franka Panda 七轴仿真与远程接管](#panda) · [Piper 数采、回放、五步训练与推理](#quick) · [完整环境、遥操作、采集、训练与评估](#workflow) · [仿真排错](#problems)

按需展开章节；命令中的路径、设备和模型名称均需按实际情况核对。

<a id="panda"></a>

## Franka Emika Panda 七轴仿真与远程接管

在仓库根目录运行下列命令。首次使用仿真环境时，先运行 `uv sync --project examples/mujoco_sim --locked --extra test`。

```bash
uv run --project examples/mujoco_sim --no-sync mujoco-sim prepare --robot panda
uv run --project examples/mujoco_sim --no-sync python -m pytest -q \
  examples/mujoco_sim/tests/test_remote_dagger.py -k panda
```

第一条命令将场景、机械臂网格和 Apache-2.0 许可证放入 `outputs/panda_sim/assets`。已有 Menagerie 副本时可加 `--source /path/to/franka_emika_panda` 离线准备。模型固定在同一个上游版本。[MuJoCo Menagerie 的 Franka Emika Panda](https://github.com/google-deepmind/mujoco_menagerie/tree/71f066ad0be9cd271f7ed58c030243ef157af9f4/franka_emika_panda)

第二条命令用独立客户端和本机 gRPC 服务端运行远程 DAgger。测试覆盖自主动作、暂停、接管、纠正数据落盘、复位和重新启动。服务端运行八维脚本策略，客户端使用 MuJoCo 的实测位置。换成训练好的策略时，检查其观测、动作顺序和单位是否与 Panda 一致。

如需同时验证 RECAP 和 RLT，可将测试命令的路径改为 `examples/mujoco_sim/tests`，保留 `-k panda`。RECAP 在远程客户端内按帧驱动采集器，核对暂停帧的动作有效位、纠正动作和回合标签。RLT 通过本机 gRPC 执行 22 步，从回放缓冲区读回限幅后的八维动作及奖励。

同一个 Panda 模型也提供一套指令与反馈分别命名的配置。夹爪指令是 `jaw_width.pos`，八个实测字段是 `joint1.encoder` 到 `joint7.encoder` 和 `jaw_width.encoder`。驱动用 `gripper_action_keys` 声明夹爪指令，并用 `joint_positions_from_observation()` 把同一帧的反馈转换为动作键和动作单位。复位先保持实测开度，待机械臂到位后再张开到 0.07 米。RECAP 在等待首个指令和暂停期间按实测位置填充动作，并保留 `recap.action_valid=false`。[异名 Panda 配置](../../src/lerobot/async_inference/client/interventions/panda/mujoco_encoders.json)

从仓库根目录运行下列命令，可用这套配置复验普通录制、远程 DAgger、远程 RECAP 和远程 RLT。三个远程用例通过本机回环 gRPC 连接服务端。

```bash
uv run --project examples/mujoco_sim --no-sync python -m pytest -q \
  examples/mujoco_sim/tests -k mujoco_encoders
```

### 双 Panda 主从接管

`mujoco_panda_pair` 创建两个独立的 Panda 动力学模型。策略运行时，两臂执行相同目标。暂停时，从臂保持当时的实测姿态，主臂主动对齐。接管前还会重新比较七个关节和夹爪，默认要求连续 3 个控制步满足关节误差 ≤ 0.02 rad、夹爪开度误差 ≤ 1 mm。60 个仿真控制步内未能对齐时，客户端保持暂停，操作员可以排除阻碍后重试。[双臂配置](../../src/lerobot/async_inference/client/interventions/panda/mujoco_pair.json)

在原有远程 DAgger 或 RECAP 客户端命令中选用该配置。需要手动操作时加入以下参数，在客户端终端用 `/start`、`/pause`、`/correct` 切换阶段。在主臂 MuJoCo 窗口右侧的 **Control** 面板调整执行器。前七项控制关节，第八项控制夹爪，0 为闭合、255 为张开。接管时，从臂跟踪主臂的实测关节位置和开度，采集器保存发给从臂的这组专家目标。

```bash
--config_path=src/lerobot/async_inference/client/interventions/panda/mujoco_pair.json \
--intervention.master_viewer=true --dagger_input_device=prompt
```

再次输入 `/correct` 退出接管。DAgger 保存纠正片段并复位，RECAP 先回到暂停，收到 `/success` 或 `/failure` 后保存整轮并复位。两者均在下一次 `/start` 后恢复策略控制。

下面的验证通过本机 gRPC 运行两种客户端。测试脚本只向主臂输入操作员的目标，并用 MuJoCo 执行器限位制造真实的位置偏差。pytest 结果目录中的 `alignment.json` 和 `handover.json` 保存了各阶段两臂的实测值，`episodes/` 中有对应数据集。`motion.npz` 按主臂、从臂顺序保存逐步采样的完整 MuJoCo `qpos` 和两臂各自的仿真时钟，阶段结束位置见 `handover.json` 的 `segment_ends`。

```bash
uv run --project examples/mujoco_sim --no-sync python -m pytest -q \
  examples/mujoco_sim/tests/test_panda_pair.py
```

### 单臂与脚本示教器

启动远程 DAgger 或 RECAP 客户端时，可将以下参数加入原命令。JSON 显式选择 `mujoco_panda`、`teleoperator` 和 `scripted_panda`，并提供与测试脚本姿态配套的对齐容差。七个臂关节按弧度计，`gripper.pos` 是两指总开口，范围为 0 到 0.08 米。[Panda 仿真配置](../../src/lerobot/async_inference/client/interventions/panda/mujoco.json) · [其他本体与接管方式](../dagger.md#intervention)

```bash
--config_path=src/lerobot/async_inference/client/interventions/panda/mujoco.json
```

每次下发动作推进一个仿真控制周期。测试使用 `--fps=30 --interpolation_multiplier=2`，对应默认的 `--robot.control_hz=60`。更改控制频率时，将 `control_hz` 设为每秒实际下发动作的次数。

在有图形桌面的客户端上，加 `--robot.viewer=true` 可观看接管过程。也可单独打开同一从臂的 MuJoCo 窗口，让脚本操作设备驱动机械臂，按 Ctrl+C 退出。

```bash
uv run --project examples/mujoco_sim --no-sync lerobot-teleoperate \
  --robot.type=mujoco_panda --robot.viewer=true --teleop.type=scripted_panda \
  --temperature_monitor=false --status_indicator.backend=none
```

普通 `lerobot-record` 也可用这对设备采集八维关节示范。下面的命令保存一秒钟到新的本地目录。

```bash
uv run --project examples/mujoco_sim --no-sync lerobot-record \
  --robot.type=mujoco_panda --teleop.type=scripted_panda \
  --dataset.repo_id=local/panda_record --dataset.root=outputs/panda_sim/record_run1 \
  --dataset.single_task="Move the Panda arm and close its fingers" \
  --dataset.num_episodes=1 --dataset.episode_time_s=1 --dataset.fps=60 \
  --dataset.video=false --dataset.push_to_hub=false --temperature_monitor=false \
  --status_indicator.backend=none --play_sounds=false
```

<a id="quick"></a>

## 数采、回放、五步训练与推理短流程

先完成 [仿真流程的环境与资源准备](#workflow-安装与首次检查)，从仓库根目录逐条执行。
新终端需先按[安装与首次检查](#workflow-安装与首次检查)清理继承的环境变量，再执行下列渲染设置与命令。
以下使用 `outputs/piper_sim/smoke_run1`；每次检查请换一个尚未使用的输出目录。
默认使用 CPU 验证链路，已有可用 GPU 时可将两处 `cpu` 改为 `cuda`。

```bash
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

uv run --project examples/piper_sim --no-sync piper-sim doctor --width 160 --height 120

uv run --project examples/piper_sim --no-sync piper-sim record \
  --controller expert --episodes 2 --success-only --width 160 --height 120 \
  --root outputs/piper_sim/smoke_run1/dataset --repo-id local/piper_sim_smoke

uv run --project examples/piper_sim --no-sync piper-sim replay \
  --root outputs/piper_sim/smoke_run1/dataset --repo-id local/piper_sim_smoke

uv run --project examples/piper_sim --no-sync lerobot-train \
  --dataset.repo_id=local/piper_sim_smoke \
  --dataset.root=outputs/piper_sim/smoke_run1/dataset \
  --dataset.video_backend=pyav \
  --policy.type=act --policy.device=cpu --policy.push_to_hub=false \
  --policy.pretrained_backbone_weights=null --policy.dim_model=128 --policy.n_heads=4 \
  --policy.dim_feedforward=512 --policy.n_encoder_layers=2 --policy.n_decoder_layers=1 \
  --policy.n_vae_encoder_layers=2 --policy.chunk_size=8 --policy.n_action_steps=8 \
  --batch_size=4 --steps=5 --save_freq=5 --log_freq=1 --num_workers=0 \
  --env_eval_freq=0 --eval_steps=0 --wandb.enable=false \
  --output_dir=outputs/piper_sim/smoke_run1/train

uv run --project examples/piper_sim --no-sync piper-sim evaluate \
  --policy outputs/piper_sim/smoke_run1/train/checkpoints/last/pretrained_model \
  --device cpu --width 160 --height 120 --episodes 2 --duration 2 --seed 10000 \
  --report outputs/piper_sim/smoke_run1/evaluation.json \
  --video-dir outputs/piper_sim/smoke_run1/videos
```

该流程只训练五步，用于检查依赖、数据、checkpoint 与推理能否衔接；任务学习需要更多
演示与训练步数。所有动作由程序专家或策略发送给虚拟从臂，不连接真实主臂。

<a id="workflow"></a>

## 完整环境、遥操作、采集、训练与评估

<details>
<summary>展开完整环境、遥操作、采集、训练与评估</summary>

| 要做的事 | 入口 |
| --- | --- |
| 安装环境、准备模型、检查虚拟相机 | [安装与首次检查](#workflow-安装与首次检查) |
| 主臂遥操作、数采、回放 | [遥操作](#workflow-真机主臂遥操作仿真从臂) · [数采](#workflow-数据采集) · [回放](#workflow-回放) |
| ACT 训练、闭环评估 | [训练](#workflow-act-训练) · [推理和评估](#workflow-模型推理和评估) |
| 逐条验证数采到推理 | [五步训练短流程](#quick) |
| 测试、环境检查与问题定位 | [测试](#workflow-测试) · [仿真排错](#problems) |

本节的 Piper 插件类型为 `piper_mujoco`，专用命令是 `piper-sim`。从 **LeRobot 仓库根目录**
执行下列命令，`uv --project examples/piper_sim` 选择仿真自己的 `.venv`；真机主项目
继续使用仓库根 `.venv`。只有显式选择 `--controller leader` 才会连接真实主臂。

<a id="workflow-安装与首次检查"></a>

### 安装与首次检查

`examples/piper_sim` 有独立的 `pyproject.toml`、`.python-version` 和 `uv.lock`，固定
使用 uv 管理的 Python **3.12.14**。先按[环境准备](../setup.md#install)
把独立 `uv` 加入 PATH，退出已激活的 Conda 环境。以下清理与渲染设置在当前终端执行一次；
每个新终端都需要重新执行，设置不会自动传递给其他终端：

```bash
unset UV_PROJECT_ENVIRONMENT UV_PROJECT UV_WORKING_DIR UV_PYTHON UV_CONFIG_FILE UV_NO_CONFIG
unset UV_PYTHON_PREFERENCE UV_NO_MANAGED_PYTHON UV_ENV_FILE UV_ISOLATED UV_NO_PROJECT
unset PYTHONHOME PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
unset VIRTUAL_ENV
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

uv sync --project examples/piper_sim --locked --extra test

# 已有 outputs/piper_sim/assets/piper.xml 时可直接执行 doctor。
# 首次准备可复用本机 Menagerie 资源；复制到 outputs，不修改来源。
uv run --project examples/piper_sim --no-sync piper-sim prepare \
  --source "$HOME/桌面/openrua-project/sim/piper/vendor/agilex_piper"

uv run --project examples/piper_sim --no-sync piper-sim doctor
```

安装位置固定为 `examples/piper_sim/.venv`。它与根环境共用 uv 默认下载缓存，已安装包
分别管理。`--no-sync` 表示日常运行不重新安装包；首次使用及依赖变更后，先执行上面的
`uv sync`。本项目将当前仓库 LeRobot 与仿真插件都以 editable 方式安装。

| 依赖 | 用途 |
| --- | --- |
| `lerobot[training]` | ACT 训练、数据集读写、视频解码；ACT 无独立 extra |
| `lerobot[core_scripts,evaluation]` | 标准 `lerobot-record/replay/teleoperate/rollout/eval` 命令 |
| `lerobot[piper]` | `--controller leader` 的真实主臂 CAN/SDK 依赖 |
| `mujoco`、`numpy`、`gymnasium` | 仿真物理、数组和环境接口 |
| 本项目 `test` extra | pytest 和远程客户端、服务端测试使用的 gRPC 依赖 |

只在主动修改依赖或根项目元数据后更新仿真锁文件：

```bash
uv lock --project examples/piper_sim --python 3.12.14 --managed-python
uv sync --project examples/piper_sim --locked --extra test
```

没有本地资源时，`uv run --project examples/piper_sim --no-sync piper-sim prepare` 会从
固定的 Menagerie commit 下载 XML、网格和 MIT 许可证，并记录 SHA-256。
默认模型目录由插件源码位置推导到当前仓库的 `outputs/piper_sim/assets`，也支持
`PIPER_SIM_ASSETS` 或 `--model-path` 显式覆盖。

数采与回放的 `--root` 必须明确指定。直接 CLI 使用 Hugging Face/PyTorch 的标准缓存
位置；如果希望复用此前脚本的仿真专用缓存，可在当前终端额外设置：

```bash
export HF_LEROBOT_HOME="$PWD/outputs/piper_sim/datasets"
export TORCH_HOME="$PWD/outputs/piper_sim/torch"
```

这些缓存变量不改变 Python 环境，也不改变下文显式传入的 `--root`。`MUJOCO_GL=egl`
用于虚拟相机的离屏渲染；使用 `--viewer` 时还需要可用的桌面显示。

<a id="workflow-真机主臂遥操作仿真从臂"></a>

### 真机主臂遥操作仿真从臂

主臂继续使用现有 `can_master` 配置。先按原有方式完成 CAN 设置，并清空主臂运动空间。
只有显式选择 `--controller leader` 才导入并连接真机主臂。
连接与退出涉及主臂驱动的初始化、回零/夹爪及断开；操作前阅读[主臂生命周期与使用边界](#problems-真机主臂与验证边界)。

```bash
uv run --project examples/piper_sim --no-sync piper-sim teleoperate \
  --controller leader --viewer --realtime --duration 120
```

接入主臂时，先逐关节低幅度确认方向、零位与模型限位。需要调整时，用 `--joint-signs`
指定六个 `1/-1`，用 `--joint-offsets` 指定六个 rad 偏置。两者也会被存入数据集的
仿真说明文件。关节与夹爪的单位、映射关系见[动作与时序约定](../development/architecture.md#simulation-动作与时序约定)。

从臂目标每帧默认最多变化 0.10 rad。录制前会让虚拟从臂逐渐对齐主臂；无法在八秒内
对齐时退出并提示检查姿态/限位。此过程不向主臂发送对齐指令。

查看器中 Enter 提前结束当前回合；录制时 Backspace 丢弃并重录；关闭查看器停止。

<a id="workflow-数据采集"></a>

### 数据采集

```bash
# 人操作真实主臂，虚拟相机和虚拟从臂提供观测。
uv run --project examples/piper_sim --no-sync piper-sim record \
  --controller leader --viewer --episodes 10 --duration 20 \
  --root outputs/piper_sim/datasets/human_v1 --repo-id local/piper_human

# 程序专家：无需 CAN，适合验证流程和生成抓取放置示范。
uv run --project examples/piper_sim --no-sync piper-sim record \
  --controller expert --episodes 20 --success-only \
  --width 160 --height 120 \
  --root outputs/piper_sim/datasets/expert_v1 --repo-id local/piper_sim_pick_place

# 在同一数据集继续追加；保持原相机、单位和 FPS 配置一致。
uv run --project examples/piper_sim --no-sync piper-sim record \
  --controller expert --episodes 10 --success-only --resume \
  --width 160 --height 120 \
  --root outputs/piper_sim/datasets/expert_v1 --repo-id local/piper_sim_pick_place
```

场景提供红色方块、绿色目标区域和物体位置随机化；`--no-randomize` 固定初始位置。
程序专家与策略输入的区别见[场景、程序专家与成功判定](../development/architecture.md#simulation-场景程序专家与成功判定)。

也可使用 `--controller keyboard --viewer`：`1..6` 增大对应关节，`QWERTY` 减小对应
关节，空格切换夹爪。当前键盘控制为关节模式；真机主臂是主要的人工示教入口。

输出为标准 `LeRobotDataset`，默认 H.264 视频，支持 `--no-video` 保存图像。
默认相机为 `top,wrist`，
可用 `--cameras top,wrist,down` 增加第三路。数据不会自动上传 Hub。

失败回合默认仍可保存；`--success-only` 则只保留成功回合。
标准数据与 `simulation.json` 的字段、来源标签及回放依赖见[数据与回放语义](../development/architecture.md#simulation-数据与回放语义)。

<a id="workflow-回放"></a>

### 回放

```bash
uv run --project examples/piper_sim --no-sync piper-sim replay \
  --root outputs/piper_sim/datasets/expert_v1 --repo-id local/piper_sim_pick_place \
  --episode 0 --video outputs/piper_sim/replay_0.mp4

# 加 --viewer --realtime 可以在查看器里按原速度播放。
```

回放会对比每帧关节状态；[误差超限或缺少 `simulation.json`](#problems-回放误差或缺少仿真说明文件)时按排错页检查。

<a id="workflow-act-训练"></a>

### ACT 训练

首次运行可先执行[五步训练短流程](#quick)，逐条确认数据读写、checkpoint 和推理。
该流程只验证工程链路；任务学习应使用更多演示和训练步数。
本机 8 GB 显存建议先用双相机、160×120、较小 batch 实测，再增加分辨率和模型规模。

```bash
uv run --project examples/piper_sim --no-sync lerobot-train \
  --dataset.repo_id=local/piper_sim_pick_place \
  --dataset.root=outputs/piper_sim/datasets/expert_v1 \
  --dataset.video_backend=pyav \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=30 --policy.n_action_steps=30 \
  --batch_size=4 --steps=20000 --save_freq=5000 --num_workers=2 \
  --env_eval_freq=0 --wandb.enable=false \
  --output_dir=outputs/piper_sim/train/act_pick_place
```

默认 ACT 会使用预训练视觉骨干；若需要完全离线运行，增加
`--policy.pretrained_backbone_weights=null`（视觉骨干从零训练）。

<a id="workflow-模型推理和评估"></a>

### 模型推理和评估

```bash
uv run --project examples/piper_sim --no-sync piper-sim evaluate \
  --policy outputs/piper_sim/train/act_pick_place/checkpoints/last/pretrained_model \
  --device cuda --width 160 --height 120 \
  --episodes 20 --seed 10000 --duration 20 \
  --report outputs/piper_sim/evaluation/metrics.json \
  --video-dir outputs/piper_sim/evaluation/videos
```

相机名称和尺寸必须与训练一致。评估用独立种子，输出每回合视频、成功率、实际耗时
和仿真时间。[成功判定](../development/architecture.md#simulation-场景程序专家与成功判定)与[验证范围](#problems-真机主臂与验证边界)分别维护。

插件也注册 `RobotConfig` 与 `EnvConfig`，可从原有入口显式选择新类型：

```bash
uv run --project examples/piper_sim --no-sync lerobot-rollout \
  --robot.type=piper_mujoco --robot.width=160 --robot.height=120 \
  --policy.path=outputs/piper_sim/train/act_pick_place/checkpoints/last/pretrained_model \
  --strategy.type=base --duration=20 --fps=30

uv run --project examples/piper_sim --no-sync lerobot-eval \
  --policy.path=outputs/piper_sim/train/act_pick_place/checkpoints/last/pretrained_model \
  --env.type=piper_mujoco --env.observation_width=160 --env.observation_height=120 \
  --eval.n_episodes=10 --eval.batch_size=1 \
  --output_dir=outputs/piper_sim/evaluation/native_eval
```

自动复位和严格动作记录请优先使用本插件的 `record`/`replay`/`evaluate` 会话入口。
原 `lerobot-record` 的主臂回零和人工复位行为保持原样。

<a id="workflow-测试"></a>

### 测试

从仓库根目录运行 Panda、Reacher 的远程采集回归和 Piper 专用仿真对照。每条命令使用对应项目的锁文件。

```bash
uv run --project examples/mujoco_sim --locked --extra test python -m pytest -q examples/mujoco_sim/tests
uv run --project examples/piper_sim --locked --extra test python -m pytest -q examples/piper_sim/tests
```

两关节 Reacher 使用 Gymnasium 随包提供的 MuJoCo 模型。七轴 Panda 从上述步骤准备场景后，使用同一项远程 DAgger 回归。

```bash
uv run --project examples/mujoco_sim --locked --extra test python -m pytest -q examples/mujoco_sim/tests/test_remote_dagger.py
```

测试在独立进程里启动 `robot_client_dagger`，按用例选择本体和操作设备。真实 DAgger 服务端通过本机回环 gRPC 发送脚本策略动作。测试在推理尚未返回时暂停并接管，读回保存的纠正数据，核对复位后下一轮传给服务端的位置。参数见[选择接管控制器](../dagger.md#intervention)。

另有 DAgger 和 RECAP 的逐帧测试，通过 Python 注入操作员并发送策略动作。测试检查实测位置、迟到动作块的拒收，以及超出虚拟从臂限位时保存的原始专家目标。RECAP 还检查自主、暂停、纠正分段及回合结局。

RLT 用脚本策略和本机回环 gRPC 运行 22 个控制步，核对限幅后的动作回执和奖励。每次运行的数据写到 pytest 临时目录。Piper 的抓取、数采和回放对照使用已准备的 `piper.xml`，缺少该资源时 pytest 会跳过对应测试。[Piper 模型准备](#workflow-安装与首次检查)

测试中的真实主臂由替身代替，不连接 CAN。[测试覆盖](../development/architecture.md#simulation-测试覆盖)
与[现场验证边界](#problems-真机主臂与验证边界)见对应专题。
可选的 [smoke.sh](../../examples/piper_sim/smoke.sh) 批处理调用相同的直接 uv CLI，
使用标准 `examples/piper_sim/.venv`；其完整逐条命令在[短流程](#quick)维护。

</details>

<a id="problems"></a>

## 资源、显示、回放误差与环境排错

<details>
<summary>展开资源、显示、回放误差与环境排错</summary>

正常安装、数采、训练和推理命令统一在[仿真流程](#workflow)维护。
本页集中说明资源与显示要求、回放限制、真实主臂边界，以及 uv 环境检查。

<a id="problems-模型资源与显示"></a>

### 模型资源与显示

默认模型目录是当前仓库的 `outputs/piper_sim/assets`，由插件源码位置推导。
使用其他资源目录时，检查 `PIPER_SIM_ASSETS` 或 `--model-path` 是否指向预期模型；
资源准备入口见[安装与首次检查](#workflow-安装与首次检查)。

`MUJOCO_GL=egl` 用于虚拟相机的离屏渲染；每个新终端都需要重新执行流程页的环境清理
和渲染设置。使用 `--viewer` 还需要可用的桌面显示。自动测试中的虚拟相机检查不等于
已经完成实际 GUI 显示验收。

<a id="problems-回放误差或缺少仿真说明文件"></a>

### 回放误差或缺少仿真说明文件

回放默认最大允许误差为 0.002（关节 rad / 夹爪 m），超出会返回错误。
它依赖录制时的完整仿真初始状态；字段说明见[数据与回放语义](../development/architecture.md#simulation-数据与回放语义)。

若丢失 `simulation.json`，标准数据集仍可训练，但不能使用此确定性场景回放入口。

<a id="problems-真机主臂与验证边界"></a>

### 真机主臂与验证边界

只有显式选择 `--controller leader` 才导入并连接真机主臂。连接和退出会执行原主臂驱动
的初始化、回零/夹爪及断开流程；仿真回合复位不额外调用主臂的 `calibrate()`。
本插件没有力反馈。

录制前让虚拟从臂逐渐对齐主臂；无法在八秒内对齐时退出并提示检查姿态/限位，
此过程不向主臂发送对齐指令。关节方向、零位与映射参数的检查见[主臂遥操作流程](#workflow-真机主臂遥操作仿真从臂)。

Piper 回归测试中的真实主臂由替身代替，不连接 CAN。实际主臂联动需在设备旁验收。
这是简化的位置控制仿真，不用于验证真机 CAN 时序、MIT 力矩参数或电机温度。
Panda 和 Reacher 的远程异步软件回归见[仿真测试](#workflow-测试)。真机控制时序、接触力回传和迁移后的任务成功率需要单独验证。

<a id="problems-uv-环境检查"></a>

### uv 环境检查

在仓库根目录可分别核对 Panda / Reacher 环境与 Piper 专用环境的解释器。

```bash
uv run --project examples/mujoco_sim --no-sync python -c 'import sys; print(sys.executable); print(sys.base_prefix)'
uv run --project examples/piper_sim --no-sync python -c 'import sys; print(sys.executable); print(sys.base_prefix)'
cat examples/piper_sim/.venv/pyvenv.cfg
```

基础解释器应来自 uv 管理的 Python，`include-system-site-packages` 应为 `false`。
环境缺失时按[安装流程](#workflow-安装与首次检查)重新同步；
终端变量与旧入口退役记录见[环境整理](../archive/diagnostics.md#environment)。

可选的 `smoke.sh` 批处理调用直接 uv CLI，使用标准 `.venv`；
与它等价、便于逐条执行的命令见[五步训练短流程](#quick)。

</details>
