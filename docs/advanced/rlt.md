# RLinf 后端与 RLT

[返回手册首页](../README.md)

RLT 使用独立的特征训练、actor-critic 与 replay 流程。核对 Stage 1 模型及数据身份后，可在机器人本机或通过远端服务采集 replay。

准备环境 → Stage 1 训练和导出 → 采集带奖励的执行窗口 → 用 replay 训练 Stage 2，或在采集期间在线更新。

本页章节：[两阶段训练、导出与远端采集](#workflow) · [checkpoint、LoRA、replay 与时延排错](#problems)。

按需展开章节；命令中的路径、设备和模型名称均需按实际情况核对。

<a id="workflow"></a>

## 两阶段训练、导出与远端采集

本页集中整理现有 Pi0.5 教程中的 RLT 操作入口。完整参数解释和 Python 接口示例保留在[网站教程](../source/pi05.mdx#rlt-stage-1-train-reload-and-export-rl-features)。RLT 使用冻结的 Pi0.5 特征训练小型 actor-critic；它与 [RECAP 完整任务记录](recap.md#collection)是不同的数据流程。

| 当前要做什么 | 从哪里开始 |
| --- | --- |
| 在任务模型上训练 RLT 特征 | [Stage 1](#workflow-1-stage-1训练与导出特征模型) |
| 用已采集的 latent replay 训练 / 续训 actor | [离线学习](#workflow-2-从已有-replay-训练或续训) |
| 在机器人本机采集 replay、更新 actor 或恢复学习 | [单机 RLT](#local-rlt) |
| 用现有 deployment 客户端采集带奖励的远端执行窗口 | [远端 RLT](#workflow-3-远端-rlt-采集与部署) |
| 采集时学习并在窗口边界加载新 actor | [在线学习](#workflow-在线学习与权重更新) |
| 自己编写同步采集程序、对接任务奖励 | [同步采集接口](#workflow-4-同步采集接口与迁移) |

<a id="workflow-0-环境与文件所在机器"></a>

### 0. 环境与文件所在机器

所有命令在**当前机器的 LeRobot 仓库根目录**执行，使用根 `.venv`，不使用 Piper 仿真子项目的环境。环境清理与 uv 安装见[环境准备](../setup.md#install)。先同步依赖，日常命令使用 `uv run --no-sync`。

| 机器 / 用途 | 准备命令 | 文件位置 |
| --- | --- | --- |
| Pi0.5 Stage 1、导出及 RLT 学习机 | `uv sync --locked --inexact --extra pi05-training` | 该机器上的模型、数据和 learner 输出目录 |
| 混合 LoRA 训练或导出 PEFT checkpoint | 在上项基础上执行 `uv sync --locked --inexact --extra peft` | 保留 adapter 对应的原始 base checkpoint |
| 远端推理服务器 | `uv sync --locked --inexact --extra pi05-server` | Stage 1 模型、actor checkpoint、远端采集生成的 replay |
| 连接 Piper 的电脑 | `uv sync --locked --inexact --extra piper-client` | 相机 / CAN 配置和奖励回调模块 |

这是沿用已有 Pi0.5 角色环境的准备方式，不要求单独安装 RLinf、Ray、Hydra、OpenPI 或 JAX。同机承担多个角色时保留所需 extra 的并集；训练机与推理服务器不同时，把完整模型 / replay 复制到实际使用它们的机器，并修改相应路径。服务器和客户端必须使用配套版本代码。

<a id="workflow-1-stage-1训练与导出特征模型"></a>

### 1. Stage 1：训练与导出特征模型

起点是已有任务训练的 **full / merged Pi0.5 checkpoint**，包含匹配的 processors、统计量和 tokenizer。LoRA adapter 先按[混合微调与合并教程](../source/pi05.mdx#vlm-lora-with-a-fully-trained-action-expert)处理。现有普通训练配方的 dataset、batch size、步数和输出目录继续沿用，不在这里另设一套任务训练参数。

对齐基准是 RLinf 提交 `061c4cce80bbab998ef90585475d3f51290a2dfa` 的
[`realworld_rlt_stage1_sft_openpi_pi05.yaml`](https://github.com/RLinf/RLinf/blob/061c4cce80bbab998ef90585475d3f51290a2dfa/examples/sft/config/realworld_rlt_stage1_sft_openpi_pi05.yaml)
和 [`realworld_rlt_stage2_ac_mlp.yaml`](https://github.com/RLinf/RLinf/blob/061c4cce80bbab998ef90585475d3f51290a2dfa/examples/embodiment/config/realworld_rlt_stage2_ac_mlp.yaml)。
Stage 1 默认 `joint`，训练完整 VLA 和 RLT；冻结 VLA、LoRA 与 trained RTC 是可选扩展。
上游 Stage 1 配方为全参数、总 batch 64、micro batch 16、seed 42、20000 步，
AdamW `lr=1e-5, betas=(0.9,0.95), eps=1e-8, weight_decay=1e-10`，clip 1，
warmup 1000、cosine 衰减至 `2.5e-6`。对应 policy 参数片段为：

```bash
--policy.backend=rlinf --policy.use_rlt=true --policy.rlt_training_mode=joint \
--policy.rlt_alpha=1.0 --policy.chunk_size=20 --policy.n_action_steps=10 \
--policy.num_inference_steps=4 --policy.rlt_prefix_seq_len=1024 \
--policy.rlt_image_only=false --policy.rlt_use_mask=true \
--policy.optimizer_lr=1e-5 --policy.optimizer_betas='[0.9,0.95]' \
--policy.optimizer_eps=1e-8 --policy.optimizer_weight_decay=1e-10 \
--policy.optimizer_grad_clip_norm=1.0 --policy.scheduler_warmup_steps=1000 \
--policy.scheduler_decay_steps=20000 --policy.scheduler_decay_lr=2.5e-6
```

相机、proprio/action 维度、数据集和机器人控制单位仍由实际硬件决定，不能把上游 Franka 的 19D 状态直接套到 Piper。

两种训练方式的现有参数如下；这是追加到 `uv run --no-sync lerobot-train ...` 的参数片段，不能单独执行：

| 方式 | 需要设置 | 保留什么 |
| --- | --- | --- |
| 冻结 VLA，仅训练 RLT | `--policy.backend=rlinf --policy.use_rlt=true --policy.rlt_training_mode=frozen_vla` | 已有任务 checkpoint 和普通训练参数；移除 `--peft.*` |
| VLM LoRA + 完整 action expert 联合训练 | `--policy.backend=rlinf --policy.use_rlt=true --policy.rlt_training_mode=joint --policy.rlt_alpha=1.0` | 原混合 LoRA 配方及 PEFT 参数 |

冻结模式的完整 dtype、AMP、RLT 维度和 mask 参数见[Stage 1 参数段](../source/pi05.mdx#rlt-stage-1-train-reload-and-export-rl-features)。该模式不需要奖励标签。RLT 结构参数必须与后续 checkpoint 匹配；默认模块较大，容量和内存边界见[排错](#problems-stage-1-与-checkpoint)。Stage 1 的中断恢复仍用[普通训练续训](../training.md#resume)，不是下一节的小型 learner CLI。

将完整训练 checkpoint 导出为自包含推理目录：

```bash
uv run --no-sync python examples/tutorial/pi05/export_rlt.py \
  --checkpoint outputs/piper_rlt_stage1/checkpoints/last/pretrained_model \
  --output-dir outputs/piper_rlt_inference \
  --device cpu
```

输出包含完整 VLA、RLT encoder、processors 和 tokenizer；存在 adapter 时会先合并，重建 decoder 被移除，并标记 `rlt_inference_only=true`。该目录用于动作推理与特征提取，**保留完整训练 checkpoint 供 Stage 1 续训**。联合 PEFT 的 `merge_lora.py --rlt-encoder-only` 提供对应导出方式。

<a id="workflow-2-从已有-replay-训练或续训"></a>

### 2. 从已有 replay 训练或续训

输入可以是 `FixedWindowReplayBuffer.save()` 生成的文件，也可以是单机或远端 RLT 的**一个 session 目录**，其中每个分片记录一个实际执行窗口。

以下命令不加载 VLA 权重，也不连接机器人：

```bash
uv run --no-sync python examples/tutorial/pi05/train_rlt_stage2.py \
  --replay outputs/piper_rlt_replay.pt \
  --output-dir outputs/piper_rlt_stage2_0001 \
  --device cuda --steps 1000 --batch-size 256

uv run --no-sync python examples/tutorial/pi05/train_rlt_stage2.py \
  --resume outputs/piper_rlt_stage2_0001 \
  --output-dir outputs/piper_rlt_stage2_0002 \
  --device cuda --steps 1000 --batch-size 256
```

`--replay` 与 `--resume` 二选一；输出目录必须是新的。这里 `--steps=1000` 表示**追加 1000 次 learner 更新**，不同于普通 Pi0.5 续训的目标总步数。`--resume` 要指向完整输出目录，不能只给其中的 `actor/`；它恢复 actor、critics/targets、两套优化器、replay、采样与 Python/Torch RNG。`--discount` 只用于新训练，续训读取已保存的 discount。

当前 replay 是 v2，完整 learner checkpoint 是 v3。旧 LayerNorm/SiLU actor 与旧 critic/optimizer 不兼容新网络，必须重新训练，不能通过 `strict=false` 或 warm start 绕过。兼容的旧 replay 可用于重新训练，CLI 会保留其 `vla_normalized` 坐标约定；它不能直接作为新 `rlinf_env` 数据使用。v1 replay 仍只有每个窗口均执行满 K 步时可升级；旧短窗口缺少完整计划，需要重新采集。

```bash
uv run --no-sync python examples/tutorial/pi05/train_rlt_stage2.py \
  --replay outputs/new_rlt_replay.pt \
  --output-dir outputs/rlt_corrected_0001 \
  --device cuda --steps 1000 --batch-size 256
```

`--actor-checkpoint` 只能加载已经使用新 tanh 网络的 actor，并与 `--replay` 配合，critics / optimizers 从新状态开始。维度、探索配置、特征身份、窗口、RTC 与坐标约定须一致。v3 保存持续梯度和随机数状态，以恢复上游实际梯度裁剪/更新顺序。

Stage 2 默认三层 256 的 tanh actor、双 LayerNorm+tanh critics，`gamma=0.96`、`tau=0.005`、Q/BC 权重 `0.1/5`、reference dropout `0.5`、探索标准差 `0.002`；Adam 学习率均 `3e-4`，clip 10，critic:actor 为 4:1，从第 0 次更新起更新 actor，target 每次更新。

远端采集后把第一条命令的输入换成 `--replay outputs/piper_rlt_rtc/SESSION_UUID`。session 位于推理服务器；在另一台学习机训练前先复制它。同步 Stage 2 和远端 RTC replay 的结构不同，不要混合或把前者完整 checkpoint 当作后者续训输入。

<a id="local-rlt"></a>

### 单机 RLT 采集与在线学习

使用含 RLT 特征权重、已合并并带有处理器的 Stage 1 PI05 checkpoint。机器人动作名称和顺序须匹配模型。Piper 双相机示例使用 30 Hz 策略、60 Hz 电机控制、10 步执行窗口和 3 步已承诺前缀。

```bash
uv run --no-sync python -m lerobot.async_inference_local.scripts.rlt \
  --config_path=src/lerobot/async_inference_local/config/piper_rlt.json \
  --pretrained_name_or_path=/absolute/path/to/stage1 \
  --rlt.replay_dir=/data/local_rlt_replay
```

启动时先用真实观测预热一次首窗口和一次续接窗口，再测量 `max(1, inference.warmup_runs)` 次续接。每次都须短于 `rlt.prefix_steps / fps - rlt.budget_margin_s` 才会进入 ready。整个过程不下发动作，也不写入 replay。

出现 ready 后输入 `/start`。手工奖励支持 `/success`、`/failure` 和 `/truncate`，也可用 `--rlt.reward_provider=my_task:reward` 指定返回 `RewardSignal` 的任务函数。函数接收新观测和驱动实际下发的动作。每个策略步只记一次奖励，多个电机插值 tick 形成一个策略步。暂停、复位或退出会撤销当前代际，已写入的完整窗口保留在 `replay_dir/<session>/`。迟到的推理结果不能延长已承诺前缀。

可用 `--rlt.actor_checkpoint=/path/to/actor` 加载已有 RTC actor。需要从兼容的非 RTC Stage 2 actor 初始化时，另加 `--rlt.warmstart_stage2_actor=true`。开启学习使用 `--rlt.online.enabled=true --rlt.online.checkpoint_dir=/data/local_rlt_learner`，可另设 `--rlt.online.learner_device`。退出完成后，`checkpoint_dir/<session>/final` 包含 actor、critic、优化器和 replay。下次启动时使用 `--rlt.online.enabled=true --rlt.online.resume_checkpoint=/path/to/final`。离线 Stage 2 可以直接读取本次写出的 replay 窗口。

<a id="workflow-3-远端-rlt-采集与部署"></a>

### 3. 远端 RLT 采集与部署

这是网站教程的 Stage 3，复用 `policy_server_deployment` / `robot_client_deployment`。先准备[部署配置](../deployment.md#configuration)和[远端连接](../deployment.md#connection)，按实际机器修改 JSON 中的相机、任务、GPU、服务器地址等字段。

Stage 1 模型必须是 full / merged、`backend=rlinf`、`use_rlt=true`，保存 tokenizer / processors 和与机器人一致的 `action_feature_names`。其 chunk 至少覆盖 `execution_horizon + prefix_steps`；下例要求至少 13 行。

在**推理服务器**运行；首次不指定 actor，采集冻结 VLA 的参考轨迹，不执行随机初始化的 actor：

```bash
uv run --no-sync python -m lerobot.async_inference.server.policy_server_deployment \
  --config_path=src/lerobot/async_inference/config/policy_server_deployment.json \
  --rtc.mode=guided \
  --rlt.enabled=true --rlt.execution_horizon=10 --rlt.prefix_steps=3 \
  --rlt.replay_dir=outputs/piper_rlt_rtc
```

在**机器人电脑**运行；`pretrained_name_or_path` 是服务器读取的模型路径：

```bash
uv run --no-sync python -m lerobot.async_inference.client.robot_client_deployment \
  --config_path=src/lerobot/async_inference/config/robot_client_deployment.json \
  --pretrained_name_or_path=/server/checkpoints/pi05_rlt_stage1 \
  --rtc_mode=guided \
  --rlt.enabled=true --rlt.execution_horizon=10 --rlt.prefix_steps=3 \
  --rlt.reward_provider=manual
```

保留配套的 Piper、相机、task、fps 和插值设置。两端 policy fps、RLT window / prefix 必须一致；`rlt.prefix_steps` 与普通 `rtc.execution_horizon` 是不同参数。RLT 使用 Stage 1 保存的数值 profile，普通 `pi05_inference.profile` 不覆盖冻结特征；服务器的 compile 开关和 mode 仍控制编译。

| 客户端命令 | 含义 |
| --- | --- |
| `/start` | 开始一轮 |
| `/success` | reward 1，任务终止 |
| `/failure` | reward 0，任务终止 |
| `/truncate` | reward 0，时间限制截断，仍保留 bootstrap 语义 |
| `/reset` | 丢弃未完成窗口并复位，不伪造成功 / 失败标签 |

手工结果只在 `/start` 成功且当前轮仍在运行时接收；开始新一轮会清除旧反馈。`/reset` 后需再次 `/start`，再提交该轮结果。

其余执行区间 reward 为 0，反馈在 policy interval 消费。也可配置 `--rlt.reward_provider=module:function`；回调接收 `(raw_post_step_observation, actual_absolute_command)` 并返回 `RewardSignal`。这里没有内置 DAgger 接管。

已完成的执行窗口（包括真实终止 / 截断的短窗口）会原子写入服务器上的 `outputs/piper_rlt_rtc/<session_uuid>/g..._s....pt`。按[离线学习](#workflow-2-从已有-replay-训练或续训)训练后，可加载 `--rlt.actor_checkpoint=/server/checkpoints/rlt_rtc/actor`，并用 `--rlt.actor_version` 标识版本；在线更新见下节。

默认 `--rlt.io_contract=rlinf_env`：actor 接收原始 proprio 与 VLA 后处理后的环境动作，执行回执也保持环境坐标，跟随上游真机接口。actor 的 tanh 输出范围仍为 `[-1,1]`，需要匹配环境的动作接口；这不等于自动把任意 Piper 关节范围映射到该区间。现有按 VLA 归一化坐标控制 Piper 的数据/配置须显式用 `--rlt.io_contract=vla_normalized`，属于本地扩展，不能宣称与上游环境坐标相同。

<a id="workflow-在线学习与权重更新"></a>

#### 在线学习与权重更新

在前述服务端命令追加：

```bash
--rlt.online.enabled=true \
--rlt.online.schedule=rlinf_async \
--rlt.online.learner_device=cpu \
--rlt.online.checkpoint_dir=outputs/piper_rlt_online
```

默认调度 `rlinf_async` 对齐固定版本 RLinf 实机示例的训练循环：累计两条从 step 0 开始的完整 episode 后，持续重复每轮 8 次更新，不再要求有新的 episode 完成。每轮默认更新 critic 8 次、actor 2 次；batch 256，从最近 200 条完整 episode 内均匀采样窗口。每轮开始时固定可用轨迹视图，新到数据在下一轮纳入；即使采集端淘汰旧窗口，当前轮仍可完成采样。未完成、取消和 ring 中已丢失起始窗口的 episode 不作为新一轮训练数据。

`weight_sync_interval=1` 表示每完成一轮训练发布一次权重。推理 owner 在两次推理调用之间安装快照并确认接收，learner 收到确认后才继续下一轮；空闲时也会被唤醒接收权重，不必等待新的 episode 或客户端请求。已经返回给机器人的动作计划和对应回执保留原动作、原版本。actor 与 learner 使用独立模型和训练 RNG；训练失败会唤醒推理 owner 并传播错误。

`max_cycles=8000` 对应上游示例的训练轮次上限，默认最多 64000 次 critic 更新。达到上限后停止学习，服务端仍可用最后已同步的策略推理；结束服务时保存最终 checkpoint。调试时可显式设置 `--rlt.online.schedule=episode`，恢复每新增一个完整 episode 分配一轮训练的方式；这是本地可选模式，不是上游实机默认调度。

CPU 是本地部署的隔离默认，可指定独立 CUDA 设备；同一 GPU 上训练与 VLA 推理的时延需实际验证。正常关闭会完成当前训练轮次、解除权重确认等待并停止启动下一轮，随后保存 `outputs/piper_rlt_online/SESSION_UUID/final`。续训设置 `--rlt.online.resume_checkpoint=.../final`，不同时设置 `actor_checkpoint`；恢复 replay、优化器、梯度、RNG、已完成轮数及在线调度参数，新 session 的 episode ID 使用偏移避免冲突。续训默认沿用保存的调度；显式提供 `schedule`、`weight_sync_interval` 或 `max_cycles` 可覆盖相应设置，`max_cycles` 是包含已完成轮数的总上限。旧在线 checkpoint 没有调度类型时采用 `rlinf_async`，没有轮数时由 `optimization_step // update_epochs` 推算。精确恢复独立训练 RNG 要求 learner 的设备类型保持相同。

Checkpoint 同时保存 actor 是否可用：无初始 actor 时，未完成采集预热或只更新过 critic 的任务，重启后继续用冻结 VLA 采集，直到 actor 实际完成更新；显式加载的初始 actor 会保留可用状态。旧 checkpoint 缺少该标记时，仅在 actor 优化器记录了实际更新后启用 actor；旧版本中尚未更新的预训练 actor 无法与随机初始化区分，会继续预热。离线 checkpoint 转在线时，将保存的对应设备 RNG 状态迁入独立训练 RNG；若目标设备没有保存的 RNG 状态，则使用在线 `seed` 初始化。推理侧随机数消耗不会改变后续训练的随机数序列。

此改动对齐持续更新、训练轮次和阻塞式权重同步的调度顺序，使用本地线程与快照邮箱实现。无初始 actor 时的 frozen VLA 采集预热仍是本地流程；上游键盘切换参考/actor 的采集策略、Ray/FSDP 集群与分布式广播未复刻。严格同步接口使用 `rtc_prefix_steps=0`；远端三步 continuation 是 Piper 的额外执行约定，不属于本次调度对齐。

若要把匹配的同步 Stage 2 actor 用作 RTC 初始策略，需显式添加服务端参数 `--rlt.warmstart_stage2_actor=true`。这只迁移策略权重，RTC critics 和优化器仍从新状态开始；兼容性边界见[排错](#problems-stage-2-与远端-rtc)。

启动会先做不发运动命令的预热和时延测量。30 Hz、3 步 prefix 和默认 5 ms 余量对应 95 ms 预算。首个冷窗口还要求在客户端 `observation_max_age_s` 内开始执行，计时从初始观测中最老的传感器时间开始，包含推理和等待电机锁的时间；通过预热并不替代该检查。超时处理及参数边界见[排错](#problems-stage-2-与远端-rtc)。

<a id="workflow-4-同步采集接口与迁移"></a>

### 4. 同步采集接口与迁移

同步 Stage 2 采集是 `FrozenRLTFeatures`、`FixedWindowRollout`、`RobotWindowStep` 的 Python 接口，完整示例见[网站教程](../source/pi05.mdx#rlt-stage-2-actor-critic-and-fixed-execution-window-replay)。示例中的 `io`、`prepare`、`task_reward` 必须由应用提供，不是开箱即用的机器人采集命令；连接、复位和独占硬件由调用者管理。

代码迁移保留完整仓库与根环境文件；匹配基线上的增量文件清单见[服务器同步说明](../source/pi05.mdx#synchronizing-these-changes-to-a-training-or-inference-server)。必须一起携带 RLinf 模块的 `LICENSE` / `README.md`，不能只复制模型文件或用少数改动文件替换整个 `policies/` 目录。

<a id="problems"></a>

## checkpoint、LoRA、replay 与时延排错

<details>
<summary>展开checkpoint、LoRA、replay 与时延排错</summary>

这里整理已有模块 README、Pi0.5 教程和实现校验中的限制；它们不是一次真实机器人训练的故障日志。普通 Pi0.5 性能问题见[推理排错](../archive/diagnostics.md#performance)。

<a id="problems-rlinf-后端与-lora"></a>

### RLinf 后端与 LoRA

| 现象 / 条件 | 核对与处理 |
| --- | --- |
| MEM 配置被拒绝 | RLinf 后端没有实现 MEM；用不含 MEM 的完整 Pi0.5 checkpoint 对比后端，不能静默丢弃 MEM 参数 |
| 裸 RLinf checkpoint 配置加载失败 | 裸 `config.json` 不是 LeRobot 配置；显式提供匹配 horizon / features 的 `PI05Config`，使用对应 LeRobot processors / stats |
| strict loading 缺键、额外张量或形状错误 | 原生网络与转换后的全部有效张量都要匹配；其他 RLinf task-specific heads 不受支持，不应靠关闭 strict 绕过 |
| 跨后端加载未合并 adapter | 先保留 base 并合并为 full / merged checkpoint，再做转换；raw converter 不转换两种网络布局的未合并 LoRA |
| fused vision LoRA 的 dropout / bias 报错 | 这一路径要求 `lora_dropout=0`、`lora_bias=false`，初次包装、加载或增加 adapter 都检查；语言 MLP adapter 仍支持自己的 activation dropout |
| 两后端动作不完全相同 | RLinf 保留 exact GELU，参考 OpenPI 为 tanh 近似，混合精度 / 时间特征也有差异。应测量动作误差与任务表现，不能承诺逐位一致 |

关于 GELU 的上游背景保留于[原说明](https://github.com/RLinf/RLinf/issues/1725)。转换 parity 测试会对齐源 activation 以隔离权重布局变换，不能据此宣称与未经改动的 LeRobot 模型完全等价。

<a id="problems-stage-1-与-checkpoint"></a>

### Stage 1 与 checkpoint

| 现象 / 条件 | 核对与处理 |
| --- | --- |
| 没有 RLT 权重时是否会自动初始化 | 仅明确声明的普通 LeRobot PI05 base 可自动初始化；没有 LeRobot 配置的裸 native base 必须在加载 API 显式 `initialize_rlt=True` |
| 保存配置启用 RLT，但权重部分 / 全部缺失 | 视为损坏或不匹配的训练 checkpoint，non-strict core loading 也不会放过；恢复完整 checkpoint |
| native RLT 权重结构不匹配 | `rlt_embed_dim`、层数、head、MLP ratio、prefix 容量等需与保存配置一致；不是加载时随意调小的内存开关 |
| prefix 超出容量 | 224px 每相机 256 tokens；`rlt_image_only=false` 时再加 `tokenizer_max_length`。3 相机 + 200 tokens 为 968，4 相机为 1224，必须被 `rlt_prefix_seq_len` 覆盖 |
| RLT 训练显存大 | 上游默认 width 2048、encoder/decoder 各 2 层、MLP ratio 4 合计约 7.47 亿参数；FP32 参数 / 梯度 / Adam moments 约 11.1 GiB，尚未包含 VLA、激活和联合 PEFT 的 frozen copies |
| 开启 gradient checkpointing 仍不够 | 它只减少保存的激活，参数和优化器占用不变；更改结构需重新训练匹配模型，不能当作已有 checkpoint 的无损降配 |
| encoder-only 导出不能续训 | `rlt_inference_only=true` 的导出缺重建 decoder，只用于动作推理 / 特征提取；Stage 1 续训使用完整训练 checkpoint |

上述内存数值是教程中的结构估算，不是本机全尺寸训练实测值。

<a id="problems-stage-2-与远端-rtc"></a>

### Stage 2 与远端 RTC

| 现象 / 条件 | 核对与处理 |
| --- | --- |
| frozen feature identity 不匹配 | 当前 fingerprint 为 v2，覆盖模型、processors 和 bundled tokenizer。旧 identity 不能证明实际 tokenizer 来源，应重新计算匹配配置并重新采集 replay，不手工改名冒充兼容 |
| 缺 tokenizer bundle 或包含目录符号链接 | 旧 processors 需重新导出 tokenizer；目录符号链接需物化。Hub 输入需固定完整 commit revision |
| actor / replay 需要再次归一化 | 不应再次转换；它们已使用保存的 `io_contract`。特征身份、坐标与形状都必须匹配 |
| learner 没有可训练输入 | `--replay` 需非空 replay 文件或含已完成窗口的单一 session 目录；不是 LeRobotDataset / RECAP sidecar |
| `Legacy partial RLT replay` / 缺少 `planned_action` | replay v2 每窗口保存完整计划与实际回执。v1 仅每窗口均执行满 K 步时可自动升级；旧 replay 中不足 K 步的终止 / 截断窗口缺未执行计划，须重新采集，不能用零尾部冒充计划 |
| `Legacy RLT critic/optimizer checkpoints cannot resume` | 新 v3 使用上游 tanh actor / LayerNorm+tanh critics。旧 SiLU actor 也必须重训；使用兼容 replay 开始新训练，不传旧 actor；[迁移命令](#workflow-2-从已有-replay-训练或续训) |
| `io_contract` 不匹配 | 默认 `rlinf_env` 使用原始状态与环境动作；旧 replay 无此字段时表示 `vla_normalized`。二者不能混用或手工改标签。选择旧模式须明确 `--rlt.io_contract=vla_normalized` |
| `actor-checkpoint` / `hidden-dims` 不匹配 | 仅与 `--replay` 配合；保存的 actor 与 replay 须具有相同 frozen features、窗口和 RTC 约定。保留 actor 的维度与探索配置，显式 `--hidden-dims` 必须与保存值一致 |
| learner 续训参数被拒绝 | `--resume` 与 `--replay` 互斥；输出目录需新建；`--steps` 为追加更新数，`--discount` 不能覆盖续训中保存的值 |
| remote setup 被拒绝 | 仅支持 deployment 的 guided PI05；两端协议、policy fps、window / prefix 一致，满足 `0 < prefix_steps < execution_horizon`，模型 chunk 与客户端 `actions_per_chunk` 都覆盖 window + prefix |
| Stage 1 / actor 不适合远端加载 | Stage 1 必须 full / merged、RLinf 后端、启用 RLT，保存正确动作顺序与 processors；actor 必须属于同一 feature identity |
| 同步 Stage 2 actor 用于 RTC 时 schema 不匹配 | 仅可显式 `warmstart_stage2_actor=true` 做 policy-only 初始化；新增首层输入列置零，RTC critics / optimizers 从新状态开始。完整 replay / optimizer checkpoint 不跨 schema 续训 |
| reward provider 缺失 / 无效 | 选择 `manual` 或提供 `module:function` 回调返回 `RewardSignal`；加载校验在连接机器人前完成，执行步骤必须报告实际发送命令 |
| 预热测时超过 prefix 预算 | 启动有两次无运动预热和至少一次测量，最大 RTT 要小于 `prefix_steps / fps - budget_margin_s`。默认 30 Hz、3 步和 5 ms 余量为 95 ms；降低延迟、增大仍小于 window 的 prefix 或同时降低两端 policy fps |
| `RLT cold observation expired` | 首个计划必须在客户端 `observation_max_age_s` 内开始执行；从初始观测中最老的传感器时间计时，包含推理和电机锁等待。核对相机 / 观测采集时间、实际推理时延及电机锁占用；增大 RPC `request_timeout_s` 不会绕过该限制 |
| `fresh post-command sensors` / `reward observation predates` | 奖励观测的状态采集时间与最老相机时间，都必须不早于最后一次插值电机发送完成，且满足 `observation_max_age_s`。检查后台观测采集和相机帧更新；不能用旧图像搭配新状态。失败时动作可能已发送，但该步不调用奖励回调、不生成回执，需按执行失败恢复 |
| 推理失败后 prefix 未执行完 | prefix 的每个 policy step 开始前检查已完成响应，失败、异常或非法响应会中止后续策略步；若在当前步执行中收到失败，下一策略步才停止，该检查不在电机插值子步内 |
| 运行中超时、复位或取消 | 客户端不会延长已承诺 prefix 或静默重放不完整窗口；未完成数据丢弃，重新开始 episode。时间截断与真正 terminated 不同，需提供复位前最终观测 |

feature fingerprint v2、replay format v2、learner checkpoint v3 和 `io_contract` 分别校验不同约定，不能互相替代。

同步采集的动作版本更新只能发生在窗口之间；过期版本或中途替换被拒绝。`RobotWindowStep` 要求调用者独占已连接的 RobotIO，并提供观测准备 / 奖励回调；不会替调用者连接、复位或回零。取消 / deadline 在等待电机锁后、驱动写入前检查，不能撤销驱动已经开始的写操作。

远端 RLT 可显式启用 `rlt.online.enabled=true`；普通 RTC 不自动开启学习。默认 `rlinf_async` 调度在两条完整 episode 就绪后持续训练，不需要新的 episode 完成；每轮 8 次更新，默认每轮同步权重并等待推理 owner 确认。`max_cycles` 默认总上限 8000，续训时已完成轮数也计入；需要延长训练时显式提高此值。`schedule=episode` 是可选的旧式触发模式。停止服务会解除同步等待并保存当前轮完成后的状态。

调度顺序以本地线程和快照邮箱实现，未复刻上游集群部署、键盘 policy-switch 采集路由或分布式广播；无初始 actor 的 frozen VLA 预热及 RTC continuation 仍是本地约定。远端 RLT 仍不接入内置 DAgger、RECAP 或 trained RTC。原生 RLinf Stage 2 参数需要名称映射，不能直接当作本地 checkpoint 加载；sharded Stage 2 和真实 Piper 任务效果未验证。

<a id="problems-验证边界"></a>

### 验证边界

已有验证覆盖 miniature 真实网络的 mask / 梯度、processors round trip、完整 / PEFT 加载合并、encoder-only 导出、optimizer resume；Stage 2 覆盖真实 `RLTrainer` 更新、奖励 / mask、relative-action round trip、取消 / 复位和精确恢复。远端测试使用真实本地 gRPC 与 mock robot，覆盖 policy / motor 步数、回执、延迟结果、等待电机锁期间复位、journal 训练 / 续训，以及 miniature guided-sampler parity 和 CUDA Inductor 编译。

[逻辑回归测试](../../tests/rl/test_rlt_logic_fixes.py)还覆盖短成功窗口回报的跨窗口 bootstrap、实际执行前缀与计划尾部组合、v1 replay 升级边界、旧 actor 初始化新 critic，以及推理失败和冷启动观测过期时拒绝后续动作。

[运行时契约测试](../../tests/rl/test_rlt_runtime_contracts.py)覆盖一次 fingerprint 检查后的加载兼容性、独立动作坐标快照和最终回执不再解码新计划；[观测时序测试](../../tests/async_inference/test_rlt_freshness.py)覆盖最后一次电机发送后的状态 / 相机时间，以及开始与复位时的手工反馈接收边界。

这些测试验证软件契约，不代表已经测得 Piper 任务成功率、全尺寸训练显存或目标服务器全模型时延。

</details>
