# Pi0.5 模型训练

[返回手册首页](README.md)

同一页完成资源下载、guided / trained 选择、单卡 / 双卡训练和中断恢复。每条命令中的路径和 GPU 都需要按实际机器核对。

首次先下载资源 → 选择 RTC 模式并训练 → 查看 checkpoint → [部署评估](deployment.md)。新增数据开始新一轮微调，恢复中断才使用 resume。

本页章节：[首次下载 tokenizer、模型和数据](#downloads) · [guided / trained 与单卡 / 双卡完整配方](#train) · [恢复被中断的同一轮训练](#resume) · [整理训练检查点](#checkpoints) · [数据标记、统计量与续训排错](#problems) · [steps、epoch、batch 与学习率参考](#budget) · [策略选择与历史性能快照](#policy)。

按需展开章节；命令中的路径、设备和模型名称均需按实际情况核对。

<a id="downloads"></a>

## 首次下载 tokenizer、模型和数据

<details>
<summary>展开首次下载 tokenizer、模型和数据</summary>

在训练服务器的仓库根目录执行。按实际路径修改下面变量，然后只运行所需下载项；如 Hub 要求授权，先按[登录与排错](README.md#遇到问题)配置访问。

```bash
DATASET_NAMESPACE='sukasu403'
DATASET_BASE_DIR='/home/yzh/具身智能/训练数据'
BASE_MODEL_ROOT='/home/yzh/具身智能/基座模型/Lerobot'
```

**D1：下载 PaliGemma 资源，排除 `.safetensors` 权重文件。**

```bash
uv run --no-sync hf download google/paligemma-3b-pt-224 \
  --local-dir "${BASE_MODEL_ROOT}/paligemma-3b-pt-224" \
  --exclude "*.safetensors"
```

下载目录与训练配方的 `--policy.text_tokenizer_name` 一致。`"*.safetensors"` 保留引号，交给下载工具匹配。

**D2：下载训练数据集的 `v1.0` 版本。**

```bash
uv run --no-sync hf download "${DATASET_NAMESPACE}/shape-matching_89_with_dagger_30" \
  --local-dir "${DATASET_BASE_DIR}/shape-matching_89_with_dagger_30" \
  --repo-type dataset \
  --revision v1.0
```

训练这份下载的数据时，将[训练配方](#train)中的 `--dataset.repo_id` 改为 `"${DATASET_NAMESPACE}/shape-matching_89_with_dagger_30"`，替换原示例中的 `dagger_merged`；`--dataset.root` 已与上述下载目录一致。

**D3：下载 Pi0.5 基座模型。**

```bash
uv run --no-sync hf download lerobot/pi05_base \
  --local-dir "${BASE_MODEL_ROOT}/pi05_base"
```

基座模型保存在 `基座模型/Lerobot` 下；具体训练选择哪个起始模型，仍由执行命令中的 `--policy.pretrained_path` 指定。

</details>

<a id="train"></a>

## guided / trained 与单卡 / 双卡完整配方

所有命令在训练服务器的仓库根目录、同一个 Bash 终端执行。首次准备依赖：`uv sync --locked --inexact --extra pi05-training`。下方 `uv run --no-sync` 只运行已准备好的 `.venv`，不在启动时安装依赖。

按顺序设置路径、选择一种 RTC 模式，再执行单卡或双卡命令。两种模式共用下方完整命令，只改变训练前缀长度和输出名称；不要把所有方案一次执行。下载和中断续训见本手册的对应章节。

<a id="train-1-路径与数据准备"></a>

### 1. 路径与数据准备

先完成[环境准备](setup.md#install)，按需[下载模型与数据](#downloads)。修改下方示例路径；本页变量在本页定义，无需从其他页面复制变量。

```bash
DATASET_NAMESPACE='sukasu403'
DATASET_BASE_DIR='/home/yzh/具身智能/训练数据'
MODEL_ROOT='/home/yzh/具身智能/微调模型/Lerobot'
BASE_MODEL_ROOT='/home/yzh/具身智能/基座模型/Lerobot'
TRAIN_LOG_DIR='/home/yzh/具身智能/训练日志/Lerobot'

mkdir -p "$TRAIN_LOG_DIR"
```

`DATASET_NAMESPACE` 是数据集的用户名或组织名。每次执行时，修改下方命令中 `--dataset.repo_id` 的数据集名称、`--dataset.root` 的子目录、`--policy.pretrained_path` 的模型目录和 checkpoint，以及 `--policy.text_tokenizer_name` 的 tokenizer 子目录。`MODEL_ROOT` 同时用于读取起始模型和保存本轮模型，`RUN_NAME` 决定本轮输出子目录和日志文件名。

训练集的 `repo_id` 与本地 `root` 应指向同一份数据。现有命令保留 `dagger_merged` 的 repo_id 与 `shape-matching_89_with_dagger_30` 的本地目录示例；如果使用下载页的同名 Hub 数据集，应同时核对并替换 repo_id。

`intervention_sampling_ratio` 需要有效的 True / False 两组样本；只有纠正片段的全 True 数据不能直接启用混合采样。`use_pretrained_stats=true` 要求起始 checkpoint 带完整 processor 配置和统计量。原理见[训练架构](development/training.md#semantics)。

<a id="train-2-选择-rtc-模式"></a>

### 2. 选择 RTC 模式

下面两段只执行一段。切换模式时重新执行对应整段，再选择单卡或双卡命令。

<a id="train-guided-rtc"></a>

#### guided RTC

普通 Pi0.5 微调不训练动作前缀，部署时使用 guided RTC：

```bash
RTC_TRAINING_MAX_DELAY=0
RTC_RUN_TAG='guided'
```

<a id="train-trained-rtc"></a>

#### trained RTC

训练最大前缀长度 `D=25`，配套远端部署预算 `B=25`、触发阈值 `Q=25`、动作块 `C=50`。必须实际完成动作前缀训练，不能只修改已有 checkpoint 的配置后就使用 trained 推理。

```bash
RTC_TRAINING_MAX_DELAY=25
RTC_RUN_TAG='trained_delay25'
```

两种模式均显式设置 `chunk_size=50`。`RTC_RUN_TAG` 只用于输出名称，实际训练行为由 `RTC_TRAINING_MAX_DELAY` 传给 `policy.rtc_training_max_delay`。

<a id="train-现有四条配方的差别"></a>

<a id="train-3-选择单卡或双卡"></a>

### 3. 选择单卡或双卡

| 设置 | 单卡 | 多卡 |
| --- | --- | --- |
| GPU | `4` | `4,5`，共 2 张 |
| 每卡 batch size | `32` | `16` |
| 梯度累积 | `1` | `1` |
| 有效总 batch size | `32` | `32` |
| 训练步数 | `10000` | `20000` |
| 干预数据目标采样比例 | `0.3` | `0.5` |
| 学习率 / 最终学习率 | `5e-6` / `5e-7` | 使用当前 Pi0.5 默认值 |

单卡、多卡使用不同的训练设置，因此两者不仅是 GPU 数量不同。在当前 `policy.type=pi05` 配置下，多卡默认学习率为 `2.5e-5`、最终学习率为 `2.5e-6`。如需做相同配置的单卡与多卡对照，应同时对齐步数、采样比例、学习率和调度参数。

<a id="train-single-gpu"></a>

<a id="train-单卡guided-t1--trained-t3"></a>

#### 单卡（guided T1 / trained T3）

```bash
RUN_NAME="pi05_shape_matching_${RTC_RUN_TAG:?先选择 RTC 模式}_single_b32_s10000_ratio30_lr5e-6"

CUDA_VISIBLE_DEVICES=4 nohup uv run --no-sync lerobot-train \
  --dataset.repo_id="${DATASET_NAMESPACE}/dagger_merged" \
  --dataset.root="${DATASET_BASE_DIR}/shape-matching_89_with_dagger_30" \
  --policy.type=pi05 \
  --policy.pretrained_path="${MODEL_ROOT}/pi0.5_shapeMatching_b32_s20000/checkpoints/020000/pretrained_model" \
  --policy.text_tokenizer_name="${BASE_MODEL_ROOT}/paligemma-3b-pt-224" \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.chunk_size=50 \
  --policy.n_action_steps=50 \
  --policy.rtc_training_max_delay="${RTC_TRAINING_MAX_DELAY:?先选择 RTC 模式}" \
  --policy.optimizer_lr=5e-6 \
  --policy.scheduler_decay_lr=5e-7 \
  --policy.scheduler_decay_steps=10000 \
  --steps=10000 \
  --output_dir="${MODEL_ROOT}/${RUN_NAME}" \
  --job_name="$RUN_NAME" \
  --batch_size=32 \
  --accelerator.gradient_accumulation.steps=1 \
  --num_workers=8 \
  --save_freq=1000 \
  --wandb.enable=true \
  --wandb.disable_artifact=true \
  --seed=1000 \
  --use_pretrained_stats=true \
  --intervention_sampling_ratio=0.3 \
  > "$TRAIN_LOG_DIR/$RUN_NAME.log" 2>&1 &

TRAIN_PID=$!
echo "训练进程 PID：$TRAIN_PID"
```

<a id="train-multi-gpu"></a>

<a id="train-双卡guided-t2--trained-t4"></a>

#### 双卡（guided T2 / trained T4）

```bash
RUN_NAME="pi05_shape_matching_${RTC_RUN_TAG:?先选择 RTC 模式}_multi_b32_s20000_ratio50"

CUDA_VISIBLE_DEVICES=4,5 nohup uv run --no-sync torchrun \
  --standalone \
  --nproc-per-node=2 \
  --module lerobot.scripts.lerobot_train \
  --dataset.repo_id="${DATASET_NAMESPACE}/dagger_merged" \
  --dataset.root="${DATASET_BASE_DIR}/shape-matching_89_with_dagger_30" \
  --policy.type=pi05 \
  --policy.pretrained_path="${MODEL_ROOT}/pi0.5_shapeMatching_b32_s20000/checkpoints/020000/pretrained_model" \
  --policy.text_tokenizer_name="${BASE_MODEL_ROOT}/paligemma-3b-pt-224" \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.chunk_size=50 \
  --policy.n_action_steps=50 \
  --policy.rtc_training_max_delay="${RTC_TRAINING_MAX_DELAY:?先选择 RTC 模式}" \
  --steps=20000 \
  --output_dir="${MODEL_ROOT}/${RUN_NAME}" \
  --job_name="$RUN_NAME" \
  --batch_size=16 \
  --accelerator.gradient_accumulation.steps=1 \
  --num_workers=8 \
  --save_freq=1000 \
  --wandb.enable=true \
  --wandb.disable_artifact=true \
  --seed=1000 \
  --use_pretrained_stats=true \
  --intervention_sampling_ratio=0.5 \
  > "$TRAIN_LOG_DIR/$RUN_NAME.log" 2>&1 &

TRAIN_PID=$!
echo "训练进程 PID：$TRAIN_PID"
```

双卡配方每卡 batch 为 16，有效总 batch 为 32。改变卡数时，同时修改 `CUDA_VISIBLE_DEVICES`、`--nproc-per-node` 和每卡 `--batch_size`。有效总 batch = 每卡 batch × 卡数 × 梯度累积步数。

<a id="train-4-查看进度和取出模型"></a>

### 4. 查看进度和取出模型

启动后在同一终端执行：

```bash
tail -f "$TRAIN_LOG_DIR/$RUN_NAME.log"
```

`Ctrl+C` 只退出日志查看，后台训练继续运行。每轮新训练使用新的 `RUN_NAME`，避免覆盖日志或复用已有输出目录；可在命令中的名称末尾追加轮次。单卡示例输出到 `${MODEL_ROOT}/${RUN_NAME}/checkpoints/010000/pretrained_model`，双卡示例对应 `checkpoints/020000/pretrained_model`。把所选完整 checkpoint 路径填入[部署客户端](deployment.md#start)的 `--pretrained_name_or_path`；该路径由推理服务器读取。

<a id="resume"></a>

## 恢复被中断的同一轮训练

<details>
<summary>展开恢复被中断的同一轮训练</summary>

本页用于恢复被中断的训练，包括优化器、调度器、步数和采样状态。用新增数据开始下一轮微调时，使用[训练指南](#train)并选择 [guided](#train-guided-rtc) 或 [trained](#train-trained-rtc) 模式，不要套用这里的 `resume=true`。

在训练服务器的仓库根目录运行。先把路径改成要恢复的 checkpoint；该目录必须保留完整的 `pretrained_model` 和同级 `training_state`，只有模型权重不能恢复训练状态。

```bash
TRAIN_CONFIG='/path/to/dagger_round_2/checkpoints/001000/pretrained_model/train_config.json'
```

<a id="resume-单卡"></a>

### 单卡

下面沿用单卡配方的 GPU 4，按实际机器调整可见设备：

```bash
CUDA_VISIBLE_DEVICES=4 uv run --no-sync lerobot-train \
  --config_path="$TRAIN_CONFIG" \
  --resume=true
```

<a id="resume-多卡"></a>

### 多卡

保留原训练的数据并行规模。下面对应原双卡配方，不要直接用它恢复其他规模的任务：

```bash
CUDA_VISIBLE_DEVICES=4,5 uv run --no-sync torchrun \
  --standalone \
  --nproc-per-node=2 \
  --module lerobot.scripts.lerobot_train \
  --config_path="$TRAIN_CONFIG" \
  --resume=true
```

`steps` 从保存的训练配置恢复，表示目标总循环步数，不是追加步数。例如 checkpoint 在 1000 步、目标为 2715 步，则继续剩余 1715 步。如需修改目标总步数，显式添加 `--steps=目标总步数`，同时核对学习率调度计划。

复现同一采样序列需要保持代码 / sampler 版本、数据及顺序 / 标记、筛选条件、seed、ratio、每卡 batch size 和数据并行进程数一致。旧版本 sampler 的 checkpoint 不能承诺恢复旧版本原本会取到的后续序列。详细边界见 [训练架构](development/training.md#semantics-续训与采样位置)。

</details>

<a id="checkpoints"></a>

## 整理训练检查点

<details>
<summary>展开检查点保留规则与清理命令</summary>

工具位于 [`yzh/training_tools/cleanup_checkpoints.py`](../src/lerobot/yzh/training_tools/cleanup_checkpoints.py)。从仓库根目录运行，必须显式指定本轮训练的 `checkpoints` 目录；默认只预览，并保留步数为 5000 倍数的目录：

```bash
CHECKPOINTS='/path/to/run/checkpoints'
uv run --no-sync python -m lerobot.yzh.training_tools.cleanup_checkpoints \
  --checkpoints "$CHECKPOINTS" --keep-every 5000
```

`--keep-every` 必须是正整数，可按实际保留间隔调整。仅处理指定目录的直接子目录，目录名须全部为 ASCII 数字；前导零不影响步数。普通文件、符号链接及其他名称的目录会跳过；最新一步没有额外豁免，若步数不是间隔的倍数也会列入清理。

确认预览中的待删除目录后，用相同参数添加 `--delete`：

```bash
uv run --no-sync python -m lerobot.yzh.training_tools.cleanup_checkpoints \
  --checkpoints "$CHECKPOINTS" --keep-every 5000 --delete
```

每次删除的是完整 checkpoint 目录，包括其中的权重和训练状态。清理前结束该目录的训练写入，并保留仍需部署或续训的 checkpoint；工具不会重写 `last` 等符号链接。

</details>

<a id="problems"></a>

## 数据标记、统计量与续训排错

<details>
<summary>展开数据标记、统计量与续训排错</summary>

本页用于核查训练是否按预期读取数据与配置；实验预算见 [训练实验记录](archive/experiments.md#local-sft)。

<a id="problems-8-数据要求和启动日志"></a>

<a id="problems-数据要求和启动日志"></a>

### 数据要求和启动日志

比例采样要求：非 streaming 数据集；`intervention` 已声明并保存为 `dtype=bool, shape=(1,)`；经过训练/验证划分、episode 筛选和支持的帧过滤后，两组都非空；`0 < ratio < 1`，batch size 为正数。

合并原示范时，如果缺少标记，可以用数据合并工具的 `fill_missing_intervention=true` 填充 `False`。这是合并步骤的设置，不是 `lerobot-train` 参数。只有干预组的数据无法使用这个双组采样器；如果本来只打算训练单一组，关闭比例采样即可。

启动时应能看到：

```text
Loading normalization statistics from pretrained policy: ...
Intervention sampling (probabilistic): ... non-intervention frames, ... intervention frames.
Within each group: shuffle without replacement, reshuffle only on exhaustion; unfinished group cycles continue across epochs.
Per-sample probabilities: 0.7 non-intervention, 0.3 intervention ...
```

固定配额模式则会显示每批的两组样本数。`use_pretrained_stats=false` 不会打印上面的旧统计量提示。评估 dataloader 不使用这个比例采样器，保留评估数据本来的分布。

<a id="problems-常见配置误解"></a>

### 常见配置误解

| 现象或疑问 | 核查方法 |
| --- | --- |
| 模型权重加载成功但动作尺度变了 | 检查完整 processor 配置/状态，以及 `use_pretrained_stats`；加载权重本身不等于保留统计量 |
| 干预组为空或无法创建比例采样器 | 检查布尔标记、筛选与验证集划分；只有全 True 的纠正集不能直接做两组混采 |
| 每个 batch 的干预数不同 | 查看每卡 `batch_size × ratio` 是否为整数；概率模式只保证期望比例 |
| 日志 `epch` 大于 1 但某些帧尚未出现 | 日志按总曝光数折算；虚拟 epoch 和组内完整遍历是不同计数 |
| 开启 padding mask 后报缺少 `action_is_pad` | 检查数据/预处理是否保留该字段；不要将 mask 静默关掉来掩盖缺失 |
| resume 后步数理解不一致 | `steps` 是整轮目标总步数；不是从当前 checkpoint 额外训练的步数 |
| resume 的采样顺序变化 | 保持 sampler 版本、数据及顺序/标记、筛选、seed、ratio、每卡 batch 和并行规模一致 |

`sample_weighting=null` 与 uniform 权重并不等价：样本有效长度不同时，有效动作元素均值和逐样本均值不同。比例采样也不自动加 loss 权重。公式、反例及回归测试见 [训练 loss 说明](development/training.md#semantics-10-loss-来源与-padding-mask)。

</details>

<a id="budget"></a>

## steps、epoch、batch 与学习率参考

<details>
<summary>展开steps、epoch、batch 与学习率参考</summary>

以下由原 `AGENT_GUIDE.md` 第 7 节拆出，经验范围并非所有策略通用的收敛保证。

Use epochs and sample exposure to interpret the step budget. The ranges below are the original guide’s starting heuristics; convergence and useful training duration must be checked for the actual task.

<a id="budget-rule-of-thumb"></a>

### Rule of thumb

- **Typical total: 5–10 epochs.** Start at 5, eval, then decide if more helps.
- Very small datasets (< 30 episodes) may want slightly more epochs — but first, **collect more data**.
- VLAs with a pretrained vision backbone typically need **fewer** epochs than training from scratch.

<a id="budget-steps--epochs-conversion"></a>

### Steps ↔ epochs conversion

```text
samples_per_loop_step = per_device_batch_size * data_parallel_world_size
total_frames         = sum of usable frames over all episodes
loop_steps_per_epoch ≈ ceil(total_frames / samples_per_loop_step)
total_loop_steps     ≈ epochs * loop_steps_per_epoch

effective_batch_size = samples_per_loop_step * gradient_accumulation_steps
optimizer_updates    ≈ total_loop_steps / gradient_accumulation_steps
```

本地 `lerobot-train --steps` 计数的是读取 micro-batch 的训练循环步数，填写 `total_loop_steps`，不能把梯度累积后的优化器更新次数直接代入。普通采样下上式是近似值，尾批、丢弃帧和分布式补齐会影响精确步数；干预比例采样的两组曝光另见 [训练架构](development/training.md#semantics)。

Single-GPU examples for `--batch_size=8` and no gradient accumulation:

| Dataset size            |  Frames | Steps / epoch | 5 epochs | 10 epochs |
| ----------------------- | ------: | ------------: | -------: | --------: |
| 50 eps × 30 s @ 30 fps  |  45,000 |        ~5,625 |      28k |       56k |
| 100 eps × 30 s @ 30 fps |  90,000 |       ~11,250 |      56k |      113k |
| 300 eps × 30 s @ 30 fps | 270,000 |       ~33,750 |     169k |      338k |

Pass the resulting total with `--steps=<N>`; eval at intermediate checkpoints (`outputs/train/.../checkpoints/`).

<a id="budget-per-policy-starting-points-single-task-50-episodes"></a>

### Per-policy starting points (single-task, ~50 episodes)

| Policy         | Batch | Steps (first run) | Notes                                                             |
| -------------- | ----: | ----------------: | ----------------------------------------------------------------- |
| `act`          |  8–16 |           30k–80k | Usually converges under 50k for single-task.                      |
| `diffusion`    |  8–16 |          80k–150k | Benefits from longer training than ACT.                           |
| `smolvla`      |   4–8 |           30k–80k | Pretrained VLM → converges fast.                                  |
| `pi0` / `pi05` |   1–4 |           30k–80k | Memory-bound; use gradient accumulation for effective batch ≥ 16! |

<a id="budget-batch-size-guidance"></a>

### Batch size guidance

- **Bigger batch is preferable** for stable gradients on teleop data.
- If GPU memory is the bottleneck, use **gradient accumulation** to raise _effective_ batch without raising peak memory.
- Scale **learning rate** gently with batch; most LeRobot defaults work fine for a 2–4× batch change.

<a id="budget-scale-lr-schedule--checkpoints-with---steps"></a>

### Scale LR schedule & checkpoints with `--steps`

当前 `CosineDecayWithWarmupSchedulerConfig` 在训练总步数小于配置的 decay 步数时，会自动按比例缩短 warmup 和 decay；SmolVLA 使用这一调度器。缩短训练时先核对 `Auto-scaling LR scheduler` 日志和最终配置，不能假定未手动改 decay 就不会衰减。不同策略可能使用不同调度器，实现见 [schedulers.py](../src/lerobot/optim/schedulers.py)。

需要明确控制实验设置时，可以显式指定 decay 和保存间隔。例如下面的片段用于支持这些字段的策略：

```bash
uv run --locked lerobot-train ... \
  --steps=5000 \
  --policy.scheduler_decay_steps=5000 \
  --save_freq=5000
```

同时核对 warmup 在短训练中所占比例。`save_freq` 按需要评估的间隔设置（例如每 1k–5k 个循环 step 保存）；保存频率不会因学习率调度器自动缩放而自动调整。

For checkpoint statistics, intervention sampling and resume semantics, see [training architecture](development/training.md#semantics). Complete Piper recipes are maintained in [training workflows](#train).

<a id="budget-smolvla-unfreeze-the-vision-encoder-for-real-gains"></a>

### SmolVLA: unfreeze the vision encoder for real gains

SmolVLA ships with `freeze_vision_encoder=True`. Unfreezing usually **improves performance substantially** on specialized tasks, at the cost of more VRAM and slower steps. Enable with:

```bash
uv run --locked lerobot-train ... --policy.type=smolvla \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false
```

<a id="budget-signals-to-stop--keep-going"></a>

### Signals to stop / keep going

- Compare intermediate checkpoints on the task; a flat training loss alone is not a sufficient stopping rule.
- If loss keeps falling, check whether task success also improves before extending the budget.

上述带 `...` 的命令只是参数片段，需要合并到完整训练命令。干预比例采样下，一个虚拟 epoch 不等于每组样本刚好遍历一次；两组的曝光预算见 [训练架构](development/training.md#semantics) 与 [历史实验](archive/experiments.md#local-sft)。

</details>

<a id="policy"></a>

## 策略选择与历史性能快照

<details>
<summary>展开策略选择与历史性能快照</summary>

以下内容迁自原 `AGENT_GUIDE.md` 第 6 节，保留原有测量条件。这是既有参考快照，本次整理没有重新测量；不用于保证当前机器的显存占用或训练耗时。

Match the policy to the user's **GPU memory** and **time budget**. Numbers below come from an internal profiling run (one training update per policy). They are **indicative only** — see caveats.

<a id="policy-profiling-snapshot-indicative"></a>

### Profiling snapshot (indicative)

Training duration depends on the task and dataset; see [training budgets](#budget).

> **Human-facing version:** the [Compute Hardware Guide](source/hardware_guide.mdx) reuses the table below and adds a cloud-GPU tier guide and a Hugging Face Jobs pointer.

| Policy      | Batch | Update (ms) | Peak GPU mem (GB) | Best for                                                                                         |
| ----------- | ----: | ----------: | ----------------: | ------------------------------------------------------------------------------------------------ |
| `act`       |     4 |    **83.9** |          **0.94** | First-time users, laptops, single-task. Fast and reliable.                                       |
| `diffusion` |     4 |       168.6 |              4.94 | Multi-modal action distributions; needs mid-range GPU.                                           |
| `smolvla`   |     1 |       357.8 |              3.93 | Language-conditioned, multi-task, small VLA. **Unfreeze vision encoder for big gains** (see [training budgets](#budget)). |
| `xvla`      |     1 |       731.6 |             15.52 | Large VLA, multi-task.                                                                           |
| `wall_x`    |     1 |       716.5 |             15.95 | Large VLA with world-model objective.                                                            |
| `pi0`       |     1 |       940.3 |             15.50 | Strong large VLA baseline (Physical Intelligence).                                               |
| `pi05`      |     1 |      1055.8 |             16.35 | Newer π policy; similar footprint to `pi0`.                                                      |

**Critical caveats:**

- **Optimizer:** measured with **SGD**. LeRobot's default is **AdamW**, which keeps extra optimizer state → **peak memory will be noticeably higher** with the default, especially for `pi0`, `pi05`, `wall_x`, `xvla`.
- **Batch size:** the large policies were profiled at batch 1. In practice use a **larger batch** for stable training (see [batch size guidance](#budget-batch-size-guidance)). Memory scales roughly linearly with batch.

<a id="policy-decision-rules"></a>

### Decision rules

- **< 8 GB VRAM (laptop, 3060, M-series Mac):** → `act`. Maybe `diffusion` if you have ~6–8 GB free.
- **12–16 GB VRAM (4070/4080, A4000):** → `smolvla` with defaults, or `act`/`diffusion` with larger batch. `pi0`/`pi05`/`wall_x`/`xvla` feasible only with small batch + gradient accumulation.
- **24+ GB VRAM (3090/4090/A5000):** → any policy. Prefer `smolvla` (unfrozen) for multi-task; `act` for single-task grasp-and-place (still often the best ROI). Could experiment with `pi0` or `pi05` or `xvla`
- **80 GB (A100/H100):** → any, with healthy batch. `pi05`, `xvla`, `wall_x` become comfortable.
- **CPU only:** → don't train here. Use Google Colab (see [`docs/source/notebooks.mdx`](source/notebooks.mdx)) or a rented GPU.

</details>
