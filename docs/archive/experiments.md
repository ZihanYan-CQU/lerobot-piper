# 历史记录：训练实验与 Evo-RL 对照

[返回手册首页](../README.md)

保留原日期、数据规模、论文和模型卡证据。历史命令用于追溯实验，新训练从[训练手册](../training.md)开始。

按需要展开记录；其中的步数和数据比例不能直接视为新任务的默认值。

本页章节：[2026-10-04 / 16：本地 SFT2 数据预算与实验配方](#local-sft) · [2026-10-16：Evo-RL 前两轮 SFT 对照](#evo-rl)。

按需展开章节；命令中的路径、设备和模型名称均需按实际情况核对。

<a id="local-sft"></a>

## 2026-10-04 / 16：本地 SFT2 数据预算与实验配方

<details>
<summary>展开2026-10-04 / 16：本地 SFT2 数据预算与实验配方</summary>

本页是 2026-10-04/16 的本地数据审计、历史实验配方和后续工程建议。数据集名称、17,375 个干预帧、2,715 steps、学习率和单卡 batch 都属于该次对照条件，不能作为新的数据或硬件配置的默认值。原文未声称这些参数已取得最佳任务效果；本次整理也未重新读取远端训练配置、复验数据或执行训练。

公开实验的固定来源和论文/模型卡区别见 [Evo-RL 前两轮 SFT 调研](#evo-rl)。日常完整命令统一维护在训练流程。

<a id="local-sft-6-用当前合并数据理解比例和曝光次数"></a>

<a id="local-sft-用当前合并数据理解比例和曝光次数"></a>

### 用当前合并数据理解比例和曝光次数

2026-10-04 本地数据集元数据为：

| 数据 | episodes | 帧数 |
| --- | --- | --- |
| `block/shape-matching_89` | 89 | 117,485 |
| `block/dagger_merged` | 30 | 17,375，全部标为干预 |
| `block/shape-matching_89_with_dagger_30` | 119 | 134,860 |

以下假设没有划出验证集、没有额外过滤帧，且沿用这两组标记；实际训练以启动日志里的两组有效帧数为准。

不设置比例时，干预帧的自然占比约为 `17375 / 134860 = 12.88%`。设置 30% 后，相同抽样预算下，干预组预期曝光次数约为自然采样时的 `30% / 12.88% ≈ 2.33` 倍。

单个数据并行进程时，三个配置的虚拟 epoch 对比如下：

| 每卡 batch / ratio | 模式 | 总抽样次数 | A 抽取次数 | B 抽取次数 |
| --- | --- | --- | --- | --- |
| 8 / 0.3 | probabilistic | 134,864 | 期望约 94,405 | 期望约 40,459 |
| 10 / 0.3 | fixed | 167,840 | 117,488 | 50,352 |
| 8 / 0.5 | fixed | 234,976 | 117,488 | 117,488 |

概率模式第一种设置中，A 的预期抽取次数少于 117,485，所以一个虚拟 epoch 通常还走不完 A 的第一轮；B 则已经平均走了约 2.33 轮。下一 epoch 会继续剩下的队列。

第二种设置虽然仍是 30%，但因为每批固定 7A+3B，并按固定模式计算长度，一个虚拟 epoch 的总抽样次数更多。不同配置的“一次 epoch”不能当作等量训练。相同 step 下若 batch size 不同，抽样总量和有效 batch 也不同。

30% 是已有示例配置；对照 Evo-RL 的 SFT + Int. 时，建议先用 50%。采样比例本身不保证解决犹豫、夹爪行为或成功率问题。比较 checkpoint 时，仍应使用一致的任务评估条件。

<a id="local-sft-7-常用命令"></a>

<a id="local-sft-7-历史-sft2-对照配方2026-10-16"></a>

<a id="local-sft-历史-sft2-对照配方2026-10-16"></a>

### 历史 SFT2 对照配方（2026-10-16）

以下保留 2026-10-16 的实验命令，以便核对参数。日常启动和断点续训请使用 [训练流程](../training.md#train)。以下以普通、完整的 policy checkpoint 为例；步数按干预曝光预算计算，不代表已验证的最佳停止点。

<a id="local-sft-71-从旧模型开始一轮纠错微调对齐-evo-rl-的-sft--int-loss"></a>

<a id="local-sft-从旧模型开始一轮纠错微调对齐-evo-rl-的-sft--int-loss"></a>

#### 从旧模型开始一轮纠错微调：对齐 Evo-RL 的 SFT + Int. loss

以下按已核对的 17,375 个干预帧、单卡 batch=32 计算，目标为 2.5 个干预起点曝光 epochs。从采集这批干预时使用的 SFT1 checkpoint 开始。

```bash
uv run --locked --extra pi05-training lerobot-train \
  --policy.path=/path/to/base_run/checkpoints/020000/pretrained_model \
  --dataset.repo_id=block/shape-matching_89_with_dagger_30 \
  --dataset.root=/path/to/shape-matching_89_with_dagger_30 \
  --use_pretrained_stats=true \
  --intervention_sampling_ratio=0.5 \
  --sample_weighting=null \
  --policy.mask_action_padding_loss=true \
  --policy.rtc_training_max_delay=0 \
  --policy.optimizer_lr=2.5e-6 \
  --policy.scheduler_decay_lr=2.5e-7 \
  --policy.scheduler_warmup_steps=200 \
  --policy.scheduler_decay_steps=2715 \
  --batch_size=32 \
  --accelerator.gradient_accumulation.steps=1 \
  --seed=1000 \
  --resume=false \
  --steps=2715 \
  --save_freq=500 \
  --policy.push_to_hub=false \
  --wandb.enable=false \
  --output_dir=outputs/train/dagger_round_2
```

新一轮 `resume=false` 需要使用新的输出目录。模型从旧权重开始，优化器、调度器和训练步数重新开始。

200 步 warmup 沿用公开 D3 干预实验；本地总长度较短，其占比更高。这里对齐的是 loss、混合比例和干预曝光预算，不是完整数值复现：公开 D3 使用 8 卡、全局 batch=64、FP32 且关闭 AMP；上面命令单卡 batch=32，dtype 沿用原 checkpoint（首轮命令记录为 BF16）。直接对照 Evo-RL 时关闭训练 RTC；若要继续训练 RTC，需要单独标记该实验。

<a id="local-sft-72-在上面的命令中切换采样设置"></a>

<a id="local-sft-在上面的命令中切换采样设置"></a>

#### 在上面的命令中切换采样设置

| 想要的行为 | 替换参数 |
| --- | --- |
| 每批严格 7A+3B | `--batch_size=10 --intervention_sampling_ratio=0.3` |
| 每批严格 4A+4B | `--batch_size=8 --intervention_sampling_ratio=0.5` |
| 数据自然比例，保留旧统计量 | `--intervention_sampling_ratio=null`，保留 `--use_pretrained_stats=true` |
| 改用当前数据集统计量 | `--use_pretrained_stats=false`，保留采样参数 |

每项是替换原参数，不是在同一条命令中保留两个相互冲突的值。从保存的配置开始时，显式传 `null` 可清除其中已有的采样比例。

改变 batch、干预比例或数据量后，必须按[本地数据量与 2.5 epochs 的步数](#local-sft-11-本地数据量与-25-epochs-的步数)重新计算 `steps`，并同步修改 `policy.scheduler_decay_steps`；不能继续照抄 2715。

<a id="local-sft-11-本地数据量与-25-epochs-的步数"></a>

<a id="local-sft-本地数据量与-25-epochs-的步数"></a>

### 本地数据量与 2.5 epochs 的步数

2026-10-16 直接读取本机 `/home/cpy/.cache/huggingface/lerobot/block` 下的 metadata 和 Parquet 核对：

| 数据 | episodes / 连续段 | 帧数 | 30 FPS 时长 |
| --- | ---: | ---: | ---: |
| `shape-matching_89` 原示范 | 89 | 117,485 | 65 分 16 秒 |
| `dagger_merged` 纯干预 | 30 | 17,375 | 9 分 39 秒 |
| `shape-matching_89_with_dagger_30` 合并集 | 119 | 134,860 | 74 分 55 秒 |

30 个干预段全部为 `intervention=True`，没有段内交回策略的转折；长度最短 395、中位数 542、最长 971 帧，没有不足 50 帧的段。这与“接管持续到任务结束”的当前采集方式一致。实际视频内容和任务成败没有通过本次计数审计确认。

即便整段长于 chunk，靠近尾部采样仍会 padding。在 H=50、所有起点均匀取样时，干预池约 4.23% 的动作时间位置为 padding，原示范约 1.86%，1:1 混合约 3.04%。因此 mask 是应补齐的实现差异，但现有数据不支持“极短片段的大量 padding 是退化主因”这一结论。

本项目 `steps` 计 micro-batch 循环次数。设 `B_loop = 每卡batch × 数据并行进程数`，`p` 为干预比例，`N_int` 为实际可采样的干预起点数：

```text
干预曝光 epochs = steps × B_loop × p / N_int
steps = ceil(2.5 × N_int / (B_loop × p))
```

这里是起点采样曝光，不是每个动作作为 chunk 内目标出现的次数；也不是混合数据集日志中的 `epch`。有筛选或验证集时，先从 N_int 中扣除对应帧。有梯度累积时不要再给 B_loop 乘累积次数；若需要完整更新结束后停止，把 steps 向上对齐到累积次数的倍数。

对当前 N_int=17,375：

| B_loop | p=0.5 的 steps | p=0.3 的 steps（期望曝光） |
| ---: | ---: | ---: |
| 8 | 10,860 | 18,099 |
| 16 | 5,430 | 9,050 |
| 32 | **2,715** | **4,525** |
| 64 | 1,358 | 2,263 |

batch=32、p=0.5 每步严格 16 个干预，2715 步抽取 43,440 个干预起点，对应 2.50014 epochs；同样抽取 43,440 个原示范起点，只额外回放约 0.370 个示范 epochs。

首轮命令记录为单卡、batch=32、无梯度累积、20,000 steps。按全部 117,485 帧都参与训练计算：`20000 × 32 / 117485 = 5.4475`，即约 **5.45 个示范曝光 epochs**。这高于论文基线的 2.5，但单凭 epoch 数不能判断过拟合；实际 run 若有筛选或不同 batch，应以其保存配置重算。

建议先用当前数据完成一次上述对照，再以有效人工控制量 **30 分钟**为第一采集目标；若主要失败类型仍缺少多样纠正，再扩到 **60 分钟**。这是本项目的分阶段工程建议，不是论文证明的最低数据量：

| 干预池目标 | 总帧数（30 FPS） | 比当前新增 | 单卡 batch=32、p=0.5、2.5 epochs 的 steps |
| --- | ---: | --- | ---: |
| 当前 | 17,375 | — | 2,715 |
| 30 分钟 | 54,000 | 36,625 帧，约 20 分 21 秒 | 8,438 |
| 60 分钟 | 108,000 | 90,625 帧，约 50 分 21 秒 | 16,875 |

优先补不同初始位置、物体姿态、失败阶段及恢复方式，避免仅靠人工一直完成简单尾段来凑时长。Evo-RL D3 的约 63 分钟分为 748 个短人工段，本地是 30 个平均约 19 秒的长段；两者 episode 数不能直接比较，独立失败恢复的覆盖也需单独记录。新增数据应来自实际待改进策略，并保留来源 checkpoint 与结果标签。

<a id="local-sft-12-当前采样器与-evo-rl-的差异"></a>

<a id="local-sft-当前采样器与-evo-rl-的差异"></a>

### 当前采样器与 Evo-RL 的差异

| 项目 | Evo-RL 公开 D3 补丁 | 本项目 |
| --- | --- | --- |
| 两个数据池 | 原示范 A + 单独提取的纯人工片段 B | 按帧的 `intervention=False/True` 分组 |
| 组间比例 | A/B 交替；偶数 batch 下严格 1:1 | batch×ratio 为整数时固定配额，否则按概率选择组 |
| 组内抽样 | shuffle 后不放回，耗尽重洗 | 相同，额外保留跨虚拟 epoch 尚未取完的组内顺序 |
| 比例与恢复 | 该补丁固定 1:1 | 任意合法比例，并支持确定的采样位置恢复 |

对当前合并集，False 池恰好是原示范，True 池恰好是纯人工段；在 batch=32、ratio=0.5 时，两者主要训练语义相同。本项目实现更适合继续维护，建议保留，先用 p=0.5 对齐参考配置，再固定干预曝光量比较 p=0.3。没有依据认为换成它的交替索引顺序就会提升成功率。固定配额能保证每批来源比例，但不保证比概率混合获得更高最终成功率。

若以后合并完整自主 rollout，False 池会含策略动作，便不再等于专家示范；人工起点也可能产生跨回交边界的 chunk。应先导出纯人工连续段作为训练 episode，保持原示范池独立。采样比例只决定起点来源，不会自动做来源过滤或 loss 加权。[采样与 loss 复现补丁](https://huggingface.co/Elvinky/pi05-piperx-3h-intervention-1to1-mask-8884s-seed1000-fp32/blob/c1898a9ff5b3350aefa7fd0a7cfcc0528498dae0/reproducibility/intervention_training.patch)

<a id="local-sft-13-是否支持一次-rollout-内多次接管"></a>

<a id="local-sft-是否支持一次-rollout-内多次接管"></a>

### 是否支持一次 rollout 内多次接管

当前“接管直到任务结束”是有效的采集方式。由于每次人工窗口单独保存为 episode，只需记录人工起点和 episode 结束，不必先实现多次切换才能训练；末尾 padding mask 仍然需要。

为了减少重复复位和人工完成容易尾段，建议后续支持“策略 → 人工纠正 → 同一现场交回策略 → 必要时再次接管 → 最终结果”。当机器人已回到策略能够继续的状态，就交回策略；任务结束或无法继续时仍正常结束 rollout，不必刻意凑多次接管。

目前 `robot_client_dagger.py` 的 `stop_correction()` 保存后调用 `reset_rollout()`，并没有同一 rollout 的恢复自治入口。本次仅完成 loss 集成，未改变硬件接管状态机。后续实现时，应保持物理 rollout 身份，给每个人工段单独记录边界；恢复自治时用现场新观测发起推理并清空过期动作/历史缓存。DAgger 可分别保存人工段，RECAP 保留完整轨迹和最终结果，再从成功轨迹导出人工训练片段。不能仅去掉一次 reset 调用，就让旧动作队列继续执行。

</details>

<a id="evo-rl"></a>

## 2026-10-16：Evo-RL 前两轮 SFT 对照

<details>
<summary>展开2026-10-16：Evo-RL 前两轮 SFT 对照</summary>

调研日期：2026-10-16。范围：首次专家示范 SFT，以及从该模型继续进行的「专家示范 + 人工干预」SFT。依据为论文、项目数据页关联的 Elvinky 公开模型、随模型发布的训练配置/复现补丁，以及本项目当前工作区源码。未进行实机效果验证。

最值得本项目先对齐的，是**连续干预片段边界、时间 padding 的 loss mask、第二轮降低学习率，以及按干预池曝光量控制训练长度**。本项目已具备 1:1 起点采样；采样比例只是配方的一部分。

同日实现更新：已接入 `policy.mask_action_padding_loss`，默认关闭、第二轮显式开启；默认标量 loss 对齐下述公开补丁的有效元素均值。LeRobot 原有的可选样本加权接口保留，但本轮配方明确使用 `sample_weighting=null`，没有新增 RA-BC 或干预 loss 权重。本地实际数据审计、训练命令、曝光步数和多次接管建议见 [训练实验记录](#local-sft)与 [loss 机制](../development/training.md#semantics-10-loss-来源与-padding-mask)。

<a id="evo-rl-1-先区分三类证据"></a>

### 1. 先区分三类证据

- **论文协议**：[Evo-RL v1，2026-10-09](https://arxiv.org/html/2610.13345v1)。描述成功轨迹过滤、人工连续片段和迭代方式，但不提供完整的前两轮优化器配置表。
- **公开实验记录**：主数据页关联了 [D3 干预模型](https://huggingface.co/Elvinky/pi05-piperx-3h-intervention-1to1-mask-8884s-seed1000-fp32)。其 `train_config.json`、复现补丁和数据清单能补足很多训练细节。以下精确超参数主要取自这些记录，不能宣称每个公开 checkpoint 都已与论文表格中的某一行一一对应。
- **GitHub 通用示例**：调研时 [main 的固定快照](https://github.com/MINT-SJTU/Evo-RL/blob/25a23467d2c80092889d9408abb15cb3d605fef6/README.md) 仍展示 ACP 文本标签、`steps=30000`、BF16 等模板。它与下面发布模型使用的定制 LeRobot 0.6.1 配方有差异，不能直接作为论文的精确复现参数。

<a id="evo-rl-2-论文对第二轮-sft-的要求"></a>

### 2. 论文对第二轮 SFT 的要求

论文 §III-B 定义：保留最终成功轨迹中由人控制的帧，并保持连续片段边界；训练动作 chunk 限于同一人工控制片段。原专家示范继续参与训练，人工接管前后的策略动作不直接进入纠错模仿池。

§V-D 的消融实验从同一个训练了 2.5 epochs 的 SFT 模型开始，加入约一小时人工干预，干预采样概率为 0.5。PiperX 的 attempt success rate 从 SFT 的 22.73% 提高到 SFT + Int. 的 78.72%。这是尝试级指标，不是完整五次插入任务的成功率；也不能作为本项目效果保证。[论文 §III-B、§V-B、§V-D](https://arxiv.org/html/2610.13345v1)

这里的第二轮仍使用监督式动作学习目标；后续基于 value/advantage 的数据筛选是另一个阶段。先复现 SFT + Int.，无需先完成 value 模型。

<a id="evo-rl-3-人工干预究竟有多少"></a>

### 3. 人工干预究竟有多少

下表来自公开模型卡，时长按帧数 / 30 FPS 计算。D1/D3/D7 表示第一轮的专家示范预算。

| 公开实验 | 初始专家示范 | 人工控制帧 | 人工控制时长 | 连续干预段 | 首轮训练步数 | 第二轮新增步数 |
|---|---|---:|---|---:|---:|---:|
| D1 | 54 episodes，107,322 帧，约 0.994 h | 103,237 | 57 分 21 秒 | 557 | 4,193 | 8,066 |
| D3 | 149 episodes，323,507 帧，约 2.995 h | 113,713 | 1 时 3 分 10 秒 | 748 | 12,637 | 8,884 |
| D7 | 336 episodes，754,251 帧，约 6.984 h | 115,937 | 1 时 4 分 25 秒 | 831 | 29,463 | 9,058 |
| full558 系列 | 558 episodes，1,255,729 帧，约 11.627 h | 138,514 | 1 时 16 分 57 秒 | 616 | 50,000 | 10,822 |

来源：[D1 模型卡](https://huggingface.co/Elvinky/pi05-piperx-1h-intervention-1to1-mask-8066s-seed1000-fp32)、[D3 模型卡](https://huggingface.co/Elvinky/pi05-piperx-3h-intervention-1to1-mask-8884s-seed1000-fp32/blob/c1898a9ff5b3350aefa7fd0a7cfcc0528498dae0/README.md)、[D7 模型卡](https://huggingface.co/Elvinky/pi05-piperx-7h-intervention-1to1-mask-9058s-seed1000-fp32)、[full558 干预模型卡](https://huggingface.co/Elvinky/pi05-piperx-full558-intervention-1to1-mask-10822s-seed1000-fp32/blob/eb7a43340ed2b17aedccba76a4f5c3194fa52e4f/README.md)。full558 原始帧数另见 [run card](https://huggingface.co/Elvinky/pi05-piperx-full558-demo-value-1to1-step1511-seed1000/blob/064a19c3bc9d926f3c24bf7a39b2184347119554/RUN_CARD.md)。

**这些是实际人工控制时间，不是打开机器人一小时，也不是一小时完整 rollout。** 例如 D3 的原始采集包含 82 条完整轨迹、463,814 帧，约 4.295 小时；人工控制占其中 24.5169%，提取后才得到约 1.053 小时的 748 个训练片段。未保存的采集、复位和等待不计入该时长。[D3 原始数据卡](https://huggingface.co/datasets/Elvinky/pi05-piperx-3h-demo-dagger-full-episodes-20260911)

D1/D3/D7 分别用各自的初始策略采集纠错，不是三种示范预算共享同一份干预。这让纠错状态对应具体策略的失败分布。约一小时是这些实验的预算，不是已经证明的最低有效数据量。

<a id="evo-rl-4-两轮训练的精确参数以记录最完整的-d3-为例"></a>

### 4. 两轮训练的精确参数：以记录最完整的 D3 为例

配置来源：[第一轮 train_config.json](https://huggingface.co/Elvinky/pi05-piperx-3h-seed1000-fp32/blob/2ba7d1689a2ecce55477c9bf58b7af701144849d/train_config.json)、[第二轮 train_config.json](https://huggingface.co/Elvinky/pi05-piperx-3h-intervention-1to1-mask-8884s-seed1000-fp32/blob/c1898a9ff5b3350aefa7fd0a7cfcc0528498dae0/train_config.json)、[第二轮实际启动参数](https://huggingface.co/Elvinky/pi05-piperx-3h-intervention-1to1-mask-8884s-seed1000-fp32/blob/c1898a9ff5b3350aefa7fd0a7cfcc0528498dae0/reproducibility/training_command.json)。

| 参数 | 第一次 SFT：专家示范 | 第二次 SFT：示范 + 干预 |
|---|---|---|
| 初始化 | `pi05_base` | 第一轮 D3 的 step 12,637 checkpoint |
| 训练数据 | D3 的 323,507 帧 | 同一 D3 示范 + 113,713 帧纯人工片段 |
| 采样 | 示范起点帧 | 每卡 4 个示范 + 4 个干预；全局 32 + 32 |
| 全局 batch | 64 | 64 |
| 每卡 batch / 卡数 | 8 / 8 | 8 / 8 |
| 训练长度 | 12,637 步，目标 2.5 个示范 epochs | 新增 8,884 步，目标 2.5 个干预曝光 epochs |
| 峰值学习率 | **2.5e-5** | **2.5e-6** |
| 最终学习率 | 2.5e-6 | 2.5e-7 |
| 调度 | cosine decay with warmup | cosine decay with warmup |
| warmup | 422 步 | 200 步 |
| decay steps | 12,637 | 8,884 |
| 优化器 | AdamW | 新建 AdamW，`resume=false` |
| betas / eps | `(0.9, 0.95)` / `1e-8` | 相同 |
| weight decay / clip norm | `0.01` / `1.0` | 相同 |
| 更新参数 | 全参数；视觉编码器不冻结；非 expert-only；非 LoRA | 相同 |
| 数值精度 | FP32，AMP 关闭 | FP32，AMP 关闭 |
| gradient checkpointing / compile | 开启 / 关闭 | 相同 |
| 随机种子 | 1000 | 1000 |
| 图像增强 | 关闭 | 关闭 |
| action chunk | 50 步；实际动作 14 维 | 相同 |
| 动作形式 | `use_relative_actions=false` | 相同 |
| 归一化 | STATE/ACTION 使用 QUANTILES | 保留第一轮 D3 的数值尺度 |
| 时间 padding loss mask | 配置未声明这一训练专用开关 | `mask_action_padding_loss=true` |
| 额外按样本加权 | `sample_weighting=null` | `sample_weighting=null`；1:1 通过 sampler 实现 |

第一轮的每卡 batch 来自训练配置，全局 batch 与 2.5 epochs 来自[第一轮模型卡](https://huggingface.co/Elvinky/pi05-piperx-3h-seed1000-fp32/blob/2ba7d1689a2ecce55477c9bf58b7af701144849d/README.md)。第二轮环境记录为 LeRobot 0.6.1、PyTorch 2.11.0+cu128、Transformers 5.5.4、Accelerate 1.14.0，8 张 RTX PRO 6000；这是该公开运行的环境，不应代替论文其他实验的硬件描述。

full558 是另一条初始化链：其 [SFT 配置](https://huggingface.co/Elvinky/pi05-piperx-full558-50k-seed1000-fp32/blob/1b6ae5f2625f2acd5fb9e5f652df5683960e9a49/config.json) 记录首轮 LR 2.5e-5 → 2.5e-6、warmup 1200、decay 50,000；[干预轮配置](https://huggingface.co/Elvinky/pi05-piperx-full558-intervention-1to1-mask-10822s-seed1000-fp32/blob/eb7a43340ed2b17aedccba76a4f5c3194fa52e4f/train_config.json) 则为 LR 2.5e-6 → 2.5e-7、warmup 200、decay 10,822。该首轮发布包未附 `train_config.json`，不能把其他实验的训练元信息无条件补到它上面。

<a id="evo-rl-5-最容易误解的训练长度"></a>

### 5. 最容易误解的训练长度

第二轮的「2.5 epochs」以**干预池的起点采样次数**为分母。设干预帧数为 `N_int`，每次优化器更新消耗 `B` 个样本，干预比例为 `p`，目标曝光为 `E_int`：

```text
optimizer_updates = ceil(E_int * N_int / (B * p))
```

D3 的实际数字为：

```text
SFT1: ceil(2.5 * 323507 / 64) = 12637
SFT2: ceil(2.5 * 113713 / (64 * 0.5)) = 8884
```

第二轮中，专家示范的额外曝光仅为 `8884 * 32 / 323507 ≈ 0.879` 遍。full558 的干预轮相应只额外回放约 0.276 遍原示范。这里不是把整个合并数据再训 2.5 遍。[公开计划文件](https://huggingface.co/Elvinky/pi05-piperx-3h-intervention-1to1-mask-8884s-seed1000-fp32/blob/c1898a9ff5b3350aefa7fd0a7cfcc0528498dae0/reproducibility/plan.json)

**本项目的计数差异：** 当前 `lerobot_train.py` 中 `steps` 统计每卡读取的 micro-batch，而非总是统计优化器更新。无梯度累积时二者相同；有累积时，要区分 `B_update = batch_size × DP数量 × accumulation` 和每个循环 step 的样本量 `B_loop = batch_size × DP数量`。本地曝光估算为：

```text
E_int ≈ loop_steps * B_loop * p / N_int
```

如需整次累积结束后停止，令 `loop_steps` 向上对齐到 accumulation 的倍数。不能把原运行的 8,884 次更新直接等同于所有本地配置的 `--steps=8884`。同时核对实际日志中的 LR 调度长度。[本地训练计数](../../src/lerobot/scripts/lerobot_train.py#L690)

<a id="evo-rl-6-片段边界和-loss-mask-比比例采样更值得先核查"></a>

### 6. 片段边界和 loss mask 比比例采样更值得先核查

公开 D3 构建脚本逐条轨迹提取 `intervention=True` 的最大连续区间，分别建立训练 episode，保留来源 episode 和帧范围。11 个不足 50 帧的片段也全部保留，最短 16 帧。[构建脚本](https://huggingface.co/Elvinky/pi05-piperx-3h-intervention-1to1-mask-8884s-seed1000-fp32/blob/c1898a9ff5b3350aefa7fd0a7cfcc0528498dae0/reproducibility/build.py)

因此需要同时满足：

1. chunk 不跨越人工段结束边界，也不把两次不连续接管拼成连续动作。
2. 不足 50 步时可以补齐，但补齐位置不参与 loss 的分子或分母。
3. 仅对真实机器人动作维度计算损失。

公开补丁的默认标量 loss 是本卡 batch 内的有效动作元素均值：

```text
valid[b,t] = not action_is_pad[b,t]
loss = sum(loss_element[b,t,d] * valid[b,t])
       / (sum(valid[b,t]) * real_action_dim)
```

它不等于先把 padding loss 置零再对完整 `B×H×D` 求平均；也不等于每条长短不同的片段先单独平均后再等权求 batch 均值。**1:1 是起点样本比例，不保证两类数据贡献完全相等的有效动作元素数。** [实际 loss 补丁](https://huggingface.co/Elvinky/pi05-piperx-3h-intervention-1to1-mask-8884s-seed1000-fp32/blob/c1898a9ff5b3350aefa7fd0a7cfcc0528498dae0/reproducibility/intervention_training.patch)

本项目读取器把越过 episode 末尾的动作索引截到最后一帧，并生成 `action_is_pad`。调研开始时 Pi0.5 未使用这个字段；同日已在 `forward` 和 `_reduce_training_rtc_loss` 中接入，通过 `policy.mask_action_padding_loss=true` 启用。[读取器](../../src/lerobot/datasets/dataset_reader.py#L301)、[Pi0.5 loss](../../src/lerobot/policies/pi05/modeling_pi05.py#L161)

举例：20 帧纠错片段，从首帧取 50 步 chunk，就会包含 30 个末动作补齐位置。不开 mask 时这些位置仍参与监督。实际核对的本地 30 个干预段最短为 395 帧，没有这种不足 50 帧的短段；H=50 时干预池尾部 padding 占比约 4.23%。是否造成当前实机退化，需要消融验证，不能仅凭源码认定。

新增 mask 已与现有 RTC 训练合并为 `有效时间位置 = 非padding AND 非RTC已知前缀`，同步处理默认标量 loss、上游可选的 `reduction='none'` 和 `loss_per_dim`。直接对照公开 SFT + Int. 使用 `rtc_training_max_delay=0`、`sample_weighting=null`；保留接口不等于启用样本加权。

<a id="evo-rl-7-与当前工程的对应关系"></a>

### 7. 与当前工程的对应关系

| 环节 | 本项目已有能力 | 集成时需要处理的差异 |
|---|---|---|
| 1:1 起点采样 | `InterventionBalancedSampler` 在每卡 batch=8、ratio=0.5 时固定 4+4 | 可复用；没有证据表明更换采样器本身就能解决效果问题 |
| 干预片段 | DAgger 每个纠错窗口单独保存，帧标记为 true | 已有基本片段边界；保存窗口不等于确认最终任务成功 |
| 完整轨迹与结果 | RECAP 采集已有 success/failure sidecar、segment_id、action_valid | 可据此导出成功轨迹中的有效人工连续段；原始完整轨迹另供价值学习 |
| 时间 padding | DatasetReader 已生成 mask，Pi0.5 已接入可选 loss mask | 第二轮显式开启 `policy.mask_action_padding_loss=true` |
| 归一化 | 已实现 `use_pretrained_stats=true` | 第二轮显式开启，保持第一轮保存的处理器尺度 |
| 学习率 | Pi0.5 默认峰值仍为 2.5e-5 | 复现公开干预配方需显式改为 2.5e-6，不能只改采样比例 |
| 训练预算 | 已支持 steps 和 sampler 状态恢复 | 按干预曝光计算，区分 sampler 虚拟 epoch、循环 step 和优化器更新 |

对应源码：[sampler](../../src/lerobot/datasets/sampler.py#L179)、[DAgger 保存](../../src/lerobot/async_inference/client/recording/corrections.py#L200)、[RECAP 结果保存](../../src/lerobot/async_inference/client/recording/rollout_recap.py#L274)、[处理器统计量选择](../../src/lerobot/scripts/lerobot_train.py#L109)、[默认学习率](../../src/lerobot/policies/pi05/configuration_pi05.py#L111)。

如果以后直接合并完整 RECAP rollout，现有 `intervention=False` 池会同时包含专家示范和自主动作；仅设置 ratio 不会把二者区分开。同时，在完整 episode 内按人工起点采样，也不会自动限制后续 chunk 始终为人工动作。需要先导出训练视图，或加入来源/片段约束。

<a id="evo-rl-8-公开材料中需要保留的区别"></a>

### 8. 公开材料中需要保留的区别

**论文成功过滤与公开 D3 构建存在证据缺口。** 论文要求成功轨迹；但 D3 的 `build.py` 抽取源数据里全部人工帧，没有显式 success 条件，源数据卡也明确结构验证不保证每条轨迹成功。因此不能声称该公开模型严格验证了论文的成功过滤。建议本项目依靠已有 RECAP outcome 做明确过滤，并记录过滤前后的数据规模。[D3 数据说明](https://huggingface.co/datasets/Elvinky/pi05-piperx-3h-demo-dagger-full-episodes-20260911)、[构建脚本](https://huggingface.co/Elvinky/pi05-piperx-3h-intervention-1to1-mask-8884s-seed1000-fp32/blob/c1898a9ff5b3350aefa7fd0a7cfcc0528498dae0/reproducibility/build.py)

**项目指南原先引用的 35,999 步实验，第二个池并非纯干预。** 它混合 138,514 个人工帧和 322,261 个 value 筛选帧；全局 32 个原示范 + 32 个混合池样本。按帧均匀采样时，人工帧占全 batch 的期望约为 `0.5 × 138514 / 460775 = 15.03%`。该训练预算不能直接当作纯 50% 人工干预的 SFT2 配方。[35,999 步模型卡](https://huggingface.co/Elvinky/pi05-piperx-full558-intervention-value-1to1-step35999)。原引用位于整理前的 `AGENT_GUIDE.md` 第 406 行

**1,511 步也不是这里的第二轮人工 SFT。** 同名公开 checkpoint 明确只使用 full558 原示范及其 value 筛选子集，没有人工干预；其预算是 0.15 个筛选池曝光 epoch。论文中的训练耗时描述与此公开记录的模型身份不能直接合并解释。[1,511 步模型记录](https://huggingface.co/Elvinky/pi05-piperx-full558-demo-value-1to1-step1511-seed1000/blob/064a19c3bc9d926f3c24bf7a39b2184347119554/README.md)

**公开模型的完整加载检查不等于实机成功率验证。** D3 发布记录还注明最终保存阶段发生分布式等待超时，之后独立验证了导出权重完整性；不要把这些包视为已认证的优化器断点续训包。[D3 发布记录](https://huggingface.co/Elvinky/pi05-piperx-3h-intervention-1to1-mask-8884s-seed1000-fp32/blob/c1898a9ff5b3350aefa7fd0a7cfcc0528498dae0/README.md)

<a id="evo-rl-9-建议本项目的第一个对照实验"></a>

### 9. 建议本项目的第一个对照实验

以下是基于上述证据的工程建议，不是声称已经找到当前效果差的唯一原因：

1. 已核对当前数据为 17,375 干预帧、30 个连续段、约 9 分 39 秒；H=50 的尾部 padding 占比约 4.23%。后续仍需按已有结果标签分 success/failure 统计，不能从 `intervention=True` 推断成功。
2. 使用部署时实际采集干预的那个 SFT1 checkpoint；原专家数据回放，人工段独立成 episode。已有 DAgger 数据没有最终 outcome 的部分单独标识，不能补造成功标签。
3. 启用已接入的时间 padding mask，使用已有比例采样能力，先固定 `p=0.5`、`sample_weighting=null`。直接对照公开配方时 `rtc_training_max_delay=0`；训练 RTC 作为独立实验比较。
4. 对照公开配方：新建优化器，LR 2.5e-6 → 2.5e-7，目标 2.5 个干预曝光 epochs，保留旧归一化。全局 batch 64 是公开实验设置；换 batch 后重算曝光和调度，不机械复制 8,884 步。200 步 warmup 也只适合相近长度的运行。
5. 为定位原因，在同一训练预算和固定实机初始条件下比较现有方案与补齐 mask 后的方案；记录任务成功、需要接管的次数/时长和完成耗时。检查 demo 保持能力，而非只看混合训练 loss。
6. 在 SFT + Int. 基线可靠后，再引入 value/advantage 筛选，单独评估它带来的增益。其数据来源和权重需与纯干预配方分别记录。

Pi0.5 的 loss reduction 已完成集成；后续可继续完善从 `meta/recap` 导出成功人工连续片段的离线训练视图。现有采样器和统计量保留功能可以继续复用。

</details>
