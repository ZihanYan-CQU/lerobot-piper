# 历史记录：RECAP 与云端时延方案

[返回手册首页](../README.md)

保存当时的论文对照与方案取舍。实现现状查看 [RECAP 手册](../advanced/recap.md)和[部署手册](../deployment.md)。

保留调研时的日期和版本；计划、建议与已验证行为分别阅读。

本页章节：[2026-10-13：RECAP / RLinf 集成路线](#recap-rlinf) · [2026-10-15：A2C2 云端时延迁移设计](#a2c2)。

按需展开章节；命令中的路径、设备和模型名称均需按实际情况核对。

<a id="recap-rlinf"></a>

## 2026-10-13：RECAP / RLinf 集成路线

<details>
<summary>展开2026-10-13：RECAP / RLinf 集成路线</summary>

本文保留 2026-10-13 的调研判断及文内后续更新；当时的缺口与集成建议不是当前实现状态清单。实际采集实现以架构和流程文档为准。

调研日期：2026-10-13。结论来自论文、维护者文档、公开源码及本地代码检查；未运行外部训练、转换现有数据或连接机器人。下文的接入设计、优先级和工期是针对本项目的工程判断。

本地基线：LeRobot `0.6.2`，HEAD `6ba77ea87e81a375dc70091f617c79007b9dbc24`，并包含当前未提交的 Piper、DAgger、RTC、训练和数据集修改。外部源码检查固定于 RLinf `abdc6f8d52b830db5512bb95725927b20542cfb6`、Evo-RL `2b7d2e095a5de7e039691999a42b6276f7e0f6fb`；文档的 `latest` 与其他仓库的 `main` 后续可能变化。

**2026-11-12 组织方式更新：在现有 LeRobot 中采用 RLinf 式的分阶段离线 RECAP，使用专用目录、入口和配置，并复用底层组件。** 这替代早期参考 Evo-RL 向普通训练入口接入 hook 的建议，以及所有专用文件必须使用 `_recap.py` 后缀的约定。已有完整任务采集与结果标签保留；回报、价值、优势及策略训练仍待实现。外部 RLinf 可作为后续独立后端，当前选择不代表已经接入其运行环境。

模型层进一步参考仓库已有的 `pi05/rlinf/rlt.py` 和 `RLinfPI05Pytorch`：RECAP 模型、价值网络与 processor 规划在 `pi05/rlinf/recap/` 中，策略复用已有网络，value 按参考配方单独适配；算法、数据和阶段入口分层组织。该位置取代先前计划的通用 `policies/recap/`，现有 RLT 保持原行为。详见[本地 RLT 分层参考](../development/architecture.md#recap-参照现有-rlt-的模型分层)。

**2026-11-13 已完成前三步的代码接入：[首版复现协议](../advanced/recap.md#protocol)固定 RLinf `cce237cbe8ae6f2887766056998369e1694bbbfd`，独立的数据审核、回报计算、value 训练和 advantage 标注见[离线流程](../advanced/recap.md#offline)。** value 实际输入已核对为图像和任务文本，不含 state；旧协议审核产物需复核。人工回 home 属于任务；奖励按记录帧计数，回报上界固定为零，策略排除无效动作。下文的旧提交、其他算法方案及按任务阈值建议保留作历史调研，后续实现以首版协议为准；优势条件策略训练、部署和真实效果验证尚未完成。

第二步已实现 schema 2 rollout 的[独立数据适配](../advanced/recap.md#offline)：源内容快照、任务审核、跨分片索引、动作监督 mask 与 N-step 连续性检查。该实现不生成回报或优势标签，普通训练与部署入口未接入这些新模块。

<a id="recap-rlinf-1-recap-到底需要实现什么"></a>

### 1. RECAP 到底需要实现什么

这里的 RECAP 指 Physical Intelligence 在 π*0.6 中提出的 **RL with Experience and Corrections via Advantage-conditioned Policies**。完整流程是：收集轨迹与任务结果，训练价值函数，估计动作优势，为策略增加优势条件，部署后继续收集。原论文采用分轮离线更新；人工纠正可以加入，但并非每轮都必须有。因此，第一版无需同时实现机器人在线采集、价值更新和策略更新。论文中的 π0.6 基座与本项目 Pi05 不同，在 Pi05 上实现该训练方法，应称为“Pi05 + RECAP”，不能据此宣称复现了官方 π*0.6 模型。[原论文](https://arxiv.org/html/2511.14759v1)

对本项目可以采用如下算法契约，所有回报和价值必须使用同一尺度：

```text
完整轨迹 + success/failure
  → return-to-go 标签
  → V(image, state 可选, task)
  → A_t = Σ[k=0..N-1] γ^k r_(t+k) + γ^N V(o_(t+N)) - V(o_t)
  → I_t = 1[A_t ≥ 该任务的阈值]
  → π(action_chunk | observation, task, I_t)
```

这是设计表达式；实际实现要截断到有效连续区间，对真实终止状态去掉 bootstrap，单独处理采集截断。策略仍可使用现有 flow-matching loss，但输入需要包含经过训练的优势条件。单纯增加纠正样本权重、筛选成功轨迹或使用奖励加权 BC，均不能替代这条完整链路。

第一版推理可以固定使用正优势条件。条件丢弃让模型同时学会有条件和无条件行为；需要更强引导时再评估 CFG。CFG 与 RTC 分别控制行为偏好和跨动作块的连续执行，集成时要分别配置和验证。[论文的条件推理说明](https://arxiv.org/html/2511.14759v1#A1.SS5)

<a id="recap-rlinf-2-本项目已经具备哪些基础"></a>

### 2. 本项目已经具备哪些基础

| 能力 | 本地证据 | 集成含义 |
| --- | --- | --- |
| Piper 驱动、主从控制和人工接管 | [Piper 接管控制器](../../src/lerobot/async_inference/client/interventions/piper/controller.py) | 可以复用现有控制权交接、CAN 桥和故障处理 |
| 纠正窗口录制 | 同文件的 `DaggerCorrectionRecorder`，每次 `begin/end` 成为一个 episode | episode 不一定是完整任务；自主段未保存，不能直接生成可信任务回报 |
| 干预帧字段 | [录制 schema](../../src/lerobot/async_inference/client/recording/corrections.py) | 已有 `intervention: bool[1]`，但没有完整任务结果及优势字段 |
| 演示与纠正混合采样 | [lerobot_train.py](../../src/lerobot/scripts/lerobot_train.py#L360) | 可复用 `intervention_sampling_ratio`，新增自主轨迹后需能区分三种数据来源 |
| 预训练归一化统计量沿用 | [训练处理器构建](../../src/lerobot/scripts/lerobot_train.py#L127) | 可减少迭代微调时动作尺度变化 |
| Pi05 的文本/状态预处理 | [processor_pi05.py](../../src/lerobot/policies/pi05/processor_pi05.py#L48) | 优势条件可以在 tokenizer 前注入，第一版可保留模型结构 |
| Guided / trained RTC | [modeling_pi05.py](../../src/lerobot/policies/pi05/modeling_pi05.py#L769) | 本地已有自定义 hard-prefix 推理和训练 loss mask，外部模型不能假定兼容 |
| RL 算法入口 | [rl/algorithms/factory.py](../../src/lerobot/rl/algorithms/factory.py#L46) | 当前工厂只实现 SAC，不能靠修改算法名称启用 RECAP |
| 奖励模型与样本权重 | [rewards](../../src/lerobot/rewards/factory.py)、[训练样本权重](../../src/lerobot/scripts/lerobot_train.py#L241) | 可用于结果辅助标注或对照实验；奖励/进度模型不是经过当前回报定义训练的价值函数 |
| LeRobot v3 数据格式 | [dataset_metadata.py](../../src/lerobot/datasets/dataset_metadata.py#L61) | 外部 v2.1 路径、跨文件 episode 和 metadata 布局需要适配 |

本地全局检索中，RECAP 只出现在 HIL 文档的论文介绍，没有找到对应训练算法。现有 DAgger 的工作边界也明确写在 [DAgger 架构](../development/inference.md#dagger)。

<a id="recap-rlinf-3-开源实现的实际状态与取舍"></a>

### 3. 开源实现的实际状态与取舍

| 项目 | 核实到的实现状态 | 对本项目的价值与限制 |
| --- | --- | --- |
| LeRobot 官方 | 官方 RL-11 路线图仍列出完成 RECAP 集成；PR #2923 已关闭且未合并 | 不能认为升级或设置一个参数就能使用；当前 HIL-SERL/SAC 不是 Pi05 RECAP。参见 [路线图](https://github.com/huggingface/lerobot/issues/3832)、[PR #2923](https://github.com/huggingface/lerobot/pull/2923) |
| Physical Intelligence/openpi | 本次检查未找到官方发布的完整 RECAP 训练链；有对应的公开支持请求 | 可作为 Pi05 模型来源，但社区实现不等同于官方 π*0.6 训练代码。参见 [支持请求](https://github.com/Physical-Intelligence/openpi/issues/857) |
| **MINT-SJTU/Evo-RL** | 基于 LeRobot/PyTorch，包含真机采集、分布式价值预测、N-step 优势和文本条件训练；发布 SO101/Piper 工作流 | 可参考局部算法实现。它基于 LeRobot 0.4.4，不能整库覆盖当前 0.6.2。参见 [仓库说明](https://github.com/MINT-SJTU/Evo-RL) |
| **RLinf** | 四阶段离线 RECAP：回报计算、价值模型 SFT、优势标注、CFG 策略训练 | **采用其模块与入口组织方式**；也可作为后续独立后端和算法对照。现成配方主要围绕 LIBERO，需要补充 Piper 数据与部署适配。参见 [RECAP 文档](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/recap.html) |
| ybpy/pistar | OpenPI/JAX 分支，具有 `train_value.py`、VLM 优势标注及优势条件策略闭环，覆盖 Piper 等平台 | 适合参考算法和真机流程；与本项目 PyTorch、处理器和 checkpoint 的集成成本较高。参见 [PiStar](https://github.com/ybpy/pistar) |
| Destiny000621/RECAP | 在 pistar 上扩展 YAM 真机流程，文档列出了价值训练/标注阶段的修补与额外依赖处理 | 可参考采集和迭代流程；YAM 适配及第三方依赖步骤仍需自行验证。参见 [实现说明](https://github.com/Destiny000621/RECAP/blob/main/README.md) |

对以上社区项目，本次核实的是代码存在、输入输出和工作流，没有独立复现其成功率或实时性能。

**Evo-RL 值得移植的部分**

其 [价值模型](https://github.com/MINT-SJTU/Evo-RL/blob/2b7d2e095a5de7e039691999a42b6276f7e0f6fb/src/lerobot/values/pistar06/modeling_pistar06.py) 把视觉与语言特征投影、融合后输出离散价值分布；它是社区的具体实现，不应假设结构与 PI 原模型或 RLinf Critic Expert 完全相同。适合借鉴目标构造、分布式价值输出及模型保存接口。

其 [优势标注脚本](https://github.com/MINT-SJTU/Evo-RL/blob/2b7d2e095a5de7e039691999a42b6276f7e0f6fb/src/lerobot/scripts/lerobot_value_infer.py) 实现 N-step 优势、按任务计算分位数阈值，以及可选的人工干预正标签覆盖；[ACPPromptHook](https://github.com/MINT-SJTU/Evo-RL/blob/2b7d2e095a5de7e039691999a42b6276f7e0f6fb/src/lerobot/rl/acp_hook.py) 在原始 batch 上添加正/负优势文本并进行 dropout。这几个模块的概念可移植；数据集就地写回、batch 字段形状和旧版训练 hook 需要重新适配。

**RLinf 的实现与 Evo-RL 不应混用默认参数**

RLinf 配方默认 `positive_only_conditional=true`、`unconditional_prob=0.1`；负优势样本走无条件分支。Evo-RL 的 hook 则支持正/负标签并对标签做 dropout。这是两种具体训练路由，必须在实验记录中明确。[RLinf 配置](https://github.com/RLinf/RLinf/blob/abdc6f8d52b830db5512bb95725927b20542cfb6/examples/offline_rl/config/cfg_rl_openpi.yaml)

RLinf 当前优势脚本对所配置的数据集合计算统一阈值；Evo-RL 按任务计算阈值。因此，跨任务混合数据不宜不加检查地交换二值标签。建议保留连续优势，再由本项目按选定协议生成 indicator。[RLinf 优势计算](https://github.com/RLinf/RLinf/blob/abdc6f8d52b830db5512bb95725927b20542cfb6/examples/offline_rl/advantage_labeling/recap/process/compute_advantages.py)

<a id="recap-rlinf-4-rlinf-基础设施对本项目的具体作用"></a>

### 4. RLinf 基础设施对本项目的具体作用

RLinf 把执行过程分成可放置在不同节点/GPU 的 Worker，使用 WorkerGroup 管理同类进程、Channel 传递数据，Runner 编排训练流程。机器人应用里通常把 `env` 放在控制节点，`rollout` 负责模型推理，`actor` 负责学习更新。这里的 actor 是训练角色，不是本项目 `RobotClient` 的同义词。[执行流程](https://rlinf.readthedocs.io/en/latest/rst_source/concepts/execution_flow.html)、[真机节点配置](https://rlinf.readthedocs.io/en/latest/rst_source/guides/realworld_robot.html)

它的主要价值是把环境采样、模型推理、参数更新和权重同步分开，支持跨节点部署与扩展。本项目已有“机器人端 + GPU 推理服务器”，但没有在线 learner、replay buffer 和模型版本同步闭环；这些是 RLinf 能补充的部分。单机离线 RECAP 的收益主要来自算法流水线，多机器人持续采集时才更能体现调度基础设施的价值。

RLinf-USER 已展示 Franka 等真机上的 SAC、RLPD、SAC-Flow、HG-DAgger 工作流。其公开 π0 改善案例使用 HG-DAgger，不能把这些结果当作 Piper RECAP 的验证结果。[RLinf-USER](https://rlinf.readthedocs.io/en/latest/rst_source/resources/publications/rlinf_user.html)

**Piper 支持应分三层理解：**

| 层次 | 已核实的内容 | 仍需完成 |
| --- | --- | --- |
| 硬件 | `PiperArm` 通过 pyAgxArm 控制六关节和夹爪 | 与当前主从镜像、接管协议的集成 |
| 基础环境 | 有 `PiperEnv` / `PiperReachEnv` 和 mock SAC 测试配置 | 具体任务的 reward、success、reset、摄像头和遥操作绑定 |
| Pi05 + RECAP 真机闭环 | 未找到可直接运行的本项目对应配方；官方 Piper 文档明确只覆盖硬件检查 | 数据转换、模型部署、RTC 语义、完整任务验证 |

证据：[Piper 硬件文档](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/piper.html)、[PiperEnv 源码](https://github.com/RLinf/RLinf/blob/abdc6f8d52b830db5512bb95725927b20542cfb6/rlinf/envs/real/piper/base.py)、[mock SAC 配置](https://github.com/RLinf/RLinf/blob/abdc6f8d52b830db5512bb95725927b20542cfb6/tests/e2e_tests/embodied/piper_mock_sac_mlp_reach.yaml)。

跨公网接入时还需要处理 Ray 节点间双向可达。当前一个策略服务端口或 SSH 转发能够工作，不表示整个 Ray 集群已经可用；官方云边指南建议通过互通网络或 overlay 解决。[云边部署文档](https://rlinf.readthedocs.io/en/latest/rst_source/guides/cloud_edge.html)

<a id="recap-rlinf-5-推荐的接入架构"></a>

### 5. 推荐的接入架构

```mermaid
flowchart TD
    A[现有 Piper 控制与 DAgger 状态机] --> B[独立 RECAP 完整任务录制与结果标注]
    B --> C[不可变 LeRobot 数据快照]
    C --> D[独立回报计算 / 价值训练 / 优势标注入口]
    C -. 可选独立后端 .-> E[RLinf 价值训练与优势标注]
    D --> F[按帧索引保存的回报与优势附属表]
    E --> F
    F --> G[独立 RECAP 策略训练入口 / 复用 Pi05 主干]
    G --> H[RECAP 专用服务端与客户端 / 复用 RTC]
    H --> A
    C -. 后续扩展 .-> I[RLinf Env / Rollout / Actor 持续学习]
```

**路线 A：LeRobot 内部离线 RECAP，当前选择。** 参考 RLinf 把回报计算、价值训练、优势标注和策略优化拆成独立入口；在 `recap/` 子包中实现数据适配、训练和模型扩展，模型层参照已有 `pi05/rlinf/` 与 RLT 的分层，复用 RLinf Pi05 主干、优化器、checkpoint 工具、RTC 和驱动。普通训练器、部署及 RLT 入口保持原有行为。RECAP 模型的条件预处理和加载由专用服务端负责。Evo-RL 等实现仍可作为算法对照，其默认参数和训练路由应逐项核对，不能随目录调整混用。

**路线 B：RLinf 只负责价值训练和优势标注。** 把完整数据快照导出到独立 RLinf 环境，取回 sidecar 标签，在本地训练优势条件 Pi05。这样可以使用 RLinf 的分布式计算，同时避免第一阶段转换 Pi05 权重。前提仍是完成 Piper 观测映射、v3 数据读取和标签语义适配。

**路线 C：RLinf 同时负责策略训练及在线闭环。** 适合后续多机器人、多 GPU 或持续在线更新需求。需要额外的模型 backend、环境协议、推理服务器适配和 checkpoint 转换验证，工作量明显大于 A/B。建议先复现一个官方模拟环境配方，再接入录制回放环境，最后接真机任务。

<a id="recap-rlinf-6-最先补齐的数据契约"></a>

### 6. 最先补齐的数据契约

建议保留已有 LeRobot 标准字段，在新增的完整轨迹数据中约定下表。表中包含后续训练所需的目标字段，已实现的采集字段以 [RECAP 采集说明](../development/architecture.md#recap) 为准。

| 信息 | 推荐语义 |
| --- | --- |
| `episode_index`、`frame_index`、`timestamp` | 任务内可追溯帧位置；附属标签以数据集版本 + episode + frame 联合定位 |
| `observation.*`、`task` | 复用当前相机、关节及任务输入 |
| `action` | 与该时间步一致、确实进入执行链的动作标签；明确是高层 endpoint 还是下发命令 |
| `intervention` | 保留现有 bool 字段，表示当前帧由人工接管 |
| `source` | 单独区分 `demo` / `autonomous` / `correction`；`intervention=false` 无法区分前两种 |
| `policy_action`、`commanded_action` | 分别保存模型候选与执行链命令，便于核对插值/EMA/接管后的差异 |
| `policy_id`、`request_id`、`policy_step` | 关联模型版本、推理请求和实际执行进度，排除未执行的 chunk 后缀 |
| episode outcome | `success` / `failure`；保留是否依赖人工纠正完成；未确认保存的中断片段丢弃 |
| 任务结束原因 | 记录已确认结果的结束原因；RECAP 首版不保留采集中断样本，也不需要额外结果状态 |
| `segment_id`、continuity mask | 表示暂停/复位/丢帧导致的非连续区间，避免 N-step 跨越不相关状态 |
| 回报、value、advantage、indicator | 写入版本化附属表，并记录价值 checkpoint、reward 配方和阈值配置 |

已有纠正片段可以继续用于 BC 或经过审核的专家正条件样本。没有完整后续轨迹及结果的片段，不应伪造成功终止、回报或价值标签。现有合并工具将缺失 `intervention` 补为 false，只表示来源标记缺失时的处理，不能证明数据是自主成功轨迹。

完整录制应从任务开始到任务结果确认持续工作，并保留控制来源切换。人工纠正后复位的当前行为，也要给出该任务本次尝试的明确结果；不能把“保存纠正窗口”直接解释为“任务成功”。程序复位动作不进入任务动作监督；操作者在停止录制前手动回 home 的动作仍会被记录，需要在任务定义或后续裁剪中明确其归属。

根据实际采集流程，第一阶段已采用独立 `_recap` 入口，见 [采集说明](../development/architecture.md#recap)。只按明确的成功/失败保存，`/reset` 和退出丢弃未确认保存的本轮，不额外采集停止后的末帧。之前提议的 `unknown/aborted` 属于工程扩展，并非论文定义，现已取消；RECAP 的 Monte Carlo 回报需要已知任务结局，论文未明确要求保留无结局的中断前缀。[RECAP §IV-A、§V-C](https://arxiv.org/html/2511.14759v2)

**RTC 时间对齐是独立验收项。** 当前 30 Hz policy step 与插值后 60 Hz 下发是两个时间尺度。N-step 的 N、reward 的每步代价以及终止位置应基于同一时间尺度。必须保留原始目标、过滤后命令和实测状态的区别，不能用整个模型预测块替代实际轨迹；未被接纳、暂停后作废和未执行的动作都不能当作真实转移。

原始数据应做成快照，标注写到附属表。例如 `meta/recap/<label_version>.parquet`，训练时严格按联合索引关联，不覆盖现有数据。RLinf 的回报脚本虽然把回报放在 sidecar，但仍更新 `meta/stats.json` 和 `meta/info.json`，所以也应对副本运行。[RLinf 回报脚本](https://github.com/RLinf/RLinf/blob/abdc6f8d52b830db5512bb95725927b20542cfb6/examples/offline_rl/advantage_labeling/recap/process/compute_returns.py)

<a id="recap-rlinf-7-路线-a-的具体代码落点"></a>

### 7. 路线 A 的具体代码落点

实现按[RECAP 阶段与目录约定](../development/architecture.md#recap-离线阶段与代码组织)进行：以专用 `recap/` 目录、独立入口和配置隔离职责，复用已有底层组件。目录内部无需重复 `_recap.py` 后缀；已有采集入口及与普通部署并列的扩展仍保留后缀。下表中的训练与本地部署文件是后续计划，尚未创建；普通训练器、PI05 和通用数据读取器不增加 RECAP 分支。

| 位置 | 建议改动 |
| --- | --- |
| `async_inference/client/robot_client_recap.py` | 独立的任务级开始、结束、success/failure 事件；引用 DAgger 控制能力，维持原 DAgger 采集语义 |
| [RECAP 整轮记录器](../../src/lerobot/async_inference/client/recording/rollout_recap.py) | 记录自主段与人工段，通过共享观测锁协调相机读取 |
| 新增 `src/lerobot/rl/recap/` | 回报、优势、阶段配置与训练编排；包初始化不自动加载训练或模型 |
| 新增 `examples/offline_rl/advantage_labeling/recap/` | 回报计算、价值训练和优势标注三个独立入口 |
| 新增 `examples/offline_rl/config/recap/` | 各阶段专用配置，记录数据版本、indicator 来源、条件路由、dropout 和输出位置 |
| 新增 `examples/offline_rl/policy_optimization/recap/train_policy.py` | 专用策略训练入口，使用 RECAP 数据适配和优势条件；复用通用优化与保存工具 |
| 新增 `src/lerobot/datasets/recap/` | 按动作块逐位置处理 action_valid、连续区间和实际时间，读取结果/优势附属表，配置来源配比 |
| 新增 `src/lerobot/policies/pi05/rlinf/recap/` | 参照已有 RLT 模块分层，实现价值模型及专用 Pi05 配置、模型、processor；复用 RLinf Pi05 主干，专用损失、条件处理和可选 CFG 不改变普通或 RLT 实现 |
| `async_inference/server/policy_server_recap.py` | 在专用服务端显式加载 RECAP 策略/处理器；原 deployment/DAgger 服务端保持原有加载行为 |
| 新增 `async_inference_local/scripts/deploy_recap.py`、`runtime/deployment_recap.py` 等 | 本地专用入口和扩展，单向复用本地运行时，保持其不导入远端 async 包的边界 |

独立采集入口与 recorder 已实现；价值训练、优势标注、策略训练及 RLinf 对接仍是后续计划。

第一版不需要同时引入新 VLA、在线 PPO 或任务专用自动奖励模型。可以先人工标注任务结果，用分布式价值模型学习回报，再基于当前 Pi05 做条件微调。若先用状态或冻结图像特征的小模型验证数据链，应把它记为工程验证版，避免与完整视觉语言价值模型的效果混为一谈。

保留现有 trained RTC 时，需要验证优势条件不会改变 action prefix 的归一化和坐标系；前缀仍应被固定，loss 仍只作用于后缀。后续使用双分支 CFG 时，两分支必须共享同一动作噪声及前缀约束，并重新测量 chunk 延迟和队列空转率。

<a id="recap-rlinf-8-路线-bc-接入-rlinf-必须解决的兼容问题"></a>

### 8. 路线 B/C 接入 RLinf 必须解决的兼容问题

| 问题 | 源码事实 / 对本项目的影响 | 建议处理 |
| --- | --- | --- |
| Piper 观测映射 | RECAP value loader 当前 `_REPACK_KEYS` 列出 LIBERO/Franka 变体，没有 Piper | 为价值训练、优势推理、策略训练分别补充 Piper 映射，不能只改 YAML 的 robot_type |
| 相机与动作语义 | 本项目是六关节绝对角度 + 夹爪；Franka 示例可能采用末端位姿 | 配置相机名称、RGB/layout、关节顺序、绝对/相对动作和 mask，禁止直接套末端动作模板 |
| 夹爪单位 | 本地 `gripper.pos` 为米；RLinf Piper 环境为开合比例 0～1 | 在适配器按实测行程换算，并验证开合方向；例如 `fraction = metres / stroke_metres` |
| 标签名称 | Evo-RL 用 `complementary_info.*`；RLinf 的 sidecar `advantage` 是布尔值，连续值是 `advantage_continuous` | 明确内部连续 advantage 与 indicator，做字段映射和类型/shape 校验 |
| 成功标签 | RLinf 回报脚本对 `type=sft` 默认成功；非 SFT 要求帧表有 `is_success` | 将经过确认的 success/failure 映射到预期字段；无任务结果的外部或旧版数据应排除 |
| v3 文件布局 | 回报脚本逐个 Parquet 按局部 episode 计算；部分任务读取路径仍直接使用 tasks.jsonl | 如果 episode 跨文件，则需全局按 episode 聚合后计算；兼容 tasks.parquet，核对 MP4 路径及帧时间 |
| 运行环境 | 当前项目 transformers extra 要求 5.4～5.6；RLinf embodied 要求 4.51～4.57.6，Evo-RL 要求 4.57.1～5.0 | 使用独立环境/容器；移植模块时针对当前依赖适配，不直接合并完整 requirements |
| checkpoint | RLinf CFG 模型、LeRobot Pi05、OpenPI JAX 有不同加载/预处理路径 | 先采用标签交换；若转换权重，要验证 key、shape、tokenizer、norm stats、动作输出和 RTC 行为 |
| 推理 API | 当前 RLinf CFG `sample_actions` 没有本地 trained RTC 的 hard-prefix 接口 | 全栈接入需要新增 backend 适配；普通 checkpoint 加载成功不代表能替换现有 server |
| 硬件连接所有权 | 两套驱动同时连接同一 Piper/CAN 会争用；本地另有主从影子控制 | 保持一个进程/服务负责设备所有权；RLinf 通过其协议访问，或整体切换设备所有者 |

对应证据：[RECAP value loader](https://github.com/RLinf/RLinf/blob/abdc6f8d52b830db5512bb95725927b20542cfb6/rlinf/data/datasets/recap/value_dataset.py)、[优势字段加载](https://github.com/RLinf/RLinf/blob/abdc6f8d52b830db5512bb95725927b20542cfb6/rlinf/data/datasets/recap/cfg_model.py)、[CFG 模型及 sampler](https://github.com/RLinf/RLinf/blob/abdc6f8d52b830db5512bb95725927b20542cfb6/rlinf/models/embodiment/openpi_cfg/openpi_cfg_action_model.py)、[RLinf 依赖](https://github.com/RLinf/RLinf/blob/abdc6f8d52b830db5512bb95725927b20542cfb6/pyproject.toml)、[Evo-RL 依赖](https://github.com/MINT-SJTU/Evo-RL/blob/2b7d2e095a5de7e039691999a42b6276f7e0f6fb/pyproject.toml)、[本地夹爪单位](../../src/lerobot/motors/piper/piper_PyAgxArm.py#L28)。

v3 跨文件问题是基于代码执行路径的条件性判断：是否会影响当前数据，需要检查实际 episode/shard 布局，不能仅凭版本号断言所有数据都会出错。

此外，RLinf CFG sampler 在启用 guidance 时显式执行有条件/无条件两个分支；当前代码在 scale=1 时也仍计算两分支。接入异步 RTC 时必须测量实际延迟；可以先在本地实现等价的正条件单分支推理，再比较需要强化引导时的收益与开销。

**RLinf 离线验证的入口已经存在。** 完成上述适配并修改配置后，可在独立 RLinf checkout 中运行其四个官方阶段：

```bash
# 这些是 RLinf 的现有入口；不是在当前 LeRobot 中可直接运行的命令。
# 先将配置中的数据、模型、Piper transform、输出路径和资源设置改为实际值。
bash examples/offline_rl/advantage_labeling/recap/process/run_compute_returns.sh recap_compute_returns
bash examples/offline_rl/advantage_labeling/recap/run_value_sft.sh recap_value_model_sft
bash examples/offline_rl/advantage_labeling/recap/process/run_compute_advantages.sh recap_compute_advantages
bash examples/offline_rl/policy_optimization/cfg_rl/run_cfg_rl.sh cfg_rl_openpi
```

路线 B 只需要前面三个阶段，第四阶段由本项目独立的 Pi05 RECAP 训练入口承担。RLinf 文档给出的 LIBERO-10 Task 0 示例从 48.8% 提升至 66.5%，可作为软件复现实验的参考，不能外推为 Piper 上的预期改善。[官方配方与实验](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/recap.html)

**路线 C 的环境设计建议**：新增一个针对本项目任务的 Gymnasium 环境或远程 bridge，以 `reset/step` 返回观测、reward、terminated、truncated、info，复用本地控制器维护接管、复位和超时状态。固定 `env` 位于机器人端，推理及训练位于 GPU 端，先单环境运行。跨回合切换模型版本时清空旧动作队列和请求 generation，避免同一个待执行 chunk 混入两个模型版本。若算法使用行为策略概率，人工干预和过期轨迹必须按该算法的离策略规则处理。

<a id="recap-rlinf-9-分阶段交付与验收"></a>

### 9. 分阶段交付与验收

| 阶段 | 交付 | 验收重点 |
| --- | --- | --- |
| P0：数据闭环 | 全轨迹 recorder、结果标注、来源/版本字段、数据审计 | 自主成功、自主失败、人工纠正、采集取消均可追溯；复位及失效动作不混入任务 |
| P1：离线最小版本 | 回报构造、价值训练、优势附属表、Pi05 条件训练与推理 | 已知小轨迹的回报/优势正确；tokenizer 前后条件可见；原有 RTC 与 DAgger 不回归 |
| P2：效果对照 | 固定任务/场景的对照评测、误差与资源分析 | 比较当前 SFT、DAgger 微调、成功数据 BC、RECAP；记录自主成功率及人为干预 |
| P3：RLinf 扩展 | 先外部价值后端，按需要进一步接入在线 workers | 录制回放环境通过后再验证真机；权重版本、环境 reset、断连恢复和回报一致 |

工期粗估：P0 约 3～5 个工作日，P1 约 1～2 周，P2 主要取决于采集与评测数量；RLinf 价值后端适配再预留约一周，完整在线接入通常还需数周。这里假设一名熟悉当前代码的工程师、机械臂与训练资源可用；不含收集足够数据或达到目标成功率的时间，也不构成进度保证。

建议先收集约 20～50 个带明确结果的完整 episode 验证链路，再按任务难度扩大成功/失败覆盖。这是工程启动规模建议，不是“达到该数量即可训练好价值函数”的算法结论。

验收应覆盖：

1. **数据正确性**：帧索引唯一，图像、状态、命令对齐；episode 和连续区间边界正确；人工/自主来源以及真实结果可追溯。
2. **标签正确性**：手算轨迹验证 N-step、终止、截断和 reward/value 缩放；附属表与数据快照严格匹配；阈值按选定协议计算。
3. **泛化与泄漏**：按 episode/采集轮次切分训练与验证；价值模型不能通过 frame_index、最终结果字段直接读取答案。
4. **训练/部署一致性**：prompt 条件不被覆盖或截断；checkpoint 保存并恢复同一条件和归一化设置；推理默认选择已训练的条件。
5. **RTC 一致性**：前缀坐标系和单位不变，hard-prefix 不漂移，loss mask 正确；比较延迟、队列空转和动作不连续情况。
6. **任务效果**：分别报告无人接管成功率、人工辅助成功率、每回合干预次数、成功耗时、失败类型；固定场景分布并给出样本数/置信区间。

资源方面，第一版可在同一训练 GPU 上顺序运行价值训练与策略微调，价值网络不必部署到机器人端。先使用较小 batch、梯度累积及可选冻结/LoRA 实测显存，避免直接照搬外部多卡配置。当前硬件的显存余量、训练吞吐和端到端延迟尚未测量，因此本报告不提供每轮训练耗时承诺。

**当前的下一步实现任务**是“RECAP 数据快照校验 + 独立回报计算阶段”。已有完整任务录制与明确结果标签；下一步需验证无效动作、连续区间、实际时间和终止位置，并用手算轨迹检验标签，再接入价值训练、优势标注与策略优化。阶段顺序和目录以[架构约定](../development/architecture.md#recap-离线阶段与代码组织)为准。

</details>

<a id="a2c2"></a>

## 2026-10-15：A2C2 云端时延迁移设计

<details>
<summary>展开2026-10-15：A2C2 云端时延迁移设计</summary>

日期：2026-10-15。状态：论文和源码审阅、设计建议；本次没有接入或运行修正头。

当前约束是云端 A100、客户端有 NVIDIA GPU、单个云端推理请求在途、chunk 长度 50，策略端点约 30 Hz，经插值以约 60 Hz 下发。目标是长预测、短开环执行，让新的观测尽快影响动作。客户端 GPU 型号、显存与端到端运行时间尚未确认。

建议并行推进图像传输减负与本地修正头研究。延迟估计只能帮助安排切换，无法让云端模型提前看到尚未到达的观测；本地闭环可以在云端等待期间响应新观测。修正头不能替代任意时长的云端重规划。

<a id="a2c2-核验过的官方实现"></a>

### 核验过的官方实现

用户提及的论文对应 [Leave No Observation Behind: Real-time Correction for VLA Action Chunks](https://arxiv.org/abs/2509.23224)，方法名为 Asynchronous Action Chunk Correction，缩写 A2C2。官方发布了 [LIBERO 代码](https://github.com/k1000dai/a2c2-libero)与 [Kinetix 代码](https://github.com/k1000dai/a2c2-kinetix)。本次重点阅读与机器人视觉输入更接近的 LIBERO 实现，固定版本为 `54dd088302a0ef3f50c4add3ec927ab94d76a406`。

| 官方代码 | 已核实的行为 | 对本项目的意义 |
| --- | --- | --- |
| [modeling_residual_transformer.py](https://github.com/k1000dai/a2c2-libero/blob/54dd088302a0ef3f50c4add3ec927ab94d76a406/src/lerobot/policies/residual_transformer/modeling_residual_transformer.py) | 当前图像和状态、基础动作、完整原始 chunk、时间特征、可选 VLM 特征进入修正网络。归一化动作空间内学习专家动作与基础动作的差，再相加并反归一化。 | 可迁移残差建模方式；需要适配本项目的 processor、动作单位和 π0.5 特征。 |
| [train_residual_transformer.py](https://github.com/k1000dai/a2c2-libero/blob/54dd088302a0ef3f50c4add3ec927ab94d76a406/src/lerobot/scripts/train_residual_transformer.py) | 在同一 episode 内选源时刻 s 和偏移 k，取 s 的预测第 k 项与 s+k 的观测、专家动作组成样本。 | 可利用已有 Piper 示教启动训练；修正头需要训练，基础模型可以冻结。 |
| [create_dataset_for_residualpolicy.py](https://github.com/k1000dai/a2c2-libero/blob/54dd088302a0ef3f50c4add3ec927ab94d76a406/eval_libero/create_dataset_for_residualpolicy.py) | 在示教数据上运行基础模型，缓存预测 chunk 和 VLM 表征。 | 可以离线生成缓存，不必在每次训练迭代运行 π0.5。 |
| [evaluation_libero.py](https://github.com/k1000dai/a2c2-libero/blob/54dd088302a0ef3f50c4add3ec927ab94d76a406/eval_libero/evaluation_libero.py) | 每个环境步读取新观测并修正当前基础动作；用 pending chunk 模拟给定延迟。 | 是研究参考实现，没有替本项目实现真实网络抖动、控制线程截止时间、重置与过期结果处理。 |

论文在仿真中验证方法。附录 A.5 报告 32M 修正头在 RTX 5080 Laptop 16 GB 上的 100 次平均推理时间约 4.7 ms；这不是当前客户端上的控制周期预算，也没有提供本项目所需的采集至下发 P99。参见[论文附录](https://arxiv.org/html/2509.23224v1#A5)。

<a id="a2c2-建议的执行结构"></a>

### 建议的执行结构

云端继续用旧观测产生名义计划；本地用最新观测修正即将执行的一步：

```text
云端 π0.5 → 50 步名义 chunk + 少量上下文 → 本地修正头 → 30 Hz 策略端点 → 60 Hz 插值 → Piper
                                                    ↑
                              最新 RGB、关节状态、原 chunk 索引、观测年龄
```

建议原型的输入与输出为：

```text
corrected_target = base_target + correction(
    latest_images, latest_joint_state,
    base_target, immutable_source_chunk, source_chunk_index,
    source_context, source_observation_age, local_image_age
)
```

完整 chunk 和原始索引来自官方实现；显式加入两种观测年龄是本项目针对抖动和停顿的扩展建议。动作索引在停顿期间可能不增长，不能用 k/30 代替实际经过时间。原始 chunk 的索引也不能用全局动作步数对 50 取模获得。

在 30 Hz 策略周期内，修正计算的总预算约为 33.3 ms，必须包括图像预处理、数据拷贝和调度。先保留现有 60 Hz 插值，无需一开始就在每个电机 tick 运行视觉网络。每步新观测能够影响动作是目标，能否达标需要在实际客户端上测量。

云端重规划仍然尽早触发，不能为了修正头而增加固定执行长度。若云端一次请求需要 T 秒，单请求架构下新的云端计划产生速度仍受 T 限制；本地修正主要缩短局部反馈的等待时间，不能保证承担全新的语义任务或无限期纠正过期计划。

<a id="a2c2-本项目需要修改的接口"></a>

### 本项目需要修改的接口

| 位置 | 当前行为 | 迁移要求 |
| --- | --- | --- |
| `robot_client_deployment.py::_InterpolatedClient.control_loop_action` | 取出端点后交给插值器；已经进入插值的端点保持不变。外层持有生命周期和命令锁。 | 修正结果必须在端点提交前准备好。独立 worker 计算，控制线程只检查结果并原子提交，不在锁内等待相机或 GPU。 |
| 同文件 `_ScheduledAction` | 已有 source observation ID 与 raw action index。 | 使用这些标识；增加 generation、图像序号和截止时间校验，防止重置、换 chunk 后误用旧修正。 |
| 同文件 observation sender | 云端请求触发观测获取。 | 建立独立、持续更新的本地观测缓存，供云端请求和修正头共享。每个消费者只取最新快照，不建立待处理旧帧队列。 |
| `rtc_remote.py::RemoteRTCActionChunk` | 返回动作和 RTC 元数据，不携带 VLM 表征。 | 加可选的小型上下文字段，在客户端按 source ID 保存不可变完整 chunk；避免传输整个 KV cache。 |
| `modeling_pi05.py::sample_actions` | 现有 VLM 前缀 forward 返回值的第一项被忽略，保留 KV cache。 | 核验输出后，复用这一次 forward 的少量隐藏特征作为上下文；训练与部署使用相同提取方式，不额外运行一次完整 VLM。 |
| `piper_follower_PyAgxArm.py::send_action` | 下发前仍可能做关节和夹爪 EMA。 | 分别记录基础动作、修正目标、滤波后命令与测量状态。结合跟踪误差评估滤波造成的滞后，避免修正收益被额外平滑抵消。 |

动作空间建议先统一到后处理后的绝对关节/夹爪目标，并使用专门的归一化统计训练修正头。必须明确 π0.5 的相对动作重定位与修正发生的顺序。不能把旧观测下的相对动作直接与当前绝对角度相加。

为修正幅度、目标变化率和夹爪定义独立限制。修正结果超时或标识失效时，走现有有效动作或停顿策略；不要照抄 LIBERO 的全零动作兜底，因为 Piper 全零位置指令有实际运动含义。

ZMQ 相机还有两个需要处理的细节：`async_read()` 消费并清除共享新帧事件，不宜让两个独立消费者都等待它；`latest_timestamp` 当前是在接收解码后记录，并不是传感器曝光时刻。可复用非阻塞读取思路，但需要共享快照、帧序号和明确的时间戳语义。跨机器单程耗时不能直接用未同步的时钟相减。

<a id="a2c2-与-rtc-前缀的关系"></a>

### 与 RTC 前缀的关系

当前 guided 路径通过 `RTCActionRef` 从服务器缓存恢复名义动作，支持已有 splice bridge，不能表达任意学习到的残差。客户端如果改了实际提交的端点，服务器仍按旧引用恢复前缀，二者会失配。

trained 路径发送显式前缀，并在 `TrainedRTCClientRuntime.accept()` 检查返回前缀和请求快照相同。但请求发出后，本地根据新图像产生的修正并不在快照里。因此即使这项检查通过，也不能推出修正后的下发端点与该前缀一致。这是计划协议问题，不代表当前 RTC 本来就保证物理关节状态精确等于前缀。

回传已知修正和实际关节状态有帮助，但无法预先回传未来观测产生的修正。保留两种明确的设计选择：

1. 将 RTC 前缀定义为名义参考，本地修正作为反馈控制器。需要显式区分名义计划和实际提交目标，并在相同执行机制下训练、评估；不能沿用“硬前缀等于实际提交动作”的解释。
2. 在已承诺的前缀窗口内冻结修正。它更容易保持现有前缀契约，却会降低等待期间的响应性，与本次优化目标存在冲突。

因此建议先独立验证单请求异步 π0.5 + A2C2，并保留现有 RTC 作为比较基线。取得效果后再实验 guided RTC 的名义参考方案；严格 trained RTC 的组合另行设计。论文称方法与 RTC 互补，并不等于开源 LIBERO 示例已经验证了本项目的前缀契约。

<a id="a2c2-无需训练就能推进的优化"></a>

### 无需训练就能推进的优化

1. **降低上传图像体积。** 本地日志 `logs/robot_client_deployment_1791887645.log:316` 等记录每次发送约 1.84 MB，接近两路 640×480 uint8 RGB 原图。若实际 checkpoint 与当前 π0.5 默认 224×224 输入一致，可以将等价 resize/pad 提前到客户端。两路原始像素从 1,843,200 字节变为 301,056 字节，约减少到 1/6.12。保持宽高比、颜色、数值范围与插值约定，调整传输元数据；“等价”需要用模型输入张量对照验证。
2. **再比较图像编码。** 基于端到端耗时和任务表现评估 JPEG 等方案；既有相机传输已压缩时避免无谓解码再编码。上传维持 uint8 或压缩字节，避免转 float32 后扩大四倍。传输耗时收益取决于实测带宽、编码成本和网络抖动，不能把像素减少比例当作整体加速比。
3. **消除观测积压。** 本地持续采集，发送时拿最新快照；预处理、图像传输与电机下发分离。控制 tick 不因获取相机新帧阻塞。
4. **单独优化服务器耗时和尾部抖动。** 根据实际加载配置和 profiler 分开看预处理、VLM 编码、去噪、RTC 引导、GPU 等待与后处理。再选择专用 GPU、预热、编译、精度或去噪步数实验，并验证策略质量。当前代码默认值不能证明服务端采用了同样配置。
5. **以新观测何时影响动作衡量收益。** 上轮增加的 `RTC RPC PHASES` 可区分服务器阶段与其余耗时；其中 `outside_server_ms` 包含传输、序列化、排队等，不能直接叫网络 RTT。还需要图像年龄和“观测被修正头使用→对应端点实际下发”的关联记录。

<a id="a2c2-训练和验证顺序"></a>

### 训练和验证顺序

第一阶段先完成传输和观测缓存优化，记录现有 guided/trained 的真实延迟分布、任务成功率、切换回退与停顿。

第二阶段冻结当前 π0.5，在 Piper 示教上缓存预测和上下文，训练修正头。按 episode 划分训练/验证集合。初始沿用官方的跨时刻监督，之后让样本覆盖日志里的实际 chunk 年龄与抖动。仅改变时间标签并不能合成停顿后的真实视觉和接触状态；这些情况需要回放环境或新增执行/人工纠正数据。若以后结合 RTC，缓存生成也要覆盖相应的前缀条件，不能仅在无前缀输出上训练后假定可直接泛化。

第三阶段在客户端进行只记录输出的运行，测量修正端到端 P50/P90/P99、错过截止时间比例、修正幅度，以及基础/修正/滤波后/实测关节之间的差异。小离线 MSE 不代表闭环成功，尤其不能用执行过的失败动作本身充当专家标签。

第四阶段做受控任务对比：当前 RTC、普通异步策略、普通异步策略加修正头。在一致的延迟条件、初始状态和任务下比较成功率、完成时间、回退、局部响应时间和停顿。合格后才研究 guided 混合方案；trained 混合方案需要单独验证前缀语义。

优先交付顺序：图像 payload 优化及共享观测缓存 → π0.5 缓存数据导出与修正头训练 → 本地独立 worker 和影子运行 → 受控执行 → RTC 组合实验。

</details>
