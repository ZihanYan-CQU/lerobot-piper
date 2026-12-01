# 开发参考：推理与接管

[返回手册首页](../README.md)

查阅远程请求调度、RTC、单机线程、PI05 推理和 DAgger 控制权交接的实现。运行命令分别在[部署](../deployment.md)与[DAgger](../dagger.md)手册。

选择需要修改的子系统。各节保留原实现说明、状态边界、代码入口与验证范围。

本页章节：[远程部署：请求、RTC、动作计划与复位](#remote) · [单机推理：线程、观测与动作时效](#local) · [PI05：图像、精度、编译与预热](#pi05) · [DAgger：接管状态机与纠正数据](#dagger)。

按需展开章节；命令中的路径、设备和模型名称均需按实际情况核对。

<a id="remote"></a>

## 远程部署：请求、RTC、动作计划与复位

<details>
<summary>展开远程部署：请求、RTC、动作计划与复位</summary>

本文保留请求、线程、动作计划和复位的实现说明。原说明基线为 2026-10-15，目录边界于 2026-10-17 更新；后续功能与验证日期在各专题内保留。双端目录见本页[目录与依赖边界](#remote-目录与依赖边界)，人工接管见 [DAgger 架构](#dagger)。

图像输入、精度档位与预热独立放在 [PI05 推理架构](#pi05)；延迟试验及历史测量放在 [PI05 性能排查](../archive/diagnostics.md#performance)。

<a id="remote-本页阅读路线"></a>

### 本页阅读路线

- [目录边界](#remote-目录与依赖边界)、[文件职责](#remote-2-从哪些文件读起)、[线程与请求](#remote-3-线程队列与一次正常请求)、[执行步与请求编号](#remote-4-动作步插值占用与请求-id)。
- [Guided RTC](#remote-5-guided-rtc什么时候请求如何生成如何合并)、[插值和驱动平滑](#remote-6-线性插值与-piper-ema)、[Trained 训练条件](#remote-7-trained-rtc训练端到底改变了什么)与[远端执行](#remote-8-trained-rtc远程部署的独立路径)。
- [复位与重试](#remote-10-重试复位和故障)、[双端参数职责](#remote-11-参数应放在哪一端)、[连续观测](#remote-16-持续采集发请求时选择最新快照)。

<a id="remote-1-系统解决什么问题"></a>

<a id="remote-系统解决什么问题"></a>

### 系统解决什么问题

模型一次预测 `actions_per_chunk` 个未来动作。机器人执行旧动作时，后台采集观测、上传到服务器、生成下一块动作，再将仍有效的部分接入执行计划。

四件事分工不同：

| 机制 | 解决的问题 | 发生位置 |
| --- | --- | --- |
| 异步客户端/服务器 | 采集、网络和推理较慢时，控制线程仍能执行已有动作 | deployment 基础设施 |
| Guided RTC | 生成下一块时参考旧轨迹，改善跨块衔接 | 服务器的去噪过程 |
| Trained RTC | 训练模型在已知干净动作前缀下预测后续动作，推理时固定前缀 | Pi05 训练代码 + 独立部署 runtime |
| 线性插值 | 在两个 policy endpoint 之间增加下发命令 | 客户端 `ActionInterpolator` |

单请求在途和异步执行可以同时成立：**只有一个仍有效的推理请求，但机器人与该请求的采集、传输、推理并行工作。** `SendObservations` 上传成功仅表示服务器收到了请求，不表示动作已生成。

<a id="remote-2-从哪些文件读起"></a>

<a id="remote-从哪些文件读起"></a>

### 从哪些文件读起

<a id="remote-目录与依赖边界"></a>

#### 目录与依赖边界

`src/lerobot/async_inference/` 按部署位置分为三类，迁移步骤见[连接与迁移](../deployment.md#connection)：

| 目录 | 职责 | 迁移到哪端 |
| --- | --- | --- |
| `shared/` | 双端共用的配置、通信对象、图像传输、诊断、RTC 与 RECAP 辅助逻辑 | 两端 |
| `server/` | 策略加载、推理、PI05 预热和 guided RTC 处理器 | 服务端 |
| `client/` | 机器人控制、插值、人工接管、DAgger / RECAP 数据记录 | 客户端 |

`shared/configs.py` 和 `shared/rtc_trained.py` 仍完整保留两端代码。`shared/` 不导入本目录下的服务端或客户端入口；服务端与客户端也不互相导入。子包的 `__init__.py` 不主动加载入口。

<a id="remote-核心文件"></a>

#### 核心文件

| 文件 | 主要职责 / 推荐定位符 |
| --- | --- |
| [client/runtime/deployment.py](../../src/lerobot/async_inference/client/runtime/deployment.py) | `RobotClientDeployment` 生命周期、单请求门控与观测快照，`_InterpolatedClient` 插值下发，`_InterpolatedActionSchedule` guided 动作计划 |
| [policy_server_deployment.py](../../src/lerobot/async_inference/server/policy_server_deployment.py) | `PolicyServerDeployment` 握手/模型缓存/代际切换；`_RTCServer` 推理工作线程和 guided RTC |
| [rtc_trained.py](../../src/lerobot/async_inference/shared/rtc_trained.py) | `TrainedRTCClientRuntime`、`TrainedRTCServerRuntime`、`TrainedActionSchedule` |
| [rtc_remote.py](../../src/lerobot/async_inference/shared/rtc_remote.py) | 请求、动作块、重试响应、动作引用、协议版本，以及 rollout generation / 请求序号的编解码 |
| [configs.py](../../src/lerobot/async_inference/shared/configs.py) | 公共配置与旧异步入口专用配置的拆分 |
| [action_interpolator.py](../../src/lerobot/utils/action_interpolator.py) / [cycle_timer.py](../../src/lerobot/utils/cycle_timer.py) | 线性插值与控制节拍 |
| [modeling_rtc.py](../../src/lerobot/policies/rtc/modeling_rtc.py) / [relative.py](../../src/lerobot/policies/rtc/relative.py) | guided 权重、引导修正，以及相对动作前缀重新锚定 |
| [modeling_pi05.py](../../src/lerobot/policies/pi05/modeling_pi05.py) / [flow_matching.py](../../src/lerobot/policies/common/flow_matching.py) | trained RTC 的训练输入、loss、硬前缀去噪 |

实际客户端继承关系为：

```text
_RTCClient
  └─ _InterpolatedClient
       └─ RobotClientDeployment
```

实际服务器继承关系为：

```text
_BasePolicyServer
  └─ _RTCServer
       └─ PolicyServerDeployment
```

入口没有继承历史 `robot_client_rtc*` / `policy_server_rtc*` 文件。旧实现已删除，研究当前行为时应沿上面的类层次阅读。

<a id="remote-文件维护边界"></a>

#### 文件维护边界

- 机器人端顶层的 `robot_client*.py` 是启动入口。参数定义在 `client/configs/`，控制循环在 `client/runtime/`，数据写入在 `client/recording/`。[客户端导航](../../src/lerobot/async_inference/client/README.md)
- 会话代际编号常量及三个编解码函数已整体合入 `shared/rtc_remote.py`，原 `shared/rtc_session.py` 已删除。通信对象和会话编号规则现在统一维护，编号格式与函数行为不变。
- `server/policy_server_dagger.py` 虽然较短，但定义了独立入口和 DAgger 模型缓存默认值，RECAP 也复用它。
- `client/interventions/base.py` 定义远程接管接口，`interventions/piper/` 管理 Piper 双臂和 CAN 桥，`interventions/teleoperator.py` 驱动绝对位置示教器。Panda 和 Reacher 各有独立的仿真接管配置。纠正窗口和 RECAP 整轮记录分别位于 `client/recording/corrections.py` 与 `client/recording/rollout_recap.py`。
- `shared/metadata_recap.py` 同时被服务端、客户端和记录器使用，保留它可以避免三者相互导入。

<a id="remote-3-线程队列与一次正常请求"></a>

<a id="remote-线程队列与一次正常请求"></a>

### 线程、队列与一次正常请求

<a id="remote-31-谁在并行运行"></a>

<a id="remote-谁在并行运行"></a>

#### 谁在并行运行

| 执行者 | 主要工作 | 等待/通信对象 |
| --- | --- | --- |
| 客户端主线程及 prompt 辅助线程 | `/start`、`/reset`、`/stop`，监控退出并清理硬件 | 生命周期条件变量、退出事件 |
| `control_loop` | 消耗动作、插值、下发命令，并判断是否需要新观测 | 本地 action schedule |
| `rtc-observation-collector` | 自主运行期间持续采集，只保留最新完整观测 | 单份 `_latest_observation`，与 RPC 独立 |
| `observation_sender` | 收到请求任务后取最新有效观测、构造当前前缀、上传请求 | 单槽 `_request_mailbox` |
| `receive_actions` | 持续调用 `GetActions` 长轮询，接收动作或 retry | 服务器 `_action_mailbox` |
| 服务器 gRPC 处理线程 | 接收完整观测，校验 ID，发布到单槽邮箱 | `_observation_mailbox` |
| 服务器 `RemoteRTCInference` 线程 | 串行处理最新待推理观测，运行预处理/模型/后处理 | 模型和 processor |

三个原有客户端工作线程通过 barrier 启动，发送线程负责启动独立采集线程；连接完成后处于 `READY`，需要 `/start` 才采集 rollout 观测。gRPC 可以有多个处理线程，但正常模型推理由一个后台工作线程串行执行。

```mermaid
sequenceDiagram
    participant C as 控制线程
    participant O as 观测发送线程
    participant S as 服务器推理线程
    participant R as 动作接收线程
    C->>C: 队列需要补充且请求槽为空
    C->>O: 先占请求槽，再发布请求任务 N
    par 继续执行
        C->>C: 旧动作 / 插值 / 下发
    and 生成下一块
        O->>O: 取持续刷新的最新观测，再快照执行进度和前缀
        O->>S: SendObservations(N)
        S->>S: 预处理、RTC 采样、后处理
        R->>S: GetActions 长轮询
        S-->>R: chunk N
        R->>R: 校验并更新动作计划，释放匹配请求槽
    end
    C->>O: 下一控制 tick 若需要补充，再发布 N+1
```

图中箭头简化了 gRPC 接收线程和服务端邮箱，模型不会在上传 RPC 里同步完成。

<a id="remote-32-请求槽为何要在发布请求任务之前占用"></a>

<a id="remote-请求槽为何要在发布请求任务之前占用"></a>

#### 请求槽为何要在发布请求任务之前占用

`RobotClientDeployment._request_observation_if_ready()` 按以下顺序执行：

1. 确认当前为 `RUNNING`，处理已有请求超时。
2. 如果 `_inflight_request_id` 非空，直接返回，连队列扫描都跳过。
3. 查询剩余连续动作数和触发阈值；无需补充时返回。
4. 构造 ID，设置 `_inflight_request_id`、请求起始时间，再写入请求邮箱。

请求槽覆盖 **邮箱等待 → 选择/等待新鲜观测 → 序列化 → 上传 → 推理 → 动作返回及处理**。采集线程可在此期间持续更新缓存，但不会自行发请求。邮箱只有一个位置本身不足以实现这个约束；真正的约束是请求槽。

正常情况下，下一次请求基于上一结果处理后的计划产生。这避免“上一请求未返回，队列已接近耗尽，又用极短旧前缀发出另一请求；随后前一个结果改写了实际执行路径”的时序问题。它不保证网络足够快，也不保证永不缺动作。

<a id="remote-33-触发时刻和采集快照时刻不同"></a>

<a id="remote-触发时刻和采集快照时刻不同"></a>

#### 触发时刻和采集快照时刻不同

控制线程发布请求任务时，并没有立即固定 action prefix。默认发送线程选择后台最新完成、满足新鲜度要求的观测，然后取得当前执行快照。关闭 `continuous_observation` 时，才恢复请求触发后调用 `robot.get_observation()` 的方式：

```text
触发时 executed = 100
等待发送线程/新鲜观测期间机器人继续执行
快照时 executed = 103
请求的 chunk_start / observation.timestep = 104
前缀也从快照时的实际剩余计划取
```

`_snapshot_execution_state()` 将动作进度和动作前缀配对，缓存只保存传感器值。相机调用和上传 RPC 放在 lifecycle 锁之外，采集前后重新检查 generation，避免慢相机/网络阻塞动作下发和代际切换；实际复位运动仍与正在进行的硬件采集互斥。

这是**调度元数据的一致快照**，不代表关节、各相机曝光、网络时钟具备硬件级同步。缓存存在有限的传感器滞后，通过 `observation_max_age_s` 限制并单独记录；详见[持续采集，发请求时选择最新快照](#remote-16-持续采集发请求时选择最新快照)。

<a id="remote-4-动作步插值占用与请求-id"></a>

<a id="remote-动作步插值占用与请求-id"></a>

### 动作步、插值占用与请求 ID

有两个不同的 “in-flight”，不能混淆：

| 状态 | 含义 | 何时释放 |
| --- | --- | --- |
| `_inflight_request_id` | 一个仍有效的观测/推理请求 | 结果处理、失败、超时或生命周期失效 |
| `action_schedule._inflight` | 插值器已经取走、正在向其运动的 policy endpoint | 该 endpoint 的最后一个插值命令成功下发 |

guided schedule 把“可替换未来动作”和“插值器占用的 endpoint”分开。`consume_next()` 将下一个 endpoint 从未来字典移入 `_inflight`；后来的 chunk 不能修改它。`qsize()` 和 prefix 快照仍包含这个 endpoint，因为它还没下发完。

`latest_action` 表示最后一个完成命令下发的 policy endpoint 索引，不是已由位置传感器验证到位的索引。`first_mutable_step()` 越过已下发和正在插值的 endpoint，给出真正允许新 chunk 改写的第一步。

请求 ID 使用：

```text
observation_id = (rollout_generation << 32) | request_sequence
```

开始新 rollout、复位、停止，以及 DAgger 暂停都会更新 generation。旧请求即使晚到，也不能修改新一轮计划。同一 generation 内的超时请求另有 `_retired_request_id` 防止其晚到结果生效。

<a id="remote-5-guided-rtc什么时候请求如何生成如何合并"></a>

<a id="remote-guided-rtc什么时候请求如何生成如何合并"></a>

### Guided RTC：什么时候请求、如何生成、如何合并

<a id="remote-51-客户端触发阈值"></a>

<a id="remote-客户端触发阈值"></a>

#### 客户端触发阈值

记 `C = actions_per_chunk`，`q = 剩余连续 policy endpoint 数`，`m = rtt_trigger_margin_steps`。

固定阈值为 `q0 = floor(C * chunk_size_threshold)`。默认 `chunk_size_threshold=0.5`。

当 `adaptive_rtt_trigger=true` 且已有请求延迟估计时：

```text
R = ceil(平滑后的“触发请求到动作返回”延迟步数)
latency_guard    = R + m
continuous_refill = C - R + m
threshold = min(C - 1, max(q0, latency_guard, continuous_refill))
```

`q <= threshold` 且请求槽为空时允许补充；`_force_fresh_snapshot` 可跳过队列阈值，但仍不能越过请求槽。

默认自适应模式在匹配请求的结果到达后，会设置 `_force_fresh_snapshot`，在**下一个控制 tick** 允许采集新的观测。即使这次返回比历史估计快、队列仍很长，也不会为了等到阈值而延后重规划。关闭 `adaptive_rtt_trigger` 可恢复 guided 固定阈值触发。

`latency_guard` 为下一次等待保留动作；`continuous_refill` 让已返回的块在剩余动作不多时能尽快接续下一请求。较慢延迟样本立即抬高估计，较快样本以 `0.2` 的比例逐步降低估计。请求槽占用期间，阈值再高也不会发出第二个有效请求。

这一估计使用单调时钟，包含采集前的邮箱等待及采集时间。它和服务器用于去噪的 delay buffer 是两套用途不同的量。代码还会对 `2 * 本次延迟步数 + m >= C` 的持续容量不足给出警告；警告不会自动增大 chunk 或降低 fps。

<a id="remote-52-前缀用引用传输"></a>

<a id="remote-前缀用引用传输"></a>

#### 前缀用引用传输

guided 请求主要包含：

```text
RemoteRTCObservation
  observation                  观测、任务、时间戳、起始步
  observation_id               generation + 请求序号
  executed_action_step         已消耗到的 policy step
  action_refs                  未来连续动作的来源引用
  latency_feedback_*           上一有效结果的延迟反馈
```

普通引用 `RTCActionRef(source_observation_id, action_index)` 指向服务器缓存中某块的某一行。服务器同时缓存模型空间动作和后处理后的可执行动作，默认保留 10 块。

`_reconstruct_prefix()` 最多重建 `rtc.execution_horizon` 步。若引用丢失，返回 `prefix_unavailable` 重试响应，要求客户端重新采集；不会静默把“无法重建前缀”解释为“可以不使用动作前缀”。

若 checkpoint 使用相对动作，旧块相对的是旧观测状态。服务器用缓存的**绝对动作**和**本次观测状态**重新做相对化、归一化，避免直接沿用旧坐标原点。

<a id="remote-53-服务器生成下一块"></a>

<a id="remote-服务器生成下一块"></a>

#### 服务器生成下一块

主调用链是：

```text
_predict_remote_chunk()
  → raw_observation_to_observation()
  → preprocessor：观测预处理，并保存本次相对动作参考状态
  → _reconstruct_prefix() / reanchor_relative_rtc_prefix()
  → 计算 conditioned_delay
  → policy.predict_action_chunk(...)
  → 对整块调用 postprocessor
  → 缓存原始/可执行动作，返回 RemoteRTCActionChunk
```

服务器默认保留最近 10 个不同请求的客户端 RTT，使用 nearest-rank P90，再加 1 个 policy step 的余量。RTT 用客户端单调时钟计算，起点为执行前缀快照，终点为结果到达。服务端自身处理耗时存入独立窗口，仅在尚无客户端 RTT 时作为启动估计；同一请求不再以“服务器耗时 + 客户端 RTT”计入两次。

`rtc_delay_quantile=1.0` 可选择窗口最大值。P90 在不足 10 个样本时仍取最大值，满 10 个样本后可以排除一个尾部值。预算还取 P90 与快升慢降保护值的较大者：真实慢样本立即抬高估计，较快样本以 0.2 系数逐步降低。保护值不超过当前窗口的最大 RTT，旧尖峰退出窗口后不再留下额外拖尾。只排除明确标记的启动预热，不丢弃正常请求的慢样本；迟到接纳检查仍然必要。

例如，保护值原为 400 ms，收到 800 ms 的真实请求后立即变为 800 ms；随后连续收到 400 ms，保护值依次降到 720、656、604.8 ms。guided 预算取 `max(P90, 保护值)`，换算为步数后再加 margin，并受前缀/执行窗口约束。两者不相加，也不会让服务器额外等待；代价是短期内更保守、更多沿用旧动作前缀。客户端另有包含采集/等待时间的触发估计，用于提前发起下一次请求，不能把它与服务器 RTT 直接累加。

设真实重建长度为 `P`，估计延迟为 `d_est`，实际引导起始长度为：

```text
P > 0：d = min(d_est + rtc_delay_margin_steps, P, C - 1)
P = 0：d = 0，无旧动作引导
有效 mask 终点 E = min(rtc.execution_horizon, 传入的真实前缀长度)
```

默认 deployment 使用指数衰减权重：前 `d` 步权重为 1，`d` 到 `E` 之间逐渐衰减，`E` 之后为 0。**guided 的权重 1 也不等于硬拷贝这些动作。** 它是去噪修正，与 trained 的硬前缀不同。

服务器保留真实前缀长度；`RTCProcessor` 先裁定有效引导范围，再为张量形状补零。不能先把短前缀补成长前缀，再把补的值当真实轨迹施加非零 guidance。

部署使用轻量 guided 引导，不在模型 forward 前开启输入梯度。2026-10-16 已移除本地完整 VJP 扩展及其开关；旧启动命令中的 `--rtc_full_vjp=...` 和离线脚本的 `--rtc-full-vjp` 都应删除。轻量路径保留前缀约束及权重，不应描述为与论文完整 VJP 数值等价。

<a id="remote-54-返回时检查真实执行进度"></a>

<a id="remote-返回时检查真实执行进度"></a>

#### 返回时检查真实执行进度

客户端先处理 generation、废弃请求、模式以及重复/乱序块，再计算：

```text
execution_delay = max(0, first_mutable_step - chunk_start_step)
wall_delay      = ceil(观测到结果的墙钟时间 * fps)
```

接纳依据使用动作进度。队列耗尽时墙钟继续走，但 policy step 不会凭空前进。

guided 默认仍使用本地的 `execution_delay > conditioned_delay + 3` 拒收规则。配置 `guided_late_action_tolerances` 后，超出这 3 步的结果会进入轨迹相容性检查，而不是直接丢弃：

- 按绝对步号比较本次块起点至已冻结 endpoint 的**每一行**，包含已执行的目标和正在插值的目标，防止中途走了不同轨迹、最后又碰巧回到同一锚点。guided 的强约束区也接受检查，因为它不是硬拷贝。
- 比较第一个可执行新动作与同一步的旧目标；队列耗尽时，与最后一个已承诺目标比较。
- 所有特征误差均在各自容差内才立即合并。历史缺失、没有可执行后缀或误差超限仍拒收并重新采集。

容差字典必须完整覆盖机器人 `action_features`，单位与动作一致，例如 Piper 的关节为弧度、夹爪为米。空字典保留原规则。检查使用的是已承诺的**目标轨迹**，并不验证 EMA 后的实发命令、真实关节状态、接触状态或任务语义；不能将通过检查等同于消除了回退。`RTC GUIDED LATE` 会记录接纳原因和最大归一化误差，`max_error_ratio <= 1` 表示满足容差。

有效块按**绝对动作步**合并：

- 已下发或正在插值的 endpoint 保持不变。
- 可变未来区域内，较新请求 ID 的动作覆盖较旧动作，即逐步 LWW。
- 不把 `conditioned_delay` 当成客户端必须保留旧队列的硬所有权边界。
- 被跳过的旧行保留为合并过程的上下文，日志区分 `stale / inserted / replaced`。

<a id="remote-6-线性插值与-piper-ema"></a>

<a id="remote-线性插值与-piper-ema"></a>

### 线性插值与 Piper EMA

<a id="remote-61-线性插值"></a>

<a id="remote-线性插值"></a>

#### 线性插值

`interpolation_multiplier=N` 时，对相邻 endpoint `A`、`B` 下发：

```text
A + (B - A) / N, A + 2(B - A) / N, ..., B
```

例如 `fps=30, N=2`：policy/RTC 仍按 30 Hz、50 步等单位工作，常规命令按 60 Hz 下发。RTC 延迟、前缀长度和队列阈值都不乘 2。最后一项直接拷贝 `B`，避免浮点插值误差改变 endpoint。

普通 deployment 第一项没有前一动作作插值起点，会直接下发第一项；之后开始 N 倍插值。DAgger 在启动时显式用当前姿态播种插值器，细节见其文档。

只有 `emitted_policy_action=true` 且命令已成功下发后，才 `commit_inflight()` 并更新 `latest_action`。提高插值倍数不会提高模型推理频率，也不会自动缩小模型生成的跨块跳变。

<a id="remote-62-动作插值与驱动平滑"></a>

<a id="remote-动作插值与驱动平滑"></a>

#### 动作插值与驱动平滑

| 层 | 是否改动 policy endpoint | 作用范围 / 默认值 |
| --- | --- | --- |
| `ActionInterpolator` | 保留 endpoint，插入中间命令 | guided 和 trained；倍数默认 1 |
| Piper EMA | 改变实际发给驱动的命令目标 | 取决于机器人/控制器配置；不属于 RTC 算法 |

将跨块偏差分摊到后续若干 endpoint 的拼接桥接已经删除。未来动作保留新模型输出，已进入插值的 endpoint 保持不可改写；`RTCActionRef` 只记录动作来源与行号。旧命令必须移除 `--active_splice_bridge_steps`，即使其值为 0。正常线性插值与双臂 CAN 通信桥保留。

普通 Piper `send_action()` 还可能执行 `cmd = alpha * target + (1-alpha) * previous_cmd`。机器人 dataclass 默认关节 `alpha=0.25`、夹爪 `alpha=0.5`；本机部署 JSON 将两者显式设为 `1`。`alpha=1` 跳过该低通。这可能使实际下发值落后于插值目标。开启 `--debug_rtc_diagnostics=true` 后，命令日志会记录 requested/sent 的差异；`latest_action` 仍是序列进度，不代表测量位置已到位。相关代码：[Piper 驱动](../../src/lerobot/robots/piper_follower/piper_follower_PyAgxArm.py)。

普通 `send_action()` 经可选 EMA 后通过 `write_js()` / SDK `move_js()` 连续下发。复位使用独立的 planned 路径，不复用这层 streaming EMA。

命令跳变、反向和跟踪误差阈值仅在 `debug_rtc_diagnostics=true` 时用于**诊断告警**，不自动限速、裁剪或改变模型动作。

<a id="remote-7-trained-rtc训练端到底改变了什么"></a>

<a id="remote-trained-rtc训练端到底改变了什么"></a>

### Trained RTC：训练端到底改变了什么

当前独立 deployment trained 路径限定 Pi05。训练算法在 `PI05Policy.forward()` 内，部署文件本身不执行训练。

设训练动作块为 `A`，长度 `H=policy.chunk_size`，最大训练前缀长度为 `D=policy.rtc_training_max_delay`：

1. 每个样本独立均匀采样 `d ∈ {0, 1, ..., D}`；`D=0` 时关闭此训练分支。
2. 前 `d` 个动作直接使用数据集中的干净真值，对应 flow timestep 设为 0。
3. 后缀按普通 flow matching 加噪：`x_t = t * noise + (1-t) * A`，目标速度为 `noise - A`。
4. 模型接收每个动作位置的 timestep，学习根据观测和已知动作前缀生成后缀。
5. flow MSE 只对后缀求平均，排除已知前缀；loss 先截到真实动作维度，避免模型补齐维度进入实际动作 loss。

```text
训练样本： [A0 A1 A2 A3 A4 A5 ...]
采样 d=3： [干净前缀   ][加噪后缀 ...]
时间输入： [0  0  0   ][t  t  t  ...]
loss：     [不计入     ][预测误差 ...]
```

约束为 `0 <= D < H`。训练前缀来自数据集，不是在线 deployment 上传的远程前缀。两者的联系是：训练让模型学会这一条件形式，部署时用当前已经计划好的动作替换干净前缀。

训练配置片段（加入你已有的 Pi05 训练命令）：

```bash
--policy.rtc_training_max_delay=10
```

需要在这个配置下实际训练/微调并保存 checkpoint。给一个普通 checkpoint 手改同名配置值，并不等于已经学会 trained RTC。

推理时 `PI05Pytorch.sample_actions()` 准备硬前缀，`euler_integrate()` 在**每次去噪前后**恢复该前缀，并把前缀位置的时间保持为 0；后缀正常去噪。该分支不执行 guided VJP。

<a id="remote-8-trained-rtc远程部署的独立路径"></a>

<a id="remote-trained-rtc远程部署的独立路径"></a>

### Trained RTC：远程部署的独立路径

<a id="remote-81-显式动作前缀与固定预算"></a>

<a id="remote-显式动作前缀与固定预算"></a>

#### 显式动作前缀与固定预算

`rtc_trained.py` 不导入 deployment 或历史 guided 客户端类。deployment 只提供共用的采集、RPC、代际隔离、插值下发和复位。

客户端通过 `TrainedActionSchedule.snapshot_prefix()` 发送显式的 **CPU 绝对动作张量** `trained_prefix`，包含正在插值的 endpoint 和连续未来动作。此时 `action_refs` 为空。空张量表示队列确实为空；`None` 表示缺少必要传输状态，不能当作“无需动作前缀”。无论是否有动作前缀，模型仍使用当前观测和任务条件。

服务器先处理本次观测，再把绝对动作转换到该 checkpoint 的模型空间：有相对动作时按本次 state 重新锚定，然后应用保存的归一化。

设固定预算 `B=trained.delay_steps`，训练最大值 `D`，客户端固定触发阈值 `Q=trained.queue_threshold`，请求块长 `C`：

```text
B 默认使用 checkpoint 的 D
Q 默认 floor(C / 2)
0 < B <= D
2 * B <= C <= policy.chunk_size
B <= Q < C
本次硬前缀长度 d = min(B, 本次真实前缀长度 P)
```

这些是当前部署 runtime 的固定调度选择。`B`、`Q` 不从 guided RTT 历史或自适应阈值计算。

`trained.replan_on_result=true` 为默认值：接纳本次结果后，下一个控制 tick 即允许新的观测采集，保持单请求在途。它不改变硬前缀 `B`，也不延后早到结果的合并。设为 `false` 可恢复仅按固定 `Q` 触发；`Q` 仍作为启动/回退阈值及握手预算校验的一部分。

<a id="remote-82-结果接纳"></a>

<a id="remote-结果接纳"></a>

#### 结果接纳

服务器 `predict()` 的耗时若满足 `d > 0` 且 `ceil(服务端本次处理秒数 * fps) > d`，返回 `delay_exceeded`，让客户端采集新快照。

客户端 `accept()` 还会校验：请求存在、模式/起始步/块长/步号/维度匹配，动作有限，返回的前 `d` 步与请求的绝对前缀在容差内相等。然后计算包含冻结 endpoint 的实际消耗：

```text
consumed = max(0, first_mutable_step - chunk_start_step)
P > 0 且 consumed > d → 拒绝
consumed >= 返回块长度 → 拒绝
否则 → 保留冻结 endpoint，整体替换可变后缀
```

服务器检查自身处理时间，客户端检查实际执行进度，二者覆盖不同风险。连续 RTC 接纳拒绝达到默认 5 次会使客户端停止；普通 RPC 超时走传输恢复，不计入这个硬前缀拒绝计数。

<a id="remote-83-模式差异"></a>

<a id="remote-模式差异"></a>

#### 模式差异

| 行为 | Guided | Trained |
| --- | --- | --- |
| checkpoint 要求 | 模型支持 RTC 去噪接口 | 当前限实际完成 trained RTC 训练的 Pi05 |
| 前缀传输 | 缓存引用 `action_refs` | 显式绝对张量 `trained_prefix` |
| 模型约束 | 加权去噪修正 | 每步去噪固定前 `d` 步 |
| 请求触发 | 默认结果到达即允许下一次采集，另有自适应阈值 | 默认结果到达即允许下一次采集，可退回固定 `Q` |
| 延迟预算 | 滚动延迟估计 | 固定 `B`，本次再受 `P` 限制 |
| 返回计划 | 逐步 LWW 合并 | 整体替换可变后缀 |
| 迟到容忍 | 默认 `conditioned_delay + 3`；可配置逐特征轨迹相容性检查 | `consumed <= d`，无 guided 的 3 步容忍 |
| 完整 VJP | 不使用，本地扩展已移除 | 不使用 |
| 单请求、generation、插值、复位 | 共用 | 共用 |

因此，**trained RTC 可以与异步远程执行、线性插值同时使用；当前 `rtc.mode` 选择 guided/trained 之一，不会在同一次采样里叠加两套 RTC 算法。**

<a id="remote-9-模型与传输层的性能处理"></a>

<a id="remote-模型与传输层的性能处理"></a>

### 模型与传输层的性能处理

| 实现 | 实际收益及边界 |
| --- | --- |
| 一次请求传整个 chunk | 控制 tick 不发逐动作 RPC；服务端整块后处理 |
| 动作块的紧凑序列化 | 动作块将动作打包为一个稠密张量，并保存时间戳/步号，避免逐行 view 重复序列化大块底层 storage；不是网络压缩或零拷贝 |
| 单槽 latest 邮箱 | 避免堆积等待中的旧任务；运行中的模型计算不会被新邮箱内容自动取消 |
| 模型保持加载 | 普通 rollout 复位只清缓存/历史，不反复加载权重 |
| `reuse_last_policy=true` | deployment 默认跨客户端重连复用匹配的模型；键含模型类型、checkpoint 引用、device，不是文件内容哈希 |
| processor 单独缓存 | 特征/rename map 改变时可重建处理器，同时复用匹配权重 |
| Pi05 观测 token KV cache | 同一次动作生成中，观测/语言前缀编码结果供各去噪步复用；不要与 RTC 的动作前缀混淆 |
| `num_inference_steps` / `compile_model` / dtype | 属于 checkpoint/模型配置；影响采样成本或计算方式，不是 deployment 自动延迟调节器 |
| 默认关闭 verbose 诊断 | 跳过不需要的 guided tensor 快照、合并前后扫描；RTC 日志尽量在释放控制/生命周期锁后输出 |
| 可选有界队列历史 | 只有开启 `debug_visualize_queue_size` 才逐 tick 采集；最多 100,000 条，跨复位保存并在退出断开硬件后绘图 |

`inference_latency` 是服务端每次处理的最短目标时长，当前 deployment / DAgger / RECAP 默认 `0`，不增加人为等待；显式设为正值时，处理较快的请求会 sleep 补足，较慢时不额外等待。它不是 measured RTT，也不是超时阈值。

客户端默认 `log_rtc_timing=false`。需要分析时开启 `--log_rtc_timing=true`：每次动作块返回在 INFO 输出一条 `RTC RPC PHASES`，不需要打开逐 tick 的 verbose 诊断。它包含接纳结果、采集/上传阶段、`server_inference_ms`、`snapshot_to_result_ms`、实际消耗及剩余步数。`outside_server_ms` 是快照到返回减去服务端处理时间，包含序列化、传输、排队及交付等待，不能直接当成纯网络延迟；各阶段可能重叠，不能全部相加。`live_steps` 是接纳后还可执行的返回行数，不等于这些行已经完全脱离旧前缀的影响。

Pi05 另有训练侧的 `gradient_checkpointing`（显存与重计算交换）、`freeze_vision_encoder`、`train_expert_only` 等选项。这些控制训练资源/可训练参数范围，与 `rtc_training_max_delay` 所改变的条件生成任务不同。相关定义在 [configuration_pi05.py](../../src/lerobot/policies/pi05/configuration_pi05.py)，不应把它们当成 deployment 顶层参数传给服务器。

<a id="remote-10-重试复位和故障"></a>

<a id="remote-重试复位和故障"></a>

### 重试、复位和故障

<a id="remote-101-重试必须重新采集"></a>

<a id="remote-重试必须重新采集"></a>

#### 重试必须重新采集

服务器缓存引用缺失、推理错误或 trained 处理超预算时，返回 `RemoteRTCRetry` 并结束本次请求。客户端只释放匹配 ID 的请求槽，并标记强制新快照。下一控制 tick 重新读传感器和剩余计划，不复用旧 observation/prefix 原地循环推理。

运行期上传和取动作 RPC 使用 `request_timeout_s`，客户端也用它限制从请求创建开始的生命周期。超时会作废旧请求并允许新请求；旧上传、旧采集、旧结果即使后来完成，也不能清除或覆盖新请求的状态。这里保证一个**有效逻辑请求**，不声称旧网络流量或 GPU 工作已被立即取消。

服务器连续普通推理异常达到 10 次会标记 worker 失败并停止。客户端工作线程发生致命异常时进入 `FAULT`，由主线程调用 `robot.stop_on_fault()` 清理硬件，入口最终以非零错误退出。Piper 从臂通过 SDK 急停并释放连接，跳过停机位运动。远端 DAgger 和 RECAP 还会关闭 CAN 转发并急停主臂。操作者正常 `/stop` 时仍调用 `robot.disconnect()`。

<a id="remote-102-复位有位置反馈门槛"></a>

<a id="remote-复位有位置反馈门槛"></a>

#### 复位有位置反馈门槛

```mermaid
stateDiagram-v2
    [*] --> STARTING
    STARTING --> READY: 预热与校准成功
    STARTING --> FAULT: 启动失败或超时
    STARTING --> STOPPED: /stop
    READY --> RUNNING: /start
    RUNNING --> RESETTING: /reset
    READY --> RESETTING: /reset
    RESETTING --> READY: 位置反馈持续满足容差
    RESETTING --> RESET_FAILED: 超时或失败
    RESET_FAILED --> RESETTING: 再次 /reset
    RUNNING --> FAULT: 致命工作线程异常
    FAULT --> STOPPED: 主线程清理
    READY --> STOPPED: /stop
    RUNNING --> STOPPED: /stop
```

复位先推进 generation、停止 rollout 动作并清理执行历史，再按 `reset_duration_s` / `reset_fps` 生成插值航点，经 `send_action_planned()` → `write()` → `move_j()` 下发，随后持续下发目标并读取位置反馈。回位、稳定验证和张爪阶段均使用此 planned 路径，绕过 streaming EMA，并同步后续 streaming 的命令状态。启用分阶段释放时，回位保持 reset 开始时**实测的夹爪开度**，手臂到位并稳定后才张开夹爪。开始回位前也会用实测姿态重置底层命令平滑状态，避免上一次闭合指令继续夹紧物体。

默认回到启动时采集的关节姿态，也可用 `reset_pose` 指定。普通远端部署通过 `robot.read_joint_positions()` 获取启动姿态、复位起点和到位反馈。Piper 直接读取关节角度和夹爪开度，复位无需等待相机帧。远端 DAgger 和 RECAP 的到位检查仍要求主从臂各自返回新鲜反馈。

普通部署在 `reset_open_gripper=true` 且已设置 `reset_gripper_open_position` 时启用分阶段释放，开度使用从臂的动作单位。Piper 的部署 JSON 配置为 `0.07`（70 毫米）。直接用参数启动时，可传入 `--reset_gripper_open_position=0.07` 或按实际夹爪行程和物体尺寸调整。省略开度或设 `--reset_open_gripper=false` 时，夹爪随复位姿态执行。

若 `reset_to_initial_position=false` 且没有显式目标，则先保持当前关节姿态并验证稳定，再按上述配置释放夹爪。启动姿态获取失败时，不会假装已回到一个未知目标。启用分阶段释放时，**回位阶段仅以手臂关节到位为准**，仍持续下发原来的夹爪保持目标，但夹持物体造成的夹爪位置偏差不阻止后续张开；夹爪反馈仍必须存在且为有限值。**张开阶段同时检查关节和夹爪到位**，夹爪仍使用 `reset_gripper_tolerance`（默认 1 毫米）。两个阶段各自要求相应位置在容差内保持 `reset_settle_s`，各自受 `reset_verify_timeout_s` 限制。回位失败不会提前释放物体；夹爪张开失败也会进入 `RESET_FAILED`，错误会标明 `reset gripper release`，修复原因后可再次 `/reset`。未启用分阶段释放时，仍检查复位目标中的所有关节和夹爪。

`STARTING`、`RESETTING`、`RESET_FAILED` 都不能 `/start`。复位完成只表示机器人位置条件满足，任务环境中的物块等仍需操作者恢复。`/reset` 保留进程和连接，`/stop` 才结束进程并断开硬件。

服务器直到收到新 generation 的观测，才在**推理工作线程**上执行 `_begin_rollout_generation()`：清动作缓存和 processor/policy 的 episode 状态，保留权重及仍有效的延迟统计。客户端同样清除动作、请求和反馈 ID，保留有效的补充请求预算；两端默认 `latency_history_ttl_s=300`，统计空闲超时则失效，重连也会清空。旧 generation 的观测、反馈及动作仍被拒绝。不会在 RPC 接收线程并发清理正在推理的模型状态。

<a id="remote-11-参数应放在哪一端"></a>

<a id="remote-参数应放在哪一端"></a>

### 参数应放在哪一端

| 参数 | 配置位置 | 当前默认 / 含义 |
| --- | --- | --- |
| `rtc_mode` | 客户端 | `guided`；必须与服务器一致 |
| `rtc.mode` | 服务器 | `guided` |
| `fps` | 两端 | 30，必须一致；单位是 policy endpoint/s |
| `actions_per_chunk` | 客户端，握手传给服务器 | 必填，实际请求块长 |
| `chunk_size_threshold` | 客户端 | 0.5，仅 guided 触发下限 |
| `adaptive_rtt_trigger` / `rtt_trigger_margin_steps` | 客户端 | `true` / 5，仅 guided |
| `rtc.execution_horizon` | 服务器 | 10；guided 前缀重建与权重终点上限，需小于 `actions_per_chunk` |
| `rtc.prefix_attention_schedule` / `rtc.max_guidance_weight` | 服务器 | deployment 覆盖为 `EXP` / 5.0；共享 `RTCConfig` 自身默认值不同 |
| `rtc_delay_buffer_size` / `action_cache_size` | 服务器 | 10 / 10，主要服务 guided |
| `rtc_delay_quantile` / `rtc_delay_margin_steps` | 服务器 | 0.9 / 1，仅 guided；1.0 / 0 可使用窗口最大 RTT、无额外余量 |
| `guided_late_action_tolerances` | 客户端 | `{}`；完整逐特征容差开启 guided 迟到相容性检查 |
| `trained.delay_steps` | 服务器 | `None`，实际取训练最大值 |
| `trained.queue_threshold` | 客户端 | `None`，实际取 `actions_per_chunk // 2` |
| `trained.replan_on_result` | 客户端 | `true`；返回后尽快重新采集，硬前缀预算保持不变 |
| `trained.max_consecutive_rejections` | 客户端 | 5 |
| `interpolation_multiplier` | 客户端 | 1 |
| `request_timeout_s` | 客户端 | 30 秒，运行期 RPC 与请求生命周期 |
| `action_wait_timeout` | 服务器 | 5 秒，动作长轮询等待，不是整次推理超时 |
| `debug_rtc_diagnostics` | 两端分别设置 | `false`；详细日志为 DEBUG 级别 |
| `log_rtc_timing` | 客户端 | `false`；开启后收集请求细分耗时、图像上传大小并输出 INFO 时序摘要 |
| `resize_images_on_client` | 客户端 | `true`；协商 π0.5 本地图像处理；关闭后上传原图 |
| `image_transport_mode` | 客户端 | `lerobot_float32`；可选 `openpi_uint8`，见[π0.5 图像上传：float32 无损压缩 / OpenPI uint8 可选](#pi05-15-π05-图像上传float32-无损压缩--openpi-uint8-可选) |
| `continuous_observation` | 客户端 | `true`；自主运行期间持续采集，上传/推理期间继续更新最新快照 |
| `observation_capture_fps` | 客户端 | `None`，跟随策略 `fps`；独立于插值下发频率 |
| `observation_max_age_s` | 客户端 | 0.1 秒；选择观测时允许的最大采集/本地相机帧年龄 |
| `debug_visualize_queue_size` | 客户端 | `false`；图横轴实际为已保存的控制 tick 样本序号 |
| `reset_duration_s` / `reset_fps` | 客户端 | 3 秒 / 50 Hz |
| `reset_open_gripper` / `reset_gripper_open_position` | 客户端 | `true` / `None`；Piper 部署 JSON 设置为 0.07 米，回位时保持实测开度，到位后张开 |
| `reset_verify_timeout_s` / `reset_settle_s` | 客户端 | 5 秒 / 0.1 秒 |
| `reset_joint_tolerance` / `reset_gripper_tolerance` | 客户端 | 0.02 / 0.001；Piper 对应弧度/米 |
| `policy.rtc_training_max_delay` | **训练配置** | 0 关闭；部署读取保存到 checkpoint 的值 |

以下选项已从当前 deployment / DAgger 入口删除：客户端 `observation_similarity_atol`、`cooldown_margin_steps`、`aggregate_fn_name`；服务器 `obs_queue_timeout`。旧命令/配置必须移除它们。当前单请求路径没有相似度筛选和额外 cooldown；历史普通异步入口的有效聚合/观测队列配置仍单独保留。

<a id="remote-12-用命令片段对应代码路径"></a>

<a id="remote-12-启动入口与协议边界"></a>

<a id="remote-启动入口与协议边界"></a>

### 启动入口与协议边界

| 用途 | 服务端模块 | 客户端模块 |
| --- | --- | --- |
| Deployment | `lerobot.async_inference.server.policy_server_deployment` | `lerobot.async_inference.client.robot_client_deployment` |
| DAgger | `lerobot.async_inference.server.policy_server_dagger` | `lerobot.async_inference.client.robot_client_dagger` |
| RECAP | `lerobot.async_inference.server.policy_server_recap` | `lerobot.async_inference.client.robot_client_recap` |

完整启动命令、参数替换和运行顺序见 [真机部署流程](../deployment.md#start)。`pretrained_name_or_path` 由客户端发送，模型权重在服务器端加载。

两端使用同一部署协议版本，当前为 **5**；新增独立的启动校准消息，需要一起更新并重启客户端和服务端。历史 `*_rtc*` 入口使用独立协议，不能与 deployment 入口混用。

基础异步入口 `server/policy_server.py`、`client/robot_client.py` 仍由 `examples/tutorial/async-inf/`、异步推理和 Unitree 文档使用，并有独立端到端测试，继续保留。

<a id="remote-16-持续采集发请求时选择最新快照"></a>

<a id="remote-持续采集发请求时选择最新快照"></a>

### 持续采集，发请求时选择最新快照

默认已启用，可在原客户端命令中显式写出：

```bash
--continuous_observation=true --observation_capture_fps=30 --observation_max_age_s=0.1
```

`observation_capture_fps` 不填时跟随 `fps`。策略 30 Hz、插值 2 倍时，默认采集 30 Hz，命令下发仍为 60 Hz。采集线程不依赖上传或云端推理完成，也不会增加推理请求数量。每次完成采集覆盖一份缓存，旧快照不排队；上传使用独立持有的图像/状态数据，后续采集不能修改已经选中的内容。

Piper 的新采集接口先读取各相机最新缓冲帧，再读取关节反馈；OpenCV、RealSense RGB、ZMQ 支持将帧与其本地时间戳一起读取，不等待下一帧、不清除录制使用的新帧事件。普通录制接口保持原有行为。其他机器人或不支持时间戳读取的相机回退到后台 `get_observation()`，只能检查本次采集起始时间，无法额外判断相机内部帧的年龄。

发送线程选择最新完成且未用于前一次请求的有效快照，并在同一生命周期锁内重新读取当前执行步、guided 引用或 trained 前缀。**动作前缀不随观测缓存**，因此不会把采集时尚未更新的旧计划带入下一次请求。`observation_max_age_s` 默认 100 ms 是拒用旧观测的上限，不是固定等待；有新鲜数据就立即使用。若数据过旧、相机断流或还未产生首帧，发送线程等待更新，控制线程继续按既有动作队列运行。

复位、人工暂停/接管会清空缓存并切换 generation；跨越边界才完成的采集会丢弃。DAgger / RECAP 的推理采集只在自主阶段运行，人工纠正期间由原有 recorder 负责采集。请求超时或上传失败也使旧缓存失效，下一次请求等待边界后的新观测。进程停止时唤醒并回收采集线程。

开启 `--log_rtc_timing=true` 或 `--debug_rtc_diagnostics=true` 后，每次请求输出日志：

```text
RTC OBS SNAPSHOT obs=... continuous=True sample=... sensor_age_ms=... cache_age_ms=... camera_age_ms=... capture_ms=...
```

- `cache_age_ms`：完整采集完成到构建请求快照的间隔。
- `camera_age_ms`：最旧一路图像从本地相机读取线程发布到请求快照的间隔；无法获取时为 `None`。重复读取同一帧不会刷新这个时间。
- `sensor_age_ms`：从采集开始时间与最旧本地图像时间中较早者计算，用于新鲜度上限；慢采集不会在结束时重新变成“新鲜”。
- `RTC RPC PHASES.mailbox_wait_ms`：任务在请求邮箱中的等待；`observation_wait_ms`：发送线程取有效观测的等待；`capture_ms`：选中观测本身的采集耗时，连续模式下这段工作通常已在请求触发前完成。

相机时间是**本地帧就绪时间**，不是硬件曝光时间；ZMQ 使用本地接收/解码时间，无法据此排除远端相机或网络内部已存在的延迟。`TimedObservation.timestamp` 仍对应执行前缀快照，sensor age 单独记录，不混入 RTC 前缀的时间基准。

对照运行只需改客户端 `--continuous_observation=false`。保持模型、网络、任务和其他 RTC 参数相同，比较 `observation_wait_ms`、`sensor_age_ms`、完整 RTT、缺动作时长和任务成功率。该优化减少请求路径上的采集等待和旧观测排队，不能缩短云端模型计算或消除公网抖动；也没有增加 chunk size、延长旧动作执行区间或引入 A2C2。低帧率相机若频繁触发过期，应先检查实际帧率及上述 age 日志，再设置适合该传感器节拍的上限。

</details>

<a id="local"></a>

## 单机推理：线程、观测与动作时效

<details>
<summary>展开单机推理：线程、观测与动作时效</summary>

独立的 PI05 本地部署运行时，面向机械臂、相机和推理 GPU 位于同一台机器的场景。
自主部署、DAgger 纠正窗口、RECAP 整轮采集和 RLT 固定窗口各有独立入口。[本地 RECAP](../advanced/recap.md#local-collection) · [本地 RLT](../advanced/rlt.md#local-rlt)

本包不导入、调用或继承 `lerobot.async_inference` 的任何模块，不依赖 gRPC、
LeRobot transport、网络端口或 pickle。两种运行时可以分别使用；通用的
`policies`、`processor`、相机和机器人驱动仍由 LeRobot 提供。

<a id="local-目录"></a>

### 目录

```text
async_inference_local/
├── __main__.py              # python -m lerobot.async_inference_local
├── scripts/                # deploy、dagger、collect_recap、deploy_recap、rlt
├── shared/                 # 配置、内存对象、有限长度的性能统计
├── inference/              # 模型加载、图像准备、直接读取内存中的动作前缀
├── control/                # 动作计划、Piper I/O、双臂控制与物理 CAN 接管
├── recording/              # 纠正片段写入 LeRobotDataset
└── runtime/                # 本地生命周期、DAgger 接管、RECAP 采集和 RLT 执行
```

<a id="local-执行路径"></a>

### 执行路径

普通 PI05 默认在同一进程内运行三个工作线程。

1. 采集线程独立读取传感器，只发布最新的完整观测。每幅图像读出后立即取得一次独立所有权，
   防止后续相机采集覆盖正在推理的内容；不累积待处理观测队列。
2. 唯一推理线程负责模型加载、预热、处理器状态、RTC 前缀、模型调用和后处理。
   没有同时在运行的第二个模型调用。GPU 模型空间/执行空间前缀直接保留；
   完整动作块后处理后才复制到 CPU。CPU 状态分词和 GPU 前缀归一化使用独立统计对象。
3. 控制线程只访问 CPU 动作，按 `fps * interpolation_multiplier` 下发。
   当前插值终点保持不变，只替换尚未开始执行的动作；成功发送后才推进执行进度。

正常策略动作通过 streaming 路径下发；复位经 `RobotIO.send_planned()` 路由。普通 Piper 使用 planned `move_j`，本地 DAgger 进入双臂控制器的 planned 路径；两者复位均绕过 streaming EMA。

Piper 适配将相机读取放在电机锁之外，避免等相机时占住 CAN 控制锁。
底层驱动没有独立电机/相机接口时，程序化接入其他机器人使用保守的串行 I/O；
本节使用的 Piper 从臂注册名为 `piper_follower`。

设置 `continuous_observation=false` 时只启动推理和控制线程，预热和每次补充动作均由推理线程直接采集。采集结束后再快照动作进度，采集期间已执行的步数会反映在前缀中。复位和断开设备前会等待正在进行的读取完成。

默认使用最新有效观测连续重规划。设置 `refill_threshold_steps` 可以等到剩余动作降到固定步数再重规划，正在插值的终点计入剩余步数。
采集频率、策略动作频率和插值后的电机命令频率分别配置。
不要把提高模型推理速度等同于可以修改训练数据对应的 `fps`。

<a id="local-rtc-和输入语义"></a>

### RTC 和输入语义

- `guided` 复用策略层的轻量 guidance。推理线程在快照动作进度时开始计时，测到整块动作可用于控制为止。延迟预算取最近十次测量的分位数和快升慢降估计中的较大值，再换算为动作步并加余量。空闲超过 `latency_history_ttl_s` 后重新估计。[guidance](../../src/lerobot/policies/rtc/guidance.py) · [延迟估计](../../src/lerobot/policies/rtc/latency_tracker.py)
- 调度器保留整段旧计划的内存引用。guided 模型最多读取 `rtc.execution_horizon` 行，条件延迟同时受实际前缀长度、引导窗口和动作块长度减一限制。
- 默认拒收实际消耗超过条件延迟三步的 guided 块。若设置了每个动作维度的 `guided_late_action_tolerances`，则用机器人动作单位逐行比较旧计划与新块，覆盖已消耗的轨迹、插值中的终点和首个待执行动作。全部吻合才接纳。由于每次只有一个模型调用，旧计划由原快照直接提供。
- `trained` 要求 checkpoint 的 `rtc_training_max_delay > 0`。
  `--trained_delay_steps` 默认取训练上限，要求 `0 < B <= D` 且 `2*B <= actions_per_chunk <= chunk_size`。
  逐次验证硬前缀保持不变；推理耗时或实际已提交动作超出条件前缀时丢弃该结果。
- `openpi_uint8` 在 CPU 保留 OpenPI 的 PIL bilinear、向下取整尺寸和居中黑边语义，
  通过复用的 pinned buffer 将 uint8 送入 GPU 后转换为 float32；没有字节打包/解包。
- `lerobot_float32` 保留先按 checkpoint 特征尺寸缩放、再按模型尺寸 resize/pad 的路径。
  保存的处理器在两次缩放之间执行；第二次由 PI05 完成，保持图像归一化/变换的先后顺序。
  `openpi_uint8` 要求图像归一化为 identity；非 identity 的 checkpoint 应选择 `lerobot_float32`。
  两种模式是输入语义选择，不是传输协议；应与原部署选择保持一致。
- 相对动作以前缀的绝对坐标和新观测状态重新锚定。重置/暂停后不复用旧的状态、动作或相机历史。
  处理器使用 checkpoint 声明的动作名称；缺失时使用机器人实际动作顺序（或显式 `action_keys`），
  与远端保持一致，确保 `relative_exclude_joints` 对夹爪等维度正确生效。

运行时独立检查输入观测新鲜度（默认 0.1 秒）、执行时来源年龄（默认 2 秒）、
推理超时（默认 10 秒）和启动超时。相机支持时使用原始帧时间戳；不支持时只能保守地
使用采集起始时间，不能保证曝光年龄。一台旧相机不影响其他相机的时间戳检查。
暂停/复位/换任务后，带时间戳的相机必须提供边界之后的新帧；异常时间戳不会被改记为新帧。
电机锁等待结束、即将实际发送时再检查一次动作期限。动作队列耗尽后进入故障，不无限重复过期动作。
推理或控制异常先撤销动作、设置故障状态并通知退出，再在锁外记录错误，避免日志拖延动作撤销。
连续重规划还要求动作预测时域能覆盖两轮推理所消耗的步数及余量：仅能覆盖一轮推理的
chunk 并不足以保证持续运行。应根据目标设备的稳态时延检查这一容量，而不是仅增大超时。

<a id="local-性能验证"></a>

### 性能验证

`/status` 输出的样本窗口有固定上限，不逐帧写日志、不在控制线程同步 CUDA。
统计包括推理开始时的观测年龄、整条推理耗时、观测到动作块可用、观测到该来源首次下发、动作来源年龄、
电机下发耗时（含锁等待）和控制周期迟到。
图像 resize 数值、原始模型精度和已有去噪步数不会为了展示吞吐而被静默替换。

直接使用 CLI 时默认使用 OpenPI 精度配置。随包的 Piper 双相机配置显式采用远端 JSON 的 LeRobot 精度档位。生产模型的编译耗时、稳态延迟、显存峰值和 CAN 下发时序需要在部署设备上测量。

RTC 数值回归使用同一份小型 PI05 权重、图像和随机种子，在 CPU 和 CUDA 上逐行比较本地与远端的首块和续接动作。RLT 回归从小型 Stage 1 加载特征，记录模拟驱动实际下发的动作，在线更新后保存、恢复并运行 actor。[RTC 数值对照](../../tests/async_inference/test_local_rtc_parity.py) · [RLT 采集与恢复](../../tests/async_inference_local/test_rlt.py)

本地控制测试覆盖并发取消、动作衔接、分阶段夹爪复位、图像时效以及五个入口的依赖隔离。DAgger 和 RECAP 使用真实数据集写入器检验录制与续录，RECAP 离线读取器还会校验成功／失败结果、动作来源和有效性。硬件 I/O 使用模拟驱动。[本地控制与采集测试](../../tests/async_inference_local) · [RECAP 数据兼容性](../../tests/datasets/recap/test_capture_compatibility.py)

```bash
uv run --locked --extra test --extra pi --extra piper --extra intelrealsense --extra dataset \
  pytest tests/async_inference_local --confcutdir=tests/async_inference_local -q
```

DAgger 使用同一个进程内推理核心：模型始终由一个推理线程持有，接管和复位会撤销旧动作代际，
接管期间返回的推理结果不会下发。本地状态机管理接管与采集。两种部署使用相同的 Piper CAN 桥和交接控制器，软件位置示教器与双 Panda 也复用各自的控制器。
自主阶段主从两臂接收相同的平滑后控制命令；人工阶段关闭计算机动作流，由物理主臂的 CAN
控制帧直接驱动从臂，不经过 GPU 或 Python 动作插值。SocketCAN 的本机回环帧不会进入接管桥。

更多本地 DAgger 数据语义与生命周期见 [本地 DAgger](../dagger.md#local)，启动和交互见 [本地部署](../deployment.md#local)。

</details>

<a id="pi05"></a>

## PI05：图像、精度、编译与预热

<details>
<summary>展开PI05：图像、精度、编译与预热</summary>

本文解释远端 deployment、DAgger、RECAP 共用的 PI05 输入/精度配置。完整启动配方在流程文档维护。部署档位含 2026-10-20 调整与 2026-10-30 视觉推理更新；历史测量、未完成验证和优化建议见排错记录。单机输入路径见 [本地推理架构](#local)。

<a id="pi05-15-π05-图像上传float32-无损压缩--openpi-uint8-可选"></a>

<a id="pi05-π05-图像上传float32-无损压缩--openpi-uint8-可选"></a>

### π0.5 图像上传：float32 无损压缩 / OpenPI uint8 可选

OpenPI 的[远程推理文档](https://github.com/Physical-Intelligence/openpi/blob/main/docs/remote_inference.md)明确建议客户端提前缩放图像以减少带宽和延迟，示例使用 224×224；其 [PyTorch 预处理](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models_pytorch/preprocessing_pytorch.py)与 LeRobot 的 [π0.5 配置](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/pi05/configuration_pi05.py)也默认采用 224×224。这是模型已有的输入尺寸，不是将模型输入继续降分辨率。

Deployment、DAgger、RECAP 客户端共用该选项，guided、trained 和启动延迟校准都适用。默认保持原有 float32 流程，在客户端命令后添加以下参数即可显式选择：

```bash
--resize_images_on_client=true --image_transport_mode=lerobot_float32
```

选择 OpenPI 的图像处理和 uint8 上传：

```bash
--resize_images_on_client=true --image_transport_mode=openpi_uint8
```

| 模式 | 客户端处理 | 上传图像格式 | 服务端处理 |
| --- | --- | --- | --- |
| `lerobot_float32`（默认） | 复现原有两阶段缩放：feature 尺寸插值，再执行 π0.5 等比例缩放和居中补边 | CHW float32 `[0,1]`，字节重排 + zlib 无损压缩；不划算时原图上传 | 解压恢复 float32，跳过已完成的缩放 |
| `openpi_uint8` | 从原始 RGB 图像直接使用 PIL 双线性等比例缩放和居中黑色补边，匹配 `openpi_client.image_tools.resize_with_pad` | HWC RGB uint8 原始字节，不做 zlib / JPEG 编码 | 转为 CHW float32 `[0,1]`，跳过已完成的缩放 |

两种模式都在本地完成图像缩放。客户端不访问服务器上的 checkpoint 文件，也不硬编码 224；服务器加载 checkpoint 后协商实际 `image_features` 和 `image_resolution`。224 模型使用 224×224，384 模型使用 384×384。两张 224×224 RGB uint8 图像的像素载荷固定为 301,056 B，完整请求还包含状态、RTC 前缀和序列化元数据。

`openpi_uint8` 会改变缩放算法及像素数值，**不与原 float32 预处理逐位等价**；模型输入最终仍为浮点张量，不是 INT8 模型推理。float32 模式的“无损”指保留既有缩放后的 float32 像素。相机采集、录制和 DAgger / RECAP 使用的原始图像保持原尺寸；只有后台上传用的字典副本改变。

两端需同步更新 `shared/` 和各自的 `client/`、`server/` 代码并重启；服务端无需新增命令行参数。启动日志应出现 `Client image resize enabled (lossless float32)` 或 `Client image resize enabled (OpenPI uint8)`。开启 `--log_rtc_timing=true` 或 `--debug_rtc_diagnostics=true` 后，每次发送输出：

```text
RTC IMAGE UPLOAD obs=... raw_image_bytes=... image_bytes=... payload_bytes=... prepare_ms=...
```

`payload_bytes` 是完整序列化请求大小；`image_bytes` 是图像载荷合计，不含对象元数据；`prepare_ms` 包括客户端图像处理、所选模式的编码与请求序列化。可结合 `RTC RPC PHASES` 对照两种模式的本地耗时和上传时间。

默认 float32 模式遇到旧服务器未返回能力信息、非 π0.5 策略、视觉 memory、自定义图像处理、视觉归一化或提前低精度转换等无法确认等价的处理链时，保持原图上传。显式选择 `openpi_uint8` 时，若策略或处理链不支持，或服务端未确认该模式，则启动报错，避免参数被静默忽略。uint8 模式始终发送处理后的像素，即使输入小于模型尺寸。

需要与原流程对照时，仅在客户端关闭：

```bash
--resize_images_on_client=false
```

`resize_images_on_client=false` 优先于 `image_transport_mode`，此时不启用任何一种本地处理。

<a id="pi05-18-lerobot--openpi-bf16-与编译部署选项"></a>

<a id="pi05-lerobot--openpi-bf16-与编译部署选项"></a>

### LeRobot / OpenPI BF16 与编译部署选项

`--pi05_inference.profile` 控制模型参数的精度方案，`--pi05_inference.compile_model` 独立控制外层模型是否使用 `torch.compile` 加速。下面的参数均加在**服务端启动命令**后。

`backend=rlinf` 另外沿用上游默认开启的 GELU-GLU、RoPE 和门控残差独立编译；它们不受 `compile_model=false` 影响。首次调用可能包含编译开销，兼容性关闭接口见 [RLinf 网络适配](architecture.md#rlt-rlinf-网络适配精度与转换)。下表的编译行为均指外层模型。

| `profile` | 模型浮点参数的精度 | 不额外指定时的编译行为 |
| --- | --- | --- |
| `checkpoint`（默认） | 按 `config.json` 的 `dtype` 统一：`bfloat16` → 全部 BF16；`float32` → 全部 FP32 | 沿用 checkpoint 的 `compile_model` / `compile_mode` |
| `lerobot` | 强制使用 LeRobot BF16 方案：视觉塔、视觉投影、Gemma 归一化和动作/时间投影等保留 FP32 | 关闭；可用 `compile_model=true` 开启 |
| `openpi` | 强制使用 OpenPI BF16 方案：视觉编码器和视觉投影也用 BF16，视觉嵌入、Gemma 归一化和动作/时间投影等保留 FP32 | 开启，模式为 `max-autotune` |

**2026-10-30 同步官方 LeRobot 视觉推理：** `backend=lerobot` 下，`lerobot` 档位保留 FP32 视觉参数，在 CUDA 单帧推理时使用 BF16 autocast，并合并同尺寸多路相机进行编码。输出恢复图像输入的 dtype，相机顺序与掩码保持对应。训练、CPU、FP32 配置和 MEM 视频不额外启用这项推理 autocast；训练仍逐相机处理。已有服务端只需更新 [modeling_pi05.py](../../src/lerobot/policies/pi05/modeling_pi05.py) 并重启；开启编译仍需显式传入 `--pi05_inference.compile_model=true`。

**2026-10-20 起，`checkpoint` 的含义调整为“统一采用保存的 dtype”**，会覆盖运行时的 `precision_profile`，不再保留旧 checkpoint 的模块混合精度划分。它不会改动磁盘上的配置或权重；训练入口的默认精度划分仍为 `lerobot`。例如，你的 checkpoint 保存了 `"dtype": "bfloat16"`，使用默认部署选项时，视觉嵌入、归一化参数和动作/时间投影也会转成 BF16。若要保持原来的 LeRobot BF16 混合方案，请显式选择 `lerobot`；两者现在不再等效。

这里的“全部 BF16”指所有模型浮点**参数**。归一化、softmax、位置编码等内部数值计算仍可使用 FP32，Euler/RTC 采样累计和返回给后处理器的动作也保留 FP32。BF16 参数转为 FP32 无法恢复保存时丢失的精度，但后续激活计算和数值稳定性仍会受精度影响；官方保留部分 FP32 并非没有作用。`config.json` 写 BF16 也不代表权重文件中的每个张量原本都是 BF16。

OpenPI 档位还设置 `high` FP32 matmul；两种官方精度方案开启编译时默认使用 `max-autotune`。对齐所用的固定官方版本见 [精度与编译对齐记录](../archive/diagnostics.md#alignment)；普通 PI0.5 Gemma 注意力保持 eager，本选项不强制切换 FlashAttention。

对照时可以分别使用：

```bash
--pi05_inference.profile=checkpoint --pi05_inference.compile_model=false
--pi05_inference.profile=checkpoint --pi05_inference.compile_model=true --pi05_inference.compile_mode=max-autotune
--pi05_inference.profile=lerobot --pi05_inference.compile_model=false
--pi05_inference.profile=lerobot --pi05_inference.compile_model=true
--pi05_inference.profile=openpi --pi05_inference.compile_model=false
--pi05_inference.profile=openpi --pi05_inference.compile_model=true
```

每行是独立一组服务器启动参数。`compile_model=false` 表示关闭编译，仍可在 GPU 上进行 BF16 推理；`true` 会增加首次预热时间。比较精度方案时统一编译模式、观测输入和 RTC 参数，并比较预热后的延迟及任务效果。离线分析脚本可用 `--precision-profile checkpoint` 选择统一参数精度，用 `--matmul-precision high` 统一 FP32 matmul 设置。

尚未同步 2026-10-20 部署档位代码的服务端，需要同时更新以下四个文件，然后重启服务端：

- [configuration_pi05.py](../../src/lerobot/policies/pi05/configuration_pi05.py)
- [modeling_pi05.py](../../src/lerobot/policies/pi05/modeling_pi05.py)
- [pi05_inference.py](../../src/lerobot/async_inference/server/pi05_inference.py)
- [policy_server_deployment.py](../../src/lerobot/async_inference/server/policy_server_deployment.py)

使用离线分析工具时，再同步 [lerobot_profile_pi05.py](../../src/lerobot/scripts/lerobot_profile_pi05.py)。

eager 和编译模型都在正式推理线程预热，普通/RTC 代表形状默认各三次，包括预处理、后处理和 CPU 输出；握手等待其成功。随后 Pi05 客户端在 `STARTING` 状态完成两次真实往返预热（普通/RTC 各一次）和默认三次 RTC 测量，清理临时状态并确认最后一次 RTT 已反馈后进入 `READY`。校准结果经过独立协议包装，不进入动作队列或录制数据。

配置项可直接附加到现有启动命令：

| 位置 | 参数 | 默认行为 |
| --- | --- | --- |
| 服务端 | `--pi05_inference.warmup_runs=3` | 普通和 RTC 合成预热各三次；0 关闭 |
| 服务端 | `--pi05_inference.warmup_timeout_s=600` | 等待工作线程预热的上限 |
| 客户端 | `--startup_calibration_runs=3` | 两次真实预热之后测量三次往返；0 关闭整个往返校准 |
| 客户端 | `--startup_calibration_timeout_s=600` | 单次校准等待上限 |
| 两端 | `--latency_history_ttl_s=300` | 跨 rollout 保留统计，连续空闲 300 秒后失效 |

日志依次出现 `PI05 warmup`、`RTC calibration warmup`、`RTC calibration measure`、`RTC calibration ready`。每轮合成预热开始前会打印路径、轮次、prefix 和 delay；等待期间每 30 秒报告经过的时间。首次编译可能耗时较长；失败或超时阻止启动，需要解决错误后重新连接。非法内存访问等致命 CUDA 错误必须先重启服务端进程，见[重连时的段错误与 CUDA 非法内存访问](../deployment.md#problems-19-重连时的段错误与-cuda-非法内存访问)。已开始的单次 GPU 工作只能等待返回，服务器在旧线程退出前不会启动第二个推理线程。

同一客户端重连时，校准独占动作响应通道，后台接收线程在校准完成后恢复。所有 PI05 档位都在构造模型前应用部署设备，避免先按训练时保存的设备分配显存。权重文件缺失、损坏或严格加载失败会使启动报错；不会继续使用未正确加载的模型。

校准覆盖真实图像编码/传输、预/后处理和结果反序列化；自主控制期间的负载变化仍靠实际请求持续更新预算。guided 的动态 delay/prefix 已移出编译区域；实际模型输入形状变化仍可能产生新图，真实慢请求不会被当作预热丢弃。轻量引导跳过不需要的模型梯度图。trained 的固定 delay 和拒收条件不变。`--pi05_inference.compile_model=false` 可单独关闭编译，`--pi05_inference.compile_mode=reduce-overhead` 可比较其他编译模式。

官方固定版本、精度转换边界、完整命令和验证范围见 [PI0.5 官方对齐说明](../archive/diagnostics.md#alignment)。

<a id="pi05-轻量-guided-的编译边界"></a>

### 轻量 guided 的编译边界

普通无动作前缀、trained 和默认轻量 guided 路径编译完整采样函数。轻量 guided 在图外准备固定形状的动作前缀和权重，在图内执行图像/语言预填充、去噪器、引导修正与 Euler 更新；每个请求重新计算当前观测的 KV，不复用上一观测的数据。

`rtc_fast_guidance=true` 使用轻量 identity-VJP 的直接计算，`false` 是原轻量参考路径。两者均不对去噪器求导；不能将其等同论文完整 VJP。参考/诊断路径保留分段编译。算法差异、数值与编译验证及重连限制见 [2026-10-16 开销复查](../archive/diagnostics.md#performance-21-bf16--openpi--guided-rtc-的部署开销复查)。

</details>

<a id="dagger"></a>

## DAgger：接管状态机与纠正数据

<details>
<summary>展开DAgger：接管状态机与纠正数据</summary>

原说明按 2026-10-04 工作区代码编写，保留后续目录调整。本文描述双臂 CAN、状态机、人工纠正窗口和离线重训如何衔接。共用调度见 [远程部署](#remote)，采样与 loss 见 [训练架构](training.md#semantics)，完整 rollout 见 [RECAP 架构](architecture.md#recap)。

<a id="dagger-本页阅读路线"></a>

### 本页阅读路线

- [流程边界](#dagger-1-先确定当前-dagger-的边界)、[文件职责](#dagger-2-文件关系和职责)、[状态机](#dagger-3-两套软件状态与一套硬件状态)。
- [人工接管](#dagger-7-暂停和接管控制权如何交接)、[纠正记录与保存](#dagger-8-纠正数据到底记录了什么)、[复位](#dagger-9-复位与按键防误触)。
- [数据进入训练](#dagger-11-纠正数据如何变成训练改进)、[Trained 隔离](#dagger-12-trained-模式在-dagger-中如何保持隔离)、[配置含义](#dagger-13-关键配置与入口)。

<a id="dagger-1-先确定当前-dagger-的边界"></a>

<a id="dagger-先确定当前-dagger-的边界"></a>

### 先确定当前 DAgger 的边界

这套实现是一种**人工干预式、只记录纠正片段的 DAgger 工作流**：

```text
已有模型自主执行
  → 人判断需要纠正
  → 暂停模型输出
  → 人工主臂接管从臂
  → 保存纠正 episode
  → 机器人复位，人工恢复任务环境
  → 再开始自主 rollout
  → 收集完成后合并数据并离线微调
  → 重新连接、加载新 checkpoint，开始下一轮采集
```

当前客户端不自动判断成功/失败，不在线更新模型权重，也不对每个自主执行状态都请求专家标签。自主段不写入这个纠正数据集；只有人工接管窗口写入专家动作。这里的 `episode` 是一次保存的纠正窗口，未必对应从任务起点到成功的完整演示。

DAgger 和 trained RTC 是两个独立维度：

| 机制 | 改变什么 |
| --- | --- |
| DAgger 采集与重训 | 增加模型容易出错状态附近的专家纠正样本 |
| 干预比例采样 | 控制训练 batch 中原始演示和纠正帧的占比 |
| Trained RTC | 改变 Pi05 的训练条件：给出干净动作前缀，只学习生成后缀 |
| Guided RTC / 异步执行 / 插值 | 部署时生成、调度和下发动作的方式 |

可以用 guided 或 trained 模型收集 DAgger 数据；也可以在原始演示与纠正数据的混合数据集上训练 trained RTC。

<a id="dagger-2-文件关系和职责"></a>

<a id="dagger-文件关系和职责"></a>

### 文件关系和职责

| 文件 | 主要职责 / 推荐定位符 |
| --- | --- |
| [runtime/dagger.py](../../src/lerobot/async_inference/client/runtime/dagger.py) | `RobotClientDagger`、两套状态、键盘/踏板事件、暂停/接管/保存/复位、故障处理 |
| [interventions/base.py](../../src/lerobot/async_inference/client/interventions/base.py) | `InterventionConfig` 选择控制器，`InterventionRobot` 保留从臂观测并把策略与复位命令送到同一控制器 |
| [piper/controller.py](../../src/lerobot/async_inference/client/interventions/piper/controller.py) | `PiperInterventionController` 处理双臂与 CAN 桥，核对双臂反馈 |
| [interventions/teleoperator.py](../../src/lerobot/async_inference/client/interventions/teleoperator.py) | 同一动作空间中的 `Robot` 与 `Teleoperator` 组合，按控制周期下发人工目标并缓存专家标签 |
| [recording/corrections.py](../../src/lerobot/async_inference/client/recording/corrections.py) | `DaggerCorrectionRecorder` 采集纠正窗口并保存数据 |
| [policy_server_dagger.py](../../src/lerobot/async_inference/server/policy_server_dagger.py) | 复用 deployment server，仅改变跨连接模型复用的默认值 |
| [runtime/deployment.py](../../src/lerobot/async_inference/client/runtime/deployment.py) | 异步控制循环、请求门控、guided 调度、插值与复位基础逻辑 |
| [rtc_trained.py](../../src/lerobot/async_inference/shared/rtc_trained.py) | 独立 trained 前缀、固定预算与接纳规则 |
| [lerobot_edit_dataset.py](../../src/lerobot/scripts/lerobot_edit_dataset.py) / [aggregate.py](../../src/lerobot/datasets/aggregate.py) | 合并原始演示和纠正数据，补齐干预标记 |
| [lerobot_train.py](../../src/lerobot/scripts/lerobot_train.py) / [sampler.py](../../src/lerobot/datasets/sampler.py) | 保留预训练统计量、构建干预比例 sampler、离线微调 |
| [modeling_pi05.py](../../src/lerobot/policies/pi05/modeling_pi05.py) | trained RTC 的训练 loss 与推理硬前缀 |

```text
RobotClientDeployment
  └─ RobotClientDagger
       ├─ InterventionRobot
       │    ├─ 观测 → 原来的 follower robot
       │    └─ 命令 → 配置选择的 InterventionController
       │               ├─ PiperInterventionController → 双臂与 CAN 桥
       │               └─ TeleoperatorIntervention → 单臂与操作设备
       └─ DaggerCorrectionRecorder

PolicyServerDeployment
  └─ PolicyServerDagger
```

DAgger 服务器不处理按键、不操作 CAN、不保存纠正数据。这些均由机器人端负责。当前两个 DAgger 入口都不导入历史 `*_rtc_*_dagger` 实现。

<a id="dagger-3-两套软件状态与一套硬件状态"></a>

<a id="dagger-两套软件状态与一套硬件状态"></a>

### 两套软件状态与一套硬件状态

<a id="dagger-31-为什么状态名称看起来不止一套"></a>

<a id="dagger-为什么状态名称看起来不止一套"></a>

#### 为什么状态名称看起来不止一套

`RolloutState` 来自 deployment，管理一轮运行能否执行；`DAggerPhase` 管理当前由策略还是人控制。`PiperControlMode` 管理双臂硬件输出路径。它们不是三个互相替代的枚举。

| 对操作者的含义 | `RolloutState` | `DAggerPhase` | 主要输出路径 |
| --- | --- | --- | --- |
| 等待新一轮 | `READY` | `PAUSED` | 启动后的等待，或复位完成后的等待 |
| 策略自主执行 | `RUNNING` | `AUTONOMOUS` | 策略 → 插值 → 双臂共用命令 |
| 自主已暂停 | `RUNNING` | `PAUSED` | 停止自主命令；暂停转换会对齐主从臂 |
| 人工纠正 | `RUNNING` | `CORRECTING` | 物理主臂控制帧 → CAN 桥 → 从臂 |
| 复位中 | `RESETTING` | 通常为 `PAUSED` | 复位动作，普通事件不进入 |
| 复位失败 | `RESET_FAILED` | `FAULT` | 禁止直接开始下一轮 |
| 其他可处理故障 | 视发生位置而定 | `FAULT` | 策略请求/接纳/下发被阶段检查阻止 |
| 已退出 | `STOPPED` | 不再用于控制 | CAN、机械臂、记录器清理 |

因此，日志出现 `rollout=running, phase=paused` 不矛盾：这轮还没结束，但策略输出已停止。

<a id="dagger-32-默认按键顺序"></a>

<a id="dagger-默认按键顺序"></a>

#### 默认按键顺序

```mermaid
stateDiagram-v2
    [*] --> READY
    READY --> AUTONOMOUS: 右键 / 开始新一轮
    AUTONOMOUS --> PAUSED: 右键 / 停止策略并对齐
    PAUSED --> CORRECTING: 右键 / 接管校验成功
    CORRECTING --> SAVING: 右键 / 停止记录和人工转发
    SAVING --> RESETTING: 保存成功且未达到目标数
    SAVING --> STOPPED: 达到本次采集目标
    PAUSED --> RESETTING: 左键
    CORRECTING --> RESETTING: 左键 / 丢弃未保存窗口
    RESETTING --> READY: 双臂反馈验证完成
    RESETTING --> FAULT: 复位失败
    FAULT --> RESETTING: 左键重试
```

图中的 `SAVING`、`READY` 是工作流节点；`SAVING` 实际由 `_save_in_progress` 表示，`READY` 来自 `RolloutState`。实际代码没有名为 `DAggerPhase.SAVING` 或 `DAggerPhase.READY` 的枚举项。Esc 在所有阶段均可请求退出，图中省略了这些边。

| 操作 | 行为 |
| --- | --- |
| READY 时右键 | 开始干净的自主 rollout |
| AUTONOMOUS 时右键 | 暂停策略，不立即开放人工桥接 |
| PAUSED 时右键 | 验证并开放人工接管，开始记录 |
| CORRECTING 时右键 | 保存纠正，再复位；最后一个目标 episode 则退出 |
| PAUSED / CORRECTING 时左键 | 丢弃当前未保存纠正并复位 |
| FAULT 时左键 | 尝试复位恢复 |
| AUTONOMOUS 时左键 | 当前按键状态机不会直接复位；先右键暂停 |
| Esc | 设置带外退出信号；保存期间仍可请求停止硬件 |

暂停后的右键是“进入人工纠正”，不是“恢复原策略轨迹”。当前流程要求纠正/放弃后复位，再从新 rollout 开始。

<a id="dagger-4-一次自主执行如何开始"></a>

<a id="dagger-一次自主执行如何开始"></a>

### 一次自主执行如何开始

`RobotClientDagger.start_rollout()`：

1. 非阻塞获取 `_dagger_transition_lock`；如果另一转换尚未完成，立即拒绝开始。
2. 确认 `READY`、无停止信号、非 `FAULT`，且本次采集目标尚未完成。
3. `prepare_autonomy()` 关闭 CAN 桥，重新要求物理主臂处于可接收计算机命令的 follower 模式，等待新反馈。
4. 读取当前从臂姿态，播种共用 EMA，向双臂发送同一个 hold 目标。
5. 父类开始新 generation，清空旧 RTC 状态。
6. `_seed_interpolator_locked()` 用当前姿态播种插值器，进入 `AUTONOMOUS`。

这里物理“主臂”在自主阶段也接受计算机命令，与从臂作 shadow 运动；“主臂”是设备角色，不意味着它始终处于 leader 控制模式。

模型输入仍来自从臂观测，策略输出一组机器人动作，由控制器镜像给双臂；它不是一次同时预测两套独立动作的双臂策略。

<a id="dagger-5-自主阶段的异步与-rtc-路径"></a>

<a id="dagger-自主阶段的异步与-rtc-路径"></a>

### 自主阶段的异步与 RTC 路径

自主时沿用 deployment 的三个工作线程：

```text
控制线程：执行旧计划、插值下发、判断是否补充
观测线程：采集从臂观测，构造当前动作前缀，上传
接收线程：取回 chunk，验证并接纳
服务器：单个推理线程串行生成下一块
```

DAgger 还增加了几条独立执行路径：

| 执行者 | 作用 |
| --- | --- |
| 键盘/踏板监听器 | 把物理输入转换成逻辑事件，不在回调中执行耗时接管/保存 |
| `PiperDaggerOperator` | 顺序处理普通事件，执行暂停、接管、保存和复位转换 |
| `PiperDaggerCANBridge` | 持续接收物理 CAN 帧，仅在允许的阶段转发 |
| `PiperDaggerRecorder` | 按数据集 FPS 读取从臂观测、专家命令并记录 |
| `DAggerCollectionProgress` | 刷新采集进度显示，不决定控制权 |

Prompt 模式不启动上述普通操作事件线程，命令由 prompt 路径直接调用转换函数。

DAgger 在以下入口增加 `AUTONOMOUS` 阶段检查：

```text
_request_observation_if_ready()  是否允许触发新请求
send_observation()              是否允许上传
_handle_action_chunk()          是否允许接纳结果
control_loop_action()           是否允许下发策略命令
```

这是多层防护。只停止发新请求不够，因为旧采集、旧上传和旧结果仍可能返回。

| 共用机制 | 在 DAgger 中的意义 |
| --- | --- |
| 单请求在途 | 正常情况下一个仍有效的请求贯穿采集、上传、推理和返回 |
| guided 自适应触发 | 仅自主 guided 路径根据延迟调整补充时机 |
| trained 重规划 | 默认 `trained.replan_on_result=true`，接纳结果后允许下一个控制 tick 请求；固定 `trained.queue_threshold` 用于启动/回退，关闭该选项后仅按固定阈值触发 |
| 前缀快照 | guided 发动作来源引用；trained 发绝对动作张量 |
| 实际执行进度检查 | 不把墙钟等待直接当作已经执行的动作数量 |
| 新快照重试 | 失败/迟到后重新读观测和前缀，不反复使用旧输入 |
| generation 隔离 | 暂停、复位后，旧结果不能重新驱动机械臂 |
| 线性插值 | 可用于 guided 和 trained；增大命令频率，不增加推理频率 |

进入人工纠正后，RTC 接收线程可能仍在长轮询，旧服务器计算也可能尚未结束；阶段检查和 generation 使其结果失效。并非必须等 GPU 完成才能暂停控制。

<a id="dagger-6-插值与双臂命令下发"></a>

<a id="dagger-插值与双臂命令下发"></a>

### 插值与双臂命令下发

`InterventionRobot.send_action()` 把动作交给所选控制器的 `send_policy_action()`。选择 Piper 双 CAN 时，`PiperInterventionController` 通过 `send_same_action()` 将目标发给两条臂。

```text
策略 endpoint
  → ActionInterpolator 生成中间命令
  → 控制器只计算一次共用 EMA
  → 同一结果依次写入 follower 和 master
```

默认 `dagger_follower_first=true`。两个 CAN 写入是顺序操作，不是硬件同步广播；代码记录两次下发的时间跨度。计算一次 EMA 可以避免双臂各自维护不同低通状态导致目标分歧。

`fps=30, interpolation_multiplier=2` 时，自主段常规命令频率为 60 Hz，RTC 延迟和队列仍按 30 Hz policy step 计算。启动时插值器已经由真实当前姿态播种，因此可以从该姿态向首个策略 endpoint 插值。

共用 EMA 仍使用 Piper 的 `teleop_joint_alpha` / `teleop_gripper_alpha`，当前默认 0.25 / 0.5；trained 模式不会自动关闭它。线性插值与 EMA 是不同层；分摊跨块偏差的拼接桥接已删除，双臂 CAN 通信桥仍保留。应分别观察策略目标、实际下发命令及实体反馈，不能把“完成 endpoint 命令下发”等同于实体已经到位。

人工 `CORRECTING` 时，主臂物理控制帧直接经过 CAN 桥转发，从臂不经过上面的策略插值/EMA 命令链；计算机策略命令被禁止。

<a id="dagger-7-暂停和接管控制权如何交接"></a>

<a id="dagger-暂停和接管控制权如何交接"></a>

### 暂停和接管：控制权如何交接

<a id="dagger-71-暂停先作废-rtc再处理硬件"></a>

<a id="dagger-暂停先作废-rtc再处理硬件"></a>

#### 暂停先作废 RTC，再处理硬件

`pause_autonomy()` 的顺序是：

```text
phase = PAUSED
  → generation 前进
  → 清 action schedule、插值器、请求槽、延迟和本轮历史
  → 等待已经开始的最后一次计算机下发完成
  → pause_computer_output()：关闭桥、将主臂置 follower、对齐实际从臂
```

这里清的是执行/推理历史，调试用的有界队列曲线仍保留。先失效请求，再获取命令锁，是为了避免在等待硬件转换时继续放入旧模型动作。

<a id="dagger-72-人工接管前验证绝对位置"></a>

<a id="dagger-人工接管前验证绝对位置"></a>

#### 人工接管前验证绝对位置

`start_correction()` 调用 `enter_correction()`：

1. 保持 CAN 桥关闭，清理等待转发的旧帧。
2. 以从臂实际反馈为目标对齐主臂。
3. 切换主臂到 leader 模式，在切换后重新检查物理主臂的绝对关节/夹爪位置。
4. 确认专家控制缓存完整、与接管姿态相符；清理模式切换产生的旧流量。
5. 开启物理帧桥接，进入 `CORRECTING`。
6. 客户端调用 `correction_recorder.begin(task)` 开始记录。

默认接管容差是关节 0.035 rad、夹爪 0.001 m；切换后的绝对对齐需要持续满足 settle 条件。不会通过加一个坐标偏移把不一致的主从姿态“解释为一致”，也不会修改专家标签以掩盖该误差。

一次切换失败会自动重新对齐并重试一次。若持续不对齐，但已成功恢复 follower 模式并验证对齐，抛出可恢复的 `PiperHandoverAlignmentError`，客户端保持 `PAUSED`、不记录数据；若恢复本身失败或有其他硬件异常，则进入 `FAULT`。

<a id="dagger-73-can-桥为何单独有线程和代际保护"></a>

<a id="dagger-can-桥为何单独有线程和代际保护"></a>

#### CAN 桥为何单独有线程和代际保护

`PiperCANBridge` 仅转发满足以下条件的控制帧。

- 必须显式满足 `is_rx is True`，排除本机 SocketCAN 发送回显。
- 当前允许 ID 为 `0x151`～`0x159`，由 `PIPER_CONTROL_IDS` 定义。
- 排除 error、extended、remote、CAN FD 帧。
- 仅从 `can_master` 转发到 `can_follower`，不做反向转发。

`disable()` 与发送共用 `_forward_lock`，返回时已等待正在进行的发送完成；`enable()` 增加 `_forward_generation`，并在接收/转发锁下清队列后开门。工作线程对收到的帧附带接收时的 generation 检查，防止“已从队列取出、尚未发送”的旧帧跨过一次关门/开门。

这层 generation 与 RTC 的 rollout generation 不同：前者保护 CAN 帧生命周期，后者保护推理请求/动作生命周期。

CAN 收发异常会关闭桥、保存错误并停止桥线程。纠正期间控制循环调用 `assert_correction_healthy()`，发现故障就进入 `FAULT` 并停止/丢弃当前纠正记录，避免界面看起来还在采集而从臂已经不再跟随。

<a id="dagger-8-纠正数据到底记录了什么"></a>

<a id="dagger-纠正数据到底记录了什么"></a>

### 纠正数据到底记录了什么

<a id="dagger-81-记录线程与专家动作来源"></a>

<a id="dagger-记录线程与专家动作来源"></a>

#### 记录线程与专家动作来源

`DaggerCorrectionRecorder` 有独立后台线程。仅在纠正窗口 active 时，按 `dagger_dataset_fps` 采样；默认值 0 表示继承 policy `fps`。这个频率独立于 CAN 转发频率，也不乘 `interpolation_multiplier`。

每条记录的来源是：

| 字段 | 来源 |
| --- | --- |
| 关节状态、图像等 `observation.*` | 从臂 `get_observation()` |
| `action` | `read_expert_action()` 读取完整、未改写的主臂 leader 控制命令 |
| `task` | 当前纠正窗口启动时的任务文本 |
| `intervention` | 标量布尔特征，shape `(1,)`，本记录器始终写 `True` |

专家 action 是主臂的控制目标，不是从臂测量到的位置，也不是暂停前的模型预测。数据记录的是绝对机器人动作；模型训练若使用相对动作/归一化，在 processor 中转换。

观测读取与专家命令读取是顺序执行，CAN 则持续异步运行。因此它们是同一采样循环中的配对，不是同一硬件时间戳锁存的原子测量。采集延迟和缓存年龄仍可能影响标签对齐。

`_observation_capture_lock` 由推理采集和纠正采集共享，避免两个线程同时调用摄像头读取。正式人工纠正时，推理路径的阶段检查本身也会阻止新观测请求。

<a id="dagger-82-保存丢弃与最后一个-episode"></a>

<a id="dagger-保存丢弃与最后一个-episode"></a>

#### 保存、丢弃与最后一个 episode

人工纠正时按右键：

```text
停止新采样并等当前一帧结束
  → 关闭 CAN 桥，切回 follower 模式，建立双臂 hold
  → 标记保存中，丢弃重复普通输入事件
  → finish_window(save=True)
  → 有帧且无记录错误才 save_episode()
  → 未到采集目标：执行复位，等待新一轮
  → 已到采集目标：请求退出，进入硬件归位/断开流程
```

保存阶段不长期持有 DAgger transition 锁，主线程可响应带外 Esc。`save_episode(parallel_encoding=False)` 避免在持有 Piper CAN 线程的进程里为多相机编码创建 fork 进程池；视频编码仍有耗时，不是实时控制的一部分。

按左键复位会丢弃当前未保存窗口，已保存 episode 保留。空窗口或记录失败的窗口不会增加成功保存计数。

`dagger_num_episodes` 统计**本次客户端运行**成功保存的纠正数，不等于 resume 数据集的累计 episode 数。最后一条保存完成后不先走普通下一轮复位再重复归位，而是直接进入退出清理；主臂经 controller 受控归位，从臂按自身断开流程处理。

<a id="dagger-83-记录器失败不是静默停录"></a>

<a id="dagger-记录器失败不是静默停录"></a>

#### 记录器失败不是静默停录

记录线程异常先设置 `last_error` 并停采。纠正控制循环发现该错误后进入 `FAULT`，关闭人工输出路径、丢弃失败窗口，要求复位后再开始。否则会出现“操作者以为已经录下纠正，文件却没有继续增长”的状态错配。

保存异常也会设置 `last_error`、丢弃当前缓冲区，且不增加成功保存数；退出时仍会执行 `finalize()`，不会把失败窗口再当作未完成窗口重试保存或上传。默认即时编码路径先完成所有相机的临时视频编码，再追加正式视频、Parquet 和 episode 元数据。因此某个相机编码失败时，已保存的数据保持原样，临时编码结果会被清理。

正式文件开始写入后，跨视频、Parquet 和元数据的保存仍不是原子事务。如果这一阶段中断，根目录会保留 `.episode_save_in_progress.json`；当前 writer、续录和合并会拒绝继续，避免重复使用 episode/index。此时应先备份并核对 Parquet 行数、episode 范围和视频时间范围，完成修复后才能移除标记；不要只删除标记就继续采集。旧版本遗留的异常数据即使没有标记，续录和合并也会检查行数及逐行 index、episode_index、frame_index 是否与元数据一致。

<a id="dagger-9-复位与按键防误触"></a>

<a id="dagger-复位与按键防误触"></a>

### 复位与按键防误触

这一层专门防止“还在复位就按右键，复位完成后自动开始”的情况。

普通按键先封装成 `_OperatorEvent`，绑定提交时的：

```text
rollout_generation + RolloutState + DAggerPhase
```

复位、保存或其他状态转换正在进行时，普通输入会被忽略并提示；即使某事件已经进入容量为 8 的操作队列，执行前仍要验证上述三项与当前状态一致。状态已变化的事件不会稍后变成新一轮开始命令。

`start_rollout()` 也使用非阻塞 transition 锁，拒绝等待复位结束后再偷偷启动。**右键被忽略后必须等完成提示，再重新按。**

Esc 不进入普通操作队列，直接设置 `operator_stop_event`。主线程据此走清理，停止硬件优先于可能较慢的视频 finalize / 可选 Hub 上传。

自主运行经共用 EMA 后向双臂以 `move_js` 下发；复位经双臂 `send_planned_action()` 以 `move_j` 下发，并绕过共用 EMA。

复位本身继承 deployment 的位置反馈验证，并通过 `read_reset_feedback()` 从两个 CAN 口读取**主臂、从臂的新鲜物理反馈**。不能只确认命令发送成功，也不能拿旧控制目标缓存充当到位反馈。

默认先用 3 秒、50 Hz 插值回位；回位阶段保持夹爪，验证关节到位后再张爪。回位和张爪阶段各自有 5 秒验证预算，要求相应位置持续满足容差 0.1 秒；回位检查关节，张爪检查关节与夹爪。关节容差 0.02 rad、夹爪 0.001 m。失败保持 `FAULT` / `RESET_FAILED`，右键不能开始下一轮，需左键成功复位。

复位成功后软件是 `READY + PAUSED`；还需人工恢复物块、夹具等任务环境，再按右键。代码验证的是机器人姿态，不会检查任务环境已恢复。

<a id="dagger-10-服务器权重为何默认不跨连接复用"></a>

<a id="dagger-服务器权重为何默认不跨连接复用"></a>

### 服务器权重为何默认不跨连接复用

`PolicyServerDagger` 复用全部 deployment server 行为，唯一 DAgger 专用配置默认差异是：

| 行为 | 普通 deployment | DAgger |
| --- | --- | --- |
| `reuse_last_policy` 默认 | `true` | `false` |
| 同一个连接内多次暂停/复位 | 清 episode 状态，保持权重加载 | 相同 |
| 新客户端连接请求同路径 checkpoint | 可复用匹配权重 | 默认重新加载 |

原因是 DAgger 迭代中可能把新权重写入同一个路径，路径相同不代表文件内容相同。禁用跨连接复用避免沿用旧权重。

这不是文件监控或在线热更新。训练完成后，应让新会话重新请求加载新 checkpoint；当前连接内继续 `/reset` 不会自动读取磁盘上的新权重。

<a id="dagger-11-纠正数据如何变成训练改进"></a>

<a id="dagger-纠正数据如何变成训练改进"></a>

### 纠正数据如何变成训练改进

<a id="dagger-111-合并原始演示与纠正数据"></a>

<a id="dagger-合并原始演示与纠正数据"></a>

#### 合并原始演示与纠正数据

```mermaid
flowchart LR
    O[原始演示] --> M[合并数据集]
    C[纠正 episode / intervention=True] --> M
    M --> S[按干预比例选择训练锚点]
    S --> P[归一化和可选相对动作处理]
    P --> T[Pi05 普通训练或 trained RTC 训练]
    T --> K[新 checkpoint 与 processors]
    K --> R[新部署连接加载 / 下一轮采集]
```

采集后先审核并合并原始演示与纠正 episode，保留纠正数据的 `intervention=True`，缺标记的原示范用 `operation.fill_missing_intervention=true` 补 `False`。完整命令、图形入口和兼容条件统一见[数据处理](../datasets.md#operations-3-合并数据集)；索引或写盘异常先按[数据完整性排查](../dagger.md#problems-合并前先处理数据完整性)处理。

<a id="dagger-112-干预比例采样"></a>

<a id="dagger-干预比例采样"></a>

#### 干预比例采样

DAgger 只保存人工窗口，单独的纠正集通常全为 `True`。启用 `intervention_sampling_ratio` 前，需合并有效的原示范，确保两组都非空；比例决定训练起点的来源，不给纠正 loss 额外加权。固定配额、概率模式与组内取样顺序统一见[训练架构：比例采样](training.md#semantics-3-intervention_sampling_ratio先决定组再决定组内哪一帧)。

<a id="dagger-113-保留-checkpoint-归一化统计"></a>

<a id="dagger-保留-checkpoint-归一化统计"></a>

#### 保留 checkpoint 归一化统计

下一轮纠错微调可用 `use_pretrained_stats=true` 保留起始模型的数值尺度，需要完整的 processor 配置和统计量。这与恢复被中断的同一轮训练不同；默认值、加载路径和恢复语义统一见[训练架构：归一化统计](training.md#semantics-2-use_pretrained_stats决定模型使用哪把数值尺度)。

<a id="dagger-114-同时训练-trained-rtc"></a>

<a id="dagger-同时训练-trained-rtc"></a>

#### 同时训练 trained RTC

干预采样与 trained RTC 可以一起使用，`intervention=True` 不会自动启用动作前缀训练。按[训练指南](../training.md#train-trained-rtc)选择模式并实际完成训练，再把新 checkpoint 用于下一轮采集。前缀构造和 loss 规则见[Trained RTC 训练原理](#remote-7-trained-rtc训练端到底改变了什么)，接管期间的运行边界见下一节。

<a id="dagger-12-trained-模式在-dagger-中如何保持隔离"></a>

<a id="dagger-trained-模式在-dagger-中如何保持隔离"></a>

### Trained 模式在 DAgger 中如何保持隔离

自主 trained 路径和 deployment 相同：

- 客户端发送显式绝对动作 `trained_prefix`，不使用 guided 缓存引用。
- 服务器固定 `trained.delay_steps=B`，客户端用 `trained.queue_threshold=Q` 校验预算并处理启动/回退；默认 `trained.replan_on_result=true`，接纳结果后允许尽快请求下一块，硬前缀预算保持不变。
- checkpoint 训练最大值为 `D`，必须满足 `0 < B <= D`、`2*B <= C <= policy.chunk_size`、`B <= Q < C`。
- 模型每一步去噪都硬保持前缀，不叠加 guided VJP。
- 返回时验证硬前缀和真实消耗；成功后整体替换可变后缀，保留正在插值的 endpoint。
- 不引入 guided 自适应触发、逐动作 LWW 或 guided 的迟到容忍。

人工接管期间不会继续运行这些策略接纳逻辑。暂停已经使旧请求失效，下一轮自主开始时从空计划/新 generation 起步。

需要区分两种已知前缀：训练时是数据集中同一动作块的真值前缀；远程推理时是客户端当前计划中的未来动作。模型训练学会条件生成，运行期负责确保提供的条件与即将执行的计划一致。

线性插值、generation、运行期超时、硬件控制和复位属于共用基础设施，trained 仍使用它们。trained 不会自动关闭机器人 EMA，也不会绕过接管/复位检查。

<a id="dagger-13-关键配置与入口"></a>

<a id="dagger-关键配置与入口"></a>

### 关键配置与入口

共用 RTC 参数和默认值见 [Deployment 参数表](#remote)。两端模式必须一致，服务器使用 `rtc.mode`，客户端使用 `rtc_mode`。

表中 `intervention.hardware.*` 属于 Piper 双 CAN 接管配置。显式选择 `--intervention.type=piper` 后，远程入口仍识别旧的 `dagger_*` 硬件参数名。
Python 脚本若自行解析含旧命令行参数的列表，可调用 `parse_intervention_client(RobotClientDaggerConfig, args)`。直接调用 `draccus.parse` 时使用新的嵌套参数名。[远程入口参数解析](../../src/lerobot/async_inference/client/configs/intervention.py)

| DAgger 参数 | 默认 | 作用 |
| --- | --- | --- |
| `intervention.type` | 无本体默认值 | 显式选择后端，或提供示教器以使用通用 `teleoperator` |
| `intervention.hardware.master_can_name` / `intervention.hardware.follower_can_name` | `can_master` / `can_follower` | 物理主臂与从臂的独立 CAN 口 |
| `dagger_input_device` | `keyboard` | `keyboard` / `pedal` / `prompt` |
| `dagger_advance_key` / `dagger_reset_key` / `dagger_stop_key` | `right` / `left` / `esc` | 键盘状态转换 |
| `intervention.hardware.bridge_receive_timeout_s` | 0.01 秒 | CAN 接收/发送等待 |
| `intervention.hardware.feedback_timeout_s` | 1 秒 | 新鲜反馈等待 |
| `intervention.hardware.minimum_firmware` | `1.8.9` | 当前代码要求的最低固件版本 |
| `intervention.hardware.require_safe_firmware` / `intervention.hardware.require_matching_firmware` | 均为 `true` | 验证固件可识别、主从版本一致 |
| `intervention.hardware.require_master_enabled` | `true` | 验证主臂可在 follower 模式执行镜像命令 |
| `intervention.hardware.follower_first` | `true` | 同一计算机命令先写从臂 |
| `intervention.hardware.handover_alignment_timeout_s` | 2 秒 | 接管对齐超时 |
| `intervention.hardware.handover_joint_tolerance` / `intervention.hardware.handover_gripper_tolerance` | 0.035 rad / 0.001 m | 接管容差，与 reset 容差是不同配置 |
| `intervention.hardware.handover_gripper_settle_s` | 0.05 秒 | 切换后绝对对齐需保持的时间 |
| `dagger_dataset_repo_id` | `None` | 不设置时保留接管流程，但不记录纠正 |
| `dagger_dataset_root` | `None` | 数据存储目录，resume 时需显式指定 |
| `dagger_dataset_fps` | 0 | 0 继承 policy fps；不乘插值倍数 |
| `dagger_dataset_video` / `dagger_dataset_resume` | `true` / `false` | 图像存储方式与是否继续已有数据集 |
| `dagger_num_episodes` | 0 | 0/None 不限；正数为本次成功保存目标 |
| `dagger_save_partial_correction_on_stop` | `false` | 退出时默认不保存未完成纠正窗口 |
| `dagger_dataset_push_to_hub` | `false` | 退出 finalize 后才按配置上传 |
| `dagger_dataset_image_writer_processes` / `dagger_dataset_image_writer_threads_per_camera` | 0 / 4 | 数据集图像写入配置 |

完整 server/client 命令和输入设备用法见 [DAgger 流程](../dagger.md#start)。切换 trained 的前提见上文独立路径；实际 CAN 接口必须与机器人底层总线配置一致。

Prompt 模式提供 `/start [task]`、`/pause`、`/correct`、`/reset`、`/task`、`/status`、`/stop`。`/correct` 在暂停时开启纠正，在纠正时保存并复位。慢保存期间的 Esc 带外响应由键盘入口绑定；当前踏板只绑定前进和复位两个事件，没有独立停止踏键。Prompt 的 `input()` 命令路径也不能在同步保存期间继续读取下一条 `/stop`。三种输入方式的停止入口不能混为一谈。

<a id="dagger-代码阅读路线与回归边界"></a>

### 代码阅读路线与回归边界

建议沿一次完整操作阅读：

```text
async_client()
  → start_rollout()
  → deployment 的 control_loop / observation_sender / receive_actions
  → pause_autonomy()
  → start_correction() → controller.enter_correction()
  → recorder._record_one()
  → stop_correction() → _finish_correction()
  → reset_rollout() → 核验所选后端声明的全部反馈来源
  → READY，等待人工恢复环境和新的右键
```

相关回归测试可以帮助理解边界：

- [DAgger 状态、接管与保存](../../tests/async_inference/test_robot_client_dagger.py)
- [CAN 桥、主从对齐与纠正记录](../../tests/async_inference/test_piper_hil_dagger.py)
- [DAgger 模型复用默认值](../../tests/async_inference/test_policy_server_dagger.py)
- [复位、输入失效和异常处理](../../tests/async_inference/test_deployment_p2_regressions.py)
- [trained RTC 的独立接纳逻辑](../../tests/async_inference/test_trained_rtc_deployment.py)
- [干预比例训练采样](../../tests/scripts/test_lerobot_train_intervention_sampling.py)
- [保留预训练统计量](../../tests/scripts/test_lerobot_train_pretrained_stats.py)
- [合并时补齐干预标记](../../tests/datasets/test_merge_intervention.py)

这条工作流把控制权交接、数据采集和模型训练分成可追踪的阶段。排查效果时，应分别检查“执行了什么命令”“保存了什么标签”“训练实际采样了什么”“部署加载了哪个 checkpoint”。

</details>
