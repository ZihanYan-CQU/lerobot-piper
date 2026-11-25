# 历史记录：性能诊断与环境核查

[返回手册首页](../README.md)

以下是特定日期、设备和代码版本下的日志与核查结果。日常故障处理在对应操作手册的排错章节。

每条记录保留当时的证据和未验证事项；整理文档不代表重新完成性能或硬件测试。

本页章节：[2026-10-15 / 16：PI05 与 A100 延迟日志](#latency) · [2026-10-15～30：精度、编译与官方对齐](#alignment) · [2026-10-15 / 16：传输、guided 开销与优化实验](#performance) · [2026-11-07：uv / Conda 整理与旧入口退役](#environment) · [2026-11-07：运行指令核查与设备条件](#command-audit)。

按需展开章节；命令中的路径、设备和模型名称均需按实际情况核对。

<a id="latency"></a>

## 2026-10-15 / 16：PI05 与 A100 延迟日志

<details>
<summary>展开2026-10-15 / 16：PI05 与 A100 延迟日志</summary>

这是按原日期保留的诊断与修订记录；“当前”“本轮”等表述指相应记录当时，后续修订以文内日期为准。本次整理未重新执行历史测试，也未把待验证方向改为已完成结果。

后续更新：进一步核对固定版本后确认，全视觉 FP32 和 eager Gemma 注意力也是 LeRobot 官方普通 PI0.5 路径的设计，不能将其称作本地偏离官方的错误。目前已实现可选 OpenPI 混合精度、服务端编译覆盖与连接阶段预热，并补齐 `text_tokenizer_name`；见 [官方对齐说明](#alignment)。下文保留首次排查时的基线与日志分析。

日期：2026-10-15。依据：用户提供的 checkpoint 配置、引用对话中完整的两组服务端日志、当前工作区源码，以及本地 meta-device 参数检查。首次排查时沙箱内无法访问 CUDA；后续在沙箱外使用 RTX 4060 验证了缩小模型的编译路径，见上方更新。未连接用户的 A100，因此本文没有声称测得任何 A100 优化收益。

结论：当前基础推理存在明确的优化候选，优先级是 **FP32 视觉路径及其矩阵乘精度、未编译的 10 轮动作去噪、强制 eager attention**。现有证据不足以把 300 ms 中的具体毫秒数分别归给这些因素，也不能把它当成 PI0.5 或 A100 的性能下限。

<a id="latency-1-从日志确定瓶颈范围"></a>

### 1. 从日志确定瓶颈范围

每组排除首次冷启动，使用引用对话中读到的全部后续样本。原日志是 `perf_counter` 主机分段计时，表中不是严格的 GPU kernel 时间。

| 模式 | 后续样本数 | 服务端总时长均值 | predict 均值 | preprocess 均值 |
| --- | ---: | ---: | ---: | ---: |
| 无历史动作前缀 | 27 | 337.59 ms | 312.46 ms | 24.00 ms |
| 带历史动作前缀 | 23 | 448.01 ms | 422.89 ms | 22.52 ms |

无前缀预测范围 258.33–365.03 ms，中位数 334.44 ms。预测区间占服务端日志总时间约 92.6%。即使假设其他服务端阶段全部归零，按这组日志也只减少约 25 ms；这不包含尚未提供的网络和客户端时间，**不能推导本地化只能改善 7.4% 的端到端时间**。

两组不是同时、同观测、同硬件负载的配对 A/B，均值差约 110 ms 不能全部当作 RTC 的准确额外成本。无前缀的前 11 个热样本平均预测 270.80 ms，后 16 个平均 341.11 ms，增加约 26%。需另外排查 GPU 共享、MIG 配额、功耗/时钟、CPU 调度和后台负载。

首次无前缀预测约 769 ms，属于另一类冷启动问题。该 checkpoint `compile_model=false`，不能把这次冷启动直接叫作 `torch.compile` 编译。

<a id="latency-2-bf16-配置没有覆盖整个模型"></a>

### 2. BF16 配置没有覆盖整个模型

检查位置：[`to_bfloat16_for_selected_params`](../../src/lerobot/policies/pi05/modeling_pi05.py)。代码先转换 BF16，随后将所有名称包含以下片段的参数改回 FP32：

```python
params_to_keep_float32 = [
    "vision_tower",
    "multi_modal_projector",
    "input_layernorm",
    "post_attention_layernorm",
    "model.norm",
]
```

用本地 PyTorch 2.11.0 / Transformers 5.5.4，在 meta device 创建与用户相同的 `gemma_2b + gemma_300m`、BF16、224×224 配置，得到：

| 组件 | BF16 参数数 | FP32 参数数 |
| --- | ---: | ---: |
| SigLIP 视觉编码器 | 0 | 412,442,352 |
| 视觉投影层 | 0 | 2,361,344 |
| 语言模型（含 embedding） | 2,508,455,936 | 75,776 |
| 动作专家主体 | 311,427,072 | 116,505,600 |

参数数量不是计算占比。动作专家的 FP32 部分含 AdaRMSNorm 内部的线性映射，不能理解为只有几个小的归一化标量。外部动作投影、时间 MLP 也保留 FP32。

`embed_image()` 显式将输入转换为 FP32；部署预测没有外层 autocast。视觉塔为 27 层，`embed_prefix()` 按相机顺序各跑一次。因此双相机实际执行两次 FP32 视觉编码。输入特征中写的 640×480 会先调整到 224×224，并非以 640×480 运行视觉 Transformer。

这与当前 [OpenPI 的精度选择](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models_pytorch/gemma_pytorch.py)不同：其 FP32 视觉保留列表只列 patch embedding 的权重/偏置与 position embedding，而不是整个视觉塔。当前仓库的注释说明全视觉 FP32 与训练时 dtype 稳定性有关，不能直接删除该逻辑并认为训练也等价。

优先实验两项：

1. 记录 A100 进程的 `torch.get_float32_matmul_precision()` / TF32 状态，再单独比较 `highest` 与 `high`。当前代码仅在 `compile_model=true` 的分支显式设置 `high`；`compile_model=false` 本身不保证 TF32 开启。本地检查值为 `highest/False`，**不是远端进程的实测值**。
2. 单独比较仅视觉路径的 BF16 autocast。诊断脚本提供该实验，不修改训练代码或 checkpoint；它改变计算精度，需要进一步比较真实观测上的动作差异和任务表现。

`high` 允许内部使用更快的 FP32 矩阵乘策略，不会把参数存储类型改成 BF16，也不单独控制卷积精度。参见 [PyTorch 2.11 精度说明](https://docs.pytorch.org/docs/2.11/generated/torch.set_float32_matmul_precision.html)。

<a id="latency-3-无动作前缀仍需完成完整模型采样"></a>

### 3. 无动作前缀仍需完成完整模型采样

一次普通推理近似包含：

```text
两路图像预处理
  → 两次视觉编码
  → 图像/文本观测前缀的语言模型 prefill（一次）
  → 10 × [时间/动作 embedding + KV 克隆 + 18 层动作专家 + Euler 更新]
  → 输出 50 × 7 个动作值
```

224×224、patch=14 对应每路 256 个图像 token，两路加 200 个文本 padding 槽，观测前缀总长为 712。去掉 RTC 历史动作前缀并不会去掉这个**观测前缀**。

`sample_actions()` 每次请求只 prefill 一次，并在去噪轮次之间复用该 KV；不是把 2B 语言模型完整运行十遍。但 18 层动作专家会运行十遍，eager 模式下有大量小算子、类型转换、Python dispatch 和 CUDA kernel launch。

`sample_actions()` 和 `denoise_step()` 都将相应模型的 `_attn_implementation` 写成 `"eager"`。仅在加载后设置一次 `"sdpa"` 会被后续调用覆盖。后续若增加可配置 SDPA，需要验证非因果 mask、KV cache、BF16 输出误差及 guided RTC 反向路径；不能承诺切换后整模型加速倍数。

`denoise_step()` 每次调用 [`clone_past_key_values`](../../src/lerobot/policies/common/vla_utils.py)，复制每层 KV。标准配置下是 10 轮 × 18 层 × K/V，即 360 次 tensor clone 调用，另有 cache 更新/拼接。它既有复制也有分配/调度成本。但当前 Transformers cache 会更新；直接去掉 clone 可能让同一个 cache 混入先前去噪轮次的 action token。优化需保留只读的观测前缀语义。

`compile_model=false` 是确定事实。`max-autotune`/`reduce-overhead` 的收益需要预热后测量，且首轮无前缀与 guided RTC 的动态条件可能产生不同图。本次脚本只测固定形状的普通推理。参见 [torch.compile 参数](https://docs.pytorch.org/docs/2.11/generated/torch.compile.html)。

<a id="latency-4-可以排除或需要纠正的解释"></a>

### 4. 可以排除或需要纠正的解释

| 项目 | 当前判断 |
| --- | --- |
| 忘记设置 `dtype=bfloat16` | 已设置；问题是实际模型混合精度边界 |
| `use_amp=false` 所以全模型 FP32 | 不成立；参数转换与训练 AMP 开关是两件事 |
| `gradient_checkpointing=true` 导致推理重计算 | 当前路径先 `eval()`，checkpoint 分支要求 `self.training`，不会触发 |
| 每个请求重新加载 checkpoint | 当前 deployment 缓存模型，加载也不在该 predict 计时区间 |
| 预测 50 步就逐步推理 50 次 | 50 是动作序列长度；10 才是去噪轮数 |
| 减少 `n_action_steps` / 客户端 `actions_per_chunk` 就降低模型成本 | `predict_action_chunk()` 仍生成 `chunk_size`，服务端随后裁切，通常不能降低核心采样成本 |
| 7 维动作意味着小模型 | 模型内部仍用 32 维 padding、50 个 token、大型视觉/语言/专家网络 |
| 本地化自动消除数百毫秒预测时间 | 本地化主要改变传输和调度；同实现同算力的模型采样成本仍在 |

10→5 去噪步只能减少与轮数有关的部分，不能把视觉和 prefill 时间减半；会影响策略质量，排在实现优化和测量之后。

<a id="latency-5-现有阶段日志的计时限制"></a>

### 5. 现有阶段日志的计时限制

[`policy_server_deployment.py`](../../src/lerobot/async_inference/server/policy_server_deployment.py) 目前只在阶段边界读取 `perf_counter()`，没有 CUDA 同步。CUDA 调度是异步的，某阶段提交的 GPU 工作可能在后续 CPU 拷贝时才等待完成；因此 `predict_ms` 不严格等于模型 GPU 时间，`preprocess_ms` 也可能包含同步等待。参见 [PyTorch CUDA 计时说明](https://docs.pytorch.org/docs/2.11/notes/cuda.html#asynchronous-execution)。

完整返回路径最终需要 CPU 动作，端到端“慢”的现象是真实的，但应使用同步的完整预测时长与 trace 做归因。不应在正式控制循环每个小阶段都插入 `synchronize()`，因为那会改变性能。

<a id="latency-6-已添加的离线诊断脚本"></a>

### 6. 已添加的离线诊断脚本

文件：[`lerobot_profile_pi05.py`](../../src/lerobot/scripts/lerobot_profile_pi05.py)。在 A100 上使用实际部署的同一 Python 环境和源码运行。路径应指向本次部署的微调 checkpoint 的 `pretrained_model` 目录，不能直接照抄 config 中可能指向基座的 `pretrained_path`。

先在该环境、非实机运行时段，测原始基线：

```bash
PI05_CHECKPOINT='/实际部署的checkpoint/pretrained_model'
uv run --no-sync python -m lerobot.scripts.lerobot_profile_pi05 "$PI05_CHECKPOINT" \
  --warmup 10 --runs 50 --phase-runs 5 \
  --trace /tmp/pi05_baseline_trace.json \
  --output /tmp/pi05_baseline.json
```

如果服务端使用 Conda 而没有 uv，激活同一 Conda 环境后，将 `uv run --no-sync python` 换为 `python`，避免为了测试重新解析/升级部署依赖。该脚本不启动客户端、服务器或机械臂。

随后每次只变一个因素，运行完一条再运行下一条，避免多个 benchmark 争抢同一张卡：

```bash
# 只放宽 FP32 matmul 内部精度。
uv run --no-sync python -m lerobot.scripts.lerobot_profile_pi05 "$PI05_CHECKPOINT" \
  --matmul-precision high --warmup 10 --runs 50 --output /tmp/pi05_high.json

# 与上一条比较：相同 high 设置下增加编译，首次编译单列在 warmup_ms。
TORCH_LOGS=recompiles,graph_breaks uv run --no-sync python -m lerobot.scripts.lerobot_profile_pi05 \
  "$PI05_CHECKPOINT" --matmul-precision high --compile-mode max-autotune \
  --warmup 10 --runs 50 --output /tmp/pi05_high_compile.json

# 与第一条原始基线比较：只对视觉路径增加 BF16 autocast。
uv run --no-sync python -m lerobot.scripts.lerobot_profile_pi05 "$PI05_CHECKPOINT" \
  --vision-autocast --warmup 10 --runs 50 --output /tmp/pi05_vision_amp.json
```

还可用 `--image-size checkpoint` 测 480×640 输入在 `predict_action_chunk()` 内缩放的成本，或用 `--num-steps 5` 量化轮数敏感性。默认输入是模型原生 224×224，匹配客户端已提前缩放的场景。

报告包含：

- 实际导入的模型源码路径和 SHA256、软件版本、TF32 状态、CPU 线程数、GPU 起止快照和进程列表。
- 冷启动/预热逐次时长，以及独立、无阶段插桩的同步预测 P50/P95 与全部顺序样本。
- 单独的 eager 阶段记录：图像处理、两路视觉编码、语言 prefill、10 轮去噪、动作专家、KV clone。
- 固定合成图像/token/noise 得到的模型空间动作，便于不同精度实验比较数值差异。

阶段时间有嵌套：`vision_per_camera` 已对两路相机求和，`action_expert`/`kv_clone` 已对全部去噪轮次求和；不要再与包含它们的 `embed_prefix_inclusive`/`denoise_inclusive` 相加。CUDA Event 度量的是流上区间，含 CPU 提交不足时的空闲，不等于纯 kernel 时间；需要 trace 来辨认两者。编译模式跳过 Python 阶段包装，避免插桩改变编译图。

该脚本使用合成观测，衡量固定形状的基础开销，不包含外部 processor、tokenizer、摄像头、网络和后处理，不能替代真实观测端到端测试或任务成功率评估。仅支持本地单文件 `model.safetensors`，严格加载失败即退出，防止误测随机模型。

首次排查时，用户配置中的 `text_tokenizer_name` 尚未在当前工作区定义；后续已补齐该字段。引用对话的无前缀修改仍不完全存在于当前 deployment 文件，因此远端源码可能有差异。诊断脚本不加载 tokenizer，未知模型字段会报错，模型源码 SHA256 用于确认测量的是哪份代码。

持续变慢时，在同一测量窗口另开终端记录：

```bash
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used,power.draw,power.limit,clocks.sm,temperature.gpu --format=csv -l 1
nvidia-smi -L
```

`-L` 用于确认完整型号/MIG。单个起止快照不能排除中间的降频或其他进程瞬时占用。

<a id="latency-7-首轮诊断的验证边界"></a>

### 7. 首轮诊断的验证边界

已完成：当前模型的 meta 参数类型检查、诊断 CLI/配置解析/合成输入/计时包装的 CPU smoke 检查和 Ruff 检查。工作区未安装 uv，检查使用现有 `lerobot` Conda 环境。未修改生产模型、训练逻辑或部署默认配置。

尚待 A100 结果：各阶段实际毫秒占比、TF32/编译/视觉 autocast 的收益、长时间运行的 P95、真实动作误差与任务表现。不能据现有日志承诺降低到某个毫秒数。

<a id="latency-8-2026-10-16bf16-选项之外日志揭示的优化顺序"></a>

### 8. 2026-10-16：BF16 选项之外，日志揭示的优化顺序

<a id="latency-81-优先解释持续升高的延迟而不只看平均值"></a>

#### 8.1 优先解释持续升高的延迟，而不只看平均值

无前缀日志在第 12 个热请求（`obs=4294967308`，19:03:01）出现台阶：前 11 个热请求的 `predict_ms` 平均 270.80，后 16 个平均 341.11，增加约 26%。相应预处理从平均 21.74 ms 增至 25.55 ms。该配置未开启编译，不能直接解释为重编译；日志也一直是 `prefix=0`。

这提示应检查运行条件或输入路径是否变化，不能仅凭日志断定降频。先保持同一观测、噪声、形状，记录完整顺序样本，同时观察 GPU 其他进程、MIG 配置、SM 时钟、功耗/温度和 CPU 负载。现有诊断脚本只抓 GPU 起止快照，无法排除运行中间的资源变化；可使用上节连续采样命令及 [NVIDIA 时钟限制原因](https://docs.nvidia.com/deploy/nvidia-smi/index.html#clocks-event-reasons)定位。若固定输入仍出现同样台阶，优先检查运行环境；若只发生于实机请求，再查输入与 CPU pipeline。

在同一配置下，另做 CPU 线程数 1/2/4 与当前值的独立对照，观察预处理和完整延迟，而非预设线程越多越快。线程与亲和性会影响调度、缓存和内存访问成本，参见 [PyTorch CPU 调优](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html#utilize-openmp)。这里没有承诺能把后段恢复到 271 ms。

<a id="latency-82-预处理的-24-ms-是第二个有量级的目标"></a>

#### 8.2 预处理的 24 ms 是第二个有量级的目标

无前缀平均 `preprocess_ms=24.00`。当前计时范围包括观测整理和 processor pipeline，不包含前面的完整网络接收；可能涵盖图像复制/缩放、归一化、tokenizer 和设备搬运，需要分别测量才能分配成本。

本次在 `helpers.prepare_raw_observation()` 找到并删除了一处确定的冗余：先为所有相机创建一组 tensor，随后又创建第二组并直接覆盖第一组。保留原来的最终转换/缩放路径，避免改动像素与输入语义。该修正只影响原始图像支路；已成功协商客户端预缩放的压缩图像会绕过它，所以不能将 24 ms 都归因于这次复制。

进一步检查 `resize_images_on_client` 是否实际协商成功，而不只看开关值。当前实现已支持客户端提前生成模型原生 224×224 输入；这减少传输和服务端整理工作，但仍需把客户端开销计入完整 RTT。先做逐阶段测量，再考虑减少 CPU/GPU 往返或调整 processor 顺序。

<a id="latency-83-冷启动与稳定运行分开处理"></a>

#### 8.3 冷启动与稳定运行分开处理

首次无前缀预测 768.81 ms，后处理区间 22.34 ms；对应稳态平均分别为 312.46 ms 和 0.34 ms。首次带前缀实验同样在约 779 ms / 23 ms 附近。两次首次请求实际都没有历史前缀，说明初始化成本值得单独处理，但不能据这些 CPU 区间精确定位到某个 CUDA 算子。

已将连接阶段预热扩展到 eager 与编译模型，并移到正式推理线程，覆盖完整预/后处理和 CPU 输出。随后用真实观测完成两次不计入统计的往返预热及默认三次 RTC 测量，成功清理临时状态后才允许开始 rollout。服务器合成预热与客户端真实校准分别可关闭，具体参数见[官方对齐说明](#alignment-预热与-rtc)。离线四组实验仍分别 warmup 后统计 P50/P95。

<a id="latency-84-rtc-的条件预算可能影响响应新观测的速度"></a>

#### 8.4 RTC 的条件预算可能影响响应新观测的速度

RTC 日志中，前 9 个有前缀请求均为 `conditioned_delay=30`，而 `measured_delay` 多为 14，之后条件预算降至 18–19。按 30 Hz，30 步是 1 秒，14 步约 467 ms。较长的旧动作条件区间可能减弱新观测对近期动作的影响；这属于闭环响应问题，不等同于少算若干去噪步。

当前服务器优先使用客户端 RTT 滑动窗口分位数，缺少反馈时才参考服务端时长，并加 margin。冷启动样本或真实网络/排队开销都可能造成这类差距；现有日志没有客户端 RTT，无法区分。应配对查看 RTT、sensor age、条件预算和缺动作/迟到块数据，再判断窗口或 margin 是否过于保守。不能仅因服务端测得 14 步就把完整预算硬改为 14，也不能将 30 步解释成服务器额外睡眠 1 秒。

实现已改为仅剔除明确标记的启动预热，正常运行的慢样本全部保留；P90 外增加快升慢降保护。普通复位保留同连接、同模型的有效统计，动作及过期反馈仍按 generation 隔离；统计默认空闲 300 秒过期，重连清空。nearest-rank P90 在样本数 1–9 时确实取最大值，第 10 个样本才允许排除一个尾部值，因此早期冷请求可能解释日志中“前九次 30，之后 18–19”的形状；缺少配对 RTT 时仍不能据此断定原因。

<a id="latency-85-暂时不要优先改动亚毫秒阶段"></a>

#### 8.5 暂时不要优先改动亚毫秒阶段

无前缀的 prefix 平均 0.78 ms、postprocess 平均 0.34 ms；RTC 模式也分别约 0.75 ms、0.76 ms。日志中的 `Starting receiver` 来自每个上传 RPC 的接收函数，不代表反复加载模型或重建 CUDA 上下文；它位于上述模型计时之外。调整日志级别可以减少输出，但不能据此解释 300 ms 的预测开销。

模型内部下一步则取决于离线 phase/trace：视觉占主导时可评估将两路同尺寸相机合批编码；去噪占主导时先看编译后小算子启动与 KV cache 复制。两者目前都只是候选，不是这组日志已经证明的瓶颈。减少去噪步数会改变策略输出，放在实现开销优化与任务回归之后。

上述分段均是主机计时，不是纯 GPU kernel 时间。现有同步离线基准和独立 trace 用于避免误归因；参见 [PyTorch CUDA 计时说明](https://docs.pytorch.org/docs/2.11/notes/cuda.html#asynchronous-execution)。

</details>

<a id="alignment"></a>

## 2026-10-15～30：精度、编译与官方对齐

<details>
<summary>展开2026-10-15～30：精度、编译与官方对齐</summary>

这是按原日期保留的诊断与修订记录；“当前”“本轮”等表述指相应记录当时，后续修订以文内日期为准。本次整理未重新执行历史测试，也未把待验证方向改为已完成结果。

2026-10-15 调研，2026-10-16 完成代码与本地验证。此次实现针对现有 LeRobot checkpoint 和 deployment/DAgger 入口，不迁移 checkpoint 格式，也不替换系统安装的 Transformers。

2026-10-20：按部署需求调整 `profile=checkpoint`，统一采用 checkpoint 配置中的 `dtype`；不再原样继承模块精度划分。`lerobot` / `openpi` 保持下列固定版本的精度方案，训练默认值不变。

2026-10-30：`lerobot` 档位的视觉推理同步到 [LeRobot `9069415`](https://github.com/huggingface/lerobot/blob/90694152570656b88b01683ff3af199647f56bde/src/lerobot/policies/pi05/modeling_pi05.py)。视觉塔和视觉投影的**参数仍为 FP32**；当模型为 BF16 配置、处于 `eval()` 且输入在 CUDA 上时，普通单帧视觉路径使用 BF16 autocast，输出恢复输入 dtype。同尺寸的多路相机合并为一次视觉编码，再按原相机顺序拆回；图像掩码仍按各相机处理。

CPU、FP32 配置和 MEM 视频路径不启用这项推理 autocast；训练继续逐相机处理，并保留调用方已有的 AMP 上下文。这次同步限于 `backend=lerobot`、`precision_profile=lerobot`，其他档位和默认部署选项不变。已有部署档位代码只需同步本次修改的 `modeling_pi05.py` 并重启服务端即可获得这两项更新。

本轮定向回归共 120 项通过，覆盖视觉计算/参数 dtype、训练反向传播、相机顺序与掩码、MEM、CPU 图捕获、CUDA Inductor 普通采样、guided RTC 图复用、TrainedRTC 前缀保持，以及部署档位加载。GPU 使用 RTX 4060。服务端预热测试保留双路 224×224 图像、200 个 token、50 步动作与两次工作线程会话，缩小模型宽度/层数；独立复测完整预热与重连约 45 秒通过。首次子进程测试曾超过 240 秒时限，因此测试预算改为与服务端默认值一致的 600 秒，并在超时时输出已捕获的进度日志；最后该项测试通过。尚未验证服务器完整 checkpoint 的 A100 性能或机器人任务成功率。

首次启用这些部署档位时，需一起同步 `src/lerobot/policies/pi05/configuration_pi05.py`、`src/lerobot/policies/pi05/modeling_pi05.py`、`src/lerobot/async_inference/server/pi05_inference.py` 和 `src/lerobot/async_inference/server/policy_server_deployment.py`，然后重启服务端。离线精度对照另需同步 `src/lerobot/scripts/lerobot_profile_pi05.py`。

<a id="alignment-官方做法并不完全相同"></a>

### 官方做法并不完全相同

最初固定核对版本：LeRobot `8975047fbb76e7fef3f482988ceccc17e2102a90`；OpenPI `215abfb217dbac7d5f1273282331b9b1866c0479`。LeRobot 视觉推理在 2026-10-30 按上方版本更新。

| 项目 | LeRobot 普通 PI0.5 路径 | OpenPI PyTorch 推理路径 |
| --- | --- | --- |
| 精度 | 配置默认 FP32，支持 BF16；BF16 下视觉参数保留 FP32，CUDA 单帧推理使用 BF16 autocast | 推理加载转换为混合 BF16；视觉 patch/position embedding 和 Gemma 归一化等保留 FP32 |
| 编译 | `compile_model=false` 为默认，可选 `max-autotune` | `pytorch_compile_mode="max-autotune"` 为默认，编译动作采样 |
| FP32 matmul | 开启编译时设置 `high` | 初始化时设置 `high`，独立于是否编译 |
| 语言前缀/动作专家注意力 | 普通采样强制 eager | 普通采样同样强制 eager |
| SigLIP 注意力 | 由 Transformers 支持的后端决定 | 同样通过 Transformers 后端选择；不是强制整模型 FlashAttention |

精度依据：[LeRobot 模型](https://github.com/huggingface/lerobot/blob/8975047fbb76e7fef3f482988ceccc17e2102a90/src/lerobot/policies/pi05/modeling_pi05.py)、[OpenPI 混合精度规则](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models_pytorch/gemma_pytorch.py)、[OpenPI 推理加载](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/policies/policy_config.py)。

编译与 attention 依据：[LeRobot 配置](https://github.com/huggingface/lerobot/blob/8975047fbb76e7fef3f482988ceccc17e2102a90/src/lerobot/policies/pi05/configuration_pi05.py)、[OpenPI 配置](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0_config.py)、[OpenPI sampler](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models_pytorch/pi0_pytorch.py)。

2026-10-15 核对时，上一次排查中的全视觉 FP32/eager 是性能候选，不应称为偏离当时 LeRobot 官方实现的错误。“两家官方都默认 BF16 + compile + FlashAttention”也不准确。这里对齐 OpenPI 的推理精度和编译默认，同时保留两家普通 PI0.5 使用的 eager Gemma 注意力。

<a id="alignment-已实现的选项"></a>

### 已实现的选项

PI05 模型配置新增 `precision_profile`：

- `checkpoint`：所有模型浮点参数统一采用 `dtype`，包括视觉嵌入、归一化参数和动作/时间/历史状态投影。部署入口的同名 profile 会在加载前选择此方案。
- `lerobot`：模型配置默认；训练或直接加载旧 checkpoint 未包含该字段时继续使用原有参数精度划分。CUDA BF16 单帧推理采用上述 autocast 和相机合并。部署默认 `checkpoint` 会显式覆盖这一字段。
- `openpi`：BF16 时，视觉 Transformer 和投影层采用 BF16，仅视觉嵌入及 Gemma 归一化等保留 FP32。FP32 模型仍保持 FP32。

OpenPI 自带的 [SigLIP 补丁](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models_pytorch/transformers_replace/models/siglip/modeling_siglip.py)在视觉 embedding 后转换激活类型。这里在模型内部实现同样的边界，兼容本项目的 Transformers 5，避免只改权重导致 FP32 输入进入 BF16 Linear 的错误。前向过程不修改参数 dtype；MEM 视觉路径也在相同位置转换激活。

使用用户配置进行 meta-device 检查：OpenPI 档位下视觉塔有 411,468,912 个 BF16 参数、973,440 个 FP32 参数，视觉投影的 2,361,344 个参数全部为 BF16。原 LeRobot 档位的这两部分全部为 FP32。这证明实际 dtype 已改变，不代表已经测得相应的速度提升。

`lerobot` / `openpi` 中保留 FP32 的 AdaRMSNorm 线性映射与动作/时间投影维持原有规则。`checkpoint` 则将这些参数也转换到配置的 dtype，并在图像、状态、动作和时间投影边界匹配输入类型。归一化、softmax 等内部数值计算和 Euler/RTC 采样累计仍保留必要的 FP32；后处理接收的动作始终为 FP32。因此“全 BF16”指参数统一，不表示每个中间张量或 CUDA 累加器都使用 BF16。

BF16 转 FP32 无法恢复权重原有的细节，但 FP32 仍会影响后续激活计算和误差累积。另外，BF16 配置下保存的权重可能本来就包含官方保留的 FP32 模块，不能凭 `config.dtype` 推断文件内每个张量的精度。全 BF16 模式需要独立比较推理效果和延迟。

补齐了上游已有的 `text_tokenizer_name` 配置，支持用户 checkpoint 中的本地 tokenizer 路径。

服务器新增 `pi05_inference` 参数组，参数会在创建/加载模型前覆盖 checkpoint 的运行时配置；不改磁盘上的 checkpoint。参数参与模型缓存 key，切换精度/编译选项后会重新加载，避免复用旧运行配置。

2026-10-20 验证：160 项相关测试通过，包含统一 BF16/FP32 参数、BF16/FP32 权重文件交叉加载、普通采样、guided RTC 编译图复用、历史图像/状态前向与反向，以及部署缓存、DAgger/RECAP 和 trained RTC 回归。CUDA 验证使用本机 RTX 4060；新增全 BF16 预热测试保留双路 224×224 图像、200 个 token、50 步动作和重连流程，但缩小模型宽度/层数。它验证类型衔接和编译执行，不证明完整 checkpoint 在 A100 上更快或实机任务效果不变。

<a id="alignment-a100-上如何启用"></a>

### A100 上如何启用

服务端现在提供三个显式选项；保留原有 host、port 和 RTC 参数，在启动命令末尾追加相应参数：

| `pi05_inference.profile` | 加载精度 | 默认编译行为 |
| --- | --- | --- |
| `checkpoint` | 按保存的 `dtype` 统一所有模型浮点参数：全 BF16 或全 FP32 | 沿用 checkpoint |
| `lerobot` | 强制 BF16；视觉塔和视觉投影参数保持 FP32，CUDA 单帧推理使用 BF16 autocast | 关闭，可显式开启 |
| `openpi` | 强制 BF16；视觉嵌入和指定 Gemma 归一化等保持 FP32 | 开启 `max-autotune` |

`lerobot` 是显式的 **LeRobot BF16 对照项**，不依赖 checkpoint 原先是 FP32 还是 BF16，也不继承其中的 OpenPI 精度设置。三个档位均支持独立覆盖 `compile_model` / `compile_mode`；`checkpoint` 不再与 BF16 下的 `lerobot` 等效。

```bash
# 统一采用 checkpoint 的 dtype，不编译。
--pi05_inference.profile=checkpoint --pi05_inference.compile_model=false

# 统一采用 checkpoint 的 dtype，显式指定与官方档位相同的编译模式。
--pi05_inference.profile=checkpoint --pi05_inference.compile_model=true --pi05_inference.compile_mode=max-autotune

# LeRobot BF16，不编译。
--pi05_inference.profile=lerobot --pi05_inference.compile_model=false

# LeRobot BF16，开启编译。
--pi05_inference.profile=lerobot --pi05_inference.compile_model=true

# OpenPI BF16，不编译。
--pi05_inference.profile=openpi --pi05_inference.compile_model=false

# OpenPI BF16，开启编译。
--pi05_inference.profile=openpi --pi05_inference.compile_model=true
```

保持默认编译模式时，两组开启编译的实验都会使用 `max-autotune` 和 `high` FP32 matmul；优先用这一对比较视觉精度划分。每组重新启动服务，使用相同 checkpoint、相机、观测与 RTC 设置，并剔除预热。

只写下面一个选项仍可启用 OpenPI 组合：

```bash
--pi05_inference.profile=openpi
```

这一个选项等价于运行时设置：

```text
dtype=bfloat16
precision_profile=openpi
compile_model=true
compile_mode=max-autotune
float32_matmul_precision=high
```

`policy_server_deployment`、继承它的 `policy_server_dagger`/`policy_server_recap` 使用相同参数。默认仍为 `profile=checkpoint`，统一参数 dtype 并继承保存的编译设置；默认选项不影响其他策略类型，非 PI05 策略不接受显式的 PI05 编译或官方 profile 覆盖参数。离线分析脚本的 `--precision-profile checkpoint` 选择同一参数精度路径。

编译模式可独立覆盖，例如：

```bash
--pi05_inference.profile=openpi \
--pi05_inference.compile_mode=reduce-overhead
```

若先单测 OpenPI 精度而暂不开编译：

```bash
--pi05_inference.profile=openpi \
--pi05_inference.compile_model=false
```

若显式选择 LeRobot BF16 精度划分并开启编译：

```bash
--pi05_inference.profile=lerobot \
--pi05_inference.compile_model=true
```

无编译时，OpenPI 会设置 `high`，LeRobot 沿用进程当前 FP32 matmul 设置；因此这两组的默认结果不是仅精度划分一个变量的对照。该设置是进程级的，不要在同一进程切换档位来测量它的默认值。下面离线实验用 `--matmul-precision high` 固定这个变量。

训练/普通策略入口仍可以直接设置 `policy.dtype`、`policy.precision_profile`、`policy.compile_model` 等模型配置；本次部署选项不改变已有训练默认值。

<a id="alignment-预热与-rtc"></a>

### 预热与 RTC

无论 eager 还是编译模型，服务器都在**正式推理工作线程**完成预热，握手等待预热成功后才返回。默认 `warmup_runs=3`，普通无前缀与代表性 RTC 前缀各三次；覆盖原始观测转换、预处理、模型、后处理及 CPU 输出。形状来自已加载 checkpoint 和客户端观测特征；trained RTC 使用已协商的固定 delay，guided 使用执行窗口内的代表 delay。

服务器预热使用合成传感器数据，不填充正式动作缓存，结束或失败时清理策略、processors 和调试跟踪，并恢复 RNG。随后 Pi05 客户端默认使用真实相机/状态、任务指令和已协商的图像传输方式，进行一次普通、一次 RTC 往返预热，再做三次 RTC 往返测量。只有后三次更新延迟估计；最后一次 RTT 通过完成消息反馈，确认临时状态清理完毕后，客户端从 `STARTING` 进入 `READY`。

校准结果由独立协议对象包裹，虽包含正常大小的动作数据以测量返回/反序列化成本，但不进入动作队列，也不写入 DAgger/RECAP 采集。RTT 起点在传感器读取后、图像编码/序列化前，终点在返回解码后；客户端补充预算还包含该次传感器读取时间。它是启动估计，不包含自主控制时的全部 CPU 竞争或邮箱等待，后续实际请求继续更新统计。

guided 的 P90 和 1 步 margin 保留，另加与客户端同样的快升慢降保护：真实慢样本立即抬高预算，下降按 0.2 系数平滑。服务器保护值还限制在当前 RTT 窗口最大值以内，旧尖峰退出窗口后不再持续抬高预算。普通 rollout reset 清动作/请求历史，保留仍有效的性能统计；默认连续 300 秒未更新则过期。重连或重新加载配置会清空旧统计。trained 的固定 delay 和迟到拒收规则不变。

普通无前缀采样仍整段编译；guided RTC 有前缀时，仅编译接收固定形状张量的模型 `denoise_step`，前缀构造、Python 时间/延迟控制和 VJP 留在编译区域之外。前缀长度和 delay 的变化不再进入去噪器的编译守卫，但相机/文本等实际张量形状变化仍可能产生新图。用 `TORCH_LOGS=recompiles,graph_breaks` 检查真实运行；必要时使用 `--pi05_inference.compile_model=false` 做对照。保留现有 KV clone，因为当前 Transformers cache 会更新，直接删除会改变去噪语义；保留 `no_grad` / 局部 `enable_grad`，不使用会阻断 guided RTC 的全局 `inference_mode`。

服务器 `--pi05_inference.warmup_runs=0` 关闭合成预热；客户端 `--startup_calibration_runs=0` 关闭真实往返预热/校准。两项都关闭时，首次实际请求承担冷启动成本。服务器 `--pi05_inference.warmup_timeout_s=600` 限制线程预热等待，客户端 `--startup_calibration_timeout_s=600` 限制每次校准等待；两端 `--latency_history_ttl_s=300` 控制各自统计的有效期。失败或超时阻止启动，不交付动作；单次已提交的 GPU 工作不能被 Python 强行取消。

部署协议已升级到 **5**，两端需一起更新并重启。启动日志区分 `PI05 warmup`、`RTC calibration warmup`、`RTC calibration measure` 和 `RTC calibration ready`。这些改动转移冷启动成本、改善初始预算，不代表降低了稳态模型 FLOPs；A100 实际收益仍应按以下四组对照测量。

<a id="alignment-2026-10-16-代码复查"></a>

### 2026-10-16 代码复查

本次复查定位并修复了以下问题：

- **滑动窗口之外的保护拖尾**：10 个 400 ms 样本之后出现一次 20 s 停顿，再收到 10 个 400 ms 样本，旧实现仍估计约 2.50 s；现在旧尖峰退出窗口后回到 400 ms。窗口内真实尖峰仍立即生效。
- **重连的接收竞争**：已有后台接收线程可能取走启动校准响应。校准现在独占接收通道，等待旧轮询完成后才重新握手；等待期间不持有 rollout 生命周期锁，停止仍可取消启动。
- **预热冗余分配**：提供完整预处理回调时，不再先创建一组马上被覆盖的 GPU 合成输入，也不再依赖未使用的合成 state schema。
- **加载失败被吞掉**：原 PI05 加载器可能在文件错误或权重不匹配时返回未正确加载的模型，且忽略具名的 revision/token/local_files_only 等参数。现在正确传递参数，加载失败直接报错。诊断脚本复用这条严格加载路径，删除重复的 key 修复/重映射实现；显式 `strict=False` 的部分加载语义保留。
- **设备覆盖过晚**：默认 checkpoint 档位也在模型构造前应用部署设备，避免先分配到训练配置保存的设备再搬运。

服务器合成预热用于正式线程的算子/编译与处理器初始化，客户端真实往返预热/测量覆盖实际输入和传输，两阶段仍分别保留。KV 缓存复制和 guided RTC 的局部梯度路径也保留：它们承担数据所有权与算法语义，不能仅按重复调用删除。

<a id="alignment-2026-10-16-guided-rtc-编译回退修复"></a>

### 2026-10-16 guided RTC 编译回退修复

本节记录当天较早的修复阶段。后续已补齐前缀编译，并将默认轻量引导改为完整采样编译；当前实现与重连验证限制见 [PI05 部署开销复查](#performance-21-bf16--openpi--guided-rtc-的部署开销复查)。

A100 日志显示普通预热第三次为 58.9 ms，但首次 RTC 为 307911.6 ms，后两次仍为 4718.4 / 4495.0 ms。真实观测 RTC 校准为 6511.4 / 4680.5 / 4598.4 ms；这不是只有第一次编译慢。日志还明确报告 `RTCProcessor.denoise_step` 的时间值守卫触发 `recompile_limit (8)`。PyTorch 达到该上限后会对相应帧回退 eager，见 [torch.compile 官方说明](https://docs.pytorch.org/docs/2.11/generated/torch.compile.html)。

根因是把原本针对普通推理的整段采样编译扩展到了含动态 Python 控制和局部 autograd 的 guided RTC。小模型 CPU 对照复现了时间标量守卫及 8 次上限，累计编译图从普通路径的 1 个增加到首个 RTC 后的 14 个，改变前缀后增加到 16 个；同时出现 `requires_grad_` / `autograd.grad` 图中断。

修复内容：

- PI05 在公开采样入口选择编译边界：普通/训练式路径维持原有整段编译；有前缀的 guided 路径使用 eager 采样循环和单独编译的模型去噪器。视觉/语言前缀预填充在该 guided 路径仍为 eager；这是避开不稳定图的实现取舍，不承诺 RTC 达到普通推理的 59 ms。
- 此阶段部署默认轻量引导仍使用原始 identity-VJP 校正、前缀权重和引导强度，只给模型速度预测包上 `no_grad`，避免在不使用速度 Jacobian 时记录模型参数梯度图。完整 VJP 当时作为可选扩展保留；2026-10-16 后续按部署需求移除了该实现及开关。当前编译覆盖、引导路径和验证限制以 [PI05 部署开销复查](#performance-21-bf16--openpi--guided-rtc-的部署开销复查)为准。
- 每轮合成预热开始前打印路径、轮次、前缀长度和 delay；握手等待期间每 30 秒报告等待时间。日志仅表示仍在等待，不假定编译器已完成多少。

2026-10-16 编译修复需要同步至服务端的运行文件为 `policies/pi05/modeling_pi05.py`、`async_inference/server/policy_server_deployment.py`、`async_inference/server/pi05_inference.py`（均位于 `src/lerobot/` 下）；2026-10-20 参数精度更新还需要文首列出的配置文件。在此前协议 5 两端代码已一致的前提下，该编译修复不修改客户端协议。更新后重新启动服务端并重新连接客户端，清除旧编译对象和旧的 6.6 s 校准预算。尚未更新时，可用 `--pi05_inference.profile=openpi --pi05_inference.compile_model=false` 保留 BF16 并关闭编译作对照；延长超时不能修复稳态 RTC 开销。

<a id="alignment-后续-a100-cuda-非法内存访问尚未确定首个失败算子"></a>

#### 后续 A100 CUDA 非法内存访问：尚未确定首个失败算子

15:11 的后续日志显示，RTC 预热调用单独编译的去噪器时出现 `CUDA error: an illegal memory access was encountered`。Dynamo 的 RNG 恢复和外层 `fork_rng` 的退出均报错。CUDA 异步错误可能在后续 API 才被报告，因此这些恢复位置不足以证明随机数状态是根因。**前面的重编译修复不等于已经解决这次 A100 内核崩溃。**

用户随后反馈重新运行部署后错误消失。目前记录为一次未稳定复现的 CUDA 异常，保留能正常运行的配置，继续核对 RTC 稳态耗时；不据此认定根因已消除，也不强制改变编译模式。

如果再次出现非法地址访问，先完整退出并重启服务端进程，不能在受影响的进程内继续尝试模型推理。恢复运行可保留 OpenPI BF16 并关闭编译；要定位编译问题，在新进程中先比较 `compile_mode=default`，再比较 `max-autotune-no-cudagraphs`。后者保留自动调优、关闭推理图回放；这些是区分原因的实验，不是已证实有效的修复。定位时可在启动前设置 `CUDA_LAUNCH_BLOCKING=1`，正式测速需移除这个调试设置。依据：[CUDA 错误状态](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__TYPES.html)、[PyTorch 异步执行](https://docs.pytorch.org/docs/2.11/notes/cuda.html#asynchronous-execution)。

本地增加了两类覆盖：使用后台工作线程、模型内部随机噪声、双 224px 图像、200 个文本 token、50 个动作的实际预热流程；以及在临时实验中保留 2048/1024 宽度、缩减到一层并强制启用 Triton GEMM 候选。两类对照暂未复现非法访问。RTX 4060 默认由于 SM 数量不足会跳过部分 GEMM 模板自动调优，测试环境不能等同于 A100；强制启用候选也不能模拟 A100 的硬件资源与内核选择。

多模式测试在同一进程切换工作线程时，还遇到 PyTorch 2.11 CUDAGraph Trees 的线程局部状态断言。这与用户此次非法访问堆栈不同，不能混为同一根因。模式对照按独立服务进程运行；后续若同进程重连触发该线程状态断言，应单独排查或对照关闭 CUDA Graph。

`pi05_inference.py` 现在在预热开始时记录 PyTorch/CUDA/Triton 版本、GPU 型号、计算能力和 SM 数量，并在 RNG 清理之前记录原始异常及所在预热阶段。该改动改善诊断信息，不改变模型算法或编译模式。

本轮预热配置/异常日志测试 11 项通过；三个独立进程中的 CUDA 后台预热回归（`default`、`max-autotune`、`max-autotune-no-cudagraphs`）均通过，包含 RNG 恢复、随机采样推进和有限输出检查。首个异常日志在模拟 RNG 恢复再次失败时仍可保留。

<a id="alignment-离线比较"></a>

### 离线比较

在 A100 上使用服务端相同的环境，下面的 checkpoint 应是实际微调部署目录：

```bash
PI05_CHECKPOINT='/实际部署的checkpoint/pretrained_model'

# 四组统一 high，只改变视觉精度划分与是否编译。
# LeRobot BF16，无编译。
uv run --no-sync python -m lerobot.scripts.lerobot_profile_pi05 "$PI05_CHECKPOINT" \
  --dtype bfloat16 --precision-profile lerobot --compile-mode eager \
  --matmul-precision high \
  --warmup 10 --runs 50 --output /tmp/pi05_lerobot.json

# LeRobot BF16，编译。
TORCH_LOGS=recompiles,graph_breaks uv run --no-sync python -m lerobot.scripts.lerobot_profile_pi05 \
  "$PI05_CHECKPOINT" --dtype bfloat16 --precision-profile lerobot --compile-mode max-autotune \
  --matmul-precision high \
  --warmup 10 --runs 50 --output /tmp/pi05_lerobot_compile.json

# OpenPI BF16，无编译。
uv run --no-sync python -m lerobot.scripts.lerobot_profile_pi05 "$PI05_CHECKPOINT" \
  --dtype bfloat16 --precision-profile openpi --compile-mode eager \
  --matmul-precision high \
  --warmup 10 --runs 50 --output /tmp/pi05_openpi_eager.json

# OpenPI BF16，编译。
TORCH_LOGS=recompiles,graph_breaks uv run --no-sync python -m lerobot.scripts.lerobot_profile_pi05 \
  "$PI05_CHECKPOINT" --dtype bfloat16 --precision-profile openpi --compile-mode max-autotune \
  --matmul-precision high \
  --warmup 10 --runs 50 --output /tmp/pi05_openpi_compile.json
```

Conda 环境无 uv 时，在原服务端环境用 `python` 替换 `uv run --no-sync python`。按顺序运行四个实验，不要同时争抢 GPU。若还要测原来的 `highest` 设置，单独将第一组的 `--matmul-precision high` 改为 `highest`。查看报告的 `effective_policy`、实际参数 dtype、P50/P95、`fixed_input_actions` 和源码路径；可用相同固定输入的动作输出比较数值差异，脚本本身不自动计算跨报告的误差。合成输入比较计算成本；真实精度变化仍需用已有观测/任务验证。

<a id="alignment-本地验证结果与边界"></a>

### 本地验证结果与边界

- 2026-10-16 guided RTC 编译修复后：部署、权重加载及 padding loss 回归 **449 项通过**；精度与编译回归另 **14 项通过**，包含 RTX 4060 上普通采样、轻量 guided RTC、完整 VJP 的 CUDA/Inductor `max-autotune`。10 个去噪时间值和 7 次请求的前缀/延迟切换总共保持两个 Dynamo 图，固定噪声输出与 eager 在测试容差内一致；轻量校正的 4 种 schedule 与原实现逐值一致。此前的 CUDA 编译验证仅覆盖普通无前缀路径，不能证明 guided RTC 已兼容。
- 2026-10-16 代码复查修复后：完整异步部署套件及 PI05 权重加载、精度、记忆、训练时 RTC 回归 **462 项通过**；包含真实 gRPC、后台接收线程重连，以及缩小模型的 CUDA/Inductor 编译。8 个本轮修改的 Python 文件通过 Ruff 检查与格式检查。新回归在修复前复现了加载失败被吞掉、具名参数丢失、保护拖尾、重连竞争、重复预热输入依赖和设备覆盖遗漏。
- 部署与相关策略回归：439 项通过。覆盖异步请求、模型复用、RTC、DAgger/RECAP、视觉记忆和本次新增配置逻辑。
- 上一轮精度/预热定向测试：17 项通过，包含 CPU BF16 前向/反向、参数类型稳定性、完整缩小版采样器的 Dynamo 图捕获，以及 RTX 4060 上 `max-autotune` / Inductor 编译后重复采样与 eager 输出一致性。这组与前一组存在重叠，不应直接相加。
- 本轮新增显式 LeRobot BF16 选项和删除原始图像重复复制后：部署/配置 30 项、图像/观测处理 33 项通过；1 项 CUDA 图像测试因沙箱内不可见 GPU 跳过。覆盖两档位的配置覆盖、编译选项优先级、切换档位后的缓存失效与 checkpoint 不被改写；四组 CLI 参数也已验证。
- 完整预热/校准改动的部署套件：411 项通过。随后补充真实 gRPC（guided/trained、图像协商一致性）与缩小模型 CUDA 编译验证，46 项通过；最后增加停止与启动并发的回归后，启动/服务端/客户端/RECAP 定向套件 88 项通过。各次测试存在重叠，不能将数量直接相加。覆盖预热失败/超时、同线程执行、校准不下发动作、重连清统计、复位保留统计、旧消息拒绝及 TTL 过期。
- 全尺寸的原有编译测试在加载默认 FP32 模型时因 RTX 4060 的 8 GB 显存不足而退出，尚未进入编译；没有修改该测试来绕过限制。
- 服务端嵌套 CLI 参数、旧 checkpoint 默认值、运行时覆盖优先级、严格加载诊断脚本与代码格式检查已验证。

初次排查时沙箱内无法访问 CUDA；后续在沙箱外确认本机为 RTX 4060 并完成缩小模型的 GPU 测试。尚未连接用户的 A100，也没有完整微调 checkpoint。**A100 上完整模型的延迟、编译稳定性和真实任务效果仍需运行上述对照测试确认。**

日志中持续升高的延迟、预处理、冷启动和 RTC 预算的进一步分析见 [延迟排查第 8 节](#latency-8-2026-10-16bf16-选项之外日志揭示的优化顺序)。

</details>

<a id="performance"></a>

## 2026-10-15 / 16：传输、guided 开销与优化实验

<details>
<summary>展开2026-10-15 / 16：传输、guided 开销与优化实验</summary>

本页集中保存原 Deployment README 中的云端延迟试验、优化候选与 2026-10-15/16 的本地验证记录。日期、设备、缩小模型和未验证边界均保留；没有 A100 实测收益的建议仍是待验证方向。本次文档整理没有重跑这些实验。

更早的日志分析见 [2026-10-15 延迟排查](#latency)，固定官方版本与精度修订见 [官方对齐记录](#alignment)，崩溃复现见 [部署排错](../deployment.md#problems)。

<a id="performance-14-云端延迟抖动的试验设置"></a>

<a id="performance-云端延迟抖动的试验设置"></a>

### 云端延迟抖动的试验设置

保持 `actions_per_chunk=50`、`fps=30` 及原有 `rtc.execution_horizon`，先比较本次调度和延迟统计改动。新版本默认立即允许下一次采集、使用 P90 + 1 步的 guided 估计；请求时序按需通过 `--log_rtc_timing=true` 开启。合格结果仍在收到时合并，不等待某个固定接管步；没有为掩盖抖动扩大 chunk 或延长旧轨迹执行。

按现有启动命令追加或显式核对：

```bash
# guided 服务器
--rtc_delay_buffer_size=10 --rtc_delay_quantile=0.9 --rtc_delay_margin_steps=1

# guided 客户端
--adaptive_rtt_trigger=true --log_rtc_timing=true

# trained 客户端（保持已经验证过的 trained.delay_steps 预算）
--trained.replan_on_result=true --log_rtc_timing=true
```

需要试验 guided 迟到接纳时，再配置独立的逐特征容差。下面是**Piper 小容差起点示例**，不是通用安全阈值；应按动作尺度、速度和实际衔接误差核对。键名必须与客户端启动时打印的 `RTC diagnostic action order` 一致：

```bash
--guided_late_action_tolerances='{"joint_1.pos":0.02,"joint_2.pos":0.02,"joint_3.pos":0.02,"joint_4.pos":0.02,"joint_5.pos":0.02,"joint_6.pos":0.02,"gripper.pos":0.001}'
```

对照时同时比较服务器耗时、完整请求 RTT 的 P50/P90/P99、迟到块接纳/拒收、`RTC STARVATION` 时长，以及相同任务的成功率和回退。新日志用于确定优化下一步应放在模型推理、排队还是传输。这里的修改改善重规划调度与抖动处理，并未降低 π0.5 本身的计算成本；单请求模式的新观测闭环速度仍受实际端到端延迟限制。trained 的固定预算不足仍会拒收，不能用 guided 容差绕过。

<a id="performance-图像传输基准2026-10-15"></a>

### 图像传输基准（2026-10-15）

2026-10-15 原有 float32 模式的本地测量：构造两路 640×480 RGB 请求，2 次预热后测量 10 次，CPU 使用 16 个 PyTorch 线程。下表是测试数据，不是实际云端链路的 RTT，也不代表新增 uint8 模式：

| 图像来源 | 原完整请求 | 新完整请求 | 减少 | 客户端处理/序列化中位数 | 解码及观测准备中位数 |
| --- | --- | --- | --- | --- | --- |
| 仓库相机示例图调整到 640×480 | 1,843,809 B | 508,972 B | 72.4% | 8.9 ms | 3.2 ms |
| 随机噪声图 | 1,843,809 B | 738,482 B | 60.0% | 12.4 ms | 3.4 ms |

float32 回归直接调用生产代码 `PI05Policy._preprocess_images()`，检查原有 CPU 视觉输入逐位一致，并保留 CUDA 绝对误差 `2e-6` 的可选测试。uint8 回归使用 OpenPI 实现生成的像素校验值，覆盖横/竖图、奇数边长、已是目标尺寸、224/384 和非方形模型尺寸；两种模式均覆盖 guided/trained 请求及实际 gRPC 启动校准。实际 A100 云端 RTT 和机械臂任务效果仍需部署后比较。

<a id="performance-17-π05-推理加速与延迟稳定后续优化建议"></a>

<a id="performance-π05-推理加速与延迟稳定后续优化建议"></a>

### π0.5 推理加速与延迟稳定：后续优化建议

以下是后续优化的验证方向，尚未在 A100 上测量收益。Pi05 配置已有 `compile_model`（默认 `false`）和 `compile_mode`（默认 `max-autotune`）；普通采样和默认轻量 guided RTC 整段编译，训练 `forward` 仍可编译。现在已增加部署专用的 `--pi05_inference.profile=openpi`、编译覆盖参数和连接阶段预热，详见[LeRobot / OpenPI BF16 与编译部署选项](../development/inference.md#pi05-18-lerobot--openpi-bf16-与编译部署选项)；服务器参数不是裸的 `--compile_model=true`。

`torch.compile` 可以减少 Python 调度和算子开销，但首次编译、输入变化触发的重编译可能造成延迟尖峰。2026-10-16 较早版本的 A100 日志中，guided RTC 的 Python 时间值变化曾触发 8 次重编译上限，预热后每次 RTC 仍耗时约 4.5 秒。当前默认轻量路径先在编译区外准备固定形状的动作前缀及延迟权重，再编译完整采样循环；时间序列在图内展开，不把逐步变化的 Python 时间作为编译函数入参。参考和调试路径保留独立编译的前缀预填充与去噪器。普通与有前缀路径仍分别预热。用相同观测序列检查 `TORCH_LOGS=recompiles,graph_breaks`，不要通过提高重编译上限或延长超时处理稳态延迟。PyTorch 对 [编译守卫与回退](https://docs.pytorch.org/docs/2.11/generated/torch.compile.html)有明确说明。

建议按以下顺序验证：

| 优先方向 | 对当前项目的具体做法 | 需要验证的边界 |
| --- | --- | --- |
| 编译与启动前预热 | 对比 eager、`reduce-overhead`、`max-autotune`；预热真实图像/文本形状、无前缀及有前缀路径，完成后才允许 rollout | 预热结果不发给机械臂、不写入正式动作缓存；报告首次耗时与稳态 P50/P95/P99、最大值、重编译次数 |
| 稳定输入形状 | 固定 batch=1、相机数量、模型原生图像尺寸、文本 padding 与张量布局；RTC 前缀使用固定容量缓冲及有效 mask | 当前 delay 数值仍随观测/执行进度变化，不为减少编译把条件延迟或执行区间拉长 |
| A100 数值精度 | 检查实际 checkpoint dtype；本仓库默认是 float32，支持 bfloat16，可评估 BF16/TF32 | 精度变化需要比较动作误差和任务效果；不能仅凭默认配置判断当前服务器是否已使用 BF16 |
| Attention 内核 | 当前 Pi05 有显式 eager attention 调用，可评估 SDPA 等融合实现 | 不是简单改一个配置就生效；需核对 mask、AdaRMS、缓存，以及 guided RTC 所需梯度 |
| 减少系统干扰 | 推理 GPU 避免同时训练/跑其他模型；检查 CPU 线程竞争、GPU 时钟/温度/功率限制，关闭高频 debug/可视化 | 用 [NVIDIA-SMI](https://docs.nvidia.com/deploy/nvidia-smi/index.html)记录事件和资源数据，确认尖峰来源，不能假设所有云端波动都来自模型 |
| 最后评估减少采样步数 | 保持 50 步预测长度，单独实验降低 `num_inference_steps` | 采样步数与预测/执行长度不同；会影响动作质量，需要任务回归，不直接作为默认改动 |

`reduce-overhead` 会尝试使用 CUDA Graphs 降低 Python/内核调度开销，适合小 batch，但要求计算路径兼容；`max-autotune` 会进行算子选择并在支持时使用 CUDA Graphs，首次编译成本更高。二者需在实际模型上比较，不能把模式名当作性能保证。参见 [PyTorch compile 参数](https://docs.pytorch.org/docs/stable/generated/torch.compile)与[性能调优指南](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)。轻量参考路径仍使用 autograd 求 identity 校正，不能把整条共享推理路径直接套上 `torch.inference_mode()`；默认轻量引导的等价优化见[BF16 / OpenPI / guided RTC 的部署开销复查](#performance-21-bf16--openpi--guided-rtc-的部署开销复查)。

基准同时记录客户端完整 RTT 和服务端处理耗时；分析 GPU 子阶段时使用 CUDA Event 或明确的同步边界，普通 CPU 计时可能只统计到 kernel 提交。现有服务端处理时间包含后处理与输出交付前的 CPU 拷贝，不能把其中的 `predict_ms` 直接等同于纯 GPU 耗时。参见 [CUDA 异步执行与计时](https://docs.pytorch.org/docs/2.7/notes/cuda.html#asynchronous-execution)。这些优化以缩短一次计算、尽早使用新观测为目标，保持长预测、短执行的调度原则。

<a id="performance-21-bf16--openpi--guided-rtc-的部署开销复查"></a>

<a id="performance-bf16--openpi--guided-rtc-的部署开销复查"></a>

### BF16 / OpenPI / guided RTC 的部署开销复查

`PI05 warmup ... ms` 从预处理前计时到预测、后处理及 CUDA 完成同步之后。`RTC PHASE` 位于外层，warmup 的开始/结束 INFO 打印也不在这段计时内。因此关日志通常不会让这个数值明显下降。首次 ordinary / RTC 的几十秒或几秒可能包含编译和自动调优；后续约百毫秒主要是模型和数据处理，不能把首轮与稳态平均比较。

2026-10-16 的优化范围集中在本地 deployment / guided RTC 扩展引入的开销。已撤回上一轮对 `flow_matching.py` 的时间张量生成修改，以及 `processor_pi05.py` 的状态复制修改；两者恢复到该轮优化前的版本，保留此前的其他功能改动。

当前保留的优化不改变去噪步数、精度及所选引导公式：

| 项目 | 当前处理 | 影响范围 |
| --- | --- | --- |
| guided 完整采样编译 | 默认轻量路径将 `_prefill_prefix`、全部去噪步及引导修正放进同一编译入口；参考、调试路径分别编译前缀和去噪器 | 补齐前缀覆盖，并减少每个去噪步往返 Python 的调度及小算子启动开销；每个动作块仍处理当前观测 |
| 轻量 RTC 的 identity VJP | 直接计算修正量，省掉每个去噪步的 autograd 遍历；保留输入梯度 dtype 的舍入语义 | 有前缀的轻量 guided 路径，包括 RTC warmup |
| 前缀权重和引导系数 | 复用不变的 mask 和标量系数；mask 缓存只有一个条目，系数最多 128 个 CPU 标量。前缀动作、噪声和模型输出不缓存 | 避免每步重复构造和传输常量 |
| 本地轻量引导中的前缀补齐 | 默认编译路径每个请求在目标设备补齐一次，并把 delay / horizon 转换成固定形状权重张量 | 省掉去噪循环内重复补齐；延迟数值和有效前缀长度变化不再成为完整采样图的 Python 编译守卫 |
| 最短请求耗时 | deployment / DAgger / RECAP 的 `inference_latency` 默认改为 0；显式正值仍可模拟延迟 | 取消继承自旧服务端的约 33 ms 人为下限；原本超过下限的请求不受影响 |

编译直接跟随已有 `compile_model` / `compile_mode`，不增加独立参数。`--pi05_inference.profile=openpi` 默认开启编译；显式设置 `--pi05_inference.compile_model=false` 则整条推理路径使用 eager。普通无动作前缀、trained 及默认轻量 guided 路径都编译整个采样函数。默认 guided 在图外准备动作前缀和权重，保留原生 CPU 标量系数的精度与 BF16 舍入语义；图内覆盖图像/语言预填充、去噪器、引导修正及 Euler 更新。参考、调试路径继续使用独立编译的前缀和去噪器。前缀编译复用的是计算图，不是上一观测的 KV 数据；每个动作块重新计算当前图像、文本及状态对应的前缀。首次 RTC warmup 会包含完整 guided 图的编译/调优成本，可能更慢，稳态延迟需单独比较。

服务端开关 `--rtc_fast_guidance=true` 默认开启，`false` 可切回之前的轻量参考实现作对照。这里的等价只针对既有轻量路径，不表示与 RTC 论文的完整 VJP 等价，也不是官方推荐模式的名称。两种实现都不对去噪器求导；本地完整 VJP 实现和参数已删除。普通无前缀和 trained 路径不会使用轻量引导修正。原有 PI05 warmup 的轮次、开始及耗时日志保留。

完整 VJP 不是为加速设计的。它计算去噪器对当前噪声动作的导数，用于前缀约束的引导修正，每个去噪步因此增加反向计算及中间激活开销。[RTC 作者参考实现](https://github.com/Physical-Intelligence/real-time-chunking-kinetix/blob/main/src/model.py)仍使用 `jax.vjp`；没有证据说明作者因“对推理无用”而舍弃它。当前 [LeRobot RTC](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/rtc/modeling_rtc.py) 在计算速度后才启用输入梯度，从代码求导可知这条路径未包含去噪器 Jacobian；[OpenPI 主线 PyTorch 采样器](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models_pytorch/pi0_pytorch.py)未包含这套 guided RTC。此次删除是用户选择精简部署算法，不代表论文方法无效。若原先已使用默认关闭配置，删除这段未执行代码本身不会进一步缩短推理耗时。

同步到服务端时，本次完整 guided 编译涉及 `src/lerobot/policies/pi05/modeling_pi05.py` 与 `src/lerobot/async_inference/server/rtc_guidance.py`。若尚未同步上一轮回退，还需同步恢复后的 `src/lerobot/policies/common/flow_matching.py` 和 `src/lerobot/policies/pi05/processor_pi05.py`，然后重启服务端。

之前报告的 **2.22 ms → 0.65 ms** 来自简单速度函数的 RTC 辅助计算测试，并包含现已撤回的时间张量修改，不作为当前版本的测速结果。它也没有测量完整 PI05、A100、网络或机械臂。当前版本的真实收益应以相同权重、输入、采样步数及编译模式下的稳态 P50/P95 为准。

本轮 **139 项 CPU 回归、40 项 CUDA 数值/编译检查通过**，Ruff 检查通过。CUDA 验证使用本机 RTX 4060 与缩小版 BF16/OpenPI PI05：普通推理、默认轻量引导和参考引导与 eager 输出对照；变更图像、文本、padding、delay 及动作前缀长度后，默认轻量路径复用普通和 guided 两个完整图，参考路径仍复用普通采样、独立前缀和去噪器三个图；KV cache 不被去噪污染。

稳态编译范围对照使用宽度 32、单层的小模型，输入为双 224px 相机、200 tokens、50 步动作及 10 步去噪，保持 BF16/OpenPI、`max-autotune`、相同权重/噪声/轻量引导；每组 9 次预热、90 次测量，包含输入处理和结果复制到 CPU。原分段范围的 P50/P95 为 **2.46/3.26 ms**；完整采样图为 **1.46/1.89 ms**，切回完整图复测为 **1.54/1.88 ms**。这说明缩小模型上的调度开销减少；不是完整 PI05 或 A100 测速，不能把该比例套用于用户百毫秒级的推理。

**重连稳定性检查尚未全部通过。** 两个独立工作线程依次复用同一模型时，`default`、`max-autotune-no-cudagraphs` 的单次检查通过；`max-autotune` 单次可以通过，但重复对照出现线程退出时的 weakref/锁异常、段错误或退出超时。缩回分段编译范围也复现段错误，完整采样范围也有异常；不能据此确定用户此前的 CUDA 非法访问与它同源，也不能宣称本次优化修复了重连问题。离线复现脚本及原始日志保存在本地 `logs/pi05_compile_alignment_2026-10-16/`（该目录被 Git 忽略）；当前结果不足以确认 `max-autotune` 跨工作线程复用的部署稳定性。[重连时的段错误与 CUDA 非法内存访问](../deployment.md#problems-19-重连时的段错误与-cuda-非法内存访问)已有关闭 CUDA Graphs 的对照参数，本次没有静默更改默认编译模式。

已核对 [OpenPI 的 PyTorch 采样实现](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models_pytorch/pi0_pytorch.py)和 [LeRobot 的 PI05 实现](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/pi05/modeling_pi05.py)：两者都在完整 `sample_actions` 入口调用 `torch.compile`，覆盖前缀及去噪循环；这不代表其任意运行配置都没有 graph break。当前默认轻量 guided 对齐这一编译范围，并验证本地常见输入变化不会重编译。`openpi` 档位的 `max-autotune`、FP32 matmul `high` 已对齐，无需新增开关。注意力后端 `eager` 与 PyTorch 是否编译是不同概念；两家默认 Gemma attention 仍使用 eager 实现，不因开启编译而改成 FlashAttention。LeRobot 主线同样保留每步 KV cache 复制，本地 Transformers 的 Gemma attention 在传入 cache 时会调用 `update`，直接删掉 clone 会污染下一步前缀。

减少 `warmup_runs` 只减少连接阶段的预热次数，不会让每次模型调用更快；设为 0 还会把首次编译带到校准或正式请求中。减少 `num_inference_steps`、图像分辨率或文本长度会改变推理行为，需要任务效果验证，本次没有修改。`torch.compile` 模式的首次成本与稳态延迟应分别比较，见 [PyTorch 编译参数](https://docs.pytorch.org/docs/2.14/generated/torch.compile.html)。

离线脚本原来只测 ordinary，现在支持与 deployment 相同的 guided 处理器。请在服务端环境运行，checkpoint、编译模式、prefix、delay、horizon 和引导参数应匹配实际配置；下面的 20/10/20 是示例：

```bash
PI05_CHECKPOINT='/实际部署的checkpoint/pretrained_model'

# 优化后的轻量 guided RTC；输出逐轮 warmup 和稳态 P50/P95。
uv run --no-sync python -m lerobot.scripts.lerobot_profile_pi05 "$PI05_CHECKPOINT" \
  --dtype bfloat16 --precision-profile openpi --compile-mode max-autotune \
  --rtc-mode guided --rtc-prefix-length 20 --rtc-delay 10 --rtc-execution-horizon 20 \
  --warmup 5 --runs 50 --phase-runs 0 --output /tmp/pi05_guided_fast.json

# 原轻量引导作对照：前缀/去噪器分段编译，包含 autograd 参考路径的开销。
uv run --no-sync python -m lerobot.scripts.lerobot_profile_pi05 "$PI05_CHECKPOINT" \
  --dtype bfloat16 --precision-profile openpi --compile-mode max-autotune \
  --rtc-mode guided --rtc-prefix-length 20 --rtc-delay 10 --rtc-execution-horizon 20 \
  --no-rtc-fast-guidance \
  --warmup 5 --runs 50 --phase-runs 0 --output /tmp/pi05_guided_reference.json
```

顺序运行，勿同时争抢 GPU。报告中的输入、固定噪声和 `fixed_input_actions` 可用于数值对照；这些是设备上的合成输入，计时不包含 tokenizer、外部处理器或 RPC。`--trace=/tmp/pi05_guided_trace.json` 单独采集一次详细 trace，只有显式运行离线脚本才生效。若需 eager 阶段分解，另用 `--compile-mode=eager --phase-runs=5`；不要将插桩轮次当作正式延迟。

</details>

<a id="environment"></a>

## 2026-11-07：uv / Conda 整理与旧入口退役

<details>
<summary>展开2026-11-07：uv / Conda 整理与旧入口退役</summary>

<a id="environment-原因与范围"></a>

### 原因与范围

2026-11-07 检查实际仓库 `/home/cpy/桌面/yzh/piper/lerobot`：主 `.venv` 原本已经是 uv-managed Python 3.12.14，`include-system-site-packages=false`；混用来自启动器回退、终端变量和新增仿真环境。

| 原来哪里混用 | 证据 | 整理后的入口 |
| --- | --- | --- |
| 终端默认 Conda base | `CONDA_PREFIX=~/anaconda3`；裸 Python 是 3.13.5 | 终端直接 `uv run --no-sync` 使用根 `.venv`；运行前按环境页检查终端变量 |
| uv 只存在于旧 Conda 环境 | `~/anaconda3/envs/lerobot/bin/uv` 为独立二进制，PATH 找不到 uv | 独立 `~/.local/bin/uv` 加入 PATH，用 `command -v uv` 核对 |
| GitHub GUI 自动查找 Conda | 项目缺 CustomTkinter 时会尝试固定 Anaconda / Miniconda 路径 | [启动器](../../src/lerobot/yzh/github_upload/start.sh) 统一通过 uv 固定项目环境，缺包提示同步 |
| GUI 依赖临时安装 | `uv --with` 提供 PyQt5 / CustomTkinter，自启动可能记录缓存解释器 | 根项目 `desktop` extra 与锁文件；WN-A100 自启动直接调用固定项目环境的 uv 命令 |
| 仿真借 Conda 包与 C++ 库 | 旧 `outputs/piper_sim/venv` 使用 `--system-site-packages`；`run.sh` 预加载 Conda `libstdc++` | [独立仿真项目](../advanced/simulation.md#workflow) 使用 `examples/piper_sim/.venv` 和自己的锁文件 |
| 安装提示指错环境 | 审查 GUI 固定建议 `conda install`；监控提示无目标 `uv pip install` | 提示使用项目 extra；手工安装必须指定解释器 |

uv 可执行文件放在 Conda 目录，不代表它会使用 Conda Python。整改前已实际用该 uv 执行 `run --no-sync python`，得到根 `.venv/bin/python` 与 uv-managed `sys.base_prefix`。真正要检查的是解释器、包路径和动态库来源。[uv 环境选择说明](https://docs.astral.sh/uv/pip/environments/)

<a id="environment-现在各环境负责什么"></a>

### 现在各环境负责什么

| 环境 | 用途 |
| --- | --- |
| 根 `.venv` | Piper 数采、训练、部署、数据工具、上传 GUI、WN-A100；由根 `pyproject.toml` / `uv.lock` / `.python-version` 维护 |
| `examples/piper_sim/.venv` | 独立 MuJoCo 仿真；使用当前仓库 editable 源码和仿真锁文件，不继承 Conda 包 |
| `/usr/bin/python3` | 系统 GTK 设备绑定，入口为 [device_bindings/start.sh](../../src/lerobot/yzh/device_bindings/start.sh) |

两套 `.venv` 都由 uv 管理，主项目和仿真分别维护自己的锁文件；依赖按用途隔离。

终端流程直接使用 `uv run --no-sync`。它继承当前 shell 的变量；先按[环境准备](../setup.md#install-1-选择所需环境)退出 Conda 并清理外部 Python / 动态库 / uv 覆盖项。`python-preference=only-managed` 本身只约束 Python 来源。WN-A100 桌面图标和自启动直接调用 uv，在桌面命令中固定解释器并清理变量；GitHub 图标由自己的 [启动器](../../src/lerobot/yzh/github_upload/start.sh) 调用 uv。

此前终端还带有 `/usr/local/cuda-11.8/lib64`，而主环境 Torch 为 `2.11.0+cu128`。这只是潜在库搜索冲突线索，不是已经确认的 CUDA 故障；常规流程按环境页清除该外部覆盖，专门依赖自定义 CUDA 工具链的实验需独立配置并验证。

<a id="environment-复查命令"></a>

### 复查命令

在实际仓库根目录执行；以下检查不连接硬件：

```bash
cd /home/cpy/桌面/yzh/piper/lerobot
command -v uv
uv run --no-sync python -c 'import sys; print(sys.executable); print(sys.base_prefix)'
uv run --no-sync python -c 'import tkinter, customtkinter; from PyQt5 import QtCore; print(QtCore.QT_VERSION_STR)'
cat .venv/pyvenv.cfg

# 仿真先按其流程准备独立环境和模型资源，再做无硬件诊断。
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl uv run --project examples/piper_sim --no-sync piper-sim doctor
```

首个 Python 应位于本仓库 `.venv/bin/python`，基础解释器应来自 `~/.local/share/uv/python`。GUI 包导入通过只说明依赖可加载，不代表已经验证实际开窗或硬件流程。

<a id="environment-旧入口退役与旧环境对照"></a>

### 旧入口退役与旧环境对照

旧仿真的 `setup.sh`、`run.sh` 和 `run-conda-legacy.sh` 已移除。仿真统一从独立 uv 项目启动，环境缺失时按[仿真流程](../advanced/simulation.md#workflow)同步标准 `.venv`。

本机仍保留 `outputs/piper_sim/uv-venv`、`outputs/piper_sim/venv` 以及 `base-prefix` / `uv-path`，当前入口已不再读取。新机器只重建上表中的 uv 环境；原有数据集、模型、视频和日志继续按各自目录使用。

旧 Conda `lerobot` 环境仅保留作显式人工诊断或对照。以下路径已确认仍存在；需要时可检查其解释器，不影响当前 shell：

```bash
"$HOME/anaconda3/envs/lerobot/bin/python" -c 'import sys; print(sys.executable); print(sys.base_prefix)'
```

这不代表当前数采、部署、GUI 或仿真已在旧环境验证通过。日常 uv 命令不会自动回退；不要把旧环境的包或 C++ 库路径注入新的 `.venv`。

上传 GUI 已移除任意 Python 解释器回退，旧 `GITHUB_UPLOAD_PYTHON` 变量会被清除。所有依赖都准备在根 `.venv`，缺包按[环境准备](../setup.md#install)补齐。

历史研究文档中的 Conda 测试保留当时事实，日常启动以流程文档中的 uv 命令为准。

<a id="environment-中文路径下的-qt-插件"></a>

### 中文路径下的 Qt 插件

本机实际界面验证发现，PyQt 的 `QLibraryInfo.PluginsPath` 会把仓库路径中的“桌面”变成 `??`，导致 Qt 窗口找不到平台插件。WN-A100 在创建 Qt 窗口前，从当前加载的 PyQt5 模块定位真实插件目录并设置 `QT_PLUGIN_PATH` 与 `QT_QPA_PLATFORM_PLUGIN_PATH`；系统安装没有 bundled 插件目录时保留原有查找机制。无需搬动仓库或切回 Conda。

Qt 路径修复位于应用内，直接 `uv run --no-sync python -m lerobot.yzh.wn_a100` 也会生效，无需脚本前缀。验证方式为中文路径回归测试及 Qt 离屏控件检查，不启动远程监控轮询。

</details>

<a id="command-audit"></a>

## 2026-11-07：运行指令核查与设备条件

<details>
<summary>展开2026-11-07：运行指令核查与设备条件</summary>

<a id="command-audit-结论与范围"></a>

### 结论与范围

本次在实际仓库 `/home/cpy/桌面/yzh/piper/lerobot` 核查本地 Piper 指南，使用当前已安装的项目环境。未发现已核查配方的入口或参数与当前代码不一致，但**当前机器尚不具备直接执行所有流程的条件**。参数解析通过、程序能显示帮助，都不代表真机任务或模型训练已运行成功。

范围包括核查时 `docs/workflows/`（现已合并到主题手册）中的环境、数采、数据处理、训练、RLT、仿真、部署、DAgger、RECAP、评估及辅助工具，并补查文档网站构建入口。上游 `docs/source/` 全部教程和研究页中的历史实验命令不在逐项实跑范围内。完整操作配方仍在各流程页维护，本页只保存本次证据、缺项和验证边界。

<a id="command-audit-各流程结果"></a>

### 各流程结果

| 流程 | 本次验证 | 结果与边界 |
| --- | --- | --- |
| [环境](../setup.md#install) | 主项目与仿真环境的解释器；根环境依赖一致性 | 两者均使用 uv 管理的 Python 3.12.14；根环境 116 个已安装包通过 `uv pip check`。这不表示所有可选 extra 已装齐 |
| [数采](../recording.md#start)、[部署](../deployment.md#start)、[DAgger](../dagger.md#start)、[RECAP](../advanced/recap.md#collection)、[指示灯](../tools.md#light) | 17 次帮助检查；47 组真实配置解析，包括 22 条完整配方及 JSON 覆盖、灯参数、trained RTC、续采、键盘/踏板变体 | 全部通过入口/参数检查；未构造机器人或策略、未连接控制服务、未验证灯效 |
| [数据处理](../datasets.md#operations) | 实际运行 info、删除 episode 到新目录、合并两份本地数据 | 全部通过。使用临时无视频合成数据，未处理用户数据；真实视频数据的大规模合并、图形回放未实测 |
| [训练](../training.md#train)、[RLT](../advanced/rlt.md#workflow) | 8 次帮助检查；14 项实际配置/参数检查，覆盖单卡/双卡、guided/trained、恢复训练、导出、LoRA 合并及 RLT | 正向检查全部通过；3 种 RLT 非法组合按预期返回错误。未加载权重或执行训练；当前根环境缺少部分训练依赖 |
| [仿真](../advanced/simulation.md#workflow) | 18 项运行检查、16 条完整命令解析；doctor 两种分辨率；无窗口 expert 执行 3 步 | 全部通过，MuJoCo 3.8.1，30 Hz，两路虚拟相机。3 步仅为启动验证，任务未完成；未据此评估成功率，也未运行完整采集/训练链路 |
| [WN-A100](../tools.md#monitor) | 帮助与 10 组参数解析、训练/磁盘 demo；真实 `--once` HTTP 查询 | 均通过，指南 19 个选项存在于当前 CLI，真实接口返回 8 卡状态。SSH 日志/磁盘、桌面显示和自启动安装未验证 |
| [桌面数据工具](../development/architecture.md#datasets)、[GitHub 工具](../tools.md#github) | 审查模块导入；合并/上传工具帮助；相关现有测试 | 数据审查 27 项、合并窗口 10 项、上传窗口 9 项测试通过。Qt 使用 offscreen；未验证真实桌面交互、GitHub 登录或真实上传 |
| [设备绑定](../setup.md#devices) | 系统 GTK 导入；相机、CAN、桌面启动器帮助与参数；只读设备状态 | 入口检查通过；未执行绑定、激活、规则保存或桌面安装，设备现状见下表 |
| [评估](../deployment.md#evaluation) | 通用 eval 帮助及其引用的部署配方解析 | 入口通过；未进行真机任务评估或加载策略测量成功率 |
| [文档网站](../development/architecture.md#documentation-构建和预览上游文档网站) | 检查构建前置依赖及当前入口 | 本机缺 doc-builder、watchdog，PATH 中无 Node/npm，构建与预览未运行，相关参数尚未通过已安装程序实证 |

数据处理实跑使用两份各含 2 个 episode、6 帧的临时数据：过滤后得到 1 个 episode、3 帧；合并后得到 4 个 episode、12 帧。无 `intervention` 的演示帧补为 `false`，纠正数据的原有标记保留；合并前后输入文件哈希一致。该检查覆盖指南中的显式输入目录和 `fill_missing_intervention=true` 用法。

<a id="command-audit-当前机器的缺项与设备状态"></a>

### 当前机器的缺项与设备状态

以下是核查时的本机状态，不代表训练服务器或以后插拔设备后的状态。

| 项目 | 实际结果 | 对使用者的影响与入口 |
| --- | --- | --- |
| 普通 Pi0.5 训练依赖 | 根 `.venv` 缺 `accelerate`、`wandb`、`transformers` | 训练前按[训练环境](../training.md#train)补齐 `pi05-training`；当前不能直接跑完整训练，`wandb login` 也缺入口。Pi0.5 本地推理同样需要模型依赖 |
| PEFT | 缺 `peft` | 使用相关 LoRA/合并流程前按[RLT 指南](../advanced/rlt.md#workflow)准备对应 extra；不影响所有非 PEFT 流程 |
| USB 指示灯 | `import hid` 报 `ModuleNotFoundError` | 按[灯依赖说明](../tools.md#light)补齐 `gamepad`。默认可选灯允许降级无灯；要求必有灯或独立查询时仍需依赖及设备 |
| GPU | PyTorch 2.11.0+cu128 的 `cuda.is_available()` 为 true，1 张 RTX 4060，驱动报告显存 8188 MiB | 已确认 CUDA 可见；未确认该显存能承载指定 Pi0.5 配方。服务器示例的 GPU 4、4/5 不能原样套用本机 |
| 相机别名 | `/dev/video_top`、`/dev/video_wrist` 存在；`/dev/video_down` 不存在 | 三相机[现场采集配方](../recording.md#three-cameras)当前不能原样使用。只用两路时查[双相机配方](../recording.md#two-cameras)，并核对实际画面；本次未打开相机 |
| CAN | `can_follower` 为 UP，bitrate 1000000；没有 `can_master` | 需要主臂的遥操作/数采还缺设备条件，先按[设备绑定](../setup.md#devices)处理。只读接口状态不证明机械臂反馈、固件或运动正常 |
| 模型、数据和路径 | 服务器 `/home/yzh/...` 及 `/absolute/path/...` 等示例不是本机可用资源 | 在实际运行端替换 checkpoint、数据、GPU、服务器地址及会话标识；解析检查未证明模型文件或 Hub revision 可用 |
| 网站构建依赖 | 尚未准备 | 仅影响文档网站构建/预览；安装步骤见[文档维护](../development/architecture.md#documentation-构建和预览上游文档网站)，不影响直接阅读 Markdown |

以上缺项在现有流程页已有准备说明，本次没有为本机缺包改写正确的启动命令，也没有同步或安装依赖。RLT Stage2 的独立学习入口不加载完整 VLA，不能把普通 Pi0.5 训练缺包的结论直接套用到所有 RLT 流程。

<a id="command-audit-验证方法与尚未执行的操作"></a>

### 验证方法与尚未执行的操作

- Python 检查使用现有 uv 环境及 `--no-sync`；仿真显式指定 `--project examples/piper_sim`。审计缓存、合成数据和日志放在 `/tmp`，关闭字节码写入。
- 配置检查调用实际 draccus/argparse 和适用的配置验证逻辑，在业务执行前截断；仅为解析 checkpoint 配置使用临时 mock，不加载权重。硬件组配置解析加入 socket 及 Python 设备文件打开拦截，且不构造机器人或 runtime；帮助检查先确认入口会在业务执行前退出。
- GPU、相机路径、CAN 状态和监控 HTTP 查询在正常权限下复核；受限沙箱最初产生的 CUDA、设备可见性、DNS 和字体缓存错误不作为本机故障结论。
- 少数首次检查超时，串行复核均通过；数据合并重试耗时约 4.2 秒。保留初次结果，未把超时归因于指令错误。
- 未实际执行机械臂运动、复位、录制，未验证相机画面、实体灯效、远端推理连接、完整训练、checkpoint 恢复、Hub 下载/上传或真实 GitHub 推送。未安装自启动、修改设备规则或改动旧 Conda 环境。

本次相关运行日志和检查脚本暂存在 `/tmp/lerobot-command-audit-20261107/`：`main/` 记录工具与数据实跑，`hardware/` 记录硬件流程参数，`training/` 记录训练/RLT，`simulation/` 记录仿真和构建前置条件。该临时目录可能被系统清理，本页保留可长期查阅的结论。

后续复核应针对发生变化的代码、环境和设备重新执行相应层级的检查，不能把这份日期记录视为未来所有环境的运行保证。

</details>
