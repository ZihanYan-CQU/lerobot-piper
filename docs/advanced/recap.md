# RECAP 整轮采集与离线处理

[返回手册首页](../README.md)

RECAP 保存整轮任务、成功失败结果和模型身份，使用独立的数据目录、配置与离线入口。

先阅读固定协议 → 采集与标注结果 → 审核数据 → 回报、value 和 advantage 处理 → 独立策略训练与部署。运行范围和限制见离线阶段说明。

本页章节：[完整任务采集、结果标注与续录](#collection) · [数据审核、回报、价值训练与优势条件组件](#offline) · [首版固定协议：版本、奖励、回 home 与动作有效性](#protocol) · [写盘失败、续录与 sidecar 恢复边界](#problems)。

按需展开章节；命令中的路径、设备和模型名称均需按实际情况核对。

<a id="collection"></a>

## 完整任务采集、结果标注与续录

<a id="local-collection"></a>

### 单机整轮采集

在一台机器上连接 GPU、机器人和示教器。从仓库根目录运行下列命令，将 checkpoint 和新数据集目录替换为实际路径。相机、任务描述和采样频率应与本次配方一致。

```bash
uv run --no-sync python -m lerobot.async_inference_local.scripts.collect_recap \
  --config_path=src/lerobot/async_inference_local/config/piper_pi05.json \
  --pretrained_name_or_path=/absolute/path/to/pretrained_model \
  --dataset.repo_id=your_name/local_recap --dataset.root=/data/local_recap \
  --input_device=prompt
```

输入 `/start` 开始一轮，`/pause` 暂停，`/correct` 切入或结束示教。按任务协议手动回 home 后，用 `/success` 或 `/failure` 提交整轮结果。键盘模式对应 S/F。`/reset` 丢弃未标注的一轮。续录使用原 repo_id、root 和 `--dataset.resume=true`。接管类型与[本地 DAgger](../dagger.md#local)相同。

每轮保存相同的 RECAP v2 字段和 sidecar，自主段记录驱动实际下发的目标，人工段记录专家目标。无命令和暂停帧的 `recap.action_valid` 为 false。sidecar 以 `local_checkpoint_files` 和 `local_load_id` 标记本机加载的模型，离线审核和后续训练可以直接读取。使用已训练的条件策略采集下一轮时，指定 `--policy_kind=conditioned --inference.precision_profile=checkpoint --inference.image_mode=lerobot_float32 --rtc.mode=guided`，并使用该产物的 fps 和相机顺序。

### 远端整轮采集

首次准备依赖：服务端执行 `uv sync --locked --inexact --extra pi05-server`；机器人电脑执行 `uv sync --locked --inexact --extra piper-client`；同机运行时同时选择这两个 extra。下方 `uv run --no-sync` 只运行已准备好的 `.venv`。

本实现记录 RECAP 离线训练需要的自主执行、人工接管、任务结果和模型版本。已实现独立的[数据审核、回报计算、value 训练、advantage 标注、策略训练及部署入口](#offline)。仓库中的 [RLinf / RLT 流程](rlt.md#workflow) 是另一条独立实现，不能直接读取这里的 RECAP 数据作为 replay。技术路线见 [RECAP / RLinf 调研](../archive/designs.md#recap-rlinf)。

采集结束后，已可使用独立的[离线数据准备入口](#offline)检查源数据、审核任务范围并生成动作 mask。当前任务包含人工回 home，审核范围保留到回位完成；准备数据不会改写原始采集文件，也不会自动启动训练。

<a id="collection-与-dagger-分开运行"></a>

### 与 DAgger 分开运行

| 项目 | DAgger | RECAP |
| --- | --- | --- |
| 客户端 | `robot_client_dagger` | `robot_client_recap` |
| 服务端 | `policy_server_dagger` | `policy_server_recap` |
| 数据 | 只保存人工纠正窗口 | 同一任务的自主、暂停和人工接管段 |
| episode 边界 | 一次保存的 correction | 一次任务尝试，按 S/F 确认结果后保存 |
| 结束人工接管 | 保存纠正窗口并复位 | 暂停，等待标注结果；也可再次接管 |
| 任务结果 | 不要求 | `success / failure` |
| 复位/退出 | 沿用原来的丢弃/部分保存规则 | 丢弃尚未确认保存的本轮；已提交的保存继续完成 |

两套入口使用不同的数据目录。RECAP 的接管参数和输入设备参数沿用 `dagger_*` 名称，数据参数使用 `recap_*`；不要将它们替换成 DAgger 的数据参数。

<a id="collection-启动"></a>

### 启动

服务端与客户端使用同一份当前代码，所有命令从对应机器的仓库根目录执行。以下是 guided RTC / Pi05 示例，模型路径位于**服务端**；将地址、路径、任务及相机参数换成已有部署的实际值。机器人和相机配置必须与训练时一致；示例沿用本项目 Piper 默认硬件配置：`can_follower` 与 `/dev/video_top`、`/dev/video_wrist`、`/dev/video_down`。需要不同相机时显式传 `--robot.cameras`。这里示例直连 `10.0.0.2:8080`；使用 [SSH 隧道](../deployment.md#connection)时，将服务端 host 和客户端 server_address 改成 `127.0.0.1` / `127.0.0.1:8080`。

服务端：

```bash
uv run --no-sync python -m lerobot.async_inference.server.policy_server_recap \
  --host=0.0.0.0 --port=8080 --fps=30 \
  --rtc.mode=guided --rtc.execution_horizon=20 \
  --recap_policy_version=pi05-iteration-03
```

客户端：

```bash
uv run --no-sync python -m lerobot.async_inference.client.robot_client_recap \
  --robot.type=piper_follower \
  --intervention.type=piper \
  --server_address=10.0.0.2:8080 \
  --policy_type=pi05 \
  --pretrained_name_or_path=/data/checkpoints/iteration-03/pretrained_model \
  --policy_device=cuda --client_device=cpu \
  --rtc_mode=guided --fps=30 --actions_per_chunk=50 \
  --interpolation_multiplier=2 \
  --task="pick the cube and place it in the bowl" \
  --intervention.hardware.master_can_name=can_master \
  --intervention.hardware.follower_can_name=can_follower \
  --dagger_input_device=keyboard \
  --recap_dataset_repo_id=your_name/piper_recap_iteration03 \
  --recap_dataset_root=/data/piper_recap_iteration03 \
  --recap_num_episodes=20
```

依赖见[环境准备](../setup.md#install)，使用项目锁定的 uv Python 和对应 extra。`recap_num_episodes=0` 表示不限数量；目标按**本进程成功写入的数据 episode** 计数，包括任务成功和任务失败，不按接管次数计数。丢弃或零帧的尝试不占 episode，也不保留结果文件。

沿用已验证的 trained RTC 部署时，同时保留服务端的 `--rtc.mode=trained --trained.delay_steps=...` 和客户端的 `--rtc_mode=trained --trained.queue_threshold=...`，加载对应 trained checkpoint。这里没有修改 guided/trained 算法。

追加采集使用同一 `recap_dataset_repo_id/root` 并加 `--recap_dataset_resume=true`；相机、动作特征、记录 fps 和 RECAP schema 必须匹配。更换 checkpoint 后可追加到同一数据集，每个 episode 自带自己的模型身份。

当前采集元数据 schema 为 2，取消了旧版的额外结束观测和未知/中止结果。已有旧 schema 数据不会自动改写或混合追加，请使用新的采集目录。模型身份自身的 schema 不受此改动影响。

<a id="collection-操作流程"></a>

### 操作流程

默认右键依次执行：

```text
READY → 自主执行 → 暂停 → 人工接管 → 暂停
                                      ↑      │
                                      └──────┘  可再次接管
```

| 按键 | Prompt 等价命令 | 行为 |
| --- | --- | --- |
| 右方向键 | `/start [task]`、`/pause`、`/correct` | 按当前阶段开始、暂停或切换接管 |
| S | `/success` | 任务成功，保存整轮并复位 |
| F | `/failure` | 任务失败，保存整轮并复位 |
| 左方向键 | `/reset` | 暂停/接管/故障时丢弃尚未确认保存的本轮，再复位 |
| Esc | `/stop` | 退出，丢弃尚未确认保存的本轮；已提交的保存继续完成 |

纯自主成功/失败也要按 S/F，无需先接管。人工接管后完成任务应标 `success`；它表示**整轮任务**成功，自主完成与人工辅助完成可通过 `intervention` 区分。暂停和接管本身不会结束任务，也不会自动产生失败标签。已判定失败的一轮可以按 F 保存，即使它比成功的一轮更短；仅因设备故障、取消采集或想重来而中断时，使用复位/退出丢弃。

按现有操作习惯，可以手动将机械臂回 home 后再按 S/F。停止时不再读取额外观测、不追加无动作末帧；最后一帧就是停止前的正常采样。录制期间手动回 home 的动作仍会被记录。若希望策略也完成回 home，可将它作为任务结束条件；若回 home 仅用于人工复位，后续训练应在实际任务结束处裁剪，否则回报会把回 home 和等待按键的时间也算入任务耗时。当前不会自动猜测或裁剪这个边界。

到达采集数量目标时保存后直接退出，使用原硬件退出流程；否则复位后等待操作者恢复环境，再开始下一轮。当前没有在被人工改变的环境中自动恢复策略的 `/resume` 功能。

用 `--dagger_input_device=prompt` 可改为命令输入，额外支持 `/status` 和 `/task <instruction>`。任务开始后禁止改任务描述。此版本暂不接受 pedal，因为现有两键踏板没有独立的任务结果输入。

**键盘模式**下，Esc 在后台编码期间仍可先关闭硬件，数据收尾随后完成。Prompt 模式的命令串行执行，保存期间不能再从同一输入行读取 `/stop`；主线程 Ctrl+C 和后台控制故障仍可触发退出。保存/复位期间重复按键和旧 generation 的排队事件会被拒绝。

<a id="collection-指示灯"></a>

### 指示灯

RECAP 复用远端 DAgger 的灯态；S/F 结果需要通过输入确认，灯光不表示任务成功率或数据校验结果。各阶段颜色与参数见[指示灯说明](../tools.md#light)。

<a id="collection-采集后检查"></a>

### 采集后检查

数据为 LeRobot v3，加上 `meta/recap/<rollout-uuid>.json` 的任务结果与模型身份。采样、动作有效性、真实时间和模型指纹的定义统一见[RECAP 数据与实现约定](../development/architecture.md#recap)。

普通训练器不会自动过滤 `recap.action_valid=false` 的帧，当前 merge/edit 工具也没有维护 sidecar 的 episode 映射。不要直接将其当作普通 DAgger 数据合并或训练；请使用下方独立的数据审核、value 训练、优势标注和 RECAP 策略训练/部署入口。保存失败或续录被拒绝时先看[异常与恢复](#problems)。

<a id="offline"></a>

## 数据审核、回报、价值训练与优势条件组件

<details>
<summary>展开数据审核、回报、价值训练与优势条件组件</summary>

第二步已实现独立的本地数据适配：读取 schema 2 完整 rollout、固定内容快照、审核任务范围、生成动作监督掩码和 N-step 连续性索引。第三步实现回报计算、独立 value 训练及 advantage 标注，见下方第 5 节；第四步实现优势条件策略组件，见第 6 节；第五步实现独立策略训练、checkpoint 和部署入口，见第 7 节；第六步补充完整链路验收与隔离回归，见第 8 节。

**2026-11-13 协议更正：value 只接收图像和任务文本，`include_state=false`。** 旧协议曾根据上游配置误写为 `true`，与其实际数据和模型输入不符。已按用户确认更正指纹；旧审核清单及 prepared 产物必须重新生成或人工核对后重新 prepare，不能只改指纹跳过审核。通用 RECAP 数据视图仍保留 state 供未来策略使用，value processor 明确排除它。

当前入口只支持本地 LeRobot v3 Parquet 数据和普通 RGB 图像/视频、state。输入须已结束采集并完成保存，不能是正在写入的目录。SFT 示教、普通 DAgger 纠正片段、深度图与其他存储后端需要各自适配，不通过改名伪装成 schema 2 rollout。输入缺失时直接报错，不从 Hub 自动下载或修复。

<a id="offline-1-生成审核草稿"></a>

### 1. 生成审核草稿

从仓库根目录执行，替换数据集绝对路径和新输出目录：

```bash
uv run --no-sync python examples/offline_rl/advantage_labeling/recap/prepare_dataset.py inspect \
  --dataset-root /absolute/path/to/recap_dataset \
  --protocol examples/offline_rl/config/recap/protocol_v1.json \
  --output-dir outputs/recap/review-001
```

生成 `source.json` 和 `review.json`。前者记录各 episode 长度、任务与原始结果，以及源文件 SHA-256；后者包含快照与协议指纹，所有任务边界和拆分仍待人工确认。完整内容哈希会读取 `meta/`、`data/`、`videos/` 和 `images/` 下的文件，大视频数据集首次检查可能耗时较长。路径不参与快照身份，同内容复制到新目录仍是同一快照；源内容或文件集合变化会改变身份。当前要求这些目录中的文件已实体化，不接受内部符号链接。

检查读取全部 Parquet 分片，按原始全局索引聚合，并与 episode metadata 和已提交 sidecar 核对。一个 episode 可以跨文件，单个文件也可以包含多个 episode。检查不会解码所有相机帧，所以 `camera_payloads_decoded=false` 不表示图像质量已经通过检查。

<a id="offline-2-填写任务审核"></a>

### 2. 填写任务审核

在新输出目录中编辑 `review.json`，保留指纹和数据类型 `rollout`。可以从 `episodes` 列表移除本轮不选用的完整 episode；不能通过复制同一 episode 的不同片段，分别放入训练和验证集合。

- 将 `source_sampling_acknowledged` 设为 `true`：确认自主 action 是观察完成时最近下发的目标，人工段是主臂目标，数据不保证严格同步的执行前状态—新动作关系。
- 每轮填写实际任务的 `start_frame_inclusive` 和 `end_frame_inclusive`，使用原始 episode 内的帧号，包含两端。起点不能为取得较好标签而任意跳过未完成的任务部分。
- **人工回 home 属于当前任务。** 成功轨迹须 `home_completed=true`，且 `home_completion_frame` 等于结束帧；回位完成后的等待尾段不选入。失败轨迹若已回位也保留到完成；未回位的失败轨迹填 `home_completed=false`、`home_completion_frame=null` 并明确失败终点。
- 确认 `outcome`。若与采集端原始结果不同，必须在 `review_notes` 中写清复核依据；产物同时保留原始与复核结果，源 sidecar 不会被改写。
- 逐轮指定 `split` 为 `train`、`validation` 或 `test`，将 `reviewed` 设为 `true`。同一输入清单中的任务必须与 `task_instruction` 一致，fps 必须与源数据一致。
- 完成全部选择后，将顶层 `status` 改为 `reviewed`。`return_scale` 和 `raw_return_min` 此阶段保持 `null`，`raw_return_max` 保持 `0`；真实统计量由后续回报阶段计算。

这些动作代表操作者对边界的确认，程序不从最后一个有效动作、S/F 按键时刻或文件末行猜测任务终点。草稿未填写时，准备命令会拒绝执行。

<a id="offline-3-生成独立索引和掩码"></a>

### 3. 生成独立索引和掩码

```bash
uv run --no-sync python examples/offline_rl/advantage_labeling/recap/prepare_dataset.py prepare \
  --dataset-root /absolute/path/to/recap_dataset \
  --protocol examples/offline_rl/config/recap/protocol_v1.json \
  --review outputs/recap/review-001/review.json \
  --action-horizon 50 \
  --output-dir outputs/recap/prepared-001
```

`50` 仅是动作块长度示例，应填写实际策略的 action horizon；它与协议固定的优势窗口 `N=10` 是不同参数。输出目录必须是源数据集之外的新目录，已存在的输出也不会覆盖。

| 产物 | 内容 |
| --- | --- |
| `audit.json` | 源内容清单、协议与审核指纹、源模型身份、动作 horizon、各拆分的 value/policy 有效帧数、mask 原因码 |
| `frames.parquet` | 原始联合索引、人工来源、复核范围内的帧、动作目标索引及 mask、N-step 有效性和 bootstrap 帧号 |

`audit.json` 只在帧表写入完成且源文件仍未变化时生成。失败输出可能留下不完整目录；缺少成功的 `audit.json` 不能作为准备完成的产物，重新运行需换新目录。

标签定位使用 `dataset_snapshot_id + rollout_id + episode_index + 原始 frame_index`。`view_id` 还绑定协议、审核内容和 action horizon；仅有相同源数据，不代表裁剪、拆分与掩码相同。后续阶段必须核对这些身份，不能只按表的行号拼接。

<a id="offline-4-训练数据接口的含义"></a>

### 4. 训练数据接口的含义

独立实现位于 [`src/lerobot/datasets/recap/`](../../src/lerobot/datasets/recap)。使用方式：

```python
from lerobot.datasets.recap.dataset import RecapDataset
from lerobot.datasets.recap.reader import RecapDataIndex, RecapSource
from lerobot.datasets.recap.review import DatasetReview
from lerobot.rl.recap.configs import RecapProtocolConfig

protocol = RecapProtocolConfig.load("examples/offline_rl/config/recap/protocol_v1.json")
source = RecapSource("/absolute/path/to/recap_dataset")
review = DatasetReview.load("outputs/recap/review-001/review.json", protocol)
index = RecapDataIndex(source, review, protocol, action_horizon=50)
policy_data = RecapDataset(index, split="train", view="policy")
value_data = RecapDataset(index, split="train", view="value")
```

| 接口/字段 | 含义 |
| --- | --- |
| `model_inputs` | 当前帧图像、state、task；不包含结果、帧号、elapsed 或其他标注元数据 |
| `action` | `[horizon, action_dim]`，有效位置读取实际记录目标，无效位置置零占位 |
| `action_loss_mask` | `[horizon]` 布尔值，**true 才参与监督**，与常见 `is_pad` 的方向相反 |
| `action_frame_indices` | 每个目标的原始帧号，无效位置为 `-1` |
| `action_mask_reason` | 首个非法边界的原因码，可同时包含多个原因 |
| `metadata` | 原始索引、原始/复核结果、控制来源、时间、N-step 信息等审核字段 |

动作块遇到无效动作、segment/generation 改变或长采样间隙后，其后全部位置失效，不能跳过非法位置再拼接后续动作。N-step 也检查 bootstrap 观测所在的边界；跨非法边界时 `n_step_valid=false` 且 `terminal=false`，不会伪造任务终止。仅在真正审核终点允许短窗口和零 bootstrap。

`value` 视图保留审核范围内的所有帧，包括暂停和等待首条命令的帧；这为后续完整任务回报留下原始位置。`policy` 视图仅选有效动作锚点且 N-step 合法的样本。空视图报错，避免无样本训练。单个已完成任务不足 10 帧时可以使用真实终点的短 N-step，仍不补造终止观测。

[`masked_action_mean`](../../src/lerobot/datasets/recap/windows.py) 对逐动作元素 loss 应用 mask，按有效元素数取均值，屏蔽位置梯度为零；全无效 batch 会报错。第四步专用策略组件已显式调用这一接口，并拒绝空监督样本。普通 PI05 和普通训练器保持原行为。

图像按当前原始帧读取，视频使用原 episode 的 `from_timestamp` 偏移和名义帧时间，裁剪不会把视频时间重新从零开始。复用已有 RGB 转换与视频解码函数；数值索引/目标保存在内存，相机数据按需读取并缓存最多两个 Parquet row group。源内容在建索引和导出前后检查稳定性，实际读取文件时再校验文件状态；这不替代独立、停止写入的数据快照。

<a id="offline-5-第三步回报价值训练和优势标注"></a>

### 5. 第三步：回报、价值训练和优势标注

从 [collection.example.json](../../examples/offline_rl/config/recap/collection.example.json) 复制一份运行清单，填入已关闭的原始数据目录及第二步输出的 `prepared_dir`。支持同一任务、fps 和相机键的多个已审核数据源，训练采样按帧均匀混合。所有拆分由审核清单决定，同一 rollout 不能重复或跨拆分出现。路径可以是绝对路径，也可以相对 JSON 所在目录；下面示例假设清单为 `outputs/recap/run-001/collection.json`。

```bash
uv run --no-sync python examples/offline_rl/advantage_labeling/recap/process/compute_returns.py \
  --collection outputs/recap/run-001/collection.json \
  --output outputs/recap/run-001/returns
```

输出 `returns.parquet` 和 `manifest.json`。回报覆盖审核区间内所有实际记录帧，包含暂停及人工回 home；最后一帧按复核结果替换奖励。尺度仅取训练拆分的 `abs(min(raw_return))`，固定上界 `0`；验证/测试只复用此尺度。没有训练帧或尺度为零会拒绝继续。表中同时保留原始回报、归一化回报、裁剪后的 value 目标、裁剪标记和真实任务终止标记；越界数量按拆分统计。

从 [value_train.example.json](../../examples/offline_rl/config/recap/value_train.example.json) 复制运行配置，填写本地 SigLIP2 SO400M patch14/224、Gemma3-270M 及其 tokenizer 目录。权重目录必须存在且文件已实体化；入口不会联网下载、安装依赖或改写模型。使用仓库的 `transformers-dep` 可选依赖（HF 5.4–5.5）；当前已验证 5.5.4。回报计算本身不需要安装 Transformers。

```bash
uv run --no-sync python examples/offline_rl/advantage_labeling/recap/train_value.py \
  --collection outputs/recap/run-001/collection.json \
  --returns outputs/recap/run-001/returns \
  --config outputs/recap/run-001/value_train.json \
  --output outputs/recap/run-001/value
```

独立 value 网络由 SigLIP2、Gemma3-270M 和 `gemma_1m` 专家组成，专家通过可反传的 KV 缓存读取图像/文本前缀；201 个 atoms 的相邻双点投影交叉熵训练。文本按上游清洗并格式化为 `Task: {prompt}.`，最长 200 tokens；图像保留长宽比补黑至 224×224 并归一化到 `[-1,1]`。训练启用上游风格的裁剪/旋转及颜色增广；对比度围绕每张图像自身的 RGB/空间均值变化，随机增强系数仍在 batch 内共享。相机名包含 `wrist` 时跳过几何增广，须确认相机命名的语义。验证与标注关闭增广。state、结果、帧号、接管身份等不会进入网络。

配置按固定 RLinf value 示例设置 **`max_epochs=30000, max_steps=-1`**，microbatch 32、累积 8 次，全局 batch 256；每 500 次更新验证，每 3000 次更新保存，最后一次更新仍验证并保存。骨干/专家学习率 `5e-5`，CLS/分类头 `1e-4`，warmup 500 后恒定；warmup 第一次更新学习率为零，与上游 LambdaLR 顺序一致。显存不足可降低 `batch_size` 并提高 `gradient_accumulation` 保持全局 batch；实际配置会随产物保存。只使用训练拆分更新梯度，验证拆分仅评估，测试拆分不参与训练或选模型。入口输出最后一步的 checkpoint，不按测试集选择。

单进程下，设训练拆分的 value 帧数为 `N`（包括审核范围内的暂停与回 home），全局 batch 为 `G=batch_size × gradient_accumulation`，每 epoch 更新数为 `U=floor(N/G)`。训练采用按 epoch 重新打乱、microbatch `drop_last=true`；epoch 结束时剩余不足一次完整梯度累积的 microbatch 也不用，不跨 epoch 补齐。默认总更新数为 `30000 × U`，累计样本消费量为 `总更新数 × G`，包含重复训练同一帧的次数。例：`N=25600, G=256` 时，每 epoch 100 次更新，总计 **300 万次更新、7.68 亿次样本消费**。不足一个全局 batch 时，在加载模型和创建输出前报错，避免上游小数据情形下迭代器在梯度累积中途耗尽；小模型验证须显式减小 batch 或累积数。

`max_steps=-1` 表示不设更新次数上限；同时配置正的 epoch 上限和非负的步数上限时，先到者停止。两个上限都关闭时沿用上游一轮的回退规则；`max_steps=0` 不更新、不生成 checkpoint。旧 JSON 的显式 `steps=N` 仍可读取，作为 `max_steps` 的兼容别名，不能同时提供二者；epoch 尾部处理采用上述新规则。**已有 `steps=8000` 的配置仍会限制为最多 8000 次更新**，要采用新默认配方，应去掉旧 `steps` 并使用新示例中的两个上限。既有运行目录及 checkpoint 不改写。

上游 `optim.total_training_steps=8000` 仅是调度器参数：固定 constant 调度且显式 warmup 500 时，它既不改变 warmup 后的学习率，也不终止训练；本地保持同样的 constant 行为，不将 8000 作为停止条件。策略阶段仍是 **30000 次更新**，勿与 value 的 **30000 epoch** 混淆。这次同步训练预算，不代表已跑完完整模型训练。详见[完整配方差异](#recipe-differences)。

启动日志及 `value/run.json` 的 `training_budget` 保存训练帧数、每轮更新数、每轮未使用帧数、总更新数和计划样本消费量。`value/metrics.jsonl` 另记录当前 epoch、轮内步数、已消费样本量、loss、梯度范数和验证指标；`value/manifest.json` 的 `metadata.latest_checkpoint` 给出实际最后一个 checkpoint 目录名。该目录包含模型 safetensors、三部分网络配置、processor、tokenizer、优化器状态和内容清单。重载不再依赖原骨干目录。checkpoint 绑定源快照、审核视图、回报产物、尺度、初始权重内容指纹、依赖版本及训练进度。当前支持重载用于标注；虽然保存优化器/RNG 供排查，**尚无恢复采样器进度的断点续训入口**。下方 `checkpoint-XXXXXXXX` 须替换为清单中的实际目录名。

```bash
uv run --no-sync python examples/offline_rl/advantage_labeling/recap/process/compute_advantages.py \
  --collection outputs/recap/run-001/collection.json \
  --returns outputs/recap/run-001/returns \
  --checkpoint outputs/recap/run-001/value/checkpoint-XXXXXXXX \
  --batch-size 32 --device cuda \
  --output outputs/recap/run-001/advantages
```

标注输出 `values.parquet`、`advantages.parquet` 和 `manifest.json`。推理包含全部审核帧；优势只计算合法 N-step 窗口：`sum(gamma^j * reward_j / scale) + gamma^k * V(next) - V(current)`。真实终点 bootstrap 为零，非法动作/切段/generation/时间间隙不伪造终止。无效窗口的 `advantage` 和 `positive` 为 **null**，不能当作负标签。第 70 百分位阈值仅使用有效训练锚点，对验证/测试复用同一阈值；`>=` 包含并列值，因此实际正样本比例可能超过 30%。人工接管帧也按优势判定，不强制为正。N-step 奖励不使用裁剪后的 MC 目标。

三个入口均按原始联合身份核对数据，不按行序盲目拼接；清单、标签或 checkpoint 内容变化会被拒绝。输出须是输入目录之外的新目录；只有最终 `manifest.json` 写入成功才视为完整产物，失败后用新目录重跑。原始数据、普通训练和原有部署入口均不变。

与上游的明确区别：这是单进程实现，使用 FP32 参数配合可选 BF16 autocast，未接入 RLinf FSDP/Ray；不承诺与其混合参数精度数值逐位一致。HF 5 迁移显式保留旧版 Gemma 专家对 CLS 的 `sqrt(hidden_size)` 缩放及完整双向前缀缓存；删除不用的语言输出头。保存格式为本地 RECAP 专用格式，不能直接交换 RLinf 完整 checkpoint。SFT 数据、策略条件训练和机器人效果不在本步已完成范围内。

<a id="offline-6-第四步独立优势条件策略组件"></a>

### 6. 第四步：独立优势条件策略组件

组件通过显式 Python API 使用，未注册到普通 PI05 工厂；第五步的专用 CLI 调用这些组件。已实现：

- [`RecapPolicyDataset`](../../src/lerobot/datasets/recap/policy.py)：读取本轮 collection、returns、advantages，验证内容清单、协议、尺度和 value checkpoint 身份记录；从 values 重算优势和训练阈值，核对标签后按原始联合身份连接。仅选有效策略锚点，保留负样本和审核范围内的回 home 帧。`test_only` value 标注默认拒绝。
- [`RecapPolicyConfig`](../../src/lerobot/policies/pi05/rlinf/recap/configuration.py)：组合显式 `PI05Config` 和本轮 `RecapProtocolConfig`；要求 `backend="rlinf"`、`use_rlt=False`、当前帧输入、状态/动作分位数归一化。当前不支持 RTC 前缀训练。
- [`RecapPolicyProcessor`](../../src/lerobot/policies/pi05/rlinf/recap/policy_processor.py)：接收本地 tokenizer 和明确的状态/动作统计量，复用已有相对动作及提示格式，按 checkpoint 的数值 profile 选择分位数公式；分别生成无条件/positive tokens。任务、状态或条件超过 token 长度就报错。仅省略 `empty_cameras` 明确声明的占位键，由底层 PI05 补空并设置 false mask；真实相机缺失仍报错。结果、价值和帧身份不会进入策略网络。
- [`RecapPI05Policy`](../../src/lerobot/policies/pi05/rlinf/recap/policy.py)：复用原 RLinf PI05 网络，负样本训练无条件分支，正样本按 10% 概率去条件。先清除无效动作目标，再对有效时间位置和实际动作维度求 loss。推理固定 positive、scale=1，复用已有动作采样；专用单步队列先后处理整个执行 chunk，再保存绝对动作。

底层组件的调用次序如下；`recap_config` 必须使用与 `collection.protocol` 一致的协议，PI05 的 `chunk_size` 必须等于 prepare 时的 `action_horizon`，处理器会检查协议指纹和动作形状。统计量须匹配初始化 checkpoint 的动作语义，尤其是 absolute/relative，不能用不匹配的统计量凑齐字段。

```python
frames = RecapPolicyDataset(collection, returns_dir, advantages_dir, split="train")
processor = RecapPolicyProcessor.from_local_tokenizer(tokenizer_dir, recap_config, dataset_stats)
policy = RecapPI05Policy.from_pretrained(base_checkpoint_dir, recap_config)
batch = processor([frames[i] for i in batch_indices])
policy.train()
loss, metrics = policy(batch)
loss.backward()
```

整块推理使用 `processor.prepare_observations([observation])` → `policy.predict_action_chunk(batch)` → `processor.postprocess(actions)`；后处理必须与本次预处理的原始状态配对。`predict_action_chunk` 输出仍为归一化动作。

单步推理使用显式后处理器：

```python
batch = processor.prepare_observations([observation])
action = policy.select_action(batch, postprocessor=processor.postprocess)
```

`select_action` 输出已经是物理单位的绝对动作，**不能再次调用 `processor.postprocess`**。它在 chunk 生成后立即完成整块后处理再入队，因此后来观测的状态变化不会改变旧 chunk 的动作参考。每轮开始调用 `policy.reset()` 清空待执行动作；队列尚未耗尽时改变 batch 大小会报错。RTC 仍须使用整块接口。普通 PI05 的 `select_action` 和后处理契约未修改。

普通 PI05 checkpoint 在此仅作为只读初始化输入。第五步使用独立 RECAP 保存/加载接口；不能把裸 `state_dict` 当作可部署产物。

当前实现沿用本地 PI05 的预处理契约，并非引入完整 RLinf 运行环境。第四步验证组件的数据流和梯度；第五步接入训练配方、训练时图像增强、独立 checkpoint 与部署入口。分布式训练和 SFT 数据适配尚未实现。

新建 RECAP 策略默认 `numerics_profile="rlinf_openpi_v1"`，对 quantile 分母和时间嵌入精度使用已核对的 OpenPI 公式；普通 PI05/RLT 不受影响。旧 RECAP 的兼容约定见[数值验收](#numerical-alignment)。

<a id="policy-training"></a>

### 7. 第五步：独立策略训练、checkpoint 与部署

训练入口为 [`train_policy.py`](../../examples/offline_rl/policy_optimization/recap/train_policy.py)，实现位于 [`policy_training.py`](../../src/lerobot/rl/recap/policy_training.py)。仅消费审核过的完整 rollout 及第三步优势产物，使用原始联合身份连接标签。普通训练器、PI05 注册表和已有启动入口不变。

**初始化与归一化。** 首轮需要本地、合并后的 PI05 权重和本地 tokenizer，输入目录需包含实体文件；拒绝 RLT、PEFT adapter、历史观测和 trained RTC 初始化。网络选择现有 RLinf 后端，真实状态/动作维度及相机键来自 collection。初始化 checkpoint 若已有动作名称，必须与本轮顺序一致。分位数统计必须明确绑定 absolute/relative 语义、排除关节和状态/动作名称，禁止仅凭维度相同混用。

已有普通 checkpoint 保存了匹配的 PI05 processors 时，可直接导出数值契约：

```bash
uv run --no-sync python examples/offline_rl/policy_optimization/recap/export_normalization.py \
  --collection /data/recap/collection.json \
  --checkpoint /data/checkpoints/pi05/pretrained_model \
  --tokenizer /data/models/paligemma-tokenizer \
  --output /data/recap/normalization.json
```

导出器检查相对动作配置、正反归一化统计及动作顺序，不会重新计算统计量。若没有匹配的已保存统计量，需要先准备正确的统计；源 rollout 的 absolute action 统计不能冒充 relative action 统计。`normalization.json` 包含 `schema_version=1`、`use_relative_actions`、`relative_exclude_joints`、`action_feature_names`、`state_feature_names` 和 `stats`；`stats` 仅包含 `observation.state` / `action` 的 `q01` / `q99` 数组。

复制并修改 [`policy_train.example.json`](../../examples/offline_rl/config/recap/policy_train.example.json)，其中路径相对该配置文件解析，然后执行：

```bash
uv run --no-sync python examples/offline_rl/policy_optimization/recap/train_policy.py \
  --collection /data/recap/collection.json \
  --returns outputs/recap/run-001/returns \
  --advantages outputs/recap/run-001/advantages \
  --config /data/recap/policy_train.json \
  --output outputs/recap/run-001/policy
```

默认遵循锁定 RLinf 策略配置的 30000 次更新、microbatch 32、梯度累积 16（总 batch 512）、AdamW `lr=1e-5, betas=(0.9,0.95), eps=1e-8, weight_decay=1e-10`、5000 步 warmup 后 cosine 降至 0、梯度裁剪 1。第一个 optimizer update 的学习率为零，保持 LambdaLR 的调用顺序。缩短 `steps` 时要同步设置更小的 `warmup_steps`。实现为单进程 FP32 参数、可选 BF16 autocast，支持 gradient checkpointing；没有接入 FSDP/Ray 或 LoRA。

默认与锁定 RLinf 的 `balance_dataset_weights=true` 一致：来源选择概率 `p_i = w_i * n_i / sum_j(w_j * n_j)`，其中 `n_i` 是该来源有效训练锚点数，再在选中的来源内均匀选帧。`source_weights=null` 等价于所有 `w_i=1`，即所有有效训练帧等概率；显式权重按 collection 顺序填写，表示每帧的相对权重，空来源概率为零。例如两个来源有 10/100 帧，默认概率为 1/11、10/11；权重 `[1,3]` 时为 1/31、30/31。正负标签均保留。每个 microbatch 按有效动作元素加权，梯度累积结束后按总有效元素数归一化；短有效片段不会获得整块样本的权重。验证使用固定随机数和无增强图像，恢复训练 RNG；只报告 validation，不读取 test 选模型，最终产物固定指向最后一步。

默认训练增强复用 RECAP 专用的 OpenPI 风格实现：非 wrist 视角 95% crop、±5° rotation，全视角亮度/对比度/饱和度变化。对比度使用每张图像自身的 RGB/空间均值，与上游 value 和安装脚本指定的 `rlinf-openpi==0.1.1` 策略处理器一致；不会因同 batch 另一张图像的亮暗而变化。`wrist_camera_keys=null` 按名称包含 `wrist` 判断；Piper 相机使用其他名称时显式填写对应键。验证和部署关闭增强。训练/部署统一使用原始 RGB → 本地 PI05 float resize/pad；这属于本地适配，没有证明与上游 OpenPI 的全部 transform 或混合精度逐位一致。

同名相机在不同数据源中可以有不同原始分辨率。独立 RECAP processor 在组批前逐张校验原始 CHW 浮点 RGB（有限值、范围 `[0,1]`、非空尺寸），再在策略设备上复用 PI05 的 float32 resize/pad 到目标尺寸；模型随后执行原有的 `[-1,1]` 缩放。这样混合分辨率不会在 `torch.stack` 时失败，训练、验证和部署采用相同处理，原始数据保持不变。

**产物与下一轮。** `policy/metrics.jsonl` 记录 loss、有效动作数量、条件路由计数和验证指标。`checkpoint-00030000/` 保存 `policy.safetensors`、`recap_policy.json`、`normalization.json`、完整 tokenizer、优化器/RNG 状态及内容清单，绑定 collection、回报、优势、value checkpoint 和初始化输入身份。保存与加载函数在 [`policy_checkpoint.py`](../../src/lerobot/policies/pi05/rlinf/recap/policy_checkpoint.py)。根目录故意不使用普通 `config.json` / `model.safetensors`，避免普通加载路径遗漏 positive 条件。

新保存的 `recap_policy.json` 使用 schema 2，记录 `numerics_profile`。部署旧 schema 1 checkpoint 时自动沿用 `local_pi05_v1`，保留旧 token、时间特征和反归一化行为；不会改写旧文件。**开始新训练**时，`PolicyTrainConfig.numerics_profile` 默认 `rlinf_openpi_v1`，包括用旧 RECAP 权重初始化下一轮；配置也可显式设为 `local_pi05_v1` 保留旧约定。模型与 processor 必须使用同一 profile，新产物自带该选择。这里的数值 profile 与 `precision_profile`（FP32/BF16 部署精度）是两个独立设置。

新训练的 `run.json` 和 checkpoint 元数据同时记录 `source_sampling_rule=source_weight_times_eligible_anchor_count`、`source_eligible_anchors` 和 `source_sampling_weights`；后者是乘过有效锚点数的未归一化来源权重。旧产物没有这个规则字段，可能采用此前各来源等概率的错误默认值；旧权重及清单不会被自动改写。

下一轮将 `initial_checkpoint` 指向该 RECAP checkpoint，并将 `tokenizer_path`、`normalization_path` 设为 `null`，使用其自带资产；协议、任务和记录 fps 必须一致。此操作是新一轮优化，重建 optimizer、学习率计划和采样器；**尚无精确恢复同一训练进度的 resume 入口**。保存的优化器/RNG 仅供排查。所有输出必须是输入目录外的新目录，原始数据和旧 checkpoint 保持只读。

**本地异步部署。** 专用入口 [`deploy_recap.py`](../../src/lerobot/async_inference_local/scripts/deploy_recap.py) 通过 `engine_factory=LocalRecapEngine` 复用现有本地生命周期、调度、暂停/复位和 guided RTC。它不导入远端 async runtime。将机器人参数保存在单独的 RECAP 配置文件中：

```bash
uv run --no-sync python -m lerobot.async_inference_local.scripts.deploy_recap \
  --config_path=/data/recap/local_deploy.json \
  --pretrained_name_or_path=outputs/recap/run-001/policy/checkpoint-00030000 \
  --inference.precision_profile=checkpoint \
  --inference.compile_model=false \
  --inference.image_mode=lerobot_float32 \
  --rtc.mode=guided
```

`fps` 必须等于训练数据记录 fps；状态/动作顺序、相机映射和 horizon 在加载时验证。默认使用 FP32、不编译；CUDA 可显式选择 `openpi`/`lerobot` BF16 profile 与 compile 参数。三种精度 profile 已通过 GPU 小网络测试，完整模型与编译后的部署仍需验证。tokenizer 必须使用 checkpoint 自带版本。推理始终 positive、scale=1，整个 chunk 立即还原为物理绝对动作；relative RTC 前缀按本次观测状态重新表示。命令与普通本地入口一致，启动后等待 `/start`，除非独立配置显式开启 `autostart`。

**远端部署与下一轮采集。** 专用服务端为 [`policy_server_conditioned_recap.py`](../../src/lerobot/async_inference/server/policy_server_conditioned_recap.py)：

```bash
uv run --no-sync python -m lerobot.async_inference.server.policy_server_conditioned_recap \
  --host=0.0.0.0 --port=8080 --fps=30 --rtc.mode=guided \
  --pi05_inference.profile=checkpoint --pi05_inference.compile_model=false
```

客户端仍可使用现有 `robot_client_recap` 采集入口，将 `pretrained_name_or_path` 设为**服务端本地** RECAP checkpoint 路径、`policy_type=pi05`、`rtc_mode=guided`、`resize_images_on_client=false`，并使 fps 与 checkpoint 一致。服务端返回经过清单校验的 RECAP artifact 身份；默认不跨连接复用权重。旧 `policy_server_recap` 继续用于普通 checkpoint 的采集指纹，不会自动切换到条件策略。首版策略未训练 RTC prefix，因此专用部署入口拒绝 trained RTC。部署代码已接通不等于真实机器人效果已经验证。

<a id="offline-7-验证范围"></a>
<a id="acceptance"></a>

### 8. 第六步：完整链路验收与隔离回归

[`test_end_to_end.py`](../../tests/datasets/recap/test_end_to_end.py) 从真实 LeRobot v3 格式的合成完整任务数据出发，顺序运行回报计算、两步 value 优化、value checkpoint 重载、优势标注、两步策略优化及策略 checkpoint 重载。优势来自实际训练后的 value 网络。测试还逐阶段核对 collection、协议、回报、value checkpoint 和优势产物身份，确认输入文件内容不变。

| 验收范围 | 验证内容 |
| --- | --- |
| 任务边界与监督 | 暂停帧保留用于 value、无优势标签；人工回 home 的末帧进入回报及策略训练；末尾动作 mask 为 4/3/2/1 个有效步，训练阈值与四个有效锚点的手算结果一致 |
| 实际训练与重载 | value 和策略权重确实更新；重载后的 value 输出与保存的标注值一致；策略输出有限的物理绝对动作 |
| 多来源图像组批 | [`test_policy_mixed_resolutions.py`](../../tests/datasets/recap/test_policy_mixed_resolutions.py) 验证同分辨率对照与 `8×8 + 8×16` 两源混合，完成实际策略优化、验证、checkpoint 重载及推理；[`test_policy.py`](../../tests/datasets/recap/test_policy.py) 核对 CPU/CUDA 图像数值与原 PI05 单样本预处理一致，并在缩放前拒绝非法原始图像 |
| 本地异步生命周期 | 真实小型策略运行于现有工作线程，启动及 RTC 预热完成后等待开始；暂停/复位撤销已完成但尚未提交的预测，恢复后使用新 generation 和空前缀，停止后线程及模拟机器人连接均释放 |
| 远端服务生命周期 | 通过实际 protobuf/pickle 载荷调用握手、观测和取动作接口；验证预热、普通/RTC 延迟校准、连续前缀、新 generation 清缓存、过期请求丢弃、重连重新加载及返回 checkpoint 身份 |
| 普通流程隔离 | 原有独立解释器检查继续阻断 RECAP 导入，核对 PI05/processor 注册表和普通 CLI 默认值；相关本地、远端及 DAgger 测试单独回归 |

只运行新增的连续链路验收：

```bash
PYTHONPATH=src uv run --no-sync python -m pytest \
  tests/datasets/recap/test_end_to_end.py -q -rs
```

该测试需要已有 Transformers 5.4–5.5 环境。网络尺寸在测试 fixture 中缩小，产物明确标记 `test_only`；部署测试只在测试进程中显式允许该标记，正式入口仍拒绝。机器人是内存模拟对象，远端接口在进程内调用，**没有连接 CAN、真实相机或跨机 gRPC 网络**。这些结果验证软件链路，不能证明完整预训练模型、训练收敛、目标机器时延或任务成功率。

完整 RECAP/协议/隔离测试入口：

```bash
uv run --no-sync pytest -q \
  tests/datasets/recap \
  tests/rl/test_recap_protocol.py \
  tests/async_inference/test_isolation_recap.py
```

测试覆盖真实 LeRobot v3 写入、跨分片索引、已有 RECAP 记录器兼容、RGB 图像和共享视频偏移、暂停/接管/间隙、回位裁剪、审核拒绝、源内容变化、只读输入、输出防覆盖、掩码梯度和普通入口隔离。测试使用合成观测和模拟机器人；用户真实数据的边界、图像质量及训练效果仍须在实际数据上验证。

第三步另覆盖手算 MC/N-step、训练尺度和阈值隔离、裁剪统计、null 标签、双点投影、真实 HF 小网络反向传播、padding 屏蔽、checkpoint 保存重载及完整 CPU 标注链路。HF 5 的小网络输出和关键梯度还与独立 HF 4.53.2 数值基准比较；基准生成器为 `tests/datasets/recap/value_reference.py`，在单独的 4.53.2 环境生成，不能用当前实现反算预期值。依赖缺失时小网络测试会 skip，必须报告；`test_only` checkpoint 默认被正式入口拒绝。CPU 小模型通过不表示真实预训练权重、GPU 训练、用户数据效果或机器人行为已验证。

2026-11-13 第三步验收为原项目环境 **95 passed, 5 skipped**、隔离环境 **100 passed**。第四步新增 **20 项测试**，涵盖标签错配/重复/缺失拒绝、负样本保留、条件丢弃边界、归一化和相对动作逆变换、真实小型 RLinf PI05 前后向、gradient checkpointing、无效目标替换为 NaN 后 loss/参数梯度不变、scale=1 正条件采样、一次优化更新和普通本地权重初始化。

第四步初次验收：上述 RECAP 测试在原项目环境 **111 passed, 9 skipped**（缺少 Transformers）；在 `/tmp/recap-value-env` 使用 Transformers 5.5.4，并加入 `test_pi05_rlinf.py`、`test_pi05_rlt.py`、`test_pi05_rlt_rtc.py` 后，**146 passed, 6 skipped**。其中 4 项因 CUDA 不可用跳过，2 个 RLT 专项模块因缺少 PEFT 跳过，不能将这些跳过项算作已验证。随后核查发现相对动作单步队列的参考状态错位，以及空相机占位键被强制读取，两项均已修复并增加回归测试。

修复后的二次核查新增 9 项测试，策略组件测试共 **29 passed**。覆盖 absolute/relative 两种动作、两行 batch 的状态变化、队列耗尽后的新参考、reset 清理、batch 大小变化拒绝、后处理失败重试、RTC 限制，以及新配置/已保存配置的空相机占位。原先第二步额外偏移 `0.4` 的复现现在与整块后处理结果完全一致；空相机占位在真实小网络中保持 false mask，并通过训练反向传播与采样。

同一套扩展回归为 **155 passed, 6 skipped**（4 项 CUDA、2 个缺少 PEFT 的 RLT 模块）；原项目环境的 RECAP/协议/隔离测试为 **115 passed, 14 skipped**（缺少 Transformers）。Ruff 检查及普通入口、PI05/RLinf 方法、processor 注册表隔离检查通过。二次核查范围内未发现新的可复现问题；项目依赖和普通流程未修改，真实预训练权重、用户数据、GPU 训练与真机效果仍未验证。

第五步验收（2026-11-13）：新增 14 项测试覆盖真实小网络两步优化、独立 checkpoint 重载与下一轮初始化、源文件不变、有效元素加权的手算梯度、数据源平衡采样、验证 RNG 隔离、CPU BF16/图像增强、统计/协议/测试模型拒绝、局部 CLI 覆盖默认值，以及本地/远端同输入输出一致和相对 RTC 前缀重定位。新增本地 RECAP 不导入远端 runtime 的隔离测试。

隔离 HF 5.5.4 环境的扩展回归命令与结果：

```bash
PYTHONPATH=src HF_DATASETS_CACHE=/tmp/recap-hf-datasets \
  UV_PROJECT_ENVIRONMENT=/tmp/recap-value-env \
  uv run --no-sync --cache-dir /tmp/recap-uv-cache python -m pytest \
  tests/datasets/recap tests/rl/test_recap_protocol.py \
  tests/async_inference/test_isolation_recap.py \
  tests/policies/pi0_pi05/test_pi05_rlinf.py \
  tests/policies/pi0_pi05/test_pi05_rlt.py tests/policies/pi0_pi05/test_pi05_rlt_rtc.py \
  tests/async_inference/test_policy_server_recap.py tests/async_inference_local -q -rs
```

结果 **389 passed, 7 skipped**：沙箱内 CUDA 不可见跳过 5 项，缺少 PEFT 跳过 2 个 RLT 模块。其中新增 RECAP CUDA 项随后在沙箱外单独运行，**1 passed**，验证了真实 GPU 小网络 BF16 训练及 checkpoint/lerobot/openpi 三种推理精度 profile。原环境 RECAP/协议/隔离回归 **120 passed, 24 skipped**（23 项缺少 Transformers、1 项沙箱内 CUDA 不可见）。首次扩展回归中两项 DAgger 测试因默认 HF 缓存目录只读失败，改用 `/tmp` 缓存后通过。Ruff、格式检查和入口 `--help` 检查通过。以上结果不代表完整预训练模型训练、GPU 编译性能、用户实际数据效果或真机动作已验证；普通项目依赖未改动。

第六步验收（2026-11-13）：新增连续链路测试 **4 passed**；原项目环境的 RECAP/协议/隔离回归 **120 passed, 28 skipped**（27 项缺少 Transformers、1 项沙箱内 CUDA 不可见）。隔离 HF 5.5.4 环境中，下面的扩展回归在沙箱外为 **640 passed, 2 skipped**，包含实际执行的 5 项 CUDA 小网络测试；跳过的是缺少 PEFT 的两个 RLT 模块，仍不计为已验证。

```bash
PYTHONPATH=src HF_DATASETS_CACHE=/tmp/recap-hf-datasets \
  UV_PROJECT_ENVIRONMENT=/tmp/recap-value-env \
  uv run --no-sync --cache-dir /tmp/recap-uv-cache python -m pytest \
  tests/datasets/recap tests/rl/test_recap_protocol.py \
  tests/async_inference/test_isolation_recap.py \
  tests/policies/pi0_pi05/test_pi05_rlinf.py \
  tests/policies/pi0_pi05/test_pi05_rlt.py tests/policies/pi0_pi05/test_pi05_rlt_rtc.py \
  tests/async_inference_local \
  tests/async_inference/test_policy_server_recap.py \
  tests/async_inference/test_policy_server_deployment.py \
  tests/async_inference/test_robot_client_deployment.py \
  tests/async_inference/test_deployment_startup.py \
  tests/async_inference/test_deployment_request_lifecycle.py \
  tests/async_inference/test_robot_client_recap.py tests/async_inference/test_piper_hil_recap.py \
  tests/async_inference/test_policy_server_dagger.py \
  tests/async_inference/test_robot_client_dagger.py tests/async_inference/test_piper_hil_dagger.py -q -rs
```

首次扩展运行在沙箱内到 **464 passed, 7 skipped** 时，因 3 项既有测试不能绑定 `127.0.0.1` 的临时端口而停止；允许本机回环端口后，上述完整重跑通过。新远端 RECAP 测试验证的是进程内 RPC；已有普通部署测试另验证真实 gRPC 回环，两者都未连接硬件。新增测试最初还修正了一处清理断言：服务端停止后线程引用被清空，而非继续持有已停止的线程对象；运行实现没有因此修改。Ruff 和格式检查通过，本轮未发现新的可复现运行错误，改动仅涉及独立验收测试和文档。

混合分辨率修复（2026-11-13）：后续核查发现独立策略 processor 在 resize 前堆叠原始图像，合法的双来源数据会在首个混合 batch 失败。新增处理器数值测试和真实训练回归均先复现该错误，再改为逐张 resize/pad 后组批。沿用上面第五步扩展回归命令（RECAP/协议/隔离、PI05 RLinf/RLT、本地异步及旧 RECAP 服务端），结果 **402 passed, 9 skipped**；其中 7 项因沙箱 CUDA 不可见跳过，2 个 RLT 模块缺少 PEFT。沙箱外补跑新增 CPU/CUDA 数值比对、已有 RECAP CUDA 训练/精度 profile 和整个 PI05 RLinf 测试文件，**35 passed，无跳过**，覆盖上述 7 项 CUDA 测试。原项目无 Transformers 环境为 **125 passed, 34 skipped**。Ruff 与格式检查通过。此次运行代码仅修改独立 RECAP processor，未修改普通流程；未进行完整模型训练或真机验收。

采样与颜色增强对齐修复（2026-11-13）：6 个针对性用例先复现旧错误，再在修复后全部通过，覆盖默认/显式来源权重、空来源与 collection 映射、固定上游颜色输出和 batch 内其他图像独立性。重新执行 RECAP 全部测试、协议/隔离、PI05 RLinf/RLT、本地异步和 `test_policy_server_recap.py`，结果 **413 passed, 15 skipped**，包含真实小网络的回报 → value → 优势 → 策略训练 → checkpoint → 本地及进程内远端推理；13 项因沙箱无法访问 CUDA 跳过，2 项缺少 PEFT。对固定 RLinf value 和 `rlinf-openpi==0.1.1` 的实际增强函数额外进行了 24 组 CPU 数值比较（16/224 像素、普通/腕部相机、3 个 seed），最大绝对误差为 0。Ruff 与格式检查通过。本次运行实现修改仅位于独立 RECAP 包，未改普通训练、PI05、RLT 或部署入口；未进行完整模型训练或真机验收。

<a id="recipe-differences"></a>

### 9. 与 RLinf 完整运行配方的差异

“算法逻辑对齐”指奖励、value 目标、优势公式和策略条件路由按固定版本实现；“完整运行配方一致”还要求训练数据、更新预算、预训练权重、输入处理、数值精度、采样随机序列和恢复方式一致。本地实现不能据此宣称复现了同一实验或同等机器人成功率。

| 项目 | 固定版本 RLinf | 本地 RECAP 与实际影响 |
| --- | --- | --- |
| Value 训练量 | 示例是 30000 epoch、`max_steps=-1`；验证/保存间隔 500/3000，8000 只是 constant 调度器参数 | 已同步默认上限、间隔及单进程每 epoch 的完整 batch 规则，保存解析后的预算与消费量。数据集帧数和显式配置仍决定实际训练量；旧配置的 `steps` 上限仍有效，没有执行完整 30000 epoch 训练 |
| 数据组成 | 接受 SFT demonstration 和 rollout；示范数据在策略阶段强制为正条件 | 当前只接受审核后的 schema 2 rollout，尚无普通 SFT 混合适配器。人工接管仍按 rollout 优势打标，不等同于 demonstration；示范/回放比例和样本分布可能不同 |
| 执行环境与精度 | Ray/FSDP worker，示例使用 `no_shard`；value 指定 BF16，并有配套 OpenPI/Transformers 环境 | 本地单进程、FP32 参数配合可选 BF16 autocast、HF 5 适配。优化目标可对齐，但显存、吞吐、舍入和梯度归约路径不等价，未证明完整训练数值逐位一致 |
| PI05 与机器人输入 | 示例采用 OpenPI `pi05_libero` 的资产和变换 | 本地复用已有 PI05/Piper 的相机、状态/动作顺序、相对动作和归一化资产；完整 OpenPI 变换未逐项证明等价，也没有锁定相同的完整预训练权重内容 |
| 采样与恢复 | 混合数据集按源长度加权，使用 NumPy、epoch 和 worker 的随机序列；runner 有恢复入口 | 本次已修正采样概率，但本地 Torch 采样器不保证相同抽样顺序。checkpoint 为独立格式；支持下一轮初始化，尚无恢复同一采样进度的精确续训入口 |
| Piper 任务边界 | 由上游具体数据集的 episode 和动作语义决定 | 按已确认约定保留人工回 home，剔除无效动作监督并检查切段/时间间隙，阈值只由有效训练锚点确定。这些是明确的数据适配，不应为了形式相同取消 |

训练停止条件见固定的 [value 配置](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/examples/offline_rl/config/recap_value_model_sft.yaml#L29)及 [SFTRunner](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/rlinf/runners/sft_runner.py#L200)。采样依据见 [ReCapMixtureDataset](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/rlinf/data/datasets/recap/common.py#L83)和 [FSDPCfgWorker](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/rlinf/workers/sft/fsdp_cfg_worker.py#L243)。新增源码和 OpenPI 发布包的 SHA-256 已记录到 [参考锁文件](../../examples/offline_rl/config/recap/rlinf_reference.lock.json)，核对时未安装或启用 RLinf 运行环境。

采样概率与图像对比度属于实现错误，已直接修正；Value 预算现也已按要求同步默认设置。上表仍保留的差异需单独定义实验目标，不能全部笼统称为算法错误。仅就上述采样/增强修复与预算同步，原始数据、审核视图及回报产物无需重做；若已有使用旧实现训练的结果，要使结果包含修复，需要在新目录重新训练 value、重算优势并训练策略，修改代码不会追溯改变旧权重。

预算对齐验证（2026-11-13）：将 120 组数据量/停止上限组合与 SHA-256 验证后的上游 `SFTRunner.set_max_steps`、`FSDPValueSftWorker.get_max_steps_per_epoch` 实际方法直接比较，均一致（数据量足够组成一个全局 batch）。新增测试覆盖真实小模型跨 epoch 训练、尾部丢弃、步数上限提前结束、最后一步验证/保存、累计样本量、旧 `steps` 配置、零更新及小数据提前拒绝。RECAP/协议/隔离、PI05 RLinf/RLT、本地异步及旧 RECAP 服务端扩展回归 **457 passed, 15 skipped**，跳过项为 13 项 CUDA 不可用及 2 项缺少 PEFT；Ruff 与格式检查通过。运行代码仅修改独立 RECAP value trainer，未启动完整模型训练或真机验证。

<a id="sft-mixture-explanation"></a>

#### 后续对齐项：SFT 示范与 rollout 混合

这是后续对齐建议中的第三项，不是前面六阶段实现中的“第三步”。**当前仍未接入普通 SFT 数据**；现有来源混合权重只能混合已审核的 schema 2 rollout，不能通过给普通数据目录加一个 `type=sft` 就使用。

SFT demonstration 指经过确认的、完整成功的示范轨迹，例如人工从任务开始操作到物体放置完成，再回 home。Rollout 指当前策略的一次完整任务尝试，可以成功、失败，也可以经过人工接管才成功。两者都可能包含人工动作，区别在于数据的用途与质量约定；接管标志本身不能证明动作应被当作可靠示范。

固定 RLinf 的处理顺序如下：

| 阶段 | SFT demonstration | Rollout（含人工接管） |
| --- | --- | --- |
| 回报 | 上游将 `type=sft` 的整轮视为成功，按每帧奖励计算 MC 回报 | 根据真实成功/失败结果计算 MC 回报 |
| Value | 同样拟合每帧的回报目标；不会把所有 value 设为 1 或 0 | 拟合相应回报目标 |
| 优势标签 | 仍计算连续优势、参与合并分布的阈值计算，最后将布尔标签强制为正 | 连续优势 `>=` 合并分布的 70 分位阈值才为正 |
| 策略训练 | 使用正条件；仍有 10% 的概率去掉条件 | 正样本同左；负样本也参与训练，但使用无条件输入 |

阈值先由混合的连续优势计算，随后才覆盖 SFT 布尔标签。接入本地时，仍须限定在合法的训练锚点拟合阈值，验证/测试只复用；无效动作继续屏蔽。因 SFT 强制为正、且阈值比较包含并列值，混合后的正样本比例不必是 30%。这一规则给正条件策略保留已确认的成功示范，但示范若错误或不符合当前任务，也会被当作正样本学习，收益须通过验证与机器人实验判断。

混合权重是每帧的来源倍率。上游默认长度平衡时，来源概率为 `P(i)=w_i × N_i / sum(w_j × N_j)`。例如 2 万个可用示范锚点与 8 万个 rollout 锚点：两者权重都为 1 时约为 20%/80%；示范权重为 4、rollout 为 1 时约为 50%/50%。这只是概率换算示例，未替当前任务选定比例。Value 与策略的可用帧集合不同，后续适配应分别记录各阶段的来源数量和采样概率。

接入需要独立的 SFT 读取与审核适配器，将相机键、关节顺序、角度/夹爪单位、动作相对/绝对语义、fps 和归一化约定对齐，再生成新的 RECAP 索引、回报及标签产物；普通 SFT 训练入口和源数据不修改。当前任务要求回 home：若历史示范在放下物体后结束，不能直接宣称它完成了当前完整任务；须先补齐相应数据或另行明确不同任务的协议。普通 DAgger 纠正片段若缺少任务起点、终点和结果，也不能仅因是人工操作就伪装成成功示范。

对应上游代码：[SFT 的成功回报约定](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/examples/offline_rl/advantage_labeling/recap/process/compute_returns.py#L164)、[先合并优势计算阈值](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/examples/offline_rl/advantage_labeling/recap/process/compute_advantages.py#L1085)、[最后覆盖 SFT 标签](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/examples/offline_rl/advantage_labeling/recap/process/compute_advantages.py#L907)。

<a id="numerical-alignment"></a>

### 10. 固定输入的独立数值验收

2026-11-13 完成配方对齐工作的第一步：固定权重、输入、flow 噪声、时间和条件路由随机数，比较上游与本地的预处理、前向、全部梯度和一次**非零学习率** AdamW 更新。随后修复验收发现的 quantile 和时间嵌入差异；运行实现只修改独立 RECAP 包，普通 PI05/RLT 与部署入口未改。

参考侧与被测侧使用不同实现。策略参考由 [policy_reference.py](../../tests/datasets/recap/policy_reference.py) 在隔离的 Transformers 4.53.2 环境中执行锁定 RLinf CFG 方法及 `rlinf-openpi==0.1.1` 的实际网络、预处理和 tokenizer 方法；先校验源码、wheel 和安装的五个 Transformers 替换文件。价值参考由 [value_reference.py](../../tests/datasets/recap/value_reference.py) 在**未应用 OpenPI 替换文件**的另一套 HF 4.53.2 环境中执行锁定的 `ValueCriticModel`/`ValueExpert` 方法，包括上游的零权重反向连接。两者都不导入本地 `lerobot`；本地测试使用 HF 5.5.4 和实际 RECAP 组件。

为使验收可在 CPU 上重复运行，参考使用缩小的真实网络、确定性的合成权重和小型 Gemma 格式 SentencePiece tokenizer；未使用完整预训练权重或生产 tokenizer 资产。模型计算方法保留上游实现，测试适配项记录在 [策略参考清单](../../tests/fixtures/recap_policy/manifest.json)。固定输出、完整梯度和更新后的权重保存在 `tests/fixtures/recap_policy/` 与 `tests/fixtures/recap_value/`，普通测试无需下载或安装上游运行环境。

| 验收内容 | 本次覆盖 |
| --- | --- |
| 图像与数值输入 | 横图、竖图及超过 224 像素的图像，Torch resize/pad、两路相机与缺失相机 mask、训练增强、state/action quantile、6 个关节的相对动作及绝对夹爪、动作逆变换 |
| 提示与路由 | 任务清理、状态离散化、普通/正优势 token 及 attention mask；同批包含正条件、正样本去条件、负样本无条件三条路径 |
| 策略 | 全 32 维有效输入直接对照上游原始 loss；7 维 Piper 输入则对上游 velocity 施加相同的有效动作目标，再比较 loss、全部梯度、裁剪和 AdamW 更新 |
| 实际策略训练器 | 调用 `policy_update` 累积 3 个 microbatch，分别有 28、14、7 个有效动作元素；更新与独立参考的整体有效元素均值一致 |
| Value | 图像/文本两阶段 KV 前向、201-bin logits/value、分类 loss、全部梯度、梯度裁剪和不同 backbone/head 学习率的 AdamW 更新 |

不能把 Piper 的 masked loss 与上游未经屏蔽的全元素均值直接要求相等。例如固定 7 维样例中，Piper 目标为 `1.6174035`，上游原始全 32 维目标为 `1.1004833`；测试同时保留两者，明确前者是已约定的动作有效性适配。

修复后，默认 `rlinf_openpi_v1` 策略的 CPU FP32 对照最大绝对误差如下。参考侧也从原始输入执行上游 Normalize，确认双方接收相同的归一化状态/动作。逐张量断言之外还检查参数确实变化，避免 warmup 第一步学习率为 0 导致“更新一致”的空验收。

| 样例 | loss | 全部梯度 | 一次更新后的参数 |
| --- | ---: | ---: | ---: |
| 32 维、全部有效 | 0 | `4.88e-8` | `3.84e-7` |
| 7 维、部分动作无效 | 0 | `3.58e-7` | `9.20e-7` |
| 7 维、开启训练增强 | `2.38e-7` | `3.87e-7` | `2.77e-7` |
| 时间嵌入敏感样例 | 0 | `4.84e-8` | `1.81e-7` |

两项差异的修复方式：

- [RECAP 专用 normalizer/unnormalizer](../../src/lerobot/policies/pi05/rlinf/recap/normalization.py) 对分母始终加 `1e-6`，同时匹配上游除法/乘法顺序。训练输入、部署动作逆变换和 RTC 前缀复用这套实现。本次原始输入的状态/动作归一化和边界 token 均与上游精确相等；原先第 128 档的边界现在与上游同为第 127 档。另测零范围、极小范围和 padded action 逆变换。
- [RECAP 网络子类](../../src/lerobot/policies/pi05/rlinf/recap/modeling.py) 只覆盖 `embed_suffix`，使用 OpenPI 的 FP64 时间特征计算和运算顺序，再转换到投影精度；复用现有网络、权重布局、采样与 RTC。固定样例时间特征误差为 0；敏感样例的参数误差从修复前约 `4.16e-6` 降为 `1.81e-7`。已删除此前 `5e-6` 的特殊容差，全部策略参数更新统一检查 `atol=1e-6`。

旧 profile 保留原始 PI05 类与 processor，新增隔离检查确认共享方法/注册表未替换。已有 schema 1 checkpoint 的推理结果与普通 PI05 原行为一致；默认新训练可读取相同权重并切换到新 profile，源产物内容不变。仅针对这两项修复，已有统计量、审核数据、returns、value 和优势标注无需重做；要获得按新约定训练的策略，应在新目录运行策略优化。当前结果只说明所列固定样例下的计算一致性，不证明全尺寸预训练模型、GPU/BF16 长训练、全部 OpenPI 数据变换或真机成功率一致。

日常验收在已安装本地 Transformers 依赖的环境中运行：

```bash
PYTHONPATH=src uv run python -m pytest \
  tests/datasets/recap/test_policy_alignment.py \
  tests/datasets/recap/test_offline_stages.py -q
```

初次数值验收新增 8 项测试，结果为 421 passed、15 skipped。两项数值修复先由收紧后的测试复现，再通过修复消除；另增 6 项覆盖零/小范围 quantile、旧 profile、旧 checkpoint 推理及新训练切换、非法 profile 拒绝。在隔离 HF 5.5.4 环境重新执行全部 RECAP、协议/隔离、PI05 RLinf/RLT、本地异步和 `test_policy_server_recap.py` 回归，结果为 **427 passed, 15 skipped**（13 项沙箱内无法访问 CUDA，2 项缺少 PEFT），Ruff 与格式检查通过。普通 PI05、原 RLinf/RLT 和共享 normalizer 源文件哈希与修改前一致。跳过项目不计为本轮已验证。

需要重新生成参考时，先按照 [锁文件](../../examples/offline_rl/config/recap/rlinf_reference.lock.json) 准备源码缓存：`policy_model.py` 对应 `openpi_cfg_action_model.py`，`value_critic.py` 对应 `modeling_critic.py`，保留 `value_expert.py` 和 wheel 的原名。两个参考环境均使用 HF 4.53.2；策略环境还需要 SentencePiece、兼容的 Tokenizers，并仅在该隔离环境应用 wheel 中的 `transformers_replace/` 文件。不要覆盖当前项目的 Transformers。以下 `/path/to/...` 是要替换的环境/缓存路径；策略输出要求是新目录，审阅差异后再替换测试产物；value 命令会更新其固定测试产物。

```bash
UV_PROJECT_ENVIRONMENT=/path/to/policy-reference-env uv run --no-sync \
  python -m tests.datasets.recap.policy_reference \
  --sources /path/to/reference-cache --output /tmp/recap-policy-new

UV_PROJECT_ENVIRONMENT=/path/to/value-reference-env uv run --no-sync \
  python -m tests.datasets.recap.value_reference --sources /path/to/reference-cache
```

</details>

<a id="protocol"></a>

## 首版固定协议：版本、奖励、回 home 与动作有效性

<details>
<summary>展开首版固定协议：版本、奖励、回 home 与动作有效性</summary>

2026-11-12 固定协议 `piper_recap_rlinf_v1`。第一步实现配置校验、参考源码锁定和数据审核模板；第二步实现 schema 2 rollout 的独立[数据检查与适配](#offline)，包括审核清单校验、动作 mask 和 N-step 连续性索引。2026-11-13 第三步实现回报计算、独立价值训练和优势标注，第四步实现独立策略条件、标签连接和掩码 loss 组件，第五步接通独立策略训练、checkpoint 与部署入口。单独的配置校验不能证明已有数据符合约定。

<a id="protocol-1-参考版本与隔离边界"></a>

### 1. 参考版本与隔离边界

算法参考固定为 RLinf 提交 [`cce237cbe8ae6f2887766056998369e1694bbbfd`](https://github.com/RLinf/RLinf/tree/cce237cbe8ae6f2887766056998369e1694bbbfd)，采用该版本的离线 RECAP 示例配置和对应实现。后续不从浮动的 `main` 混入其他默认值。

| 文件 | 用途 |
| --- | --- |
| [rlinf_reference.lock.json](../../examples/offline_rl/config/recap/rlinf_reference.lock.json) | 已核对文件的固定链接、SHA-256、检索日期及本地 PI05 后端参考版本；第三步补充处理器、训练 worker 和依赖配置 |
| [protocol_v1.json](../../examples/offline_rl/config/recap/protocol_v1.json) | 完整算法参数和 Piper 数据约定 |
| [configs.py](../../src/lerobot/rl/recap/configs.py) | 独立配置类型、严格加载、配置指纹及校验入口 |
| [dataset_review.example.json](../../examples/offline_rl/config/recap/dataset_review.example.json) | 未填写的数据审核模板，不是可直接训练的数据清单 |

现有 `pi05/rlinf/` 网络的来源提交为 `061c4cce80bbab998ef90585475d3f51290a2dfa`，与本次算法参考版本不同。保留已有网络和 RLT 行为，后续 RECAP 扩展通过显式接口适配。源码锁文件没有锁定模型权重或完整训练环境；训练前还需记录实际权重 revision/内容指纹、依赖版本和优化配置。

策略扩展位于 `pi05/rlinf/recap/`，可以复用现有 PI05 网络。**RLinf 的 RECAP value 是独立的 SigLIP2 + Gemma3-270M + Critic Expert 网络**；不能把现有 PI05 加一个 value head 就称为同结构复现。其配置指定 SigLIP2 SO400M patch14/224、`gemma_1m` critic expert，通用类的默认 expert 与此不同。第三步已在该子包实现独立网络和本地 checkpoint；已验证小网络的数值适配，真实预训练权重载入和 GPU 训练仍需实际验证。[参考 value 配置](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/examples/offline_rl/config/model/recap_value_model.yaml)、[网络实现](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/rlinf/models/embodiment/value_model/recap/value_expert.py)

普通训练、Deployment、本地异步部署、DAgger 和 RLT 不读取这些配置。第一步不修改采集状态机、普通数据读取器或 PI05 loss，不启动机器人，不转换已有数据。

<a id="protocol-2-固定的算法配方"></a>

### 2. 固定的算法配方

| 项目 | 首版约定 |
| --- | --- |
| 每步奖励 | 普通记录帧 `-1`；最后一帧成功为 `0`、失败为 `-300`，替换该帧的 `-1` |
| 折扣 | `gamma=1.0` |
| Value 输出 | `201` 个等间距 atoms，支持区间 `[-1, 0]`；预测为分布期望 |
| Value 目标 | 归一化 Monte Carlo return，投影到相邻两个 atoms，以交叉熵训练；越界裁剪并报告数量 |
| Value 输入 | 图像、任务文本，`include_state=false`；state、结果、帧号、剩余时长等均不作为 value 输入 |
| 优势窗口 | `N=10` 个记录帧，真实任务结束后 bootstrap 为 `0` |
| 正优势标签 | 训练混合数据中有效策略锚点的第 70 百分位数，`I = (A >= threshold)` |
| 人工接管帧 | rollout 中不因 `intervention=true` 直接覆盖成正标签 |
| 完整 SFT 示教 | 显式标为 `dataset_type=sft` 的数据在阈值计算后强制正标签；不能据此把纠正片段当作完整示教 |
| 策略条件路由 | `positive_only_conditional=true`；正样本以 `0.1` 概率丢弃优势条件，负样本全部走无条件分支 |
| 条件文本 | 在任务文本后附加 `\nAdvantage: positive`；条件与无条件输入分别 tokenize |
| 首版推理 | 正条件，`guidance_scale=1.0`；专用配置 `backend=rlinf, use_rlt=false` |

2026-11-13 根据固定源码实际输入更正 `include_state`：上游 YAML 虽有 `include_state=true`，但 `ValueDataset.__getitem__` 不输出 state，critic 明确按图像/文本构造前缀。此前协议将配置字段误当成生效输入；经用户确认，v1 更正为 `false`，有效指纹改为 `sha256:531f823866ba1b8fa7c83eeb0ccaf22216492de24e597fe23b2fa8cb862df0c1`。旧指纹的审核清单、prepared 和后续产物均被拒绝，需重新生成或人工复核，不自动迁移。

奖励与 N-step 参数分别取自[回报配置](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/examples/offline_rl/config/recap_compute_returns.yaml)和[优势配置](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/examples/offline_rl/config/recap_compute_advantages.yaml)。Value 采用[训练配置](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/examples/offline_rl/config/recap_value_model_sft.yaml)和[分类目标实现](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/rlinf/models/embodiment/value_model/recap/modeling_critic.py#L473)。策略以[示例 YAML](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/examples/offline_rl/config/cfg_rl_openpi.yaml#L56)覆盖后的参数为准，不采用通用模型类的其他默认值；路由与文本见[模型函数](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/rlinf/models/embodiment/openpi_cfg/openpi_cfg_action_model.py#L107)和[策略数据处理](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/rlinf/data/datasets/recap/cfg_model.py#L160)。

<a id="protocol-同一尺度上的-returnvalue-和-advantage"></a>

#### 同一尺度上的 return、value 和 advantage

设审核后任务共有 `T` 帧，索引为 `0..T-1`。原始帧索引另外保留，供追溯与标签关联。

```text
r[t] = -1                         (t < T-1)
r[T-1] = 0 if success else -300
G[t] = r[t] + gamma * G[t+1]       (G[T] = 0)

s = abs(min(G over selected training episodes)) > 0
normalized_return[t] = G[t] / s
raw_return_max = 0                (固定上界，不用样本观测最大值替代)

k = min(10, T-t)
R_k[t] = sum(gamma**j * r[t+j] for j in 0..k-1)
V_next = 0 if t+k == T else V(o[t+k])
A[t] = R_k[t] / s + gamma**k * V_next - V(o[t])
```

Value 训练目标在投影前裁剪到 `[-1,0]`，原始 return 和优势计算的 `R_k/s` 不因此被改写。归一化尺度只由已选定的训练 episode 计算，记录在快照产物中，验证集和测试集复用；退化的 `s=0` 数据拒绝进入训练。跨越非法边界的 N-step 不使用上述公式，见下节。

这里存在需要显式处理的上游细节：[value 数据处理](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/rlinf/data/datasets/recap/value_dataset.py#L173)使用 `x/abs(return_min)`，[优势脚本](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/examples/offline_rl/advantage_labeling/recap/process/compute_advantages.py#L501)使用 `(x-return_max)/(return_max-return_min)`。当 `return_max=0` 且尺度非零时二者一致；全失败数据的观测最大回报可能小于零，直接传入该值会使尺度不一致。本协议因此固定原始回报上界为零。这是本地明确的数值约束，不能声称上游对任意统计量均自动保证一致。

四帧例子的奖励和回报分别为：成功 `[-1,-1,-1,0] → [-3,-2,-1,0]`；失败 `[-1,-1,-1,-300] → [-303,-302,-301,-300]`。已用锁定版本的[回报函数](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/examples/offline_rl/advantage_labeling/recap/process/compute_returns.py#L54)核对。到任务真实末尾时使用较短的 `k` 和零 bootstrap，不复用最后一帧 value 充当结束后的 value。[上游 N-step 实现](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/examples/offline_rl/advantage_labeling/recap/process/compute_advantages.py#L770)

<a id="protocol-阈值与条件路由"></a>

#### 阈值与条件路由

首版每个训练混合数据集只允许一个任务定义，以该集合计算一个阈值；混合任务需另行定义协议。分位数使用 `linear` 插值和包含等号的比较，有并列值时正标签比例可能超过 30%，不再随机截断到恰好 30%。例如 `[-1,0,0,0,1]` 的阈值为 `0`，正标签占 80%。[阈值源码](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/rlinf/algorithms/offline/process/advantage.py#L33)

阈值只使用训练拆分中具有有效 N-step 优势且至少一个有效动作目标的锚点，不使用验证/测试集重新估计。按 episode 拆分，不能把同一任务轨迹的相邻帧分到不同拆分。上游脚本按所配置集合的标注行统计；这里排除无效策略锚点是针对 Piper 数据的显式适配。

Rollout 的负优势样本仍训练无条件策略。人工接管帧保留 `intervention` 来源标记，不仅凭此标记强制为正。上游另有明确的 **SFT 数据集级覆盖**：先把各数据集连续优势合在一起计算阈值，再将 `dataset_type=sft` 的 indicator 全设为 true。首版以 `force_demo_positive=true` 保留这条规则；它只适用于显式审核为完整成功 SFT 示教的数据，不等于把所有人工帧设为正。[SFT 标签覆盖源码](https://github.com/RLinf/RLinf/blob/cce237cbe8ae6f2887766056998369e1694bbbfd/examples/offline_rl/advantage_labeling/recap/process/compute_advantages.py#L903)

混合 SFT 数据时，上述分位数决定 rollout 标签，最终整体正标签比例还会受到 SFT 覆盖的影响。数据类型必须随输入清单保存，不能从 `intervention` 的真假自动推断。配置不额外开启 RLT，也不将策略训练替换为只保留正样本的 BC。

第四步的 `RecapPI05Policy` 已实现锁定路由：`positive & (uniform > 0.1)` 选择 positive 提示，其余样本使用无条件提示；推理固定 positive、scale=1，等价于只计算条件分支。`RecapPolicyProcessor` 在原始任务后追加 `\nAdvantage: positive`，再分别调用本地 PI05 的状态提示格式和 tokenizer，超长提示直接报错。策略仍包含离散化状态；value 的 `include_state=false` 不适用于策略输入。

动作监督沿用本地 PI05 的实际动作维度，额外屏蔽无效时间位置，按整个 batch 的有效动作元素数归一化。由于 action expert 内部有跨位置注意力，无效目标在构造 flow 输入前也清零。这是对 Piper 数据的显式适配，上游原始 CFG loss 是全元素均值。第四步复用本地 PI05 的图像预处理、提示格式和归一化；第五步接入训练配方、图像增强和 checkpoint 导出，没有证明与上游 OpenPI 的全部 transform/精度数值逐位相同。当前组件拒绝 RLT、历史观测和 RTC 前缀训练混用；已实现独立本地和远端 guided RTC 部署入口，真机效果尚未验证。

<a id="protocol-3-piper-任务与采样语义"></a>

### 3. Piper 任务与采样语义

<a id="protocol-回-home-与真实终点"></a>

#### 回 home 与真实终点

用户已确认：**人工回 home 属于任务，保留到回位完成**。默认 `manual_home=part_of_task`，任务说明需要覆盖操作和回位两个目标。成功任务必须同时完成操作与回位；操作失败后完成回位仍是失败。

每轮必须审核 `start_frame_inclusive`、`end_frame_inclusive`、`outcome`、`home_completed` 和 `home_completion_frame`。成功轨迹结束帧应选为确认回位完成的记录帧，排除回位后等待按 S/F 的尾段；不能裁掉回位动作。失败轨迹若完成回位，同样保留到完成；若在回位前就结束本轮，需要明确失败终点及未完成回位的事实。没有录到完成帧的旧数据不能虚构末帧或沿用不满足当前定义的成功标签。

这是离线选取范围，第一步不改变采集端保存行为，不改写原始 sidecar，也不自动把“最后一个有效动作”当成任务终点。配置支持显式 `exclude_reset` 供不同任务定义使用，但切换会改变指纹，不能与当前回位属于任务的数据混成一套约定。

<a id="protocol-已知的动作对齐限制"></a>

#### 已知的动作对齐限制

当前采集自主段保存观察读取完成时最近下发的控制目标，人工段保存所选接管器提供的专家目标；它们并非原始策略 chunk，也不是严格同步的“执行前状态 → 新动作”。当前数据适配必须要求确认这一来源语义，不能仅通过重命名字段就宣称与 RLinf 环境转移完全等价。`action_valid=true` 表示有可用控制目标，不证明机器人已物理到达该目标。[现有采集实现](../../src/lerobot/async_inference/client/recording/rollout_recap.py)

使用这些数据进行条件模仿学习仍需验证这种对齐方式的影响。若后续需要严格的决策前观察与执行窗口关联，应增加新的采集 schema，在独立 RECAP 路径实现，不能静默修改本协议中旧数据的含义。

<a id="protocol-暂停阶段切换与时间间隙"></a>

#### 暂停、阶段切换与时间间隙

首版奖励单位是**记录帧**，`N=10` 同样指 10 个记录位置，不是 10 个 policy chunk 或 60 Hz 控制命令。此选择沿用参考配方的离散步定义，不是按真实秒数惩罚耗时。`recap.elapsed_s` 用于检查连续性和报告耗时，不隐式将奖励改为 `-delta_t` 或折扣改为 `gamma**delta_t`；同一训练集合必须使用相同名义采样 fps。

| 数据情况 | Return / value | 策略目标与 N-step |
| --- | --- | --- |
| 有效自主或人工控制帧 | 保留任务范围内的帧 | 按连续性规则参与监督；回位人工动作也适用 |
| 暂停 / 首个命令前，`action_valid=false` | 保留已录到的帧和每帧代价 | 占位 action 不参与 loss，不作为策略锚点 |
| segment / generation 变化 | 不把完整任务拆成多个成功 episode，MC return 仍关联同一结果 | chunk 不跨界；N-step 若跨界则不生成该锚点的有效 indicator |
| 长采样间隙 | 只对已有帧计数，不补造转移、奖励或观测 | 跨间隙窗口无效，不能当成任务终止后设 bootstrap 为零 |
| 真正任务结束后的 padding | 不增加任务帧或代价 | padding 动作不监督；真实末尾允许 `k < N` 和零 bootstrap |

`recap.elapsed_s` 必须有限且严格递增，以其差值计算 `delta_t`。首版以 `delta_t > max_gap_factor / nominal_fps` 标记长间隙，默认 `max_gap_factor=2.0`；这是本地容差，需要随产物记录，不是论文参数。物理接管转换和程序复位期间未采集的时间不补算奖励，所以记录帧回报不能用于声称严格复现真实耗时目标。

第二步适配器逐个动作位置构造 mask：同一 episode、segment、generation，连续时间范围，且该位置 `action_valid=true`，才可监督；首次非法边界后的目标全部失效，不能越过边界恢复拼接。policy 视图跳过空目标及无效 N-step 锚点，独立 loss helper 按有效元素数归一化；第五步专用训练器已接入，并按全部 microbatch 的总有效元素数归一化累积梯度。N-step 到 bootstrap 观测的整个窗口也须满足连续性和有效动作要求；边界仅取消这段优势标注资格，不重写完整任务的结局。暂停帧保留用于 value 目标，策略 loss 则不使用。

<a id="protocol-4-输入审核与产物约定"></a>

### 4. 输入审核与产物约定

第二步适配输入为当前 RECAP schema 2 的完整任务数据。数据检查已实现下述结构、身份和边界约束；回报/价值/优势字段仍留给后续阶段：

- `meta/recap/<rollout_id>.json` 必须为已提交记录，episode 唯一，结果仅为 `success/failure`，布尔 success、帧数和任务说明互相一致；故障、取消及结局未知的片段不推断成失败或成功。
- 根据 LeRobot v3 episode 索引聚合全部分片，验证 frame 唯一且连续，再应用人工审核范围；不能把每个 Parquet 文件的末行当成 episode 末尾。
- [审核模板](../../examples/offline_rl/config/recap/dataset_review.example.json)中的任务边界 `null` / `reviewed=false` 必须替换成真实审核结果，顶层 `status` 改为 `reviewed`。第二步可以从源数据生成带实际身份的草稿，再验证填写的清单；回报统计量此时仍保持 `null`。原始 outcome 若不符合当前任务定义，必须人工复核并在 `review_notes` 记录依据，产物并列保存两种结果，不能静默覆盖。
- 固定源数据内容快照、显式数据类型、episode 拆分、任务、fps、回位规则和采集动作语义确认。当前 RECAP 采集数据使用 `dataset_type=rollout`，包含其中的人工接管段。记录 `raw_return_min`、固定 `raw_return_max=0`、`return_scale`，以及源策略/服务端模型身份。
- 产物统一用 `dataset_snapshot_id + rollout_id + episode_index + 原始 frame_index` 关联；有效配置指纹、源码参考、value checkpoint 身份、阈值、mask 原因、裁剪数量均随输出保存。禁止仅按行号拼接标签。
- 输入目录只读，输出写入新的 `outputs/recap/<run_id>/...`；不调用会原地更新源 `meta/stats.json` / `meta/info.json` 的上游回报脚本。

完整示教数据需要单独适配，先确认任务定义一致、包含完整结局且成功，才可显式登记为 `sft` 并采用其正标签规则。上游回报脚本直接假设 SFT 成功，本地增加上述审核条件。现有 DAgger 纠正片段不等于完整 episode，不能用于伪造 MC return，也不能改名为 `sft` 绕过检查；首版未定义不完整纠正片段的训练入口。

第二步输出 `frames.parquet` 与 `audit.json`，仅包含数据索引、mask、窗口资格和追溯元数据；尚无回报、value、advantage 或 indicator。`view_id` 另外绑定审核内容及 action horizon。实际使用方式和验证范围见[离线数据流程](#offline)。

<a id="protocol-5-第一步的运行与验收"></a>

### 5. 第一步的运行与验收

从仓库根目录校验固定配置：

```bash
uv run --no-sync python -m lerobot.rl.recap.configs \
  --config examples/offline_rl/config/recap/protocol_v1.json
```

输出 `configuration_valid_only`、参考 commit、有效配置 SHA-256，以及 `dataset_validated=false`、`value_training_implemented=true`、`policy_training_implemented=true`、`policy_deployment_implemented=true`。实现状态字段表示代码入口是否存在，不代表当前数据已完成训练或真机验证。加载器拒绝缺失字段、未知字段、重复 JSON 键、非有限数值、错误类型及偏离固定算法配方的值；不会用隐式默认值掩盖旧配置。回位约定和间隙容差可显式变更并生成不同指纹，算法配方变更需要新协议版本。源码锁文件单独保存审计依据，配置校验不会联网重新下载或认证其内容。

```bash
uv run --no-sync pytest -q \
  tests/rl/test_recap_protocol.py \
  tests/async_inference/test_isolation_recap.py
```

这些检查验证配置约束、示例/参考版本一致性、普通入口不依赖 RECAP，以及显式导入 RECAP 后普通默认值和实现未被替换。第三步的运行命令、数值测试及限制见[离线流程](#offline-5-第三步回报价值训练和优势标注)。CPU 合成数据和小模型检查不能代替真实预训练权重、用户数据、GPU 训练或机器人效果验证。

</details>

<a id="problems"></a>

## 写盘失败、续录与 sidecar 恢复边界

<details>
<summary>展开写盘失败、续录与 sidecar 恢复边界</summary>

<a id="problems-异常与恢复"></a>

### 异常与恢复

退出会先停止 CAN 和机械臂，再清理未确认的缓冲区及临时图像；采集故障会停止策略，并在退出时丢弃本轮。已经按 S/F 提交结果的一轮继续完成保存，Esc 不会把它改为丢弃。明确标注的任务失败仍是有效数据。

sidecar 经过 `recording → saving → committed`，原子替换 JSON。这三个字段值是内部写盘阶段，不是任务结果或训练标签。正常丢弃会删除该轮临时 sidecar。保存失败不自动重试、不覆盖下一 episode，保留日志供检查，避免误删已写入的数据。追加时先校验 sidecar 状态、episode 对应关系和 schema；有未完成写盘记录就拒绝追加。不要只删元数据或手工把状态改成 committed，应先核对数据/视频/episode 元数据并修复或隔离损坏的数据集。

这不是断电恢复系统。尚未保存的数值帧仍在内存，`kill -9`、掉电或底层硬件阻塞不能保证保全；日志用于发现不完整记录。正常 `committed` 数据也应在程序完成 finalize 后再用于训练。`recap_dataset_push_to_hub` 默认 false，开启时按原 dataset 上传逻辑携带 `meta/recap`。

原有 merge/edit 工具尚未适配这些 sidecar。不要直接用它们合并、删除或重排 RECAP episode 后继续训练。当前多来源训练通过 collection 引用各自已审核的原始数据及 prepared 目录，不重写 episode；独立适配器生成动作 mask，回报入口按确认的任务边界和结果计算目标。若将来增加物理合并导出器，仍须同步处理 sidecar 和原始身份映射。

</details>
