# 开发参考：模块与数据约定

[返回手册首页](../README.md)

需要修改实现时按模块查阅。操作命令在[六本常用手册](../README.md#常用流程)，推理时序与训练语义各有专门参考。

先看仓库总览，再展开对应模块；文档的维护和网站构建规则在最后一节。

本页章节：[仓库总览与主数据流](#overview) · [人工示教数采](#recording) · [审查、合并与数据工具](#datasets) · [相机 / CAN 绑定与授权](#devices) · [指示灯状态接口与设备后端](#light) · [WN-A100 模块与维护入口](#monitor) · [GitHub 上传后端与窗口](#github) · [MuJoCo 插件、动作映射与资源来源](#simulation) · [RLinf / RLT 模型、特征与 replay](#rlt) · [RECAP 实现、帧字段、sidecar 与模型身份](#recap) · [文档维护与上游网站构建](#documentation)。

按需展开章节；命令中的路径、设备和模型名称均需按实际情况核对。

<a id="overview"></a>

## 仓库总览与主数据流

LeRobot 以 PyTorch 策略、数据集和硬件接口为核心。CLI 负责把配置、设备、处理器和策略连接起来；本项目的 Piper 数采、远程/本地部署以及 DAgger / RECAP 建立在这些基础模块上。

<a id="overview-模块职责"></a>

### 模块职责

下列链接直接指向当前仓库目录；CLI 名称和依赖以 [pyproject.toml](../../pyproject.toml) 为准。

| 模块 | 负责什么 | 建议起点 |
| --- | --- | --- |
| [scripts](../../src/lerobot/scripts) | 数采、训练、评估、校准、回放和数据编辑等 CLI | `lerobot_record.py`、`lerobot_train.py`、`lerobot_eval.py` |
| [configs](../../src/lerobot/configs) | draccus 解析的 dataclass 配置，训练顶层参数和策略配置基类 | `train.py` 的 `TrainPipelineConfig`、`policies.py` 的 `PreTrainedConfig` |
| [policies](../../src/lerobot/policies) | 各策略的配置、模型、训练 loss 和动作预测 | `pretrained.py` 的 `PreTrainedPolicy`、延迟导入的 `factory.py`、`pi05/` |
| [processor](../../src/lerobot/processor) | 观测/动作重命名、归一化和前后处理步骤及流水线 | `pipeline.py` 的 `ProcessorStep` / `DataProcessorPipeline`、`normalize_processor.py` |
| [datasets](../../src/lerobot/datasets) | episode 数据、元数据、视频读取、采样和数据集合并 | `lerobot_dataset.py`、`dataset_metadata.py`、`sampler.py` |
| [robots](../../src/lerobot/robots) | 机器人观测读取、动作下发和具体硬件实现 | `piper_follower/` |
| [teleoperators](../../src/lerobot/teleoperators) | 主臂、键盘等人工输入设备和遥操作配置 | `piper_leader/` |
| [motors](../../src/lerobot/motors) | 电机总线、驱动协议与底层控制 | `piper/`、`feetech/` |
| [cameras](../../src/lerobot/cameras) | 相机配置、采集及 OpenCV / RealSense / ZMQ 等后端 | `configs.py` 和对应后端目录 |
| [envs](../../src/lerobot/envs) | Gymnasium 环境配置和创建工厂 | `configs.py` 的 `EnvConfig`、`factory.py` |
| [optim](../../src/lerobot/optim)、[distributed](../../src/lerobot/distributed) | 优化器、学习率调度与分布式训练支持 | 对应配置/工厂；训练入口负责组合 |
| [transport](../../src/lerobot/transport) | gRPC 协议定义、生成绑定与传输辅助 | `services.proto`、`utils.py` |
| [async_inference](../../src/lerobot/async_inference) | 远端部署、DAgger / RECAP，分为 client/server/shared | [部署架构与目录边界](inference.md#remote-目录与依赖边界) |
| [async_inference_local](../../src/lerobot/async_inference_local) | 同一机器内的 PI05 推理、控制与 DAgger 采集 | [本地架构](inference.md#local)；独立于远端模块 |
| [rollout](../../src/lerobot/rollout) | rollout 配置、策略与推理组织 | `configs.py`、`strategies/`、`inference/` |
| [rl](../../src/lerobot/rl)、[rewards](../../src/lerobot/rewards) | 强化学习算法与奖励模型 | `rl/algorithms/`、`rewards/factory.py`；[RLT 数据与实现](#rlt) |
| [annotations](../../src/lerobot/annotations)、[data_processing](../../src/lerobot/data_processing)、[jobs](../../src/lerobot/jobs) | 标注、数据处理和任务封装 | 对应标注流程、dataset/HF job |
| [utils](../../src/lerobot/utils)、[common](../../src/lerobot/common)、[transforms](../../src/lerobot/transforms) | 共享工具、训练/控制辅助及数据变换 | 导入工具、日志、动作插值等按调用处追踪 |
| [model](../../src/lerobot/model) | 运动学 | `kinematics.py` |
| [light](../../src/lerobot/light) | 可选 USB 指示灯、语义状态与降级 | [指示灯架构](#light) |
| [yzh](../../src/lerobot/yzh) | 本项目设备绑定、数据 GUI、远端监控及配套工具 | [数据工具结构](#datasets)、[工具流程](../tools.md)、[WN-A100 结构](#monitor) |
| [yzh/training_tools](../../src/lerobot/yzh/training_tools) | 本地训练输出维护，当前提供检查点清理 | [cleanup_checkpoints.py](../../src/lerobot/yzh/training_tools/cleanup_checkpoints.py)；[命令与保留规则](../training.md#checkpoints) |

核心类型另见 [lerobot_types.py](../../src/lerobot/lerobot_types.py) 和 [configs/types.py](../../src/lerobot/configs/types.py)。新增策略通常通过 `PreTrainedPolicy` 与注册配置接入；新增机器人、相机或环境从对应基类/配置和工厂接入。可选组件的依赖按 `pyproject.toml` extra 准备，模块导入仍遵循现有可选依赖保护。

<a id="overview-按数采--数据集--训练--部署阅读"></a>

### 按“数采 → 数据集 → 训练 → 部署”阅读

```mermaid
flowchart LR
    H[机器人 / 相机 / 人工输入] --> R[record 与数据写入]
    R --> D[LeRobotDataset / metadata]
    D --> S[sampler / processors]
    S --> T[训练入口 / policy / optimizer]
    T --> C[checkpoint / processors]
    C --> I[本地或远端推理]
    I --> A[动作后处理 / 插值 / 机器人]
    A --> H
    A --> X[DAgger 纠正]
    X --> D
    A --> Y[RECAP 完整任务采集]
    Y --> Z[RECAP 审核 / 回报 / value / 优势]
    Z --> P[独立策略训练与 checkpoint]
    P --> Q[RECAP 本地或远端入口]
    Q --> A
```

1. **数采**：从 [lerobot_record.py](../../src/lerobot/scripts/lerobot_record.py) 追踪机器人、相机和 teleoperator；按设备模块确认输入观测和专家动作的单位、名称与顺序。实际命令见 [普通数采](../recording.md#start)。
2. **数据集**：看 [LeRobotDataset](../../src/lerobot/datasets/lerobot_dataset.py)、[元数据](../../src/lerobot/datasets/dataset_metadata.py) 和 [sampler](../../src/lerobot/datasets/sampler.py)，区分 episode、起点帧和 action chunk；采后审查、Qt 合并与编辑后端的分工见[数据工具结构](#datasets)，命令见[数据处理](../datasets.md#operations)。
3. **训练**：从 [lerobot_train.py](../../src/lerobot/scripts/lerobot_train.py) 进入配置、数据读取、processors、policy 与 optimizer。统计量、干预比例和 padding 的关系见 [训练架构](training.md#semantics)。
4. **部署**：完整 checkpoint 同时包含模型与 processor 状态。先选择 [远程部署](inference.md#remote) 或 [本地推理](inference.md#local)，再看观测快照、RTC、动作下发和复位边界；实际启动见 [部署流程](../deployment.md#start)。
5. **纠正闭环**：DAgger 人工段可按[数据约定](inference.md#dagger)整理后训练，仍需核对标签和采样规则；[RECAP](#recap)保存完整轨迹、来源与任务结果，通过独立审核、回报、value、优势及策略训练入口处理，不能直接交给普通训练器或当作 RLT replay。

<a id="overview-仓库其余入口"></a>

### 仓库其余入口

| 位置 | 用途 |
| --- | --- |
| [tests](../../tests) | 按模块组织的 pytest、fixtures、mocks 与硬件/端到端测试 |
| [examples](../../examples) | 面向使用者的示例；Piper MuJoCo 插件见[仿真架构](#simulation)，操作见[仿真流程](../advanced/simulation.md#workflow) |
| [docs/source](../source) | LeRobot 上游/通用 API、策略和硬件文档 |
| [.github/workflows](../../.github/workflows) | 质量、测试、安全和发布 CI |
| [Makefile](../../Makefile)、[uv.lock](../../uv.lock) | 端到端测试入口及锁定依赖 |

查调用关系优先从流程入口追踪，不需要从每个模型实现顺序读起。问题现象和历史修订统一在 [排错索引](../README.md#遇到问题)，论文方案与未实现建议在 [研究索引](../README.md#历史资料)。

<a id="recording"></a>

## 人工示教数采

<details>
<summary>展开人工示教数采</summary>

`lerobot-record` 负责人工主臂带动从臂的演示采集。状态来自从臂反馈，示教目标来自主臂；相机观察、状态、动作和任务文字一起写入 LeRobot 数据集。模型部署与 DAgger 使用各自入口，不在这个录制配置中加载策略。

<a id="recording-维护位置"></a>

### 维护位置

| 内容 | 源码 |
| --- | --- |
| 录制、复位、重录、保存顺序与退出清理 | [lerobot_record.py](../../src/lerobot/scripts/lerobot_record.py) |
| 全局键盘 / TTY 输入与按键到事件的映射 | [keyboard_input.py](../../src/lerobot/utils/keyboard_input.py) |
| 默认条数、时长、命名、视频参数 | [configs/dataset.py](../../src/lerobot/configs/dataset.py) |
| 三相机默认配置与从臂控制选项 | [config_piper_follower.py](../../src/lerobot/robots/piper_follower/config_piper_follower.py) |
| 主臂连接、动作读取、回零 | [piper_leader_PyAgxArm.py](../../src/lerobot/teleoperators/piper_leader/piper_leader_PyAgxArm.py) |
| 从臂观察、动作写入、相机连接与退出 | [piper_follower_PyAgxArm.py](../../src/lerobot/robots/piper_follower/piper_follower_PyAgxArm.py) |
| CAN、SDK、温度监测、回零和失能 | [piper_PyAgxArm.py](../../src/lerobot/motors/piper/piper_PyAgxArm.py) |
| RGB 别名与 CAN 系统配置 | [设备绑定结构](#devices) |
| 录制 / 复位阶段到 USB 灯态 | [指示灯结构与调用范围](#light) |
| 采后多相机审查、过滤副本与数据合并 | [数据工具结构](#datasets) |

<a id="recording-数据与控制边界"></a>

### 数据与控制边界

当前 Piper 主从臂实现使用固定 CAN 接口 `can_master` / `can_follower`，配置没有串口式的 `port` 字段。默认相机是 `top`、`wrist`、`down`；完整的命令行 `robot.cameras` 字典可以替换这组配置。摄像头的 `width` / `height` 表示旋转后的输出尺寸，90° / 270° 时 OpenCV 会交换实际采集宽高。

录制阶段积累当前 episode 缓冲。正常一轮结束后执行回零和不写盘的复位遥操作，再调用 `save_episode()`；最后一轮或停止时跳过复位。重录标记使程序清空当前缓冲而不增加成功保存计数，之后仍使用原 episode 编号。此前已保存的数据不受重录影响。

`resume=true` 读取已有数据集并检查机器人、FPS 和特征兼容性；`num_episodes` 是本次额外保存的数量。新建默认给 repo_id 加日期时间戳，`no_stamp=true` 适用于调用者已生成唯一名称或自行维护批次名；续采不会再次追加时间戳。

当前默认采集流程按本机 Piper 实现说明；策略部署与复位的动作下发区别见 [部署架构](inference.md#remote)。文档整理不代表新的真机验证。

</details>

<a id="datasets"></a>

## 审查、合并与数据工具

<details>
<summary>展开审查、合并与数据工具</summary>

桌面工具集中在 [`yzh/dataset_tools/`](../../src/lerobot/yzh/dataset_tools)。采后数据工具读取本地 LeRobot 数据集，审查工具生成过滤副本，合并工具生成新数据集。两者复用 `datasets` 的编辑实现；图形窗口负责交互和任务状态，不参与机器人控制。

<a id="datasets-模块边界"></a>

### 模块边界

| 入口 / 模块 | 职责 |
| --- | --- |
| [merge.py](../../src/lerobot/yzh/dataset_tools/merge.py) | 合并启动入口、后端选择、目录发现、自动命名、输出路径校验与命令构造；保留 Tk / Zenity 兼容界面 |
| [merge_window.py](../../src/lerobot/yzh/dataset_tools/merge_window.py) | PyQt5 的 `MergeWindow`、轻量元数据 `DatasetEntry` 和 `MergeWorker`；负责选择列表、配置预览、日志与进程生命周期 |
| [lerobot_edit_dataset.py](../../src/lerobot/scripts/lerobot_edit_dataset.py) | 解析合并 CLI 配置；按显式输入 roots 加载数据，调用合并 API |
| [dataset_tools.py](../../src/lerobot/datasets/dataset_tools.py) / [aggregate.py](../../src/lerobot/datasets/aggregate.py) | `delete_episodes`、`merge_datasets` 与聚合实现，负责数据、视频、episode 索引和元数据的输出 |
| [review.py](../../src/lerobot/yzh/dataset_tools/review.py) | 独立的 CustomTkinter 审查面板；`LocalDataset` 管元数据，`EpisodeVideoDecoder` 管分段视频，`ReviewPanel` 管播放、删除标记和另存 |
| [audit.py](../../src/lerobot/yzh/dataset_tools/audit.py) | 直接读取原始 Parquet，报告结构、时间戳、有限数值和关节连续性；用于人工诊断，参数与适用范围见[数据手册](../datasets.md#operations-audit) |

合并入口默认优先 Qt。`auto` 仅在缺少 PyQt5 导入时回退到可用的 Zenity、再到 Tk；显式 Qt 或使用 Qt 专属的 `source` / `demo` 功能时，需要 Qt。Qt 初始化把插件搜索路径指向当前 PyQt5 包，并启用高 DPI。界面样式与 GitHub 上传工具保持一致，但两者是独立窗口与任务实现。

<a id="datasets-qt-选择与预览"></a>

### Qt 选择与预览

目录发现识别包含 `meta/info.json` 和 `data/` 的根目录，扫描所选目录及下一层 namespace，按自然顺序排列。`DatasetEntry` 只读取 `info.json` 的 episode 数、帧数和 FPS；读取失败的条目仍显示错误，勾选它会阻止启动。预览阶段不加载整套数据或解码视频。

勾选决定输入集合，列表顺序决定传给后端的合并顺序。搜索只隐藏条目，已勾选但被隐藏的输入仍参与合并；刷新保留手动添加的目录、勾选和既有顺序。自动名称由 namespace 与共同名称前缀生成，用户编辑后停止自动覆盖。

输出固定为配置的 LeRobot home 下的 `namespace/dataset`，不随扫描目录改变。`build_merge_command` 检查至少两个不同输入、输出 Repo ID、目录存在性及输入 / 输出包含关系；命令预览与执行使用同一构造函数。预览通过只说明这些前置条件成立，完整数据和特征兼容性由实际合并后端校验。`demo` 使用内置条目展示交互，不扫描或合并真实数据。

<a id="datasets-合并工作线程与后端"></a>

### 合并工作线程与后端

开始合并时窗口保存当前参数并锁定配置；`MergeWorker` 在 QThread 中启动独立进程组，以当前 Python 解释器执行编辑 CLI。参数以列表传入，不经 shell；子进程工作目录为仓库根目录，环境清理外部 Python / 动态库路径，再把本仓库 `src` 设为 Python 搜索路径。

工作线程持续读取合并后的 stdout / stderr，通过 Qt signals 更新日志和结果；主窗口的 QTimer 更新用时。进度条在运行中显示忙碌状态，不估算完成百分比。只有进程退出码为 0 且未请求取消才显示成功；停止先向进程组发 SIGTERM，4 秒后仍未结束再发 SIGKILL。任务尚未退出时窗口拒绝关闭，输出可能保留部分文件；处理方式见[数据工具排错](../datasets.md#problems)。

GUI 明确传入每份输入的 repo ID 与 root、输出目录，并关闭 Hub 上传。它开启 `fill_missing_intervention`：当输入中已有兼容的标量布尔 `intervention` 特征时，为缺少该列的来源补 `False`，已有值保留；所有输入均没有该列时，不凭空增加它。

后端调用链为 `handle_merge` → `merge_datasets` → `aggregate_datasets`。聚合前核对 FPS、robot type、features 和实际记录的完整性，再创建输出元数据、整理表格 / 视频及索引。Qt / Tk / Zenity 共用这条数据处理路径，界面切换不会改变合并规则。RECAP sidecar 的索引关系不由这些通用工具维护，数据边界见[RECAP 架构](#recap)。

<a id="datasets-审查播放与过滤副本"></a>

### 审查播放与过滤副本

审查窗口保留 CustomTkinter 实现。元数据加载与过滤保存分别运行在后台 Python 线程，通过 `root.after` 返回 UI 状态；播放、逐相机解码和画面缩放在 Tk 定时回调中执行，不使用合并工具的 QThread 或 CLI 子进程。

视频读取按 episode 元数据中的每路 `from_timestamp` / `to_timestamp` 定位，因此一个 MP4 可包含多个 episode。各路 `EpisodeVideoDecoder` 使用同一 episode 相对时间，播放时长取各相机片段的最短值；PyAV 按时间 seek / decode，并缓存已转换图像。切集会关闭原解码器、重置时间线，再开始新一集。

episode 编号页与当前播放 episode 分开保存：翻页只更新编号按钮，明确选集才切换视频。播放由 `playing`、`busy`、拖动状态和播放模式共同控制；到末尾后按模式暂停、单集循环或切下一集，解码失败会停止播放。

删除决定先保存在内存集合中，至少保留一个 episode。保存时复制删除集合，锁定界面并在输出父目录创建临时目录，调用 `delete_episodes` 生成过滤副本；成功后再次核对目标路径，再重命名到最终目录。源数据不被修改，输出不得已存在或与源目录互相包含。加载 / 保存期间禁止关闭，未保存删除标记由窗口单独跟踪。

<a id="datasets-维护验证"></a>

### 维护验证

界面状态与数据输出分别验证：[Qt 窗口测试](../../tests/yzh/dataset_tools/test_merge_window.py)使用测试子进程检查交互和任务生命周期；[审查测试](../../tests/yzh/dataset_tools/test_review.py)检查播放状态、分段解码与过滤副本；[数据工具测试](../../tests/datasets/test_dataset_tools.py)及[干预标记合并测试](../../tests/datasets/test_merge_intervention.py)覆盖底层编辑 / 聚合约定。

这些入口用于定位软件行为；实际数据处理命令与验收步骤集中在[数据处理流程](../datasets.md#operations)。

</details>

<a id="devices"></a>

## 相机 / CAN 绑定与授权

<details>
<summary>展开相机 / CAN 绑定与授权</summary>

实现集中在 [device_bindings](../../src/lerobot/yzh/device_bindings)，可单独复制到 Linux 电脑。
使用系统 Python / GTK 3，不依赖 LeRobot、PyTorch 或 OpenCV。

`camera_aliases.py` 按设备身份生成持久化 udev 别名；`can_port_bindings.py` 配置并验证当前 CAN 接口。
两者的生命周期不同：相机规则持久化，CAN 重启或重新插拔后需要再次激活。
`binding_checks.py` 只读核对设备身份、规则、接口名、波特率与 UP 状态，不请求系统授权。
界面在选择变化后使旧检查结果失效，并保留检查时间。

`privileged_session.py` 为同一窗口共用授权辅助进程，首次保存或激活时授权；
关闭窗口或辅助进程退出后需要重新授权。实际绑定、回滚、端口选择和提示色均见操作页。

<a id="devices-文件与开发验证"></a>

### 文件与开发验证

文件夹内容：

```text
device_bindings/
├── start.sh                # 图形面板启动入口
├── Piper设备配置.desktop   # 当前安装位置的双击入口
├── create_launcher.py      # 生成目录内 / 桌面快捷方式
├── camera_aliases.py       # 相机别名与 RGB 筛选
├── camera_aliases_gui.py   # 相机 / CAN 两个页签
├── can_port_bindings.py    # CAN 端口绑定、校验与恢复
├── can_activate.sh         # 旧命令兼容入口，转发至同一 CAN 后端
├── privileged_session.py  # 窗口内共用的授权辅助进程
├── binding_checks.py       # 相机 / CAN 绑定状态的只读检查
├── tests/                 # 可以独立运行的回归测试
├── README.md
└── LICENSE
```

在仓库根目录先进入工具目录，再执行独立测试：

```bash
cd src/lerobot/yzh/device_bindings
/usr/bin/python3 -m unittest discover -s tests -p 'test_*.py'
```

测试不需要硬件或管理员权限，桌面交互测试默认跳过。

</details>

<a id="light"></a>

## 指示灯状态接口与设备后端

<details>
<summary>展开指示灯状态接口与设备后端</summary>

正式接口位于 [`src/lerobot/light`](../../src/lerobot/light)。应用发布 `StatusCue` 阶段事件，适配器将其转换为 Orvyn 灯效；控制流程不直接拼 HID 报文。颜色与操作步骤统一维护在[状态速查](../tools.md#light)，本页说明调用层次与失败边界。

<a id="light-模块职责"></a>

### 模块职责

| 文件 | 职责 |
| --- | --- |
| [`__init__.py`](../../src/lerobot/light/__init__.py) | 导出 `StatusCue`、`StatusIndicatorConfig`、协议、空实现、Orvyn 实现及工厂 |
| [`status_indicator.py`](../../src/lerobot/light/status_indicator.py) | 三方法接口 `start()` / `show(cue)` / `close()`；配置校验、颜色映射、同步、失败降级 |
| [`light_api.py`](../../src/lerobot/light/light_api.py) | `OrvynDevice`：连接、灯状态查询、灯色 / 模式 / 基础配置、休眠和应用通道响应解析 |
| [`orvyn_device.py`](../../src/lerobot/light/orvyn_device.py) | USB HID 传输、Runtime 协议、设备枚举及维护 CLI |

```mermaid
flowchart LR
    App[遥操作 / 数采 / DAgger / RECAP] --> Cue[StatusCue]
    Cue --> Adapter[OrvynStatusIndicator]
    Adapter --> API[OrvynDevice]
    API --> Runtime[RuntimeClient + HidTransport]
    Runtime --> USB[USB HID 灯]
    App --> Null[backend=none: NullStatusIndicator]
```

`light_api.py` 还提供蜂鸣器、自动休眠配置、屏幕旋转、配额显示，以及温湿度 / 光照 / 屏幕状态解析；这些是低层设备能力，当前机器人状态适配器只使用灯和立即休眠功能。不要把这些能力误写成所有采集流程已经启用的提示。

灯控代码统一维护在 `lerobot.light`，`light_api.py` 通过包内导入使用同目录的 Runtime 协议实现。独立设备查询和灯效检查沿用[单灯检查命令](../tools.md#light-单独检查灯)，不再维护另一套设备脚本副本。

<a id="light-生命周期与配置"></a>

### 生命周期与配置

`make_status_indicator()` 只构造对象。`backend=none` 返回 `NullStatusIndicator`，三方法均为空操作；`auto` / `orvyn` 都返回 `OrvynStatusIndicator`。构造和导入公共接口不打开硬件，`hid` 模块在建立 HID 传输时才导入。

`start()` 在 `RLock` 内创建设备并连接，然后写入 `base_brightness` 和模式亮度。若 `show()` 发生在 `start()` 之前，它会先尝试启动。每次 `show()` 先写三个 RGB 槽位，再写模式、亮度和周期；操作是同步的，不使用独立灯线程。锁串行化流程线程与温度回调的更新，但不提供事件队列、故障锁存或告警优先级：后来的有效 cue 会覆盖先前灯效。

映射使用第一 RGB 槽位为红 `(255, 0, 0)`、第二槽位为橙 `(255, 127, 0)`、第三槽位为绿 `(0, 255, 0)`，未选槽位写 `(0, 0, 0)`。语义层只用 `static` / `blink`，低层虽然支持 `breath`，现有 cue 不使用呼吸灯。闪烁周期写入低层两字节字段。

正常 `close()` 会调用 `sleep_now()`，并关闭由适配器自行创建的设备；注入的测试 / 外部设备会休眠但不由适配器关闭。关闭后对象置为禁用，不能作为可重新启动对象复用。`set_led_config()` 属于设备持久化基础配置，适配器启动时会修改底色亮度；它没有在结束后恢复旧配置。

<a id="light-接入位置"></a>

### 接入位置

| 入口 / 配置 | 发出 cue 的位置 |
| --- | --- |
| [`lerobot_teleoperate.py`](../../src/lerobot/scripts/lerobot_teleoperate.py) 的 `TeleoperateConfig` | 连接后、可选温度回调、退出清理 |
| [`lerobot_record.py`](../../src/lerobot/scripts/lerobot_record.py) 的 `RecordConfig` | 每条演示的倒计时、录制、回零、场景复位、完成和断连；可选温度回调 |
| [`RobotClientDaggerConfig`](../../src/lerobot/async_inference/client/configs/dagger.py) | 准备、自主、暂停、人工纠正、复位、故障和退出 |
| [`RobotClientRecapConfig`](../../src/lerobot/async_inference/client/configs/collection_recap.py) | 继承远端 DAgger 的适配器，在接管结束和结果提交保存时显示暂停 |
| [`dagger_configs.py`](../../src/lerobot/async_inference_local/shared/dagger_configs.py) / [`runtime/dagger.py`](../../src/lerobot/async_inference_local/runtime/dagger.py) | 本地 DAgger 独立状态机；初始 / 复位后为 PAUSED，达到目标发 COMPLETE，可恢复故障发 FAULT |

灯效由入口显式发送，状态机中存在某个状态并不意味着必然发出对应 cue。例如本地 DAgger 普通退出不发 `EXIT`，终止性故障路径也没有统一的红闪事件；普通远端部署、本地部署与 `lerobot-rollout` 没有此配置字段和调用。各流程差异详见[实际灯序](../tools.md#light-各流程的实际灯序)。

<a id="light-故障语义"></a>

### 故障语义

初始化异常会把适配器设为禁用并清理自己持有的设备。默认 `required=false` 记录 warning 后继续；`required=true` 在此阶段抛出 `RuntimeError`。远端 DAgger 的 `start()` 捕获该异常、执行停止并返回失败；RECAP 启动会传播异常；本地 DAgger 由启动失败清理路径停止再抛出。不同入口的灯初始化先后不同，`required=true` 不表示检查一定发生在机器人连接之前。

已经启动后的灯色 / 模式更新异常同样禁用适配器，但不再按 `required` 抛出。远端和本地 DAgger 的显示包装还会记录其他显示异常；关闭异常通常记录日志。禁用后不轮询、不自动重连，下一次需要重新启动流程或创建新对象。异常日志的固定文本可能仍包含 `robot control will continue without it`，是否真的继续要结合 `required` 与调用入口判断。

这套机制用于阶段提示。灯故障本身不触发急停，灯状态也不证明数据已保存、机械臂已断电或软件状态已完整切换。

<a id="light-设备协议与维护边界"></a>

### 设备协议与维护边界

目标 USB VID / PID 为 `0x36B7` / `0x2030`，HID report 为 64 字节，请求 / 响应 report ID 为 `0x11` / `0x12`。`OrvynDevice` 经 `RuntimeClient` 的应用通道发送 LED 命令，等待 `command | 0x80` 的响应后解析状态。

维护 CLI 的 `devices` 枚举设备；`info` / `hardware-info` / `list` 查询 Runtime 和应用。CLI 的 **`status` 查询安装状态**，不是 LED 当前状态；查灯色应调用 `OrvynDevice.get_status()`。低层支持显式 HID `path`，但 `StatusIndicatorConfig` 没有设备路径字段，多灯选择未暴露给采集 CLI。

CLI 另含应用安装、启动、停用、删除和重启操作；这些属于设备维护，不是数采启动步骤。固件 / 应用需要支持当前 LED 应用协议，能枚举到 USB 设备不等于应用响应正常。

<a id="light-无硬件回归验证"></a>

### 无硬件回归验证

现有 [`tests/test_status_indicator.py`](../../tests/test_status_indicator.py) 使用假设备检查空实现、语义映射、默认配置、初始化降级、必需设备失败和休眠关闭，不访问 USB。准备好 test extra 后可运行：

```bash
uv run --no-sync python -m pytest tests/test_status_indicator.py -q
```

远端客户端另有 [`tests/async_inference/test_robot_client_dagger.py`](../../tests/async_inference/test_robot_client_dagger.py) 的阶段灯效断言；本地和 RECAP 测试可注入 `NullStatusIndicator`，避免把测试连接到现场灯。真实灯效与固件响应另按[单灯检查](../tools.md#light-单独检查灯)验证。

</details>

<a id="monitor"></a>

## WN-A100 模块与维护入口

<details>
<summary>展开WN-A100 模块与维护入口</summary>

<a id="monitor-文件结构与维护入口"></a>

### 文件结构与维护入口

实际实现集中到 `src/lerobot/yzh/wn_a100/`，只有三个业务模块：

| 文件 | 用途 |
| --- | --- |
| `monitor.py` | GPU / 公告数据、通用显示工具、配置保存、命令行参数和主入口 |
| `desktop.py` | 详细面板、悬浮球、轮播和鼠标交互 |
| `remote.py` | 统一的 SSH 配置、训练日志、磁盘统计、终端登录和连接检查 |
| `config.json` | 服务器连接和两份日志的路径；日后改日志位置只编辑这里 |
| `__main__.py` / `__init__.py` | Python 包入口 / 包标识，不另藏业务逻辑 |

启动关系只有一层：外部入口调用 `monitor.main()`；需要界面时才加载 `desktop.py`。
界面直接使用 `monitor.py` 的数据和 `remote.py` 的远程服务，不再跨训练、磁盘、登录三个小模块转调。
SSH 请求的超时、取消、响应大小限制和客户端回收集中在 `remote.py` 的 `_ssh_output()`，不再维护三份重复实现。
训练、磁盘和连接状态仍有各自的独立刷新周期，不会互相阻塞。

上一级目录不再保留监控代码或兼容启动脚本。统一通过本目录的 `__main__.py` 进入 `monitor.main()`：

- `python /path/to/wn_a100` 或 `python /path/to/wn_a100/__main__.py`：不依赖 LeRobot 安装、工作目录或 `PYTHONPATH`。
- `python -m lerobot.yzh.wn_a100`：已安装项目时的包入口。
- `wn-a100-monitor`：安装项目时生成的命令行入口，直接指向 `monitor.main()`。

`monitor.project_uv_command()` 生成直接调用 uv 的桌面命令，固定 uv、项目和根 `.venv` 解释器的绝对路径。`/usr/bin/env` 清理外部 Python、动态库、uv 和 Conda 覆盖变量并设置明确的工具 PATH；随后执行 `uv run --no-sync --no-env-file` 的包入口。桌面和自启动复用此命令生成逻辑，运行时无需 shell 包装脚本。终端日常使用流程页的直接 uv 命令。
测试仍集中在 `tests/yzh/test_wn_a100_*.py`，不混入运行目录。`desktop.py` 在创建 QApplication 前按已加载 PyQt5 的真实目录设置插件路径，以支持仓库的中文路径。

旧文件的处理：

| 原文件 | 现在的位置 / 处理 |
| --- | --- |
| `2.wn_a100_monitor.py`、`wn_a100_monitor.py` | 实现已在 `monitor.py` 中，两个冗余转接入口已删除 |
| `wn_a100_desktop.py` | 移入 `desktop.py` |
| `wn_a100_training.py`、`wn_a100_disk.py`、`wn_a100_ssh.py` | 合并进 `remote.py`，原文件已移除 |
| `wn_a100_training.json` | 原内容移入 `config.json`；当前两份日志路径见[监控使用说明](../tools.md#monitor-训练进度只读-ssh-日志) |
| `WN_A100_MONITOR.md` | 使用说明集中到 [辅助工具手册](../tools.md#monitor)，本页维护代码结构 |
| `wn_a100_launch.py` / `archive/launch_prototype.py.txt` | 从未接入运行流程的实验草稿已删除，可从 Git 历史恢复 |

旧配置文件名的隐式重定向也已移除；显式传入不存在的配置将直接报错，不会悄悄换用另一份配置。
旧的“待匹配日志”占位轮播分支已移除，没有解析到进度的日志仍不生成空任务页。
界面中五个仅作参数转发的绘图 / 格式化函数也已移除，直接调用画布或 `monitor.py` 中的唯一实现。
窗口设置仍位于原来的用户配置目录，SSH 共享连接位置保持不变。配置文件只保留本目录这一份有效副本。

</details>

<a id="github"></a>

## GitHub 上传后端与窗口

<details>
<summary>展开GitHub 上传后端与窗口</summary>

| 文件 | 职责 |
| --- | --- |
| [upload.py](../../src/lerobot/yzh/github_upload/upload.py) | CLI、Git 状态、代码快照、目标校验与提交推送后端 |
| [window.py](../../src/lerobot/yzh/github_upload/window.py) | PyQt5 窗口、参数文件编辑器、预览确认、文件大小与上传进度 |
| [config.py](../../src/lerobot/yzh/github_upload/config.py) | 项目外的本机参数解析与保存、桌面与应用菜单图标 |
| [start.sh](../../src/lerobot/yzh/github_upload/start.sh) | 桌面图标的内部启动器，使用已有项目环境并检查 PyQt5；不自动安装依赖 |
| [config.example.toml](../../src/lerobot/yzh/github_upload/config.example.toml) | 可编辑参数格式示例，不存放实际凭据 |
| [assets/github-mark-white.svg](../../src/lerobot/yzh/github_upload/assets/github-mark-white.svg) / [来源说明](../../src/lerobot/yzh/github_upload/assets/README.md) | 桌面、启动栏和 Qt 窗口共用的 GitHub 官方白色标志；原始来源和商标说明随资源保留 |

日常终端从 Python CLI 进入，完整命令放在[操作页](../tools.md#github)。
双击图标经内部启动器进入同一个 CLI。启动器通过 uv 固定根 `.venv`，清理外部 Python / 动态库 / Conda 环境；
旧 `GITHUB_UPLOAD_PYTHON` 变量会被清除。项目环境或依赖缺失时提示 uv 同步命令。

普通文件夹上传、代码快照与完整历史模式共享预览和目标确认；界面不另行实现一套 Git 推送逻辑。
Git 操作后端使用标准库，窗口使用项目 `desktop` extra 的 PyQt5。
参数默认放在 `~/.config/lerobot-github-upload/config.toml`；可用 `--config` 指定项目外文件。
参数内容与操作步骤在流程页维护。

<a id="github-参数编辑与图标"></a>

### 参数编辑与图标

内置 TOML 编辑器复用 `parse_preferences()` 与 `save_preferences_text()`：先校验字段、类型和参数文件位于项目外，再检查打开后文件是否被外部修改。保存时保留编辑的注释，使用私有文件权限写入；成功后重载窗口，失败时保留原文件。主表单的“保存配置”则按当前表单值序列化，两条路径均由配置模块负责写盘。

`application_icon_path()` 定位随工具提供的白色 SVG。桌面文件的 `Icon` 使用资源绝对路径；Qt 窗口也加载同一文件，并以 `lerobot-github-upload` 作为应用名和 desktop file name，与快捷方式的 `StartupWMClass` 配套。迁移时保留 `src/lerobot/yzh/github_upload/assets/`，再按[操作流程](../tools.md#github-启动)重新安装快捷方式。

资源目录 README 只维护来源与商标归属，不另设启动命令或使用手册。

<a id="github-开发验证"></a>

### 开发验证

在仓库根目录运行；测试使用临时本地裸仓库，不连接 GitHub：

```bash
uv run --no-sync python -m unittest discover -s tests/yzh/github_upload -p 'test_*.py' -v
```

</details>

<a id="simulation"></a>

## MuJoCo 插件、动作映射与资源来源

<details>
<summary>展开MuJoCo 插件、动作映射与资源来源</summary>

共用项目按本体分别提供 Panda 和 Reacher 的 `Robot` 与 `Teleoperator`，远程工作流通过配置选择两者。外部插件可用 Python 包入口 `lerobot_mujoco.models` 声明模型资源，`mujoco-sim prepare` 按所选名称加载对应资源描述。[共用仿真项目](../../examples/mujoco_sim/README.md)

Piper 专用插件位于 [examples/piper_sim](../../examples/piper_sim/README.md)，注册类型为
`piper_mujoco`，同时提供 `RobotConfig` 与 `EnvConfig`。日常入口为 `piper-sim`，
标准 LeRobot 命令也可显式选择该类型；完整参数配方在[操作流程](../advanced/simulation.md#workflow)维护。

| 源码 | 对应职责 |
| --- | --- |
| [config.py](../../examples/piper_sim/lerobot_robot_piper_mujoco/config.py) | 类型注册、配置与默认资源位置 |
| [controllers.py](../../examples/piper_sim/lerobot_robot_piper_mujoco/controllers.py) | 主臂、程序专家、键盘与策略动作来源 |
| [simulation.py](../../examples/piper_sim/lerobot_robot_piper_mujoco/simulation.py) | 关节与夹爪映射、物理推进、状态恢复和成功判定 |
| [scene.py](../../examples/piper_sim/lerobot_robot_piper_mujoco/scene.py) | 从模型资源构造任务场景与碰撞体修正 |
| [cli.py](../../examples/piper_sim/lerobot_robot_piper_mujoco/cli.py) | 数采、回放、推理与评估会话 |
| [assets.py](../../examples/mujoco_sim/lerobot_robot_mujoco/assets.py) | 各插件共用的模型资源准备与 SHA-256 记录 |

<a id="simulation-动作与时序约定"></a>

### 动作与时序约定

默认六关节的 SDK rad 数值直接映射到 MJCF。`--joint-signs` 与 `--joint-offsets` 的
操作方法见[主臂遥操作](../advanced/simulation.md#workflow-真机主臂遥操作仿真从臂)。
夹爪始终使用 SDK 的总开口宽度（米），内部换算为 MuJoCo 单指位移，最大总开口 0.07 m。

主臂模式使用真实时间节拍，仿真以固定子步推进；相机读取不会推进物理时间。
关节每帧变化上限与录制前对齐的操作说明在[遥操作流程](../advanced/simulation.md#workflow-真机主臂遥操作仿真从臂)。

<a id="simulation-场景程序专家与成功判定"></a>

### 场景、程序专家与成功判定

场景中的红色方块和绿色目标区域支持物体位置随机化。程序专家使用仿真物体位姿求解
任务轨迹，通过普通位置执行器和碰撞接触完成抓取，没有将物体焊接到夹爪或直接移动到目标。
模型的输入仍然只有相机和七维关节/夹爪状态，不包含专家使用的物体位姿。

成功需要方块先被提升至少 3.5 cm，再放入目标区、松爪并稳定至少 0.3 秒。
评估结果的适用范围见[真机主臂与验证边界](../advanced/simulation.md#problems-真机主臂与验证边界)。

<a id="simulation-数据与回放语义"></a>

### 数据与回放语义

输出使用标准 `LeRobotDataset`。每帧记录动作前的观测，以及实际下发给仿真的限位后动作。
程序专家和人工示范使用相同字段，但明确标记数据来源。

额外的 `simulation.json` 保存相机/控制配置、完整回合初始状态、随机种子、动作来源及
成功标记。`--joint-signs`、`--joint-offsets` 的设置也保存在仿真说明文件中。
保存视频/图像、选择相机、继续追加和筛选成功回合的参数在[数采流程](../advanced/simulation.md#workflow-数据采集)维护。

回放恢复录制时的完整仿真初始状态，而非只回零机械臂，并对比每帧关节状态。
默认误差容差与缺少 `simulation.json` 时的处理见[回放排错](../advanced/simulation.md#problems-回放误差或缺少仿真说明文件)。

<a id="simulation-策略与测试覆盖"></a>

### 策略与测试覆盖

训练器、归一化、模型实现、checkpoint 格式全部使用现有 LeRobot 代码。
推理读取 checkpoint 自带的前后处理器并执行闭环动作。

<a id="simulation-测试覆盖"></a>

#### 测试覆盖

[共用仿真测试](../../examples/mujoco_sim/tests)覆盖 Panda 与 Reacher 的远程工作流和插件隔离。[Piper 仿真测试](../../examples/piper_sim/tests)覆盖动作映射/限位、
控制时间、虚拟相机、随机复位、主臂适配器生命周期、物理抓取、标准数据集读写与确定性回放。
测试中的真实主臂由替身代替，不连接 CAN；实际主臂联动和 GUI 显示需在设备旁验收。

测试通过仿真项目的 uv 环境直接运行，命令见[仿真测试流程](../advanced/simulation.md#workflow-测试)。

<a id="simulation-模型来源与许可证"></a>

### 模型来源与许可证

资源来自 [MuJoCo Menagerie AgileX Piper](https://github.com/google-deepmind/mujoco_menagerie/tree/main/agilex_piper)，
默认下载固定 commit 为 `71f066ad0be9cd271f7ed58c030243ef157af9f4`，遵循资源自带 MIT 许可证。
资源准备会在 `provenance.json` 记录文件 SHA-256；使用 `--source` 复制本地资源时，版本标记为
`local-copy`，不能据此认定与默认下载版本相同。来源目录若含 `SOURCE.json`，还会复制为
`original-source.json` 供追溯。下载或复制命令见[安装与首次检查](../advanced/simulation.md#workflow-安装与首次检查)。

该版本手指 box 碰撞体的局部 Y 偏移与可见手指朝向相反，`scene.py` 在构造任务场景时
镜像该偏移，使碰撞体覆盖实际指尖；缓存中的 vendor XML 和网格保持原样。

</details>

<a id="rlt"></a>

## RLinf / RLT 模型、特征与 replay

<details>
<summary>展开RLinf / RLT 模型、特征与 replay</summary>

本页集中原 RLinf 模块 README 的实现说明，并对照现有 RLT 教程标出模块边界。完整推导、Python 采集示例和参数仍见[Pi0.5 网站教程](../source/pi05.mdx#optional-rlinf-network-backend)。

<a id="rlt-后端与阶段边界"></a>

### 后端与阶段边界

`PI05Config(backend="rlinf")` 在原 `pi05` 策略下选择 RLinf 的原生 PyTorch Gemma / SigLIP 网络；默认仍是 `backend="lerobot"`。两者共用 LeRobot 图像准备、tokenizer、归一化、relative actions、action queue 和远端 RTC 协议。这里没有导入 RLinf 自身的 observation transforms / runtime，不需要另装 RLinf、Ray、Hydra、OpenPI 或 JAX。

| 部分 | 输入 / 输出 | 负责范围 |
| --- | --- | --- |
| RLinf 网络后端 | 原 Pi0.5 观测 → action chunk | 网络布局、权重转换和既有 guided / trained RTC 采样 |
| RLT Stage 1 | 最后层 VLM prefix → 连续 `z_rl` | 训练 encoder / reconstruction decoder；不是动作 tokenizer |
| 同步 Stage 2 | 冻结特征、参考 chunk、执行回报 → 小型 actor-critic | 固定执行窗口、Q+BC 学习和完整 checkpoint |
| 远端 RLT（教程 Stage 3） | 上一窗口执行回执 + 下一边界观测 → 带承诺前缀的新计划 | deployment 客户端 / 服务器之间的重叠推理与 replay journal |

Stage 1 本身不采集奖励或启动在线学习。Stage 2 的同步采集 API 不接管普通 RTC 客户端。远端 RLT 需要两端显式启用 `rlt.enabled`，默认关闭；DAgger、RECAP 和 trained RTC 不属于该远端模式。

<a id="rlt-rlinf-网络适配精度与转换"></a>

### RLinf 网络适配、精度与转换

上游来源、提交与许可证保留在[模块 README](../../src/lerobot/policies/pi05/rlinf/README.md#provenance)。`modeling.py` 负责网络装配和 LeRobot 采样适配，复用已有 guided / trained RTC integrator。

时间特征先在 FP32 计算，再转成 projection dtype；Euler 积分与返回动作保持 FP32。现有数值 profile 的含义继续保留：

| profile | VLA 参数 / 计算约定 |
| --- | --- |
| `lerobot` | 视觉路径保持 FP32 |
| `openpi` | RLinf 的选择性 BF16 / FP32 路径 |
| `checkpoint` | 将全部 VLA 参数转换到选定 dtype |

与原后端一致，`openpi` profile 或开启模型编译会把进程级 FP32 matmul precision 设为 `high`。GELU-GLU、RoPE 和门控残差的独立编译与固定上游版本保持一致，默认开启；`PI05Config.compile_model` 另行控制外层模型编译，设为 `false` 不会关闭这三个运算的编译。如运行环境不支持，可在同一进程首次前向计算前调用 `lerobot.policies.pi05.rlinf.utils.set_torch_compile(False)`。首次调用可能包含编译开销。采样复用 LeRobot 编译分派：fast guided RTC 在 compiled sampler 外准备 padding、mask 和 delay，固定观测形状 / 去噪步数时可复用不同 delay / prefix 长度的图；native/reference RTC 保留独立的 compiled prefix 和 denoiser 区域。

Adaptive RMSNorm 额外支持 `(batch, action_horizon, width)` conditioning，以适配 trained RTC；标量 conditioning 沿用上游路径。仅转换后端不会让普通权重获得 trained RTC 能力，仍需相应训练配置与权重。

权重加载接受原生 RLinf `img.*` / `llm.*` safetensors，也可在内存中转换 LeRobot / OpenPI PyTorch safetensors，保留源 dtype。转换处理 fused SigLIP QKV、转置 / 堆叠 Gemma MLP、RMSNorm / AdaRMS、共享输入 embedding；不用的 token-output heads 和 SigLIP pooling head 被省略，其余张量必须可识别。

源 checkpoint 不会被修改。保存后的 LeRobot checkpoint 使用 `backend="rlinf"`，网络权重位于 `model.*`。裸 RLinf checkpoint 的 `config.json` 不是 LeRobot policy config，需要显式传入匹配 action horizon / features 的 `PI05Config`，并使用与基线相同的 LeRobot processors / stats。未支持的配置、权重和数值差异见[兼容边界](../advanced/rlt.md#problems-rlinf-后端与-lora)。

<a id="rlt-混合-lora-与完整-action-expert"></a>

### 混合 LoRA 与完整 action expert

`peft_mode="vlm_lora_expert_full"` 为语言和视觉 attention / MLP 添加 LoRA，同时完整训练并保存 action expert、adaptive norms、action projections 和 time MLP。VLM 基础权重保持冻结。

`peft_language_lora` / `peft_vision_lora` 分别选择 `none`、`attention`、`attention_mlp`（默认）；两者都为 `none` 时只训练 / 保存完整 expert。语言 MLP adapter 在激活上分别施加 gate / up / down 低秩投影，合并到原生 `w_gating` / `w_linear` 张量。

`peft.py` 的 fused vision adapter 每次 forward 使用临时有效权重，不反复 merge / unmerge，避免 BF16 冻结权重漂移；永久合并只应用一次 delta。policy 的 PEFT preparation hook 在初次包装和 `make_policy` 重载时安装该自定义分派。转换器接受 full / merged 权重，不负责跨网络布局转换未合并 adapter。

`merge_lora.py` 将 adapter 与已训练的完整 expert 导出为普通 LeRobot checkpoint，同时保存两个 processors，供 Piper / RTC 推理使用；使用 adapter 期间需保留原始 base checkpoint。fused vision 的 dropout / bias 限制见[排错](../advanced/rlt.md#problems-rlinf-后端与-lora)。

<a id="rlt-stage-1连续特征与导出"></a>

### Stage 1：连续特征与导出

`use_rlt=True` 显式启用 RLT。encoder 将最后层 VLM prefix 隐状态压缩为 `(batch, rlt_embed_dim)` 的 `z_rl`，训练时由 autoregressive decoder 重建 prefix。上游参数名得以保留，本地增加了逐样本 loss、encoder-only 导出，以及兼容 PEFT / FSDP module wrapper 的 encode forward 模式。

| 训练方式 | loss 与梯度 |
| --- | --- |
| `frozen_vla` | 冻结全部 VLA 并保持 eval，包括 expert / projections；只训练 encoder / decoder，不计算 action expert 或 flow-matching noise |
| `joint`（默认） | `rlt_loss + rlt_alpha * vla_loss`；RLT 输入为 detached VLM 特征，只有 action objective 更新 VLM 和 expert；可另选 LoRA |

新 RLT 权重保持 FP32；外层 AMP 控制运算精度。`gradient_checkpointing` 同时覆盖 RLT encoder / decoder，包括 frozen-VLA 和 PEFT 副本的训练路径，评估 / 特征提取不使用 checkpointing。它减少保存的激活，不减少参数与优化器内存。

联合 PEFT 将整个 RLT 加入 `modules_to_save` 并完整训练 / 保存。RLT loss 按整个 batch 的有效 token/channel 总数平均；适配层将逐样本 loss 按 token 数加权，`reduction="none"` 返回对该全局平均的样本贡献。joint 的 VLA MSE 包含 padded action channels，跟随上游 SFT；显式启用 action padding / trained-RTC masks 时保留这些本地扩展。`rlt_use_mask=true` 排除缺失相机和 token padding；joint 且关闭 mask 时额外做 observation-only prefix pass，避免 padding query 依赖训练动作；默认 mask 路径复用联合 pass。

`extract_rlt_features(preprocessed_batch)` 使用训练时相同的最终 prefix 和保存的归一化 / tokenizer；与独立动作 API 分别调用时各做一次 prefix pass。`predict_action_chunk_with_rlt_features(batch)` 在一次 prefix pass 中返回 `(reference_chunk, z_rl)`，供后续 adapter 使用。

`export_rlt.py` 导出完整 VLA、RLT encoder、processors / tokenizer；若有 PEFT 则先合并，并移除 reconstruction decoder。encoder-only 导出可采样动作和提取特征，但拒绝 Stage 1 训练；完整训练 checkpoint 仍用于恢复训练。

<a id="rlt-stage-2执行窗口奖励与-replay"></a>

### Stage 2：执行窗口、奖励与 replay

`rlt_actor` 默认输出 10 个 policy steps，参考 horizon 默认 20。`io_contract=rlinf_env` 使用原始 proprio、后处理后的环境参考动作和环境执行回执，与上游真机接口一致。`vla_normalized` 保留本地旧数据的归一化/relative-action 约定；两个 contract 不可混合。actor 观察 reference 前 K 行、`z_rl` 和 proprio；critics 观察特征、proprio 和完整 K 步动作。实际执行时长及其有效 mask 不作为 Q 输入。actor 为三层 256 Linear+tanh、orthogonal 初始化，末层 gain 为 `0.01*sqrt(2)`；双 critic 为三层 256 Linear+LayerNorm+tanh、Xavier 初始化，末层 Normal std `0.02`。

`rlt_ac` 通过算法工厂接入 `RLTrainer`。actor 最小化 `-0.1 * Q1 + 5 * BC`，TD target 用当前 stochastic actor 的样本与双 target Q 的最小值。人工干预同时替换 actor 条件输入中的 reference 和 BC target；原始 replay/RTC continuation 保留。reference dropout `0.5` 只作用于 actor 输入，探索标准差 `0.002`，无 entropy-temperature optimizer。FP32 Adam lr `3e-4`、clip 10、gamma `0.96`、tau `0.005`；critic:actor=4:1，从 update 0 起更新 actor。按固定版本上游实际代码，优化器只清除自己的参数组梯度，梯度裁剪覆盖 actor+critic，因此持续梯度也进入 v3 checkpoint。

`FixedWindowRollout` 在一次窗口中不替换 reference；窗口结束后的同一新观测同时作为上一 transition 的 next state 和下一窗口的 state。同步特征 / reference 调用使用 eager 与 `rtc_config=None`，Stage 1 保存的 trained-RTC 训练配置可以保留。

replay v2 分别保存完整 `planned_action` 和控制器报告的**实际发送命令** `action`。后者包括平滑、限位与人工修改，不是已到达关节位置的测量值；`rlinf_env` 直接保存环境命令，旧 normalized 模式才通过窗口原始 relative-action anchor 转回归一化坐标。训练 critic 时，已执行前缀使用实际命令，未执行尾部保留原计划作为上下文，不把它当成执行回执。每个 policy step 有独立 reward，电机插值子步不增加 learner 的步数。

执行 `n` 步的 target 为 `sum(gamma**i * reward[i]) + (1-terminated) * gamma**n * min(Q_target)`。提前终止 / 时间截断时，实际动作回执与 reward 的未执行尾部补零；有效步 mask 用于回报、折扣和 BC，Q 仍评估完整动作。截断仍 bootstrap，必须提供复位前的最终观测。取消、断连、非法奖励或采集失败会丢弃未完整窗口，必须重新 `begin_episode`，不会伪造 terminal transition。

特征模型 fingerprint 固定 Stage 1 权重、配置、归一化资源与全部 bundled tokenizer 文件；当前为 v2 namespace。actor / replay / sampled batch 都携带身份约束。修改特征模型或 processors 需要匹配的新 actor config 和新 replay，具体不兼容条件见[排错](../advanced/rlt.md#problems-stage-2-与远端-rtc)。

远端启动由 `FrozenRLTFeatures.from_pretrained` 统一计算一次 Stage 1 fingerprint，再通过 `config_factory` 使用源配置与该身份创建 actor 约定。机器人动作顺序、actor 身份和 schema 在加载完整 VLA 前校验；已有 RTC actor 与显式同步 actor 迁移继续保留各自的加载规则。

完整 learner checkpoint 为 v3，包含 actor、critics/targets、两个 optimizers、持续梯度、步数、replay、采样/训练 RNG；在线 checkpoint 还保存调度配置和已完成轮数。旧 LayerNorm/SiLU actor 和旧 critics 需重新训练，兼容 replay 可复用，但旧坐标不能改名成 `rlinf_env`。`algorithm.get_weights()` 只返回 actor 快照、坐标/特征身份与版本，已经发布的窗口计划保持不变。`online.py` 默认采用 `rlinf_async`：两条完整 episode 达到门槛后持续训练，每轮 8 次更新，从最近 200 条完整 episode 采样；每轮保留可用数据视图，采集与 ring 淘汰不破坏当前轮。默认每轮等待推理 owner 安装快照并确认后再继续，总上限 8000 轮；空闲推理线程也响应同步事件。`episode` 调度仅作为显式调试选项。停止时完成当前轮并解除同步等待，续训恢复轮数和同步间隔。上游调度源码对照测试见 `tests/rl/test_rlt_online_alignment.py`。详细参数与编排边界见[在线学习](../advanced/rlt.md#workflow-在线学习与权重更新)。

<a id="rlt-远端重叠执行"></a>

### 远端重叠执行

默认远端窗口仍为 10 个 policy actions。稳态边界捕获新观测并上传上一窗口回执后，先执行上一个 frozen VLA reference 的 `[10:13]` 三行 continuation，同时服务器计算新 reference / 特征 / actor 输出；再用新输出完成剩余 7 行。已加载 actor 时，它控制首次冷窗口的全部 10 行和稳态窗口的后 7 行；未加载 actor 时，这些行使用 frozen VLA reference。continuation 不是额外 actor 预测，交接行为需另行评估任务表现。

远端 state 增加 `observation.rtc_prefix` / `observation.rtc_prefix_mask`；actor 固定已承诺行，critics 也观察决定下一 continuation 的 reference，以及已承诺 prefix / mask。该 mask 表示决策前已知的承诺行，与执行结束后得到的有效步 mask 不同。actor 的承诺行固定，不接收 Q 梯度，也不参与 BC；全为承诺行的 batch 跳过 actor 更新。每窗口独立保存归一化 / relative-action 坐标快照和完整 `planned_action`，下一次推理不会覆盖原 anchor 或改变旧计划尾部的坐标。

服务器与客户端同一时间只允许一个待处理请求，用 session / generation / window 校验回执。复位丢弃未完成数据、隔离旧 generation 并沿用 Piper planned reset / homing；新任务需结束并复位旧 rollout。终止 / 截断的最终回执仍编码真实 next state 和 reference、保存最后一个窗口，供截断时 bootstrap；服务器不再为该回执生成或解码新的电机计划，清空 pending 后返回 `RLTFinished`。启动测时、超时与 checkpoint 兼容规则见[排错](../advanced/rlt.md#problems-stage-2-与远端-rtc)。

每个 policy interval 用于奖励与回执的观测，都必须不早于该步最后一次电机插值 `send_action` 返回的时刻。状态采集时间和最老相机时间分别核对，且观测年龄不能超过 `observation_max_age_s`；连续采集模式等待后台 collector 的合格快照，非连续模式也执行相同的时间检查。超时会拒绝该步奖励 / 回执，此时电机动作可能已经发送。

continuation prefix 的每个 policy step 开始前检查已完成的推理结果；若已返回失败、异常或非法响应，就中止剩余的策略步。该检查不在电机插值子步内；若失败在当前策略步执行中到达，会在下一策略步开始前停止。首个冷计划还受初始观测新鲜度限制：从最老传感器时间到首次驱动写入必须在 `observation_max_age_s` 内，推理等待和电机锁等待都计入；即使 RPC request timeout 未到，也会拒绝过期观测触发的动作。

<a id="rlt-代码入口"></a>

### 代码入口

| 目录 / 文件 | 职责 |
| --- | --- |
| [pi05/rlinf](../../src/lerobot/policies/pi05/rlinf/README.md) | 网络来源、转换、RLT Stage 1 与混合 LoRA 的后端实现 |
| [rlt_actor](../../src/lerobot/policies/rlt_actor/README.md) | actor 配置、模型、特征形状与 identity processor |
| [rl/algorithms/rlt_ac](../../src/lerobot/rl/algorithms/rlt_ac) | Q+BC 算法、critics / targets 与优化器 |
| [rl/rlt](../../src/lerobot/rl/rlt/README.md) | 冻结特征、回放、同步采集、RTC planner、完整恢复 |
| [server/rlt_runtime.py](../../src/lerobot/async_inference/server/rlt_runtime.py) / [client/runtime/rlt.py](../../src/lerobot/async_inference/client/runtime/rlt.py) | deployment 中显式启用的远端 RLT worker 与执行器 |
| [shared/rlt_config.py](../../src/lerobot/async_inference/shared/rlt_config.py) / [shared/rlt_remote.py](../../src/lerobot/async_inference/shared/rlt_remote.py) | 两端参数与传输协议 |
| [train_rlt_stage2.py](../../examples/tutorial/pi05/train_rlt_stage2.py) | 已有 replay 的离线学习 / 续训 CLI |

这一实现已有软件契约测试，但不等于完成全尺寸训练、目标服务器时延或 Piper 成功率验收；范围集中记录在[验证边界](../advanced/rlt.md#problems-验证边界)。

</details>

<a id="recap"></a>

## RECAP 实现、帧字段、sidecar 与模型身份

<details>
<summary>展开RECAP 实现、帧字段、sidecar 与模型身份</summary>

RECAP 当前实现完整任务采集、成功/失败标注和模型追溯、独立的[首版协议配置校验](../advanced/recap.md#protocol)，以及[离线数据审核、回报计算、value 训练与 advantage 标注](../advanced/recap.md#offline)。第四步实现独立优势条件策略组件，第五步接通独立策略训练、checkpoint 与本地/远端部署；价值和策略训练均为独立单进程入口。[RLinf / RLT](#rlt) 属于独立模型与训练路线，不改变这里的 RECAP 数据边界。日常启动与按键流程统一放在[采集指令](../advanced/recap.md#collection)。

RECAP 单向复用 DAgger 的双臂控制、接管校验、RTC generation 隔离与复位逻辑；DAgger 不依赖 RECAP。RECAP 的 `dagger_*` 接管参数和 `recap_*` 数据参数分别配置这两部分。

这些是本项目的采集约定。RECAP 论文 §IV-A 使用到 episode 结束的经验回报，§V-C 根据成功/失败标签构造末步奖励；论文没有定义 `unknown/aborted`，也没有明确要求保留无任务结局的中断片段。因此当前实现不把这类片段保存进训练数据。[RECAP 论文](https://arxiv.org/html/2511.14759v2)

<a id="recap-与现有流程隔离"></a>

### 与现有流程隔离

RECAP 通过显式的独立入口运行。已有远端/本地 Deployment、DAgger 和普通训练继续使用原来的入口、配置和数据语义；RECAP 的后续实现遵循根目录 [AGENTS.md](../../AGENTS.md) 中的隔离约束。

模型层参考本仓库已有的 [Pi05 RLinf / RLT 实现](../../src/lerobot/policies/pi05/rlinf/README.md)，将 RECAP 扩展集中在其 `recap/` 子包；保留现有 RLT 的入口、配置、训练和部署行为。

- 按 RLinf 的方式划分独立阶段、入口和配置，专用实现按职责放入 `recap/` 子包。子包内使用 `returns.py`、`train_value.py` 等语义文件名，无需重复加 `_recap` 后缀。已有采集入口保留 `_recap.py` 名称；与普通部署模块并列的 RECAP 扩展继续使用该后缀。
- RECAP 可以组合或继承现有组件，现有组件不反向导入 RECAP。禁止通过 monkey patch 或覆盖已有 registry 条目来改变普通策略；专用依赖仅由 RECAP 入口加载。本地 RECAP 仍需保留本地运行时不依赖远端 async 包的边界。
- `recap.action_valid` 的逐动作掩码、segment/实际时间处理及优势条件属于独立 RECAP 数据与训练路径，不修改普通 `dataset_reader.py`、`modeling_pi05.py` 和 `lerobot_train.py` 的既有行为。
- RECAP 配置、采集输出、标注产物和训练 checkpoint 使用独立目录；已有数据与模型作为输入读取，原始文件不被覆盖，原有启动器不自动切换到 RECAP。

`tests/async_inference/test_isolation_recap.py` 在新解释器中同时阻断 `recap` 包和 `_recap` 模块，检查普通入口仍可导入；另检查加载 RECAP 采集模块、协议配置和独立数据适配器后已有 PI05 解析和普通配置保持一致。第六步的 `tests/datasets/recap/test_end_to_end.py` 进一步贯通真实小网络的 value 训练、优势标注、策略训练及本地/远端异步生命周期，检查任务末帧、动作 mask 和产物身份。运行方式和验证边界见[完整链路验收](../advanced/recap.md#acceptance)；小网络、模拟机器人及进程内 RPC 通过不等同于完整模型或真机效果验证。

<a id="recap-离线阶段与代码组织"></a>

### 离线阶段与代码组织

2026-11-12 确定采用 RLinf 的分阶段组织方式：回报计算、价值训练、优势标注和策略优化各有入口，复用底层组件。RLinf 自身的策略入口使用通用 `SFTRunner` 配合专用 worker；本项目按相同原则复用 LeRobot 的模型、优化器和 checkpoint 工具。[RLinf 目录说明](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/recap.html#file-structure)、[策略入口](https://github.com/RLinf/RLinf/blob/main/examples/offline_rl/policy_optimization/cfg_rl/train_cfg.py)

**第三步接通回报、价值训练和优势标注；第四步接通优势条件和掩码 loss；第五步接通独立策略训练、checkpoint 及本地/远端部署入口。** 已有独立采集入口、第一步配置校验和第二步数据准备入口 `examples/offline_rl/advantage_labeling/recap/prepare_dataset.py`。运行方式见[策略训练与部署](../advanced/recap.md#policy-training)。参考提交、奖励、尺度、条件路由及人工回 home 规则以[首版复现协议](../advanced/recap.md#protocol)为准。value 输入已更正为图像/任务文本，旧审核清单须按新指纹复核。

| 职责 | 位置（相对仓库根目录） | 输入与产物 |
| --- | --- | --- |
| 回报计算入口 | `examples/offline_rl/advantage_labeling/recap/process/compute_returns.py` | 读取完整任务快照与结果，生成按数据版本、episode、frame 对齐的回报附属表 |
| 价值训练入口 | `examples/offline_rl/advantage_labeling/recap/train_value.py` | 读取观测与回报附属表，输出独立 value checkpoint |
| 优势标注入口 | `examples/offline_rl/advantage_labeling/recap/process/compute_advantages.py` | 读取快照、回报和 value checkpoint，输出连续优势、indicator 与标注配置 |
| 策略训练入口 | `examples/offline_rl/policy_optimization/recap/train_policy.py` | 读取快照及优势附属表，输出含条件配置的 RECAP 策略 checkpoint |
| 阶段配置 | `examples/offline_rl/config/recap/`、`src/lerobot/rl/recap/configs.py` | 协议、源码锁、审核模板、集合清单、value / policy 训练配置示例 |
| 算法与训练实现 | `src/lerobot/rl/recap/` | `returns.py`、`advantages.py`、`training.py`、`policy_training.py`；入口仅负责参数解析与编排 |
| 数据适配 | `src/lerobot/datasets/recap/` | 源快照、审核、帧读取、动作 mask；`collection.py` 校验混合数据，`artifacts.py` 校验内容清单，`policy.py` 按联合身份校验和连接优势标签 |
| 价值模型与策略扩展 | `src/lerobot/policies/pi05/rlinf/recap/` | value 的 `value.py`、`processor.py`、`checkpoint.py`；策略的 `configuration.py`、`policy_processor.py`、`policy.py`、`policy_checkpoint.py`、`inference.py` |
| 本地条件策略部署 | `async_inference_local/scripts/deploy_recap.py`（位于 `src/lerobot/`） | 专用 engine factory 复用本地调度和 guided RTC，不导入远端 runtime |
| 远端条件策略部署 | `async_inference/server/policy_server_conditioned_recap.py`（位于 `src/lerobot/`） | 显式加载 RECAP 格式和 positive 条件，复用远端 RTC 与采集身份协议 |

依赖方向为“专用入口 → RECAP 实现 → 已有通用组件”。普通训练入口不读取 RECAP 配置、不加载其数据适配器；现有部署与 DAgger 继续按原配置加载原策略。RECAP checkpoint 的条件处理需在专用服务端显式加载并验证，不能仅凭权重形状兼容就交给普通服务端。

每轮产物规划为独立的 `outputs/recap/<run_id>/returns/`、`value/`、`advantages/`、`policy/`。源数据只读；每个阶段通过配置指定上一步产物，校验数据版本与索引。这样可以单独重跑标注或策略训练，不自动覆盖上一轮数据和 checkpoint。

已确定目录、职责划分和首版算法/数据协议。外部 RLinf 运行环境、worker 调度及模型格式接入仍需单独适配；本项目不会因此向普通流程引入 RLinf、Ray 或 Hydra 依赖。具体兼容项见[研究方案](../archive/designs.md#recap-rlinf-8-路线-bc-接入-rlinf-必须解决的兼容问题)。

<a id="recap-参照现有-rlt-的模型分层"></a>

#### 参照现有 RLT 的模型分层

本仓库 RLT 的实际组织是独立网络模块加显式配置接入：

- [rlinf/rlt.py](../../src/lerobot/policies/pi05/rlinf/rlt.py) 实现 encoder / decoder；[rlinf/modeling.py](../../src/lerobot/policies/pi05/rlinf/modeling.py) 的 `RLinfPI05Pytorch` 在 `use_rlt=True` 时加载它，并复用普通 Pi05 的采样辅助函数。
- [configuration_pi05.py](../../src/lerobot/policies/pi05/configuration_pi05.py) 的默认值为 `backend="lerobot"`、`use_rlt=False`；[modeling_pi05.py](../../src/lerobot/policies/pi05/modeling_pi05.py) 已有后端分派、RLT 特征与损失接口。RLT 的独立性来自模块边界和显式启用，普通 Pi05 文件中也存在接入代码。
- Stage 2 的 actor、actor-critic 和 replay 分别位于 `policies/rlt_actor/`、`rl/algorithms/rlt_ac/`、`rl/rlt/`，训练入口另行组织；没有把全部算法与数据逻辑塞进网络目录。

RECAP 采用相同的职责分层：模型与价值网络放在 `pi05/rlinf/recap/`，回报、优势与训练编排放在 `rl/recap/`，数据语义放在 `datasets/recap/`，四阶段入口保持独立。策略网络和已有采样能力通过现有接口复用，不复制第二份 PI05 后端；value 则遵循 RLinf 独立的 SigLIP2 / Gemma3 / Critic Expert 结构，不能用现有 PI05 value head 直接替代并称为同结构复现。

首版专用 RECAP 配置选择 `backend="rlinf"`、`use_rlt=False`，模型由 RECAP 入口显式构造；已有 Pi05 工厂、配置默认值和 RLT 分支保持当前行为。优势条件、无效动作掩码及 checkpoint 元数据由 RECAP 扩展负责。复用主干不意味着复用 RLT 的重建目标、actor-critic 或 replay 数据契约；两种算法联合使用需要另行设计和验证。

<a id="recap-数据约定"></a>

### 数据约定

记录器从任务启动后开始按 `recap_dataset_fps` 采样，默认 `0` 继承 policy fps。它覆盖任务各阶段，**不等于逐条记录 60 Hz 插值命令或原始 CAN 帧**。采样线程与推理观察线程共享观察锁，避免同时调用相机/机器人读取。

| 帧字段 | 含义 |
| --- | --- |
| `observation.*` | 从臂关节、相机等原 LeRobot 观测 |
| `action` | 自主段：最近实际下发的插值/共享 EMA 命令；接管段：主臂控制目标 |
| `intervention` | 当前采样属于人工接管 |
| `recap.phase` | `0=autonomous, 1=intervention, 2=paused` |
| `recap.action_valid` | 有可用动作标签；暂停、首个命令到来前为 false |
| `recap.segment_id` | 每次阶段变化或恢复采样时递增，用于识别切换边界 |
| `recap.generation` | RTC generation，避免跨接管/复位关联旧请求 |
| `recap.policy_step` / `recap.source_observation_id` | 自主命令的 policy step 与来源请求；无对应命令时为 -1 |
| `recap.elapsed_s` / `recap.wall_time_s` | 实际单调时钟相对时间 / Unix 时间 |
| `recap.observation_duration_s` | 本次观察读取和样本获取耗时 |
| `recap.command_age_s` | 自主命令距离采样完成的时间；接管目标无精确发送时间，填 -1 |

动作单位继承当前 Piper 实现：关节 rad、夹爪 m。无效动作帧以测得的关节位置填充 `action`，第二步 RECAP 适配器通过 `recap.action_valid` 生成 mask；第四步专用策略组件在构造 flow 输入前清除无效目标，并按有效动作元素计算 loss。第五步训练入口已调用该组件。现有普通训练器不会自动应用该字段。

这里记录的是**观察读取完成时最近的执行目标**，不是严格同步的“执行前状态 → 新动作”对，也不是原始策略 chunk。推理等待时最近目标可能连续重复，使用 command age 判断等待长度。物理接管转换和程序复位不采样；转换前后由 segment 和实际时间暴露间隙。停止录制前的人工回 home 仍在采样范围内，与程序复位不同。

LeRobot 自带的 `timestamp=frame_index/fps` 仍是名义视频时间；实际任务耗时和采样间隔使用 `recap.elapsed_s`。首版离线协议明确按记录帧计奖励、`gamma=1`，实际时间用于连续性检查，不隐式改成按秒计算的奖励或折扣。慢相机造成的掉速不会通过补采突发帧掩盖。全程采样会额外占用相机读取、编码和磁盘资源，首次真机试采需要检查实际采样时间和控制频率。

首版任务定义已确认人工回 home 属于任务，审核范围保留到回位完成；之后等待 S/F 的尾段在离线审核中排除。逐轮终点、暂停和间隙的处理见[数据协议](../advanced/recap.md#protocol-3-piper-任务与采样语义)和[第二步操作](../advanced/recap.md#offline)。适配器已实施这些边界检查，采集端与普通训练器保持原行为。

<a id="recap-结果与模型版本"></a>

### 结果与模型版本

数据保持标准 LeRobot v3 格式，另有：

```text
<dataset-root>/meta/recap/<rollout-uuid>.json
```

每个已保存的 sidecar 包含 `episode_index`、任务、起止时间、帧数、结束原因、`outcome/success`、模型身份和客户端/服务端配置。`outcome` 只有 `success/failure`，`success` 对应布尔值，不存在第三种任务结果。存在已知采集/控制故障的本轮不能通过 S/F 保存。

模型身份用于追溯和比较不同 checkpoint 的采集效果，是本项目的工程元数据；它不是 RECAP 论文规定的训练输入，也不参与当前的成功/失败判定。

模型身份由 RECAP 服务端在加载前生成，通过 gRPC trailing metadata 返回：

- `model_version=sha256:...`：checkpoint 目录中 `.safetensors/.json/.model/.txt/.tiktoken` 文件相对路径和内容的合成指纹，包含权重及 processor/config；相同路径替换文件会改变指纹。
- `label`：可选的 `recap_policy_version`，供人阅读，不能代替指纹。
- `requested_path/resolved_path/hub_commit`：请求位置、服务端实际加载目录、Hub snapshot commit。
- `server_load_id/loaded_at_utc`：区分每次实际加载。每次连接重新加载，不接受 `reuse_last_policy=true`。

Hub 模型先解析成 snapshot，再从同一目录加载；可用服务端 `--recap_model_revision=<commit>` 固定版本。首次连接计算哈希需要读取权重，启动会变慢。加载前后检查文件 stat，发现期间发生变化会拒绝启动；使用完成写入的独立 checkpoint 目录，不要在训练中原地覆盖。指纹不是代码版本或外部基础模型依赖的完整环境快照。

RECAP 客户端要求服务端返回身份；连接旧 DAgger 服务端会报错，不会静默用路径冒充模型版本。一个服务端实例按现有 RTC 使用方式服务一套机器人客户端。

<a id="recap-实现与验证"></a>

### 实现与验证

- [RECAP 采集入口](../../src/lerobot/async_inference/client/robot_client_recap.py) 启动客户端。[runtime/collection_recap.py](../../src/lerobot/async_inference/client/runtime/collection_recap.py) 实现状态切换、模型握手和退出顺序。
- [recording/rollout_recap.py](../../src/lerobot/async_inference/client/recording/rollout_recap.py)：完整 rollout 记录、schema、结果和异常日志。
- [policy_server_recap.py](../../src/lerobot/async_inference/server/policy_server_recap.py)：实际加载目录和模型指纹。
- [metadata_recap.py](../../src/lerobot/async_inference/shared/metadata_recap.py)：共享身份校验和 JSON 写入。

针对新代码的测试命令：

```bash
uv run --locked --extra test --extra piper-client --extra pi05-server pytest -q \
  tests/async_inference/test_piper_hil_recap.py \
  tests/async_inference/test_policy_server_recap.py \
  tests/async_inference/test_robot_client_recap.py
```

测试覆盖真实无相机 LeRobot 数据读写、跨阶段 episode、结果/模型身份、恢复检查、保存故障、旧 RTC 请求隔离以及慢保存时的硬件退出顺序。真机 CAN、相机吞吐和 GPU 模型推理仍需现场试采验证。

</details>

<a id="documentation"></a>

## 文档维护与上游网站构建

<details>
<summary>展开文档维护与上游网站构建</summary>

最近一次[指令核查记录（2026-11-07）](../archive/diagnostics.md#command-audit)区分实际运行、参数检查和仍缺少的前置条件；日常完整命令继续在各流程页维护。

<a id="documentation-文档按主题维护"></a>

### 文档按主题维护

首页只保留六本常用手册，以及进阶、工具、开发与历史入口。同一个任务的准备、命令和排错放在同一手册；较长的可选模式使用页内折叠章节。

| 位置 | 内容 |
| --- | --- |
| `docs/README.md` | 总入口与阅读顺序 |
| `docs/setup.md`、`recording.md`、`datasets.md`、`training.md`、`deployment.md`、`dagger.md` | 六本常用手册 |
| `docs/tools.md`、`docs/advanced/` | 工具、仿真、RLT、RECAP 专用流程 |
| `docs/development/` | 模块、推理和训练实现；固定 RECAP 协议随专用手册维护 |
| `docs/archive/` | 按日期保留的实验、方案和诊断证据 |
| `docs/source/` | 上游文档网站及策略 README，不与本地手册混排 |

优先补充已有主题的章节。只有形成独立任务、读者确实需要单独入口时再新增文件；不要为同一主题分别新建操作、原理、排错和导航页。源码目录的 README 只说明目录职责并链接手册。

不同硬件或运行入口的命令保留各自参数和适用条件；共用设置可以合并，不能为了减少篇幅改变控制或数据语义。历史数字保留原日期和验证范围。`docs/source/policy_*_README.md` 还被策略目录的符号链接引用，应保持可用。

<a id="documentation-构建和预览上游文档网站"></a>

### 构建和预览上游文档网站

在仓库根目录执行，先安装 Node.js，再准备 Python 环境：

```bash
uv sync --locked --inexact --extra dataset
uv pip install --python .venv/bin/python -r docs-requirements.txt

# 生成文档到临时目录
uv run --no-sync doc-builder build lerobot docs/source/ --build_dir /tmp/lerobot-docs

# 在浏览器中预览
uv run --no-sync doc-builder preview lerobot docs/source/
```

文档工具临时安装到明确指定的项目环境，不写入 `uv.lock`；后续完整同步可能移除它们，需要构建时重新安装。

预览地址：[http://localhost:3000](http://localhost:3000)。`docs-requirements.txt` 已包含 `watchdog`，无需单独安装。构建产物不提交到 Git。此构建面向 `docs/source/`；本地流程手册直接通过 Markdown 阅读。

<a id="documentation-新增或移动内容"></a>

### 新增或移动内容

1. 本地内容优先补充六本手册或已有进阶主题；确有新增独立任务时才增加页面并更新首页。
2. 网站教程在 `docs/source/` 编辑，新增页面加入 [`_toctree.yml`](../source/_toctree.yml)，`local` 填不带扩展名的相对路径。修改后重启预览并检查导航。
3. 移动或合并正文时更新仓库内链接，已有章节引用保留锚点或更新引用方。有明确旧书签兼容需求的入口保留简短跳转；已完成引用迁移的本地旧页可以清理，不为每次移动新增逐章节跳转目录。
4. 问题记录写明日期、现象、已验证的结论和仍未确定的事项；后续结果另行补充，避免把旧猜测写成当前事实。
5. 检查 Markdown 链接、代码围栏和命令语法。纯文档整理无需启动机械臂或训练任务。

旧锚点迁移示例：

```html
<a id="old-section"></a>
<a href="./new-page.md#new-section">本节已迁移至新页面</a>
```

参数名、路径和代码值使用反引号；命令使用标注语言的代码块。网站图片和视频优先托管于 [documentation-images](https://huggingface.co/datasets/huggingface/documentation-images)，通过 URL 引用。

<a id="documentation-新增-readme-的接入约定"></a>

### 新增 README 的接入约定

新增内容归入现有主题；只有新增独立手册时才更新[文档首页](../README.md#常用流程)。源码或示例目录的 README 保留目录职责，以及对应主题手册与开发参考的入口，避免复制完整手册。用户查找指令不应依赖知道代码放在哪个包。

本机流程使用 `uv run --no-sync`。Panda 与 Reacher 选择 `--project examples/mujoco_sim`，Piper 抓取和主臂示例选择 `--project examples/piper_sim`。
内部桌面启动器按工具的实际实现说明，已退役入口集中记在历史诊断记录中，不再作为日常命令的包装前缀。
上游网站教程、策略介绍符号链接和第三方来源 / 许可证说明保留原职责，不迁成 Piper 实验记录。

</details>
