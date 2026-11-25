# 数据检查与整理

[返回手册首页](README.md)

采集完成后，在这里回放、人工审查、过滤坏 episode、合并并传输数据。

回放检查 → 审查和过滤 → 合并 → 上传或下载 → [训练](training.md)。RECAP 数据使用[独立流程](advanced/recap.md)。

本页章节：[回放、审查、过滤、合并与传输](#operations) · [播放、完整性与合并排错](#problems)。

按需展开章节；命令中的路径、设备和模型名称均需按实际情况核对。

<a id="operations"></a>

## 回放、审查、过滤、合并与传输

首次准备依赖：`uv sync --locked --inexact --extra dataset_viz --extra desktop`。下方 `uv run --no-sync` 只运行已准备好的 `.venv`，不在启动时安装依赖。

命令在仓库根目录执行。每节都有自己的示例变量，按实际数据修改后单独执行；输入目录必须是完整的数据集根目录，至少包含 `meta/info.json` 和 `data/`；使用视频特征时还需保留对应视频文件。

| 需要做什么 | 入口 |
| --- | --- |
| 播放一个 episode、看动作 | [命令行可视化](#operations-1-查看数据集与单个-episode) |
| 多相机人工审查并另存过滤副本 | [审查面板](#operations-2-人工审查与过滤) |
| 按已知 episode 编号删除 | [命令行过滤](#operations-命令行过滤已知-episode) |
| 合并分批演示或演示 + DAgger | [合并](#operations-3-合并数据集) |
| 排查原始记录的帧索引、时间戳或动作异常 | [只读数据诊断](#operations-audit) |
| 上传 / 下载 Hugging Face 数据 | [传输](#operations-4-hugging-face-上传与下载) |

本页的编辑、合并工具尚未接入 RECAP 的 sidecar。RECAP 数据按 [RECAP 流程](advanced/recap.md#collection)处理，避免把附加标注与 episode 索引分离。

<a id="operations-1-查看数据集与单个-episode"></a>

### 1. 查看数据集与单个 episode

```bash
DATASET_REPO_ID='block/shape-matching_0-10'
DATASET_ROOT="$HOME/.cache/huggingface/lerobot/${DATASET_REPO_ID}"

uv run --no-sync lerobot-edit-dataset \
  --repo_id="$DATASET_REPO_ID" \
  --root="$DATASET_ROOT" \
  --operation.type=info \
  --operation.show_features=true

uv run --no-sync lerobot-dataset-viz \
  --repo-id "$DATASET_REPO_ID" \
  --root "$DATASET_ROOT" \
  --episode-index 0
```

`episode-index` 从 `0` 开始。可视化命令使用 `--repo-id` / `--episode-index`（连字符），编辑命令使用 `--repo_id`（下划线），不要混用。桌面可视化需要可用图形会话。

显式 `--root` 能避免因 HF 缓存或自定义存储目录不同而找错数据。省略时按当前 `HF_LEROBOT_HOME` 约定查找，必要时可能从 Hub 下载。

<a id="operations-2-人工审查与过滤"></a>

### 2. 人工审查与过滤

```bash
uv run --no-sync \
  python -m lerobot.yzh.dataset_tools.review
```

此审查面板要求数据集包含视频相机。在面板中选择数据集根目录，查看多路相机，标记待删除的 episode，选择输出目录，再另存过滤副本。工具默认建议未占用的 `*_filtered` 名称；输出目录不能已存在，也不能与源目录互相包含。原始数据保留。

Episode 使用编号按钮选择，每页显示 10 个；翻页只切换编号页，不打断当前播放。也可输入从 `0` 开始的编号后按回车或点击“跳转”，并用“上一集 / 下一集”逐集切换。当前集高亮，待删除集显示红色。

面板默认 2 倍速、单集循环，可调回 1 倍查看细节。通过“播完暂停 / 单集循环 / 连续播放”按钮切换播放方式；连续播放会自动进入下一集，最后一集结束后回到第 `0` 集，暂停按钮可随时停止播放。用“标记删除当前 Episode” / “保留当前 Episode”调整清单，再点击“生成过滤数据集”；至少保留一条。没有删除项时保留原数据集即可。

界面需要带 Xft 支持的 Tk。已同步环境的直接入口是 `uv run --no-sync python -m lerobot.yzh.dataset_tools.review`，使用前需安装 `desktop` 和 `dataset` extra；普通采集能运行不代表审核依赖齐全。依赖和开窗问题统一见[数据工具排错](#problems)。

<a id="operations-命令行过滤已知-episode"></a>

#### 命令行过滤已知 episode

旧笔记中“从 70–80 批次删除第 4 号 episode”的完整配方：

```bash
SOURCE_REPO_ID='block/shape-matching_70-80'
SOURCE_ROOT="$HOME/.cache/huggingface/lerobot/${SOURCE_REPO_ID}"
FILTERED_REPO_ID='block/shape-matching_70-80_filtered'
FILTERED_ROOT="$HOME/.cache/huggingface/lerobot/${FILTERED_REPO_ID}"

uv run --no-sync lerobot-edit-dataset \
  --repo_id="$SOURCE_REPO_ID" \
  --root="$SOURCE_ROOT" \
  --new_repo_id="$FILTERED_REPO_ID" \
  --new_root="$FILTERED_ROOT" \
  --operation.type=delete_episodes \
  --operation.episode_indices='[4]' \
  --push_to_hub=false
```

`[4]` 指数据集内部索引为 `4` 的 episode，不是目录名中的采集编号。多项写为 `'[0, 4, 7]'`。使用不同的 `new_repo_id`、`new_root` 输出副本；不要省略它们后误做原地编辑。输出目录应尚不存在。

<a id="operations-3-合并数据集"></a>

### 3. 合并数据集

<a id="operations-图形面板适合目录不在同一位置"></a>

#### 图形面板：适合目录不在同一位置

```bash
uv run --no-sync python -m lerobot.yzh.dataset_tools.merge
```

选择输入数据集、确认输出位置与标识，再执行。面板向合并 CLI 显式传入每份输入的根目录，且不上传 Hub。混合已有标量布尔 `intervention` 的数据与缺少该列的演示时，GUI 为缺列来源补 `False`，保留已有标记；所有输入都没有该列时不会新增。

默认使用深色 Qt 桌面面板，与 GitHub 代码上传工具保持一致。左侧扫描源目录及下一级命名空间目录，也可用“＋ 添加目录”加入其他位置的数据集；列表显示 episode / 帧数 / FPS。勾选决定是否参与合并，选中行后用 ↑ / ↓ 调整顺序，Ctrl / Shift 可选中多行一起移动。

搜索只隐藏不匹配的行，隐藏行原有的勾选仍参与合并；“全选”只勾选当前可见行，“清空勾选”清除全部选择。刷新保留仍可找到的已选数据集、手动添加目录和排序。右侧自动生成 Repo ID，手动修改名称后不会被选择或刷新覆盖，可以点击“恢复自动”重新使用建议名称。

输出位置是当前 LeRobot 数据存储根目录加 `namespace/dataset` 格式的 Repo ID，右侧会显示完整路径。根目录由 `HF_LEROBOT_HOME` 决定，未设置时按 `HF_HOME` / `XDG_CACHE_HOME` 推导，通常是 `~/.cache/huggingface/lerobot`。更换输入源目录或使用 `--source` 不会改变输出根目录；需要另存到其他位置时，在启动前将 `HF_LEROBOT_HOME` 设为一个已存在的目录，或使用下方可指定 `--new_root` 的 CLI。

至少勾选两个数据集、元信息可读、Repo ID 合法且输出目录未被占用后，“开始合并”才可点击；输入的完整性和特征兼容性还会在实际合并时检查。右上角“展开日志”可查看“运行日志”和“执行命令”，开始合并时自动展开。运行时配置锁定并显示用时，完成后可以打开输出目录。点击“停止合并”会结束合并进程，可能留下不完整的输出目录，检查后再使用。

指定启动时扫描的源目录，或仅预览示例界面（不读取、合并真实数据）：

```bash
uv run --no-sync python -m lerobot.yzh.dataset_tools.merge --source /path/to/datasets
uv run --no-sync python -m lerobot.yzh.dataset_tools.merge --demo
```

Qt 需要 `desktop` extra；未安装且未传入 `--source` / `--demo` 时，`auto` 模式优先回退到可用的 Zenity，否则使用 Tk。`--source`、`--demo` 只支持 Qt；指定 `--backend qt` 或这两个参数时，缺少 Qt 会直接报错。旧界面可显式选择 `--backend zenity` 或 `--backend tk`；`--backend` 优先于环境变量，原环境变量仍然有效：

```bash
LEROBOT_GUI_BACKEND=tk uv run --no-sync \
  python -m lerobot.yzh.dataset_tools.merge
```

<a id="operations-命令行合并已有缓存中的分批演示"></a>

#### 命令行：合并已有缓存中的分批演示

下面保留旧笔记中的九批合并方案。输入均放在默认 LeRobot 缓存对应的 `block/...` 目录时可直接使用；若实际在其他目录，改用下一节的 `operation.roots`。

```bash
MERGED_REPO_ID='block/shape-matching_89'
MERGED_ROOT="$HOME/.cache/huggingface/lerobot/${MERGED_REPO_ID}"

uv run --no-sync lerobot-edit-dataset \
  --new_repo_id="$MERGED_REPO_ID" \
  --new_root="$MERGED_ROOT" \
  --operation.type=merge \
  --operation.repo_ids='["block/shape-matching_0-10", "block/shape-matching_10-20", "block/shape-matching_20-30", "block/shape-matching_30-40", "block/shape-matching_40-50", "block/shape-matching_50-60", "block/shape-matching_60-70", "block/shape-matching_70-80_filtered", "block/shape-matching_80-90"]' \
  --push_to_hub=false
```

`shape-matching_89` 只是原数据集名称，实际轮数以合并后元信息为准。输入的相机、FPS、特征和任务编码等需要兼容，输出目录应是新的目录。

<a id="operations-命令行显式目录合并演示--dagger"></a>

#### 命令行：显式目录合并演示 + DAgger

```bash
DATASET_BASE_DIR='/home/yzh/具身智能/训练数据'
DEMO_ROOT="${DATASET_BASE_DIR}/shape-matching_89"
DAGGER_ROOT="${DATASET_BASE_DIR}/dagger_raw"
MERGED_REPO_ID='sukasu403/shape-matching_89_with_dagger_30'
MERGED_ROOT="${DATASET_BASE_DIR}/shape-matching_89_with_dagger_30"

uv run --no-sync lerobot-edit-dataset \
  --new_repo_id="$MERGED_REPO_ID" \
  --new_root="$MERGED_ROOT" \
  --operation.type=merge \
  --operation.repo_ids='["block/shape-matching_89", "sukasu403/dagger_raw"]' \
  --operation.roots="[\"${DEMO_ROOT}\", \"${DAGGER_ROOT}\"]" \
  --operation.fill_missing_intervention=true \
  --push_to_hub=false
```

按实际数据修改两个输入标识及目录；`operation.repo_ids` 与 `operation.roots` 必须一一对应且长度相同。CLI 默认不补 `intervention`，混合无标记的演示与 DAgger 时应像上面显式打开。原本已有的干预标记保留，不把整份 DAgger 的所有帧都改成干预帧。更多 DAgger 审核规则见 [DAgger 流程](dagger.md#start)。

<a id="operations-4-hugging-face-上传与下载"></a>

### 4. Hugging Face 上传与下载

需登录时先执行 `uv run --no-sync hf auth login`。本地标识和 Hub 仓库名可以不同；上传目标要使用自己有写权限的用户名 / 组织名。

<a id="operations-上传已审核的数据"></a>

#### 上传已审核的数据

```bash
HUB_REPO_ID='sukasu403/shape-matching_89_with_dagger_30'
LOCAL_DATASET_ROOT="$HOME/.cache/huggingface/lerobot/block/shape-matching_89_with_dagger_30"

uv run --no-sync hf upload "$HUB_REPO_ID" "$LOCAL_DATASET_ROOT" \
  --repo-type dataset
```

这会写入远端数据集仓库，运行前核对目标仓库和本地目录。命令默认上传到 `main`；旧笔记使用 `--revision v1.0`，需要版本分支时确认该分支已存在且可写，再添加该参数。下载的 revision 可以是已有分支、标签或提交。

<a id="operations-下载到训练服务器"></a>

#### 下载到训练服务器

```bash
HUB_REPO_ID='sukasu403/shape-matching_89_with_dagger_30'
DATASET_ROOT='/home/yzh/具身智能/训练数据/shape-matching_89_with_dagger_30'
DATASET_REVISION='v1.0'

uv run --no-sync hf download "$HUB_REPO_ID" \
  --local-dir "$DATASET_ROOT" \
  --repo-type dataset \
  --revision "$DATASET_REVISION"
```

该仓库没有 `v1.0` 时改为实际版本，例如 `main`；下载 `dagger_merged` 时同时修改 `HUB_REPO_ID` 和 `DATASET_ROOT`。随后在训练命令中用一致的 `dataset.repo_id` 与 `dataset.root`。基座模型和 tokenizer 的下载配方放在[训练流程](training.md#train)。

参数依据：[数据编辑入口](../src/lerobot/scripts/lerobot_edit_dataset.py)、[可视化入口](../src/lerobot/scripts/lerobot_dataset_viz.py)、[审查工具](../src/lerobot/yzh/dataset_tools/review.py)、[合并工具](../src/lerobot/yzh/dataset_tools/merge.py)。

<a id="operations-audit"></a>

### 原始记录的只读诊断

遇到帧数不一致、索引错位或怀疑动作记录异常时，直接读取原始 Parquet 输出诊断报告：

```bash
uv run --no-sync python -m lerobot.yzh.dataset_tools.audit /path/to/dataset
# 可连续传入多个数据集根目录
uv run --no-sync python -m lerobot.yzh.dataset_tools.audit /path/to/dataset_a /path/to/dataset_b
```

`--help` 查看参数。工具检查已登记与实际帧数、episode / frame / 全局索引、时间戳递增和动作 / 状态的 NaN、Inf，并打印前六个关节的相邻帧变化和不同滞后帧的动作—状态偏差。

偏差统计要求 action 是绝对关节目标，且与 observation.state 单位一致；不包含夹爪。脚本一次读取所需列，大数据集需留出内存。报告供人工排查，异常不会自动修复，也不作为自动验收的退出码；视频、intervention 标记和完整 action chunk 需要另外检查。代码见 [audit.py](../src/lerobot/yzh/dataset_tools/audit.py)。

<a id="operations-采后验收与交付"></a>

### 采后验收与交付

以下是三相机现场指南生成的数据结构，实际文件以采集配置为准：

```text
piper_demo_年月日_时分秒/
├── meta/
│   ├── info.json                 基本信息和已保存条数
│   ├── stats.json                数据统计
│   ├── tasks.parquet             任务说明
│   └── episodes/                 每条演示索引和视频位置
├── data/                         状态、动作、时间戳等
└── videos/
    ├── observation.images.top/
    ├── observation.images.wrist/
    └── observation.images.down/
```

视频和表格按 `chunk-000/file-000.*` 分块，一个 MP4 可能包含多条 episode。不能用 MP4 数量当采集条数，也不能单删某个 MP4 来删除演示。

把 `DATASET_ROOT` 改成本次实际数据集目录，完全退出采集后做只读检查：

```bash
DATASET_ROOT='/home/cpy/桌面/yzh/piper/lerobot/outputs/datasets/piper_demo_实际时间戳'

uv run --no-sync python - "$DATASET_ROOT" <<'PY_CHECK'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
info = json.loads((root / "meta/info.json").read_text())
print("数据目录：", root)
print("已保存条数：", info["total_episodes"])
print("总帧数：", info["total_frames"])
print("记录帧率：", info["fps"])
print("机械臂类型：", info["robot_type"])
print("相机：", [key for key in info["features"] if key.startswith("observation.images.")])
PY_CHECK
```

以下入口使用已经同步的项目环境。现场三相机配方应看到 `30` FPS、`piper_follower`、`top` / `wrist` / `down`；两相机配方则没有 `down`。提前结束导致条数少于计划数量是正常的，重录丢弃的片段不计数。

计数正确不代表演示质量合格。检查夹爪与目标是否可见，是否黑屏、模糊、相机位移或长时间停顿，再按本页审查流程过滤坏片段。审核工具暂不可用时可先用播放器检查各相机视频，但按 episode 筛选仍须使用数据工具。

交付完整数据集根目录，保持 `meta/`、`data/`、`videos/` 相对位置；只交付视频不足以训练。同时注明任务描述、保留的 episode 数、相机安装位置与画面方向、物体摆放方式，以及交付的是原始数据还是过滤副本、是否仍有待处理片段。

<a id="problems"></a>

## 播放、完整性与合并排错

<details>
<summary>展开播放、完整性与合并排错</summary>

本页说明当前工具的依赖、失败处理与数据边界；正常操作顺序和完整命令在数据处理流程中维护。

<a id="problems-界面与依赖"></a>

### 界面与依赖

| 现象 | 核对与处理 |
| --- | --- |
| 合并面板与审查面板的依赖不同 | 合并默认使用 PyQt5；审查仍是 CustomTkinter / Tk，并要求 Tk 支持 Xft。两者使用根项目环境的 `desktop` 和 `dataset` extra；需要命令行可视化时按流程页准备 `dataset_viz` |
| 合并打开了旧界面，或提示缺 PyQt5 | `auto` 优先 Qt；只有缺 PyQt5 且未使用 `--source` / `--demo` 时才回退到 Zenity（已安装时）或 Tk。检查 `LEROBOT_GUI_BACKEND` 是否指定了旧后端，再按流程页同步依赖 |
| `--source` / `--demo` 被拒绝 | 两个参数仅支持 Qt；显式选择 `tk` / `zenity` 会报错。使用这两个参数或 `--backend qt` 时，缺 PyQt5 会退出，不会改用旧界面 |
| Qt 插件或图形会话错误 | Qt 窗口启动时会设置当前 PyQt5 的插件目录；其他导入错误、插件加载失败或没有图形会话不属于缺 PyQt5 的自动回退条件。保留完整报错，按[环境整理](archive/diagnostics.md#environment)核对实际解释器和外部库变量 |
| 审查缺 CustomTkinter 或 Tk / Xft | `desktop` extra 提供 Python 窗口包，不会替换解释器自带的 Tk。按错误中显示的解释器路径检查 Tk；系统 `python3-tk` 不一定适用于 uv 管理的 Python |

<a id="problems-审查与过滤"></a>

### 审查与过滤

| 现象 | 核对与处理 |
| --- | --- |
| 选了目录仍无法审查 | 选择包含 `meta/info.json` 和 `data/` 的单份数据集根目录；审查要求至少一个 episode 和视频相机。相机视频及其元数据必须一并保留 |
| 跳转编号无效 | 编号范围是 `0` 到 `total_episodes - 1`，输入后按回车或点击“跳转”。无效输入保留当前播放；翻编号页也不会切换当前视频 |
| 连续播放又回到了第 0 集，或播放了红色标记的集 | 连续播放会循环全部 episode，不会跳过待删除集。红色只表示过滤清单，原始数据未被删除；需要停在当前集时用暂停或“播完暂停” |
| 视频加载或解码失败 | 核对该相机文件是否存在，以及 episode 的视频时间范围是否有效；失败后播放停止，不会自动跳过坏集。保持 `meta/`、`data/`、`videos/` 的相对位置，不要按 MP4 数量猜 episode 编号 |
| 无法生成过滤副本 | 至少标记一集删除，并至少保留一集。输出路径必须尚不存在，不能包含源目录或位于源目录内；输出目录最后一级名称仅允许英文字母、数字、点、下划线和连字符 |
| 保存过滤副本失败 | 当前窗口中的删除标记会保留，可根据错误修正目录或依赖后再试。过滤先写临时目录，成功后才移到目标位置；不会原地修改源数据集 |

<a id="problems-qt-合并面板"></a>

### Qt 合并面板

| 现象 | 核对与处理 |
| --- | --- |
| 列表找不到数据集 | 扫描源目录的直接子目录及下一层命名空间，不做任意深度递归；也可通过“添加目录”选择单份数据集。缺 `meta/info.json` 或 `data/` 的目录不会作为有效输入 |
| 搜索后数量与可见勾选不一致 | 搜索只隐藏行，不取消已有勾选；隐藏的已选数据仍参与合并。清空搜索检查完整清单，或用“清空勾选”后重新勾选；“全选”只勾选当前可见行 |
| 刷新后手动目录或排序仍在 | 刷新保留手动添加的目录、已有勾选和顺序；它不是清空选择。开始前核对实际勾选清单 |
| 输出没有放在 `--source` 指定目录 | `--source` 只决定扫描位置。输出固定为 LeRobot home 下的 `namespace/dataset`；home 优先取 `HF_LEROBOT_HOME`，再按 `HF_HOME` / 缓存约定确定。以右侧实际路径预览为准 |
| “开始合并”不可点击 | 需至少两份不同的有效输入、合法 Repo ID、存在的 LeRobot 根目录和未占用的输出路径；输出不能位于输入内部。元信息读取失败时也会阻止启动，查看状态栏错误；`--demo` 不执行真实合并 |
| 能开始合并却随后报错 | 列表统计和路径检查不证明完整数据兼容；FPS、特征、机器人类型及实际文件由编辑后端继续检查。展开“运行日志”查看异常和退出码，确认输入元数据与文件一致 |
| 看不到日志，或进度条没有百分比 | 日志默认折叠，开始合并时自动展开，也可手动展开。进度条表示正在工作，不是数据完成比例；最终状态以进程退出结果为准 |
| 停止或失败后输出目录仍存在 | 合并直接写输出目录，停止不会自动清理或回滚，目录可能不完整；“打开输出目录”可打开这样的目录，不能据此判断成功。保留日志，重试时使用新的输出名称，检查后再决定如何处理旧目录 |
| 合并过程中无法关闭窗口 | 先点击“停止合并”，等待进程结束后再关闭；运行期间配置被锁定，不能同时启动另一轮 |

<a id="problems-数据边界"></a>

### 数据边界

- 当部分输入已有兼容的标量布尔 `intervention` 时，GUI 为缺少该列的来源补 `False`，并保留已有标记；所有输入都没有该列时不会新增。CLI 默认不补齐，混合演示和 DAgger 时按[合并配方](#operations-命令行显式目录合并演示--dagger)显式设置。
- RECAP sidecar 尚未接入普通编辑 / 合并工具，按 [RECAP 流程](advanced/recap.md#collection)处理，避免附加标注与 episode 索引错位。

实现依据：[审查与过滤](../src/lerobot/yzh/dataset_tools/review.py)、[合并入口与参数](../src/lerobot/yzh/dataset_tools/merge.py)、[Qt 窗口](../src/lerobot/yzh/dataset_tools/merge_window.py)。

</details>
