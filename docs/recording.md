# Piper 数据采集

[返回手册首页](README.md)

用主臂带动从臂采集人工示范。先选三相机或两相机配方；同一个数据集保持相机名称、分辨率、旋转和 FPS 一致。

[准备设备](setup.md) → 选择一种配方 → 采集并保存 → [审核数据](datasets.md)。模型执行中的人工纠正见 [DAgger](dagger.md)。

本页章节：[开始前与采集规则](#start) · [三相机现场采集：检查、启动、按键与收工](#three-cameras) · [两相机分批采集与续采](#two-cameras) · [示范质量与初次采集规模](#quality) · [相机、按键、复位与保存排错](#problems)。

按需展开章节；命令中的路径、设备和模型名称均需按实际情况核对。

<a id="start"></a>

## 开始前与采集规则

数采用人工操纵主臂带动一台从臂，通过 `lerobot-record` 保存相机、从臂状态、示教动作和任务文字，不需要训练好的模型。这里的“单臂”是一台执行任务的从臂，仍需要一台主臂。

三相机和两相机配方的 `top` 分辨率、旋转以及 `wrist` 旋转不同，不能当作同一训练 / 部署配置混用。按实际硬件和已有数据选择一份配方，并保持同一数据集的相机特征一致。

三相机续采时，复用[现场指南启动命令](#three-cameras-32-复制启动命令)，将 `DATASET_NAME` / `DATASET_DIR` 指向已有数据集、`resume` 改为 `true`，不要再生成新时间戳。`dataset.repo_id` 必须使用原标识，保持相机、机器人和 FPS 兼容；`dataset.num_episodes` 表示**本次追加**条数。

<a id="start-环境与使用范围"></a>

### 环境与使用范围

维护者首次准备环境：

```bash
uv sync --locked --inexact --extra piper-client --extra core_scripts
```

同一机器承担其他用途时，同时保留相应 extra，见[环境安装](setup.md#install)。环境已经同步后可用 `uv run --no-sync python -m lerobot.scripts.lerobot_record`。命令使用项目 `.venv`；终端环境检查和缺少依赖时的处理见[环境安装](setup.md#install)。

当前 Piper 固定使用 `can_master` 和 `can_follower`，没有 `robot.port` / `teleop.port` 参数。每次重启或重新插拔 CAN 后重新激活。连接、复位和退出都会触发机械臂动作；现场指南中的按键和退出步骤属于软件流程，不能替代硬件急停。

<a id="three-cameras"></a>

## 三相机现场采集：检查、启动、按键与收工

<details>
<summary>展开三相机现场采集：检查、启动、按键与收工</summary>

本指南用于在这台 Linux 电脑上，通过人工操纵 Piper 主臂，带动一台 Piper 从臂完成任务，并将相机画面、机械臂状态和示教动作保存成新的 LeRobot 数据集。适合第一次使用本机代码的操作者。

这里的“单臂”指 **一台执行任务的从臂**；操作时还需要一台供人手操纵的主臂。使用的是本地人工示教采集入口 `lerobot-record`，不需要加载训练好的模型。

本机项目位置为 `/home/cpy/桌面/yzh/piper/lerobot`；在其他副本或机器操作时，先把本页两个 `cd` 和数据目录基础路径改成实际仓库位置。下文沿用该项目在 2026 年 11 月 7 日的默认硬件配置。先完成设备准备，再执行采集命令；不要将整篇文档一次粘贴到终端运行。

<a id="three-cameras-1-先认识设备和数据"></a>

### 1 先认识设备和数据

| 名称 | 操作者需要知道的含义 |
| --- | --- |
| 主臂 | 人手操纵的示教机械臂，对应 CAN 接口 `can_master` |
| 从臂 | 跟随示教动作、接触物体并执行任务的机械臂，对应 `can_follower` |
| CAN | 电脑与机械臂通信的接口；主臂和从臂必须分清 |
| 相机别名 | 固定设备名称，避免相机插拔后 `/dev/video0` 等数字编号变化 |
| episode | 一条演示，例如完整地“抓起一个物体并放到指定位置” |
| 数据集 | 多条 episode 的集合，包含视频、状态、动作和任务说明；状态是从臂反馈位置，动作是主臂示教目标 |
| 复位 | 一条演示结束后，让机械臂回到起始位置、将物体重新摆好 |

默认相机配置如下。三路都要可用；只接两路时，原样启动会因缺少第三路相机而失败。

| 相机名称 | 设备别名 | 保存画面的宽 × 高 | 图像旋转 | 帧率 |
| --- | --- | --- | --- | --- |
| `top` | `/dev/video_top` | 480 × 640 | 90° | 30 FPS |
| `wrist` | `/dev/video_wrist` | 640 × 480 | 0° | 30 FPS |
| `down` | `/dev/video_down` | 640 × 480 | 0° | 30 FPS |

`top` 从相机读取 640 × 480 画面，再旋转成竖幅。应通过预览核对实际安装位置和画面方向，不要只根据相机的数字编号猜测是哪一台。

<a id="three-cameras-2-每次采集前准备设备"></a>

### 2 每次采集前准备设备

<a id="three-cameras-21-准备工作台"></a>

#### 2.1 准备工作台

1. 按本机原有接线连接主臂、从臂、USB CAN 适配器和三台相机，接通机械臂电源。
2. 固定相机和物体摆放区域，确认画面能看到任务目标及夹爪操作区域。
3. 为机械臂启动、每轮复位和退出时的回零动作留出空间。启动命令执行后会连接并移动机械臂。
4. 结束此前占用机械臂或相机的采集、遥操作、推理和预览程序。同一套设备只运行一套控制程序。

<a id="three-cameras-22-打开终端并进入项目"></a>

#### 2.2 打开终端并进入项目

在 Linux 桌面打开终端，执行：

```bash
cd "/home/cpy/桌面/yzh/piper/lerobot"
```

环境维护先按[环境安装](setup.md#install)完成 `uv sync --locked --inexact --extra piper-client --extra core_scripts`。下方直接用 `uv run --no-sync` 运行项目 `.venv` 中的采集命令，启动时不安装依赖，无需脚本前缀。每次打开新终端，先执行上面的 `cd`。

<a id="three-cameras-23-核对相机和-can-绑定"></a>

#### 2.3 核对相机和 CAN 绑定

打开已有设备面板：

```bash
bash src/lerobot/yzh/device_bindings/start.sh
```

在 **RGB 相机** 页签：

1. 刷新设备列表，为 `video_top`、`video_wrist`、`video_down` 选择各自的 RGB 相机。
2. 使用“预览画面”逐一确认。不要选择深度、红外或元数据节点。
3. 如果面板只有 `video_top` 和 `video_wrist`，点击 **＋ 添加别名**，补上 `video_down`。
4. 需要修改绑定时，确保三路映射都在面板中，再点击 **保存绑定**，按系统提示输入管理员密码。保存会替换这个工具管理的整组映射，因此不能只保留新加的一路。
5. 检查完后关闭相机预览窗口，释放设备。

相机别名通常重启后仍有效。已有映射正确时不用反复保存；相机缺少唯一序列号、按 USB 位置绑定时，应保持原有 USB 插口。

在 **机械臂 CAN** 页签：

1. 分别选择主臂和从臂对应的 USB CAN 端口，两者不能是同一个。
2. 保持名称 `can_master`、`can_follower`，波特率均为 `1000000`。
3. 点击 **绑定并激活主从臂**，完成系统授权，确认激活成功。

**电脑重启或 USB CAN 重新插拔后，要重新激活 CAN。** 工具只设置当前运行状态，不会自动配置开机激活。不要照搬另一台机器的 USB 端口编号。

在终端可以做以下只读检查：

```bash
ls -l /dev/video_top /dev/video_wrist /dev/video_down
ip -details link show can_master
ip -details link show can_follower
```

三路相机别名应能找到对应设备；两个 CAN 接口应带有 `UP` 标志，并显示 `bitrate 1000000`。如果缺少接口或别名，先回到设备面板处理。

<a id="three-cameras-3-设置并启动一个新数据集"></a>

### 3 设置并启动一个新数据集

<a id="three-cameras-31-先检查采集入口"></a>

#### 3.1 先检查采集入口

这条命令只显示帮助，不连接机械臂：

```bash
uv run --no-sync python -m lerobot.scripts.lerobot_record --help
```

正常时会列出 `--robot.type`、`--teleop.type` 和 `--dataset.*` 等参数。若提示 Python 路径不存在或缺少模块，先按[问题记录](#problems)处理环境问题。

<a id="three-cameras-32-复制启动命令"></a>

#### 3.2 复制启动命令

先将下面 `TASK_DESCRIPTION` 的示例文字改成实际任务，再整段执行。命令使用当前三路相机配置，数据保存在本机；每次执行都会生成新的时间戳名称。

```bash
cd "/home/cpy/桌面/yzh/piper/lerobot"

DATASET_NAME="piper_demo_$(date +%Y%m%d_%H%M%S)"
DATASET_DIR="/home/cpy/桌面/yzh/piper/lerobot/outputs/datasets/${DATASET_NAME}"
TASK_DESCRIPTION="抓起物体并放到目标位置"

printf '本次数据保存到：%s\n' "$DATASET_DIR"

uv run --no-sync python -m lerobot.scripts.lerobot_record \
  --robot.type=piper_follower \
  --teleop.type=piper_leader \
  --dataset.repo_id="local/${DATASET_NAME}" \
  --dataset.root="$DATASET_DIR" \
  --dataset.single_task="$TASK_DESCRIPTION" \
  --dataset.fps=30 \
  --dataset.num_episodes=50 \
  --dataset.episode_time_s=60 \
  --dataset.reset_time_s=60 \
  --dataset.no_stamp=true \
  --dataset.push_to_hub=false \
  --display_data=false \
  --resume=false
```

这条命令启动后会自动连接设备、回零并开始倒计时。**第一条演示不需要按右键开始；看到“正在记录 episode 0”后直接操作主臂。**

命令中的反斜杠 `\` 表示下一行仍属于同一条命令。复制时保留它，且不要在反斜杠后面加空格或注释。

<a id="three-cameras-33-常用参数"></a>

#### 3.3 常用参数

| 参数 | 本例取值 | 含义 |
| --- | --- | --- |
| `dataset.single_task` | 实际任务的一句话说明 | 随数据保存，例如“将红色方块放入白色盒子” |
| `dataset.num_episodes` | `50` | 本次要成功保存的条数；重录丢弃的条不计数，软件不判断任务成败 |
| `dataset.episode_time_s` | `60` | 每条最多录制 60 秒，可用右键提前结束 |
| `dataset.reset_time_s` | `60` | 每条之后最多留 60 秒摆物，可用右键提前结束 |
| `dataset.fps` | `30` | 目标采样频率，每秒 30 帧 |
| `dataset.root` | `DATASET_DIR` | 数据实际保存目录 |
| `dataset.repo_id` | `local/时间戳名称` | 数据集标识；这里使用本地命名，不要求登录账号 |
| `dataset.no_stamp` | `true` | 名称已经包含时间戳，不再由程序追加一次 |
| `dataset.push_to_hub` | `false` | 本次只保存到本机 |
| `display_data` | `false` | 不开启额外的实时可视化窗口，相机仍正常采集和保存 |
| `resume` | `false` | 新建数据集 |

第一次只想熟悉流程时，可把条数改成 `2`；`0` 表示不录制，不表示不限条数。其余参数可以继续使用上面的值。实际录制时长不足 60 秒时，任务完成就按右键结束，不必刻意等满时间。

数据集最终目录由程序创建，不要提前执行 `mkdir "$DATASET_DIR"`；新建时该目录必须尚不存在。

<a id="three-cameras-4-一条演示从开始到保存的完整过程"></a>

### 4 一条演示从开始到保存的完整过程

正常流程如下；最后一条和主动退出时会跳过中间的复位阶段。

```text
连接设备并回零
      ↓
3 秒开始倒计时
      ↓
录制任务  → 人手操纵主臂，从臂跟随，图像和动作正在记录
      ↓ 任务完成按 → / n，或录制时限到达
3 秒回零提示 → 程序回零
      ↓
恢复实验环境 → 摆回物体；这段不计入数据，但主从臂仍可遥操作
      ↓ 摆好后按 → / n，或复位时限到达
保存本条并编码视频
      ↓
显示“episode N 采集完毕”
      ↓
下一条 3 秒倒计时，自动开始
```

按终端提示操作：

| 终端出现的内容 | 当前正在做什么 | 操作者的动作 |
| --- | --- | --- |
| 设备连接、回零等日志 | 初始化主臂、从臂和相机 | 等待连接完成，留出回零空间 |
| `3s 后开始采集 episode 0` | 本条开始前的倒计时 | 物体已摆好，准备操纵主臂；不要抢按右键 |
| `正在记录 episode 0；剩余时间…` | 正式录制 | 连贯地完成一次任务 |
| `主从臂将 3s 后回零` | 即将自动回零 | 等待机械臂回零，避开运动范围 |
| `请在 …s 内恢复实验环境` | 本条结束后的复位阶段 | 重新摆好物体，完成后按一次右键 |
| `episode 0 采集完毕` | 本条已完成保存 | 准备下一条，编号会变为 1 |
| `数据采集完毕`、失能倒计时等 | 整场采集的保存和退出过程 | 按失能提示扶稳从臂，等待“程序结束”和终端提示符恢复 |

**右键结束录制后，数据通常还没有完成保存。** 正常流程会先回零、留出摆物时间，再保存本条。视频编码可能需要等待；不要因为暂时没有新画面就关闭终端。

复位时间结束会自动继续下一条，没有额外的“确认开始”步骤。需要更多摆物时间时，应在下次启动前增大 `dataset.reset_time_s`。

<a id="three-cameras-5-按键速查"></a>

### 5 按键速查

按键在运行采集的终端中使用，不需要按 Enter。建议每次只按一下，观察提示变化后再进行下一步。

| 按键 | 在“正在记录”阶段 | 在“恢复实验环境”阶段 |
| --- | --- | --- |
| **→** 或 **n** | 提前结束本条录制，进入回零和复位；最后一条直接保存退出 | 提前结束摆物时间，保存刚录完的本条，然后进入下一条倒计时 |
| **←** 或 **r** | 标记丢弃本条，经过回零和复位后重新录同一编号 | 丢弃刚才录完但尚未保存的本条，准备重录同一编号 |
| **Esc** 或 **q** | 结束整场采集；已有帧且未标记重录时，保存当前录到的片段 | 结束整场采集；通常保存刚录完的本条；若这条已标记重录，则丢弃 |
| 空格、Enter、↑、↓ | 没有暂停或开始功能 | 没有暂停或开始功能 |
| **Ctrl+C** | 中断程序，当前尚未保存的一条不会按正常流程提交 | 同样可能丢失刚录完、还没保存的一条 |

记住这几个边界：

- **本入口没有暂停后继续同一条的按键。** 录制不顺时用左键重录。
- **左键只能丢弃当前尚未保存的一条。** 已出现“episode N 采集完毕”的历史数据，需要采集结束后用审核工具处理。
- **Esc 不是“丢弃本条”。** 如果任务没做完就按 Esc，未完成的片段也可能保存。
- 在 3 秒倒计时、自动回零或保存过程中，不要连续按键。某些阶段不会立即处理按键，提前按右键或退出可能让下一条还没采到帧就结束。
- 在 Wayland 或远程终端中，将焦点放在采集终端；方向键不灵时可用 `n`、`r`、`q`。使用英文输入模式，不要把采集命令作为后台任务运行。

**Esc 和 Ctrl+C 都不是硬件急停。** 正常退出还会执行保存、回零和失能步骤。出现碰撞风险或异常运动时，按现场设备的急停流程处理；不要等待采集软件完成退出。

<a id="three-cameras-指示灯提示"></a>

#### 指示灯提示

灯光用于辅助识别当前阶段：普通数采的绿闪是录制前倒计时，绿常亮是正在录制；完整灯态、复位/退出的区别及开关参数见[指示灯作用与配置](tools.md#light)。灯未连接时以终端提示为准。

<a id="three-cameras-6-四种常见操作情景"></a>

### 6 四种常见操作情景

<a id="three-cameras-61-完成一条后继续采集"></a>

#### 6.1 完成一条后继续采集

1. 看到“正在记录 episode N”后，操作主臂完成任务。
2. 任务完成，按一次 **→** 或 **n**。
3. 等待回零，看到“恢复实验环境”后摆回物体。
4. 摆好后按一次 **→** 或 **n**，或等待复位计时结束。
5. 等待本条保存和下一条倒计时，再开始下一次演示。

<a id="three-cameras-62-抓取失败或演示录坏了"></a>

#### 6.2 抓取失败或演示录坏了

1. 在录制中按一次 **←** 或 **r**。
2. 等待回零，重新摆好物体。
3. 在“恢复实验环境”阶段按 **→** 或 **n** 跳过剩余等待。
4. 程序丢弃失败片段，下一次仍录同一个 episode 编号。

如果录完后才发现失败，但还处在紧随其后的“恢复实验环境”阶段，也可以按 **←** 或 **r** 丢弃这条。按下后会进入重录准备，因此先把物体摆好再按。

<a id="three-cameras-63-最后一条做好了-想提前收工"></a>

#### 6.3 最后一条做好了 想提前收工

有两种正常操作方式：

- 当前任务已经完成、仍显示“正在记录”时，按 **Esc** 或 **q**。程序保存已经录到的内容并退出。
- 已按右键结束录制，当前在“恢复实验环境”阶段时，按 **Esc** 或 **q**。程序保存刚完成的这条并退出。

然后等待视频编码、回零和失能完成。终端会提示从臂失能倒计时，按提示扶稳，避免失能后下落；看到“程序结束”并恢复终端提示符后，再关闭窗口。

<a id="three-cameras-64-当前这一条不要了-也想结束采集"></a>

#### 6.4 当前这一条不要了 也想结束采集

1. 在“正在记录”阶段按 **←** 或 **r**，将本条标记为重录。
2. 等待回零，并明确看到 **“请在 …s 内恢复实验环境”**。
3. 此时按 **Esc** 或 **q**。程序丢弃这条已标记重录的数据并退出；更早保存好的条目保留。

不要连续快速按“左键、Esc”，也不要等到下一条倒计时才操作。这一流程依赖当前仍处在该条的复位阶段。

<a id="three-cameras-7-采后验收与交付"></a>

### 7 采后验收与交付

程序结束后在原终端查看本次输出目录：

```bash
printf '%s\n' "$DATASET_DIR"
```

按[数据集验收](datasets.md#operations-采后验收与交付)核对保存条数、相机字段和视频，再用[多相机审核工具](datasets.md#operations-2-人工审查与过滤)逐条筛选。复制完整的数据集目录，保留 `meta/`、`data/` 和 `videos/` 的相对位置。

<a id="three-cameras-8-常见问题"></a>

### 8 常见问题

相机 / CAN 缺失、方向键无响应、复位与保存顺序、已有目录、帧率、温度和可选指示灯问题集中在[问题记录与排错](#problems)。审核和过滤步骤只在[数据处理流程](datasets.md#operations)维护。

<a id="three-cameras-9-现场操作速记"></a>

### 9 现场操作速记

```text
准备：确认三路相机 → 激活主从 CAN → 关闭预览 → 摆好物体
启动：运行新建命令 → 等待连接回零 → 等 3 秒 → 自动开始录制
做好：正在记录时按 → 或 n → 等回零 → 摆物 → 按 → 或 n → 等保存
录坏：正在记录时按 ← 或 r → 等回零 → 摆物 → 按 → 或 n → 同编号重录
收工：完成任务后按 Esc 或 q → 等保存 → 按失能提示扶稳从臂 → 等程序结束
丢弃并收工：正在记录时按 ← 或 r → 等到恢复实验环境阶段 → Esc 或 q
验收：核对 meta/info.json 条数 → 检查三路画面 → 按条审核 → 交付完整目录
```

<a id="three-cameras-10-维护入口"></a>

### 10 维护入口

日常命令见[数采导航](#start)，目录和调用关系见[人工示教数采结构](development/architecture.md#recording)。此现场流程已按本机 Piper 的录制入口、键盘控制、默认相机配置和退出流程核对。

`DATASET_DIR` 只在设置它的终端中有效；换终端后需重新设置完整目录。也可以在文件管理器中打开 `/home/cpy/桌面/yzh/piper/lerobot/outputs/datasets`，找到对应时间戳的 `piper_demo_年月日_时分秒` 文件夹。

</details>

<a id="two-cameras"></a>

## 两相机分批采集与续采

<details>
<summary>展开两相机分批采集与续采</summary>

本页保留旧 `piper.txt` 的 **top + wrist 两相机**配方，适用于仍使用该硬件和图像约定的历史数据。第一次使用本机默认三相机配置，请先读[单臂现场指南](#three-cameras)。本页用于主臂带从臂采集演示。模型接管纠正数据见 [DAgger](dagger.md#start)，模型自主执行见[真机部署](deployment.md#start)。命令在机器人电脑的仓库根目录执行。

<a id="two-cameras-启动前与公共配置"></a>

### 启动前与公共配置

先在[设备绑定面板](setup.md#devices)确认主臂为 `can_master`、从臂为 `can_follower`，波特率 `1000000`。当前 Piper 实现固定使用这两个 CAN 名称，**没有** `--robot.port` / `--teleop.port` 配置项。不要根据 USB 设备号大小猜测主从臂。

连接、复位和退出流程会使机械臂回零；执行前腾出主从臂运动空间，结束后等程序完成回零再断电。单独预览相机的程序应先退出，避免与采集占用同一视频设备。

先修改并执行这段公共配置；每个新终端都需执行一次：

```bash
DATASET_NAMESPACE='block'
DATASET_NAME='shape-matching_0-10'
DATASET_BASE_DIR="$HOME/.cache/huggingface/lerobot"
DATASET_REPO_ID="${DATASET_NAMESPACE}/${DATASET_NAME}"
DATASET_ROOT="${DATASET_BASE_DIR}/${DATASET_REPO_ID}"
TASK='Place the block on the shape-matching board.'
NUM_EPISODES=10
EPISODE_SECONDS=90
RESET_SECONDS=30

CAMERAS='{
  "top": {
    "type": "opencv",
    "index_or_path": "/dev/video_top",
    "width": 640,
    "height": 480,
    "fps": 30,
    "rotation": 0
  },
  "wrist": {
    "type": "opencv",
    "index_or_path": "/dev/video_wrist",
    "width": 640,
    "height": 480,
    "fps": 30,
    "rotation": 180
  }
}'
```

此处保留旧 `piper.txt` 的两相机、30 FPS 配方。`rotation` 与分辨率需要按实际画面调整；当前代码默认还有 `down` 相机，本页显式传入完整 `CAMERAS` 后只使用 `top`、`wrist`。后续训练和部署必须保持相机名称及预处理约定一致。

`DATASET_ROOT` 是最终数据集目录，将包含 `meta/`、`data/`、`videos/`；不是这些目录的父级。新建采集时使用尚不存在的目录。`DATASET_NAMESPACE` 在本地可自定义，上传时再使用有权限的 HF 用户名 / 组织名。

<a id="two-cameras-1-先验证遥操作"></a>

### 1. 先验证遥操作

执行公共配置后，运行：

```bash
uv run --no-sync lerobot-teleoperate \
  --robot.type=piper_follower \
  --robot.id=my_follower_arm \
  --robot.cameras="$CAMERAS" \
  --teleop.type=piper_leader \
  --teleop.id=my_leader_arm \
  --display_data=true \
  --fps=30
```

确认主从臂方向、夹爪以及两路画面正确后，按 `Ctrl+C` 结束遥操作，等待断开流程完成，再启动采集。

<a id="two-cameras-2-新建数据集"></a>

### 2. 新建数据集

执行公共配置后，运行：

```bash
uv run --no-sync lerobot-record \
  --robot.type=piper_follower \
  --robot.id=my_follower_arm \
  --robot.cameras="$CAMERAS" \
  --teleop.type=piper_leader \
  --teleop.id=my_leader_arm \
  --display_data=true \
  --dataset.repo_id="$DATASET_REPO_ID" \
  --dataset.root="$DATASET_ROOT" \
  --dataset.no_stamp=true \
  --dataset.single_task="$TASK" \
  --dataset.num_episodes="$NUM_EPISODES" \
  --dataset.episode_time_s="$EPISODE_SECONDS" \
  --dataset.reset_time_s="$RESET_SECONDS" \
  --dataset.fps=30 \
  --dataset.push_to_hub=false
```

`no_stamp=true` 保留此处自管的名称，便于后续分批合并。若移除该参数，当前代码会为新建数据集的 `repo_id` 追加日期时间；续采时需使用实际生成的名称。另录一批时修改 `DATASET_NAME` 并重新执行公共配置，避免复用已有目录。

旧“长尾夹收纳”配方只需要把公共配置改为以下值，再运行相同的录制命令：

```bash
DATASET_NAMESPACE='take_storage'
DATASET_NAME='storage_binder'
DATASET_REPO_ID="${DATASET_NAMESPACE}/${DATASET_NAME}"
DATASET_ROOT="${DATASET_BASE_DIR}/${DATASET_REPO_ID}"
TASK='Put the long tail binder clips on the desk back into their box.'
NUM_EPISODES=50
EPISODE_SECONDS=60
RESET_SECONDS=30
```

<a id="two-cameras-采集过程与按键"></a>

#### 采集过程与按键

三相机和两相机使用相同的录制流程。开始前阅读[采集到保存的完整过程](#three-cameras-4-一条演示从开始到保存的完整过程)和[按键速查](#three-cameras-5-按键速查)：`→/n` 结束当前循环、`←/r` 重录、`Esc/q` 停止；停止不会自动丢弃当前片段。

<a id="two-cameras-3-续采已有数据集"></a>

### 3. 续采已有数据集

公共配置中的 `DATASET_REPO_ID`、`DATASET_ROOT` 改为已有数据集，保持相机、FPS 和机器人设置兼容，再运行：

```bash
uv run --no-sync lerobot-record \
  --robot.type=piper_follower \
  --robot.id=my_follower_arm \
  --robot.cameras="$CAMERAS" \
  --teleop.type=piper_leader \
  --teleop.id=my_leader_arm \
  --display_data=true \
  --resume=true \
  --dataset.repo_id="$DATASET_REPO_ID" \
  --dataset.root="$DATASET_ROOT" \
  --dataset.no_stamp=true \
  --dataset.single_task="$TASK" \
  --dataset.num_episodes="$NUM_EPISODES" \
  --dataset.episode_time_s="$EPISODE_SECONDS" \
  --dataset.reset_time_s="$RESET_SECONDS" \
  --dataset.fps=30 \
  --dataset.push_to_hub=false
```

这里 `num_episodes` 表示**本次追加**的轮数，不是期望最终总数。续采分支不会再添加时间戳。

<a id="two-cameras-4-采后检查"></a>

### 4. 采后检查

退出后等待视频编码完成，按[数据处理](datasets.md#operations)查看 episode、多相机同步、动作和任务文字，再决定过滤、合并和上传。采集故障统一查[问题记录与排错](#problems)。

参数依据：[Piper 从臂配置](../src/lerobot/robots/piper_follower/config_piper_follower.py)、[主臂配置](../src/lerobot/teleoperators/piper_leader/config_piper_leader.py)、[录制入口](../src/lerobot/scripts/lerobot_record.py)、[数据集录制配置](../src/lerobot/configs/dataset.py)、[键盘控制](../src/lerobot/utils/keyboard_input.py)。

指示灯的绿常亮同时用于遥操作和录制，是否写盘取决于当前入口；颜色、闪烁及配置见[指示灯说明](tools.md#light)。

</details>

<a id="quality"></a>

## 示范质量与初次采集规模

<details>
<summary>展开示范质量与初次采集规模</summary>

原指南中的数采经验集中于此。下面的数量和时长是初次试验参考，实际需要由任务覆盖度和评估决定。

Good data beats clever models. Adopt these defaults and deviate only with evidence.

<a id="quality-setup--ergonomics"></a>

### Setup & ergonomics

- **Fix the rig and cameras** before touching the software. If the rig vibrates or the operator gets frustrated, fix that first — more bad data won't help.
- **Lighting matters more than resolution.** Diffuse, consistent light. Avoid moving shadows.
- **"Can you do the task from the camera view alone?"** If no, your cameras are wrong. Fix before recording.
- Enable **action interpolation** for rollouts when available for smoother trajectories.

<a id="quality-practice-before-you-record"></a>

### Practice before you record

- Do 5–10 demos without recording. Build a deliberate, repeatable strategy.
- Hesitant or inconsistent demos teach the model hesitation.

<a id="quality-quality-over-speed"></a>

### Quality over speed

Deliberate, high-quality execution beats fast sloppy runs. Optimize for speed only **after** strategy is dialed in — never trade quality for it.

<a id="quality-consistency-within-and-across-episodes"></a>

### Consistency within and across episodes

Same grasp, approach vector, and timing. Coherent strategies are much easier to learn than wildly varying movements.

<a id="quality-start-small-then-extend-the-golden-rule"></a>

### Start small, then extend (the golden rule)

- **First 50 episodes = constrained version** of the task: one object, fixed position, fixed camera setup, one operator.
- Train a quick ACT model. See what fails.
- **Then add diversity** along one axis at a time: more positions → more lighting → more objects → more operators.
- Don't try to collect the "perfect dataset" on day one. Iterate.

<a id="quality-policy-choice-for-beginners"></a>

### Policy choice for beginners

See [policy selection](training.md#policy) and [training budgets](training.md#budget).

<a id="quality-recommended-defaults-for-your-first-task"></a>

### Recommended defaults for your first task

| Setting          | Value                                                                                                                                                 |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| Episodes         | **50** to start, scale to 100–300 after first training                                                                                                |
| Episode length   | 20–45 s (shorter is fine for grasp/place)                                                                                                             |
| Reset time       | 10 s                                                                                                                                                  |
| FPS              | 30                                                                                                                                                    |
| Cameras          | **2 cameras recommended**: 1 fixed front + 1 wrist. Multi-view often outperforms single-view. A single fixed camera also works to keep things simple. |
| Task description | Short, specific, action-phrased sentence                                                                                                              |

<a id="quality-troubleshooting-signal"></a>

### Troubleshooting signal

- Policy fails at one specific stage → record 10–20 more episodes **targeting that stage**.
- Policy flaps / oscillates → check demonstration consistency and training progress; re-record worst episodes (use **←** to redo).
- Policy ignores the object → check camera framing and lighting as well as model and input configuration.

</details>

<a id="problems"></a>

## 相机、按键、复位与保存排错

<details>
<summary>展开相机、按键、复位与保存排错</summary>

适用于人工主臂示教的 `lerobot-record`。模型执行中的人工接管问题见 [DAgger 排错](dagger.md#problems)。

| 现象 | 处理方式 |
| --- | --- |
| `./.venv/bin/python` 不存在 | 先确认位于正确仓库根目录；环境缺失时按[环境安装](setup.md#install)重建项目环境，不随意切换系统 Python |
| `uv: 未找到命令` | 按[环境安装](setup.md#install)提供独立 uv；用 `command -v uv` 核对 PATH，本机独立可执行文件为 `~/.local/bin/uv` |
| 找不到 `can_master` 或 `can_follower` | 在设备面板重新激活；电脑重启或 CAN 插拔后需再次执行 |
| 相机路径不存在，尤其是 `video_down` | 默认配置需要三路；在 RGB 页签补齐别名，保存时保留整组三路。历史两相机设备使用[显式两相机配方](#two-cameras) |
| 相机打开失败或超时 | 关闭预览和其他控制程序，检查 USB 连接、别名和实际画面；绑定冲突见[工具排错](tools.md#problems-相机和-can) |
| 方向键没有反应 | 将焦点放在采集终端，用英文 `n/r/q`，并确认不在倒计时、回零或编码阶段；监听环境说明见下方 |
| 按右键后没有立即显示保存成功 | 正常流程先回零、恢复环境，再保存和编码视频；等待 `episode N 采集完毕`，不要提前关闭终端 |
| 物体还没摆好就开始下一条 | 复位计时会自动结束；下次启动前增大 `dataset.reset_time_s`，本入口没有暂停键 |
| 按 Esc 后保存了未完成的任务 | Esc 不等于丢弃，会保留当前已有帧；在本轮尚未保存时用重录流程丢弃，或采后[审核过滤](datasets.md#operations-2-人工审查与过滤) |
| 目录已经存在，无法新建 | 重新生成时间戳名称或改批次名，不删除已有数据绕过错误；确实追加时使用数采页的续采步骤 |
| 实际帧率偏低或循环超时 | 关闭额外预览，检查相机和磁盘负载，保存日志供排查；目标 `30` FPS 不代表实际已达到 |
| 温度异常或超限 | 停止安排后续采集，按现场流程处理设备；温度监控和软件退出键不能替代硬件急停 |
| 审核窗口缺少 `customtkinter` | 使用[数据审查命令](datasets.md#operations-2-人工审查与过滤)提供依赖，或由维护者按下方方法补齐现有环境 |
| 可选指示灯连接失败或看不懂灯色 | 默认允许无灯继续，以终端提示为准；`required=true` 会要求初始化成功。依赖、USB 权限和运行中降级见[指示灯排错](tools.md#light-problems) |

<a id="problems-终端与按键"></a>

### 终端与按键

X11 使用全局键盘监听；Wayland / 无桌面 SSH 回退到交互 TTY。保持运行采集的终端焦点，使用英文输入模式，优先 `n`（结束当前循环）、`r`（重录）、`q`（停止），避免远程方向键转义序列被拆分。没有可用桌面且 stdin 不是 TTY 时，快捷键不可用；不要把交互采集放到后台。

倒计时、自动回零和保存过程不保证立即处理按键，不要连续提前按键。空格、Enter、上下方向键没有暂停 / 开始功能。完整边界和“丢弃并收工”操作见[现场按键与情景](#three-cameras-5-按键速查)。

<a id="problems-为既有环境补齐审核工具"></a>

### 为既有环境补齐审核工具

先在仓库根目录补齐锁定的 GUI 和数据集依赖，再从固定项目环境启动：

```bash
uv sync --locked --inexact --extra desktop --extra dataset
uv run --no-sync python -m lerobot.yzh.dataset_tools.review
```

`--inexact` 保留现有数采 / 训练包。不要把缺包问题转交给另一套 Conda 环境；Tk 字体或开窗问题应针对实际解释器检查。普通数采可用并不代表桌面依赖已经安装，完整操作见[数据处理](datasets.md#operations)。

</details>
