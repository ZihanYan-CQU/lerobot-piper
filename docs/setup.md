# 环境与设备

[返回手册首页](README.md)

首次使用或更换电脑，从这里完成环境安装、相机别名和主从 CAN 绑定。命令在当前机器的仓库根目录运行。

先按用途安装依赖 → 绑定并检查设备 → 打开[采集](recording.md)或[部署](deployment.md)手册。

本页章节：[安装与迁移](#install) · [相机和 CAN 绑定](#devices) · [环境、认证和日志排错](#problems)。

按需展开章节；命令中的路径、设备和模型名称均需按实际情况核对。

<a id="install"></a>

## 安装与迁移

本页只负责环境、依赖和目录约定。命令使用 Bash，在**当前机器的仓库根目录**执行；本机原工作目录是 `/home/cpy/桌面/yzh/piper/lerobot`，其他机器按实际位置进入仓库。

本仓库使用 uv 管理工作环境。主项目使用根 `.venv`，Panda 和 Reacher 使用 `examples/mujoco_sim/.venv`，Piper 专用仿真使用 `examples/piper_sim/.venv`。设备绑定面板使用系统 Python / GTK。旧 Conda 环境用于[显式诊断与对照](archive/diagnostics.md#environment-旧入口退役与旧环境对照)。项目环境缺失时按本页重新同步。

<a id="install-0-直接运行流程命令"></a>

### 0. 直接运行流程命令

Piper 数采、训练、部署和常用桌面工具统一使用仓库根目录 `.venv`。在仓库根目录执行：

```bash
# 检查当前项目使用的 Python；不会启动机械臂。
uv run --no-sync python -c 'import sys; print(sys.executable); print(sys.base_prefix)'
```

先按下一节安装所需依赖，日常直接执行 `uv run --no-sync lerobot-record ...`、`uv run --no-sync lerobot-train ...` 或 `uv run --no-sync python -m 模块 ...`。`--no-sync` 使用已准备好的项目环境，启动时不增删依赖。

uv 本身应独立安装并加入 PATH，见[官方安装说明](https://docs.astral.sh/uv/getting-started/installation/)。本机使用 `~/.local/bin/uv`，可用 `command -v uv` 核对。设备绑定的 GTK 面板使用系统 Python；MuJoCo 使用[独立仿真环境](advanced/simulation.md#workflow)。

核查证据、旧入口退役情况和外部环境混用排查见 [uv 环境整理记录](archive/diagnostics.md#environment)。

<a id="install-1-选择所需环境"></a>

### 1. 选择所需环境

先安装 uv 和 Git。如果当前终端激活了 Conda，先运行 `conda deactivate`，嵌套激活时重复退出。直接 `uv run` 会继承终端环境，不负责清理外部变量；安装或运行前若曾设置这些覆盖项，在当前终端清除：

```bash
unset UV_PROJECT_ENVIRONMENT UV_PROJECT UV_WORKING_DIR UV_PYTHON UV_CONFIG_FILE UV_NO_CONFIG
unset UV_PYTHON_PREFERENCE UV_NO_MANAGED_PYTHON UV_ENV_FILE UV_ISOLATED UV_NO_PROJECT
unset PYTHONHOME PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
unset VIRTUAL_ENV
```

项目由 [.python-version](../.python-version) 固定 Python `3.12.14`，[pyproject.toml](../pyproject.toml) 要求 Python `>=3.12` 并使用 uv 管理的解释器；依赖版本由 [uv.lock](../uv.lock) 锁定。

| 机器用途 | 同步命令 | 覆盖范围 |
| --- | --- | --- |
| Pi0.5 训练 | `uv sync --locked --extra pi05-training` | 单卡 / 多卡、guided / trained RTC、数据集 |
| GPU 推理服务器 | `uv sync --locked --extra pi05-server` | deployment / DAgger、gRPC、Pi0.5、诊断 |
| Piper 真机部署 / DAgger | `uv sync --locked --extra piper-client` | gRPC、pyAgxArm、CAN、数据集、RealSense、键盘控制 |
| 单机 Pi0.5 + Piper 推理、采集 | `uv sync --locked --extra pi --extra piper` | 用于 OpenCV 相机自主部署和 RLT。使用 RealSense 时加 `--extra intelrealsense`。采集 DAgger、采集 RECAP 或部署已训练的 RECAP 策略时加 `--extra dataset`。[本地部署](deployment.md#local) |
| Piper 遥操作 / 普通数采，含实时画面 | `uv sync --locked --extra piper-client --extra core_scripts` | 上述机器人依赖及录制 / 遥操作 CLI 的可视化依赖 |
| 数据集查看 / 过滤 / 合并 | `uv sync --locked --extra dataset_viz --extra desktop` | 数据读写、视频解码、可视化和审查 GUI |
| WN-A100 / GitHub 上传 GUI | `uv sync --locked --extra desktop` | 使用 PyQt5；数据审核 GUI 的 CustomTkinter 也在此 extra，Pillow 为核心依赖 |
| 可选 USB 指示灯 | `uv sync --locked --inexact --extra gamepad` | 复用现有 extra 的 hidapi，同时会安装 pygame；配置见[指示灯](tools.md#light) |

`piper-client` 已包含 `intelrealsense`，Linux 上会安装 `pyrealsense2`。实时显示所需的 `viz` 由 `core_scripts` 提供，不要只装 `piper-client` 后直接使用 `--display_data=true`。

同一机器承担多种用途时，一次列出所有需要的 extra，例如：

```bash
uv sync --locked \
  --extra pi05-training \
  --extra pi05-server \
  --extra piper-client \
  --extra core_scripts \
  --extra desktop
```

`uv sync` 默认会移除未选中的依赖，完整同步时要一次列出这台机器需要的全部 extra。向已经可用的机器补充某项能力时使用 `--inexact`，例如 `uv sync --locked --inexact --extra desktop`，保留已有的其他依赖。流程页采用这个增量准备方式；需要从头复现环境时按上表选择用途并集做完整同步。

日常运行统一使用 `uv run --no-sync 命令 参数...`。安装和运行分开，避免数采、训练或 GUI 启动时临时改变环境。

<a id="install-2-系统与桌面依赖"></a>

### 2. 系统与桌面依赖

uv 管理 Python 包；新机器仍需安装对应的 NVIDIA 驱动、FFmpeg 及共享库，并配置 CAN、相机设备和访问权限。设备绑定工具使用系统 Python/GTK，安装命令见[设备绑定](#devices)。桌面数据审查、GPU 监控和代码上传工具各自的额外依赖见[工具导航](tools.md)。

普通 `lerobot-record` 的离散按键在 Wayland / SSH 下可回退到交互终端，见[数采控制键](recording.md#three-cameras-5-按键速查)；DAgger 的键盘接管要求按其[流程说明](dagger.md#start)配置，不应套用普通数采的按键表。

默认 Python 包源是项目配置的清华源；Linux 上的 `torch`、`torchvision` 使用 PyTorch CUDA 12.8 专用源。`pyAgxArm` 从 `agilexrobotics/pyAgxArm` 的 GitHub 仓库安装，锁定提交 `4b0f06585db3324222616999afeda9037df2e8bd`。清华源不代理这两个外部来源。

<a id="install-3-迁移与依赖维护"></a>

### 3. 迁移与依赖维护

迁移时带上完整代码、`pyproject.toml`、`uv.lock` 和 `.python-version`，在新机器重新同步 `.venv`。不要直接复制旧 `.venv` 或 Conda 环境。

无需激活 Conda，也不要默认把 `$CONDA_PREFIX/lib` 加到 `LD_LIBRARY_PATH`。未指定解释器的 `uv pip install` 会考虑已激活的环境，可能选中 Conda；临时补包必须指定 `--python .venv/bin/python`，但这不会更新锁文件。正式流程在仓库根目录使用 `uv run --no-sync` 选择项目环境。[uv 环境选择规则](https://docs.astral.sh/uv/pip/environments/)

正式新增依赖应写入项目，例如 `uv add --optional piper-client 包名`，并同步提交更新后的 `pyproject.toml` 和 `uv.lock`。

`--locked` 报锁文件不一致时，先按[环境排错](README.md#遇到问题)检查配套文件与源配置，再由维护者确认是否需要重新 `uv lock`。

OpenPI 使用自己的仓库与运行环境；本页的 Python 和 extra 只适用于 LeRobot。服务端与客户端应使用同一版本代码，并选择一致的用途和 RTC 模式。

<a id="install-4-路径约定"></a>

### 4. 路径约定

服务器以 `/home/yzh/具身智能` 为基础目录，按“用途 / 框架或来源”分层：

| 内容 | LeRobot | OpenPI |
| --- | --- | --- |
| 基座模型 | `基座模型/Lerobot` | `基座模型/OpenPI` |
| 微调模型 | `微调模型/Lerobot` | `微调模型/OpenPI` |
| 训练日志 | `训练日志/Lerobot` | `训练日志/OpenPI` |
| 训练数据 | `训练数据` | 按实际数据来源选择 |
| 调试日志 | `DEBUG日志/CodeX` | 按实际用途选择 |

这些路径是现有机器的约定，可整体改成新机器上的基础目录。具体数据集名称、模型目录、checkpoint 和 GPU 在对应流程命令中指定。

客户端传入的模型路径由**服务器**读取；相机 `/dev/video_*` 路径属于**机器人电脑**。JSON 配置不展开 `$变量`，需要填写实际路径；Bash 命令中的变量会由当前终端展开。

<a id="install-5-按需登录"></a>

### 5. 按需登录

下载受限模型、上传数据或启用 W&B 时，在运行该操作的机器上交互登录：

```bash
uv run --no-sync hf auth login
uv run --no-sync wandb login
```

W&B 还需要在训练命令设置 `--wandb.enable=true`。`--wandb.disable_artifact=true` 关闭模型 Artifact 上传，`WANDB_MODE=offline` 用于离线记录。认证信息不写入共享命令或文档。

<a id="devices"></a>

## 相机和 CAN 绑定

<details>
<summary>展开相机和 CAN 绑定</summary>

这是可以单独迁移的 Linux 设备绑定工具，包含 RGB 相机别名和机械臂 CAN 配置面板，可单独配置主臂、单独配置从臂或同时配置两者。不需要安装 LeRobot、PyTorch 或 OpenCV；Python 版本要求为 3.10+。

<a id="devices-迁移与启动"></a>

### 迁移与启动

在仓库根目录先运行：

```bash
cd src/lerobot/yzh/device_bindings
```

**除明确注明其他工作目录的段落外，本页命令均在此目录执行。** 也可将整个 `device_bindings` 文件夹复制到其他 Linux 电脑，再进入该文件夹运行：

```bash
bash start.sh
```

日常使用可双击桌面的 **Piper 设备配置** 打开。目录移动或复制到新电脑后，在 `device_bindings` 内运行以下命令，快捷方式会记录新的实际位置，无需 sudo：

```bash
/usr/bin/python3 create_launcher.py
/usr/bin/python3 create_launcher.py --desktop
```

第一条生成目录内的 `Piper设备配置.desktop`，第二条创建当前用户的桌面快捷方式。如果桌面提示未信任，请右键图标并选择 **允许启动**。

也可以从任意工作目录执行 `bash /实际路径/device_bindings/start.sh`。启动脚本按自身位置查找程序，不依赖原电脑用户名或 LeRobot 项目路径。打开面板无需先加 `sudo`，首次点击保存或激活时再进行系统授权；同一窗口的相机与 CAN 页签共用授权，后续修改无需重复输入密码。关闭窗口会结束辅助进程和这次授权；若辅助进程异常退出，下次执行需要重新授权。

新电脑需要安装系统依赖。以 Ubuntu 22.04 为例：

```bash
sudo apt update
sudo apt install python3 python3-gi gir1.2-gtk-3.0 udev \
  iproute2 sudo policykit-1 ffmpeg
```

请在 Linux 图形桌面的终端启动面板，并使用系统 Python。新电脑的相机编号和 USB 端口可能不同，迁移后先刷新，在两个页签重新选择对应设备并执行绑定。

下面的命令均在 `device_bindings` 文件夹内执行。

默认对应关系：

| 当前设备 | 固定名称 |
| --- | --- |
| `/dev/video4` | `/dev/video_wrist` |
| `/dev/video10` | `/dev/video_top` |

<a id="devices-使用"></a>

### 使用

图形面板包含 **RGB 相机** 和 **机械臂 CAN** 两个页签，共用下方启动命令。

<a id="devices-检查是否已经绑定"></a>

#### 检查是否已经绑定

两个页签都提供 **检查绑定** 按钮和 **绑定检查** 结果区。打开、刷新或保存后会自动读取当前状态，也可以随时点击按钮重查；无需授权或输入密码。

| 检查对象 | 通过条件 |
| --- | --- |
| 相机别名 | 所选相机身份未变化，别名是有效软链接并指向该设备，且本工具的持久化规则与设备匹配 |
| 所选机械臂 CAN | USB 适配器身份未变化，接口名称和波特率与当前选择一致，且接口处于 UP 状态 |

**全部已绑定** 显示为绿色；**存在未就绪项** 显示为橙色，并逐项列出实际状态和不一致原因，例如别名不存在、设备断开、接口仍为 `can0`、波特率不符或状态为 DOWN。结果旁显示检查时间。角色选为 **本次不配置** 时显示 **未检查**，不计入通过项目。

修改相机、别名、CAN 端口或波特率后，原检查结果会清除并提示重新检查。相机页的 **预览画面** 可继续用于确认画面及安装位置。

<a id="devices-rgb-图形面板"></a>

#### RGB 图形面板

在图形桌面的终端中运行（无需先加 `sudo`）：

```bash
/usr/bin/python3 camera_aliases.py --gui
```

也可以直接运行 `camera_aliases_gui.py`。面板会读取已有的相机别名，并为每个别名提供 RGB 相机下拉选择。默认包含 `video_wrist` 和 `video_top`，可修改名称、添加或移除其他别名；`预览画面` 可以帮助确认相机的位置。选好后点击 **保存绑定**，通过系统授权窗口输入管理员密码，即可写入规则并验证链接。

列表优先使用相机的 USB 接口描述识别 RGB；普通摄像头则使用 [V4L2 支持的彩色图像格式](https://www.kernel.org/doc/html/latest/userspace-api/media/v4l/vidioc-enum-fmt.html)辅助判断。深度、红外和元数据节点不会列入候选项，无法确认的节点也不会作为 RGB 相机供选择。打开面板后若插拔相机，请刷新再选择；保存时程序会再次核对所选设备的身份。

面板使用系统 GTK 3（`python3-gi`、`gir1.2-gtk-3.0`）；保存时使用 `pkexec`（`policykit-1`），预览使用 `ffplay`（`ffmpeg`）。请使用 `/usr/bin/python3` 启动，避免 Conda 环境缺少系统 GTK 库。

只在终端查看 RGB 列表：

```bash
/usr/bin/python3 camera_aliases.py --list-rgb
```

<a id="devices-机械臂-can-面板"></a>

#### 机械臂 CAN 面板

切换到 **机械臂 CAN**，为本次需要配置的角色选择 USB CAN 端口，不需要的角色选择 **本次不配置**。至少选择一个角色；只连接一只机械臂也可以配置。默认值：

| 角色 | 接口名称 | USB 端口 | 波特率 |
| --- | --- | --- | --- |
| 主臂 | `can_master` | `1-1.2:1.0` | `1000000` |
| 从臂 | `can_follower` | `1-1.3:1.0` | `1000000` |

点击 **绑定并激活所选机械臂**，首次执行时完成系统授权。后端统一通过 `ip` 配置和验证所选接口，同目录的 `can_activate.sh` 保留为转发到同一后端的兼容入口。命令行也可以分别配置：

```bash
# 只配置主臂
sudo /usr/bin/python3 can_port_bindings.py --master "1-1.2:1.0"
# 只配置从臂
sudo /usr/bin/python3 can_port_bindings.py --follower "1-1.3:1.0"
# 同时配置主从臂
sudo /usr/bin/python3 can_port_bindings.py \
  --master "1-1.2:1.0" --follower "1-1.3:1.0" --bitrate 1000000
```

面板只列出 USB CAN 适配器，并显示当前接口名、启停状态和波特率。主从臂不能选择同一个端口。未选角色不会被重新配置；如果目标名称被未选择的设备占用，会提示名称冲突。后端会核对设备身份，处理主从名称互换，并检查最终名称、波特率及 UP 状态；失败时尝试恢复原接口名称、已有波特率和启停状态，无法完整恢复时报告错误。

执行前请停止正在占用所选 CAN 接口的机械臂程序。**CAN 功能与原脚本一样只配置当前运行状态，重启或重新插拔后需要再次激活；不会自动设置开机启动。** 相机页的 udev 别名仍是持久化的。

只读检查与命令预览：

```bash
/usr/bin/python3 can_port_bindings.py --list
/usr/bin/python3 can_port_bindings.py --dry-run
/usr/bin/python3 can_port_bindings.py --dry-run --follower "1-1.3:1.0"
```

命令行省略 `--master` 和 `--follower` 时仍使用表中的两组默认端口；只传其中一个参数时仅配置该角色。CAN 后端仅依赖 `iproute2`，不再重复调用 `ethtool`、`dpkg-query` 或嵌套 `sudo`。图形授权需要 `policykit-1`，终端提权使用 `sudo`。所有配置仅在点击相应页签的执行按钮时进行。

<a id="devices-命令行绑定"></a>

#### 命令行绑定

在本文件夹中运行：

```bash
# 查看相机及视频节点；非采集/元数据节点不能用于此绑定
/usr/bin/python3 camera_aliases.py --list

# 预览默认映射和规则，不修改系统
/usr/bin/python3 camera_aliases.py --dry-run

# 安装默认映射，自动重新加载规则并验证链接
sudo /usr/bin/python3 camera_aliases.py
```

指定其他设备或名称时，重复使用 `--map 设备=别名`：

```bash
sudo /usr/bin/python3 camera_aliases.py \
  --map /dev/video4=/dev/video_wrist \
  --map /dev/video10=/dev/video_top
```

也可以写成 `--map 4=video_wrist --map 10=video_top`。别名以 `video_` 开头，后面支持英文字母、数字、下划线和连字符。原来的 `/dev/videoN` 仍然保留。

**每次安装会替换本程序管理的全部映射，请在同一次命令中传入所有需要保留的别名。** 不传 `--map` 时使用上面的默认两组。再次绑定前应先检查当前编号；相机重启后不必重新运行程序。

<a id="devices-如何保持绑定"></a>

### 如何保持绑定

程序把规则写入 `/etc/udev/rules.d/99-lerobot-cameras.rules`，优先按相机序列号、USB 接口号和视频索引识别相机。相机编号变化后，别名仍指向同一台相机的同一个视频接口。RealSense 的彩色、深度和元数据节点通过接口号及索引区分。

没有唯一序列号时，默认自动改用连接位置（`ID_PATH`）；这种情况下需要保持 USB 插口和连接拓扑不变。可以明确指定：

```bash
# 必须使用唯一序列号，否则报错
/usr/bin/python3 camera_aliases.py --dry-run --match serial

# 将角色绑定到 USB 连接位置
sudo /usr/bin/python3 camera_aliases.py --match path \
  --map 4=video_wrist --map 10=video_top
```

程序会在写入前检查设备是否存在、是否支持视频采集、别名是否重复，以及其他规则是否直接声明了同名链接。已有的本程序规则在变更前会备份到同目录的 `.rules.bak-时间戳` 文件；不会覆盖手工维护的同名规则文件。

若旧的 `/etc/udev/rules.d/99-cameras.rules` 已定义 `video_wrist` 或 `video_top`，需要先移除其中对应的旧映射，再运行程序，避免重复定义。

规则机制参见 [udev 官方文档](https://www.freedesktop.org/software/systemd/man/latest/udev.html)。程序创建的是软链接，不会修改设备访问权限。

<a id="devices-检查结果"></a>

### 检查结果

```bash
ls -l /dev/video_wrist /dev/video_top
```

LeRobot 的 `index_or_path` 继续填写 `/dev/video_wrist` 或 `/dev/video_top` 即可。`--list` 和 `--dry-run` 只读取信息；实际安装需要在连接相机的 Linux 主机上运行并使用 `sudo`。

<a id="devices-旧笔记中的手动检查"></a>

### 旧笔记中的手动检查

从仓库根目录使用统一的 CAN 后端查找实际 USB 端口；设备号会随插口变化，主从角色必须现场确认。查询和激活都使用 `device_bindings/can_port_bindings.py`，仅依赖 `iproute2`：

```bash
/usr/bin/python3 src/lerobot/yzh/device_bindings/can_port_bindings.py --list
```

得到真实 USB 端口后，按本页 CAN 面板操作，或在仓库根目录执行（先改成现场查到的端口）：

```bash
MASTER_USB_PORT='1-10.2:1.0'
FOLLOWER_USB_PORT='1-10.3:1.0'
sudo /usr/bin/python3 src/lerobot/yzh/device_bindings/can_port_bindings.py \
  --master "$MASTER_USB_PORT" --follower "$FOLLOWER_USB_PORT" --bitrate 1000000
```

原笔记中“右边主臂、左边从臂”只是当时的摆放方式，不能由设备号数值大小推断。

相机只读检查及预览（任意工作目录）：

```bash
ls -l /dev/video*
udevadm info --query=path --name=/dev/video4
ffplay /dev/video_wrist
```

`/dev/video4` 是示例节点，检查前替换为实际编号。安装了 guvcview 时，也可用 `guvcview --device=/dev/video_top` 或 `guvcview --device=/dev/video_wrist` 预览。每次只开一个预览程序，确认后关闭再采集。

旧手工规则位于 `/etc/udev/rules.d/99-cameras.rules`，工具管理的是 `99-lerobot-cameras.rules`；应只保留一处同名别名定义。继续手工维护旧规则时，按实际 USB 路径调整 `KERNELS`，然后在设备主机重新加载：

```bash
sudo udevadm control --reload-rules
sudo udevadm trigger
```

使用本页绑定工具时它会自动重新加载，无需再做这一步。问题处理集中在[问题记录](README.md#遇到问题)，模块文件职责见[架构说明](development/architecture.md#devices)。

</details>

<a id="problems"></a>

## 环境、认证和日志排错

<details>
<summary>展开环境、认证和日志排错</summary>

本机 uv 环境清单、直接运行命令和外部环境混用排查见 [环境整理记录](archive/diagnostics.md#environment)。

这里集中通用环境诊断。认证和日志查看命令在仓库根目录执行，依赖先按对应流程准备。

```bash
uv run --no-sync hf auth login
uv run --no-sync wandb login

# 按实际训练日志位置替换
tail -f /path/to/train.log
watch -n 1 nvidia-smi
ps -u "$USER" -f

# 检查数据所在文件系统、临时目录及缓存
df -h "$HOME" /tmp
du -sh ~/.cache/huggingface
```

W&B 需同时在训练命令设置 `--wandb.enable=true`；`--wandb.disable_artifact=true` 关闭模型 Artifact 上传，`WANDB_MODE=offline` 用于离线记录。`tail -f` 中按 `Ctrl+C` 只退出日志查看。停止自己的训练进程用 `kill <PID>`。

| 现象 | 处理 |
| --- | --- |
| SSH 动态库冲突 | 仅对 SSH 清理变量：`env -u LD_LIBRARY_PATH /usr/bin/ssh user@server` |
| HF SSL / 镜像错误 | 检查 `HF_ENDPOINT`；错误镜像可用 `unset HF_ENDPOINT` 恢复官方源 |
| 磁盘不足 | 对实际数据目录执行 `df -h /path/to/data`、`du -sh /path/to/data/*`，同时检查 `/tmp` |
| 桌面工具无法开窗 | 在图形桌面终端运行并检查 `DISPLAY`；GPU 监控可改用 `--once` |
| 锁文件或缺依赖 | 确认代码、`pyproject.toml`、`uv.lock`、`.python-version` 配套，再按用途同步 extra |

认证信息通过交互登录或本机配置保存；不写入共享命令或文档。

</details>
