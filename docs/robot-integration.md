# 接入一台新机械臂

本指南以绝对关节位置控制的机械臂为例，覆盖标准 `lerobot-record` 和 `src/lerobot/async_inference/` 下的远程 DAgger、RECAP、RLT。先让 `Robot` 驱动能读实测位置、执行目标，再按你的示教设备选择接管方式。

| 你的设备和用途 | 需要实现什么 | 仓库中的例子 |
| --- | --- | --- |
| 从臂执行策略或采集远程 RLT | `RobotConfig` 和 `Robot`。厂商 SDK 能读写整臂时可以直接调用。主从臂共用一套总线读写时，可把它放在 `motors/<厂商>/` | [Panda 从臂](../examples/mujoco_sim/lerobot_robot_mujoco/panda/panda.py) · [Piper 总线](../src/lerobot/motors/piper/) |
| 用示教器录制，或在 DAgger / RECAP 中接管 | 复用能输出从臂绝对目标的示教器。新增设备时实现 `TeleoperatorConfig` 和 `Teleoperator`。远程接管再配一份 JSON 即可 | [脚本示教器](../examples/mujoco_sim/lerobot_robot_mujoco/scripted_teleop.py) · [单 Panda 接管配置](../src/lerobot/async_inference/client/interventions/panda/mujoco_encoders.json) |
| 自主时主臂也跟随，暂停后要主动对齐，或需要切换硬件控制模式 | 为这套设备实现 `InterventionConfig` 和 `InterventionController`。DAgger 和 RECAP 共用这一份实现 | [双 Panda 软件控制](../src/lerobot/async_inference/client/interventions/panda/) · [Piper 双 CAN 控制](../src/lerobot/async_inference/client/interventions/piper/) |

## 1. 写从臂驱动，约定动作和实测位置

仓库内的设备按本体放在 `src/lerobot/robots/<本体>/`。例如 `config_myarm.py` 定义并用 `@RobotConfig.register_subclass("myarm")` 注册 `MyArmConfig`，同目录的 `myarm.py` 定义 `MyArm(Robot)`，设置 `config_class = MyArmConfig`、`name = "myarm"`。如用独立插件，同样的两个文件也可以放在插件内。驱动需要满足下面的约定。[Robot 基类](../src/lerobot/robots/robot.py) · [可参考的配置类](../examples/mujoco_sim/lerobot_robot_mujoco/panda/config_panda.py)

| 接口 | 驱动负责什么 |
| --- | --- |
| `action_features`、`observation_features` | 连接前即可查询。动作按固定顺序声明，例如每轴一个 `float`。观测可以另取名，也可以包含相机及其图像形状。 |
| `get_observation()` | 用 `observation_features` 的键返回当次实测值和图像。 |
| `send_action(action)` | 按动作键向 SDK 下发目标，返回经过限幅或过滤后实际下发的指令。到达的位置由观测读取。RLT 的执行回执会使用此返回值。 |
| `connect()`、`disconnect()`、`is_connected`、`configure()`、`calibrate()`、`is_calibrated` | 实现设备的连接、配置、标定和释放。故障断开需要特殊处理时重写 `stop_on_fault()`。普通录制需要在两条示范之间执行设备专用复位时，实现 `get_episode_reset(teleop)` 返回复位回调。 |
| `gripper_action_keys` | 用元组列出动作中所有夹爪键，例如 `("jaw_width.pos",)`。无夹爪可以沿用空元组。需要复位时张开夹爪，再按该驱动的单位设置 `reset_gripper_open_position`。 |

**关节可以各用各的名字。** 当反馈与动作同名、同单位时，基类的 `read_joint_positions()` 已能工作。如果 SDK 返回编码器字段，就在 `joint_positions_from_observation(observation)` 中把这一帧转换成完整的动作键和单位。下面摘取一个两轴驱动的映射部分，肘关节和夹爪的反馈分别以弧度和米表示。

```python
class MyArm(Robot):
    config_class = MyArmConfig
    name = "myarm"
    gripper_action_keys = ("jaw_width.pos",)

    def joint_positions_from_observation(self, observation):
        return {
            "elbow.pos": observation["elbow.encoder"],
            "jaw_width.pos": observation["jaw_width.encoder"],
        }
```

若 SDK 提供的是度数或毫米，在这个方法内换算。若位置只能通过另一个硬件接口取得，则实现 `read_joint_positions()` 返回同样的完整实测姿态。暂停、复位和 RECAP 占位帧都依赖这组值。Panda 示例让数据集保留 `joint1.encoder` 等反馈名，同时让接管代码使用 `joint1.pos` 等动作名。[Panda 映射实现](../examples/mujoco_sim/lerobot_robot_mujoco/panda/panda.py) · [实测姿态读取规则](../src/lerobot/robots/utils.py)

## 2. 让录制和远程命令找到设备

如果新增示教器，在 `teleoperators/<设备>/` 或插件内用 `@TeleoperatorConfig.register_subclass("myarm_leader")` 注册配置。实现 `get_action()` 和 `action_features`，使输出和从臂的动作键、单位、零位和方向一致。基类还要求连接和标定等生命周期方法，以及 `feedback_features` 和 `send_feedback()`。只读示教器可参考脚本设备对反馈的处理。[Teleoperator 基类](../src/lerobot/teleoperators/teleoperator.py) · [只读示教器实现](../examples/mujoco_sim/lerobot_robot_mujoco/scripted_teleop.py)

选择一种注册方式，确保 CLI 在解析 `--robot.type` 和 `--teleop.type` 前已经导入配置类。

- **独立设备插件**。以 `lerobot_robot_myarm` 或 `lerobot_teleoperator_myarm` 命名可安装的分发包和对应 Python 包，在包的 `__init__.py` 导入配置类。一个机器人插件也能一并注册配套示教器。将插件安装在**机器人客户端所用的 Python 环境**。当前四个入口都会发现已安装的设备插件。配置类命名为 `MyArmConfig` 时，设备工厂会寻找 `MyArm`。如 `config_myarm.py` 与 `myarm.py` 同目录即可使用这个约定。SDK 在实例化具体设备时加载。[示例插件打包](../examples/mujoco_sim/pyproject.toml) · [注册入口](../examples/mujoco_sim/lerobot_robot_mujoco/__init__.py) · [发现与构造规则](../src/lerobot/utils/import_utils.py)
- **仓库内置设备**。在本体目录的 `__init__.py` 导入配置类，再按使用入口注册。标准录制入口需导入从臂和示教器。远程 DAgger / RECAP 通过 `register_builtin_robot_configs()` 导入从臂，通过通用示教后端导入其支持的内置示教器。普通远程部署及 RLT 在客户端的 `configs/__init__.py` 中导入从臂配置。[标准录制入口](../src/lerobot/scripts/lerobot_record.py) · [从臂注册函数](../src/lerobot/robots/utils.py) · [通用示教后端](../src/lerobot/async_inference/client/interventions/teleoperator.py) · [部署配置导入](../src/lerobot/async_inference/client/configs/__init__.py)

在机器人客户端环境中运行以下命令，用 `--help` 核对设备能否在连接前被发现。检查 MuJoCo 示例插件时，给 `uv run` 加上 `--project examples/mujoco_sim`。若列表中缺少新类型，先核对安装环境、分发包名和包入口导入的配置类。

```bash
uv run --no-sync lerobot-record --help
uv run --no-sync python -m lerobot.async_inference.client.robot_client_dagger --help
```

## 3. 给 DAgger 和 RECAP 选择接管方式

**普通位置示教器。** 在 `src/lerobot/async_inference/client/interventions/<本体>/` 下放一份 JSON。下面是仓库中两轴 Reacher 的完整设备部分，可以按自己的注册名、动作键和容差替换。容差按每个动作的单位设置，臂关节和夹爪可分别使用弧度和米。[Reacher 配置文件](../src/lerobot/async_inference/client/interventions/reacher/mujoco.json)

```json
{
  "robot": {"type": "mujoco_reacher"},
  "intervention": {
    "type": "teleoperator",
    "teleop": {"type": "scripted_reacher"},
    "alignment_tolerance": {"shoulder.pos": 0.18, "elbow.pos": 0.15}
  }
}
```

`robot.type` 选从臂，`intervention.teleop.type` 选提供专家动作的示教器。给出示教器后，客户端可以自动补上 `intervention.type=teleoperator`。`dagger_input_device` 选键盘、踏板或终端，用来决定**何时**暂停和接管。仅指定从臂时，远程 DAgger / RECAP 会在连接前要求选择接管方式，Piper 也遵循这个规则。[接管参数与操作](dagger.md#intervention)

**需要专用主从交接。** 在同一个本体目录增加下面的文件。`config.py` 和 `controller.py` 可以参考双 Panda，设备确实有独立通信桥时再增加 `bridge.py`。

| 文件 | 具体职责 |
| --- | --- |
| `config.py`、`__init__.py` | 派生 `InterventionConfig`，用 `@InterventionConfig.register_subclass("myarm_pair")` 注册。在 `__init__.py` 导入配置类以供发现，在 `make_controller(self, robot, client)` 中构造控制器。`robot` 是客户端已连接的从臂。[Panda 配置](../src/lerobot/async_inference/client/interventions/panda/config.py) |
| `controller.py` | 派生 `InterventionController`，负责选择谁可以驱动从臂，维护接管状态，并把主臂目标换算到从臂动作空间。[双 Panda 实现](../src/lerobot/async_inference/client/interventions/panda/controller.py) |
| `bridge.py`（按需） | 封装独立于客户端控制循环的通信，例如 Piper 的双 CAN 帧转发和反馈读取。[Piper 通信桥](../src/lerobot/async_inference/client/interventions/piper/bridge.py) |
| 本体 JSON | 用 `robot.type` 搭配显式的 `intervention.type`（如 `myarm_pair`），保存这套设备的参数。[双 Panda 配置](../src/lerobot/async_inference/client/interventions/panda/mujoco_pair.json) |

实现控制器时按下面的调用顺序对照。[完整方法签名](../src/lerobot/async_inference/client/interventions/base.py)

| 阶段 | 方法与验收条件 |
| --- | --- |
| 自主与暂停 | `prepare_autonomy()` 交给策略控制并返回实测起点。`send_policy_action(action)` 回报发给从臂的指令。`pause_computer_output()` 停止策略输出，使从臂保持。 |
| 进入和执行接管 | `enter_correction()` 检查对齐并准备首个有效专家样本。`step_correction()` 每步推进软件示教，若由硬件桥执行则检查桥状态。`read_expert_action()` 只读专家目标。软件示教在下发成功后缓存该次原始示教目标，供采集线程读取。 |
| 退出、复位与反馈 | `abort_to_paused()` 撤销专家控制并返回从臂实测姿态，默认的 `leave_correction()` 调用它。`send_planned_action(action)` 执行复位路径点。`read_reset_feedback(timeout_s)` 为 `reset_feedback_sources` 中每台设备返回一份完整、新鲜的实测动作坐标。默认只核验 `robot`，双 Panda 核验 `master`、`follower`。 |
| 释放与故障 | `close()` 释放控制器拥有的主臂或通信桥，客户端负责断开从臂。`stop_on_fault()` 执行故障停止。若有指令滤波器，可重写 `seed_command(pose)` 以实测姿态初始化。 |

如果在 `enter_correction()` 中发现对齐超差，先确认从臂保持、专家输出已停，再抛出 `HandoverRejectedError`。客户端会停在暂停态，允许重新对齐后再试。无法确认安全暂停时应报告故障。双 Panda 测试通过卡住夹爪来验证这条路径。[对齐与失败恢复测试](../examples/mujoco_sim/tests/test_panda_pair.py)

已有 Python 脚本通过 `dagger_controller=` 传入自定义实例时，也直接实现这套接口。旧 Piper 实例的策略下发逻辑可接到 `send_policy_action()`，硬件桥健康检查接到 `step_correction()`。

## 4. 用原有入口验收

| 流程 | 怎样选择设备和检查结果 |
| --- | --- |
| 普通录制 | `lerobot-record --robot.type=myarm --teleop.type=myarm_leader` 选择设备，另传 `--dataset.repo_id`、`--dataset.single_task` 等采集选项。回读一个 episode，核对 `action` 的名称和顺序、`observation.state` 的实测值以及相机特征。[录制说明](recording.md) |
| 远程 DAgger | 服务端 `policy_server_dagger`，客户端 `robot_client_dagger`。给客户端传 `--config_path=src/lerobot/async_inference/client/interventions/<本体>/<配置>.json`，以及策略、服务端地址和 `--dagger_dataset_repo_id`。依次执行自主、暂停、纠正、保存并复位，核对落盘的纠正片段及其专家目标。[DAgger 启动与操作](dagger.md) |
| 远程 RECAP | 服务端 `policy_server_recap`，客户端 `robot_client_recap`。复用同一份本体 JSON，独立设置 `--recap_dataset_repo_id` 和 `--recap_dataset_root`。核对整轮中的自主、暂停、纠正阶段和最终成功或失败标签。首个指令到达前与暂停帧用实测位置占位，`recap.action_valid=false`。[RECAP 采集](advanced/recap.md#collection) |
| 远程 RLT | 服务端 `policy_server_deployment`，客户端 `robot_client_deployment`。使用普通部署配置指定 `robot`，两端开启 `--rlt.enabled=true` 并匹配窗口参数。核对 Stage 1 checkpoint 的 `action_feature_names` 与从臂动作顺序，再检查 replay 中实际执行的动作、奖励和回合结束标记。[RLT 远端采集](advanced/rlt.md#workflow-3-远端-rlt-采集与部署) |

双机部署时，机器人电脑安装驱动与 SDK，服务端读取策略 checkpoint。用 `async_inference` 文件夹增量部署时，还要让客户端使用包含新驱动的 LeRobot 版本或安装设备插件。切换本体后逐项对照训练数据和 checkpoint 的动作顺序、单位、零位、观测和相机名称。[双机部署与目录同步](deployment.md#connection)

### 先在仿真中验证

需要参考双臂和双主手的手动接管时，可用 Dobot 官方四臂 USD 验证普通录制、远程 DAgger 和 RECAP。同一份配置会在暂停后检查两侧六轴及夹爪，任一侧超差都能重试。[X-Trainer 接入、仿真与手动操作](advanced/xtrainer.md)

从仓库根目录运行。首次使用时准备测试环境和 Panda 模型。已有 Menagerie 模型可给 `prepare` 增加 `--source /path/to/franka_emika_panda`。测试使用脚本策略和本机 gRPC，不需要真机或训练好的权重。[仿真环境与模型资源](advanced/simulation.md#panda)

```bash
uv sync --project examples/mujoco_sim --locked --extra test
uv run --project examples/mujoco_sim --no-sync mujoco-sim prepare --robot panda
uv run --project examples/mujoco_sim --no-sync python -m pytest -q \
  examples/mujoco_sim/tests -k mujoco_encoders
uv run --project examples/mujoco_sim --no-sync python -m pytest -q \
  examples/mujoco_sim/tests/test_panda_pair.py
```

第一组四个用例用异名反馈和夹爪验证录制、DAgger、RECAP、RLT。第二组用两台虚拟 Panda 验证自主跟随、暂停对齐、接管、退出后重新开始，以及对齐失败时保持暂停。给新本体写验收用例时，把设备配置和预期的动作、反馈、容差换成该本体的实际定义，再回读数据集或 replay 核对。硬件的模式切换和反馈时效还需要在该本体真机上验证。
