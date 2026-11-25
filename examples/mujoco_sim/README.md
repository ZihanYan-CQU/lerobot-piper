# MuJoCo 远程仿真

此项目提供 Franka Panda 和 Gymnasium Reacher 的 LeRobot `Robot` 与 `Teleoperator` 实现。注册名分别为 `mujoco_panda` / `scripted_panda` 和 `mujoco_reacher` / `scripted_reacher`。两个本体共用 `lerobot-record` 和远程异步客户端。[模型准备、查看和运行命令](../../docs/advanced/simulation.md#panda)

| 位置 | 职责 |
| --- | --- |
| [panda](lerobot_robot_mujoco/panda/) | 七个关节、两指总开口和对应的脚本操作设备 |
| [reacher](lerobot_robot_mujoco/reacher/) | 两关节模型和对应的脚本操作设备 |
| [assets.py](lerobot_robot_mujoco/assets.py) | 按已安装插件声明的 `lerobot_mujoco.models` 入口准备 Menagerie 资源 |
| [tests](tests/) | 两种本体的远程 DAgger、RECAP 采集和 RLT 回归 |

Piper 专用项目依赖这个包，提供自己的模型注册、真实主臂遥操作和抓取示例。Panda 和 Reacher 可以在此项目的独立环境里运行。[Piper 专用示例](../piper_sim/README.md)
