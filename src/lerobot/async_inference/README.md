# 远端异步推理代码

本目录实现服务器推理与机器人客户端控制。`shared/` 保存两端共用配置、通信对象及 RTC 辅助逻辑；`server/` 负责策略加载与推理；`client/` 负责机器人控制、人工接管和数据记录。

| 要查什么 | 文档入口 |
| --- | --- |
| 机器人电脑上运行哪个脚本、改哪个配置 | [客户端入口与目录说明](client/README.md) |
| 真机部署、现有 JSON 快速启动 | [部署指令](../../../docs/deployment.md#start) |
| DAgger 人工纠正采集 | [DAgger 指令](../../../docs/dagger.md#start) |
| 为其他本体选择或实现远程接管控制器 | [控制器配置与仿真示例](../../../docs/dagger.md#intervention) |
| RECAP 整轮采集与结果标注 | [RECAP 指令](../../../docs/advanced/recap.md#collection) |
| 配置覆盖、GPU、图像模式 | [部署配置](../../../docs/deployment.md#configuration) |
| SSH、代码迁移、旧模块替换 | [连接与迁移](../../../docs/deployment.md#connection) |
| 模块职责与依赖边界 | [部署目录与依赖边界](../../../docs/development/inference.md#remote-目录与依赖边界) |
| RTC 调度与动作衔接 | [部署架构](../../../docs/development/inference.md#remote) |
| 日志、异常与恢复 | [集中排错](../../../docs/README.md#遇到问题) |

远程接管接口位于 [interventions/base.py](client/interventions/base.py)。Piper 的双 CAN 控制与配置、Panda 和 Reacher 的仿真配置分别在 [piper/](client/interventions/piper/)、[panda/](client/interventions/panda/) 和 [reacher/](client/interventions/reacher/)。同步整个 `client/` 即可携带这些文件。使用 Piper 双 CAN 的旧命令需补充 `--intervention.type=piper`。

命令以 `lerobot.async_inference.server.*` / `lerobot.async_inference.client.*` 为入口，均从仓库根目录运行。单机不经过远端服务的运行时见 [async_inference_local](../async_inference_local/README.md)。
