# Piper MuJoCo 仿真插件

本目录提供 Piper 的 Robot/Env、抓取场景、真实主臂适配器和 `piper-sim` CLI。它依赖共用仿真包，旧 Panda 和 Reacher Python 导入路径转发到该包。使用 Panda 或 Reacher 时直接进入[共用 MuJoCo 项目](../mujoco_sim/README.md)。
日常从仓库根目录执行直接 uv 命令，完整配方统一在流程文档维护。

| 要查的内容 | 文档 |
| --- | --- |
| 环境、模型准备、主臂遥操作、数采、回放、训练与评估 | [仿真操作指令](../../docs/advanced/simulation.md#workflow) |
| 数采 → 回放 → 五步训练 → 推理 | [仿真短流程](../../docs/advanced/simulation.md#quick) |
| 两关节 Reacher 远程采集回归及 Piper 仿真对照 | [一条命令运行仿真测试](../../docs/advanced/simulation.md#workflow-测试) |
| 七轴 Franka Panda 模型、图形窗口与远程接管 | [Panda 仿真与远程 DAgger](../../docs/advanced/simulation.md#panda) |
| Piper 代码职责、动作与数据语义、模型来源和 MIT 许可证 | [仿真实现](../../docs/development/architecture.md#simulation) |
| 资源与显示、回放限制、真机边界和环境检查 | [仿真排错](../../docs/advanced/simulation.md#problems) |
