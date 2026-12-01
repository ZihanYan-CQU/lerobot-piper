# 本地推理代码

GPU、机械臂和相机位于同一台机器时，运行 `python -m lerobot.async_inference_local` 即可启动 PI05。推理线程直接取观测和剩余动作，控制线程按固定频率下发电机命令。默认使用后台持续采集，也可以让推理线程按需采集。现有远端 Piper 双相机配置对应的本地参数见 [piper_pi05.json](config/piper_pi05.json)。

| 要查什么 | 文档入口 |
| --- | --- |
| 启动自主运行、暂停、复位、退出 | [本地部署指令](../../../docs/deployment.md#local) |
| Piper 双 CAN、位置示教器或 Panda 双臂接管与人工纠正 | [本地 DAgger 指令](../../../docs/dagger.md#local) |
| 采集 RECAP 整轮任务、标记成功或失败 | [本地 RECAP 采集](../../../docs/advanced/recap.md#local-collection) |
| 用冻结 Stage 1 和可选 actor 采集 RLT replay、在线更新或恢复 | [本地 RLT](../../../docs/advanced/rlt.md#local-rlt) |
| 部署已训练的 RECAP 条件策略 | [专用部署入口](scripts/deploy_recap.py) |
| 环境与设备准备 | [环境准备](../../../docs/setup.md#install) |
| 目录、线程、RTC、输入语义与验证边界 | [本地推理架构](../../../docs/development/inference.md#local) |
| 远端服务器与客户端方案 | [真机部署目录](../../../docs/deployment.md#start) |
| 故障与日志 | [集中排错](../../../docs/README.md#遇到问题) |

自主部署、DAgger、RECAP 采集、条件策略部署和 RLT 均为独立入口。各流程的命令和配置见上表。
