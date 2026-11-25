<!---
Copyright 2020 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Piper 操作手册

日常按下面六个主题查找。同一主题的准备、命令和排错都在一页，较长的可选配方按需展开。

通常按 **环境设备 → 采集 → 数据整理 → 训练 → 部署 → DAgger → 再训练** 的顺序使用。

## 常用流程

| 现在要做什么 | 打开哪本手册 |
| --- | --- |
| 安装环境、换电脑、绑定相机和主从 CAN | [1. 环境与设备](setup.md) |
| 遥操作、录制示范、重录或续采 | [2. 数据采集](recording.md) |
| 回放、审核、过滤、合并、上传或下载数据 | [3. 数据检查与整理](datasets.md) |
| 下载模型、选择 RTC、单卡 / 双卡训练或续训 | [4. 模型训练](training.md) |
| 远程或单机执行模型、比较 checkpoint 表现 | [5. 模型部署与评估](deployment.md) |
| 模型执行时人工接管、保存纠正并再次训练 | [6. DAgger 人工纠正](dagger.md) |

## 遇到问题

直接打开当前任务手册中的“排错”章节：[环境](setup.md#problems)、[采集](recording.md#problems)、[数据](datasets.md#problems)、[训练](training.md#problems)、[部署](deployment.md#problems)、[接管](dagger.md#problems)。

## 进阶与工具

- 要把自己的机械臂接入录制和远程 DAgger、RECAP、RLT，可从[新机械臂接入指南](robot-integration.md)开始。
- [仿真](advanced/simulation.md)：MuJoCo 短流程、数采、训练和评估。
- [RLT](advanced/rlt.md)：RLinf 后端、两阶段训练、replay 与远端采集。
- [RECAP](advanced/recap.md)：完整任务、成功失败标注、固定协议和独立离线处理。
- [辅助工具](tools.md)：指示灯、WN-A100 监控、GitHub 上传。

## 开发参考

<details>
<summary>修改代码或查实现时展开</summary>

- [模块与数据约定](development/architecture.md)：仓库结构、硬件与工具、RLT / RECAP 实现；包含文档维护与网站构建。
- [推理与接管](development/inference.md)：异步请求、RTC、PI05、单机线程和 DAgger 状态机。
- [训练与采样语义](development/training.md)：归一化统计量、干预采样、loss 与恢复状态。

</details>

## 历史资料

<details>
<summary>追溯实验、方案和旧问题时展开</summary>

- [训练实验与 Evo-RL 对照](archive/experiments.md)。
- [RECAP / RLinf 与云端时延方案](archive/designs.md)。
- [性能诊断、环境整理与指令核查](archive/diagnostics.md)。

历史记录保留原日期和验证范围，不能直接作为当前机器的运行保证。

</details>

LeRobot 上游网站资料保留在 [source](source/)，按[网站目录](source/_toctree.yml)查阅。开发约定见 [AGENTS.md](../AGENTS.md)。
