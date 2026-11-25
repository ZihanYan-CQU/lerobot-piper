# LeRobot 用户协助说明

日常操作统一从 [文档首页](docs/README.md#常用流程) 按任务查找。开发约定在 [AGENTS.md](AGENTS.md)；本文件只记录协助用户时的上下文核对原则和原指南的历史引用。

## 协助用户时先确认什么

根据已经提供的上下文判断目标、机器人 / 遥操作器 / 相机、运行机器和 GPU、已有数据集，以及当前要完成的步骤。仅对完成任务必需且尚不明确的信息提问；用户已说明的设备和目标不用重复确认。

流程页中的设备、目录和模型路径属于示例。给出命令前结合当前代码、配置与用户机器核对，本项目使用 Piper，按其 CAN 接口、相机和主从臂约定核对。

## 原指南内容的新位置

本项目操作以 Piper 为主；其他硬件的上游教程保留在 `docs/source/`。数据质量见[采集手册](docs/recording.md#quality)，性能快照和训练预算见[训练手册](docs/training.md#budget)。checkpoint 统计量和干预采样语义统一维护在 [训练架构](docs/development/training.md#semantics)，审核与合并命令统一维护在 [数据处理](docs/datasets.md#operations)。

<a id="L406"></a>

原第 406 行引用的 [PiperX 35,999 步模型卡](https://huggingface.co/Elvinky/pi05-piperx-full558-intervention-value-1to1-step35999) 是历史参考，其中第二个采样池混合人工干预与 value 筛选数据，不能直接当成纯 50% 人工干预训练配方。背景与证据见 [Evo-RL 两轮 SFT 对照](docs/archive/experiments.md#evo-rl)。

通用教程：[安装](docs/source/installation.mdx)、[模仿学习](docs/source/il_robots.mdx)、[硬件选型](docs/source/hardware_guide.mdx)；更多页面见 [网站目录](docs/source/_toctree.yml)。
