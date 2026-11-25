# RLT actor 策略

`rlt_actor` 接收冻结 RLT 特征、proprio 与 VLA reference chunk。默认 `rlinf_env` 使用原始状态和环境动作，旧数据显式使用 `vla_normalized`。网络在 `networks.py` 对齐 RLinf `061c4cce` 的三层 tanh actor 和双 LayerNorm+tanh critic；`processor_rlt_actor.py` 使用 identity，避免重复转换坐标。

- [训练与使用指令](../../../../docs/advanced/rlt.md#workflow)
- [actor、critic、replay 与远端执行架构](../../../../docs/development/architecture.md#rlt)
- [特征身份与 checkpoint 兼容边界](../../../../docs/advanced/rlt.md#problems)

critic 和 Q+BC 更新由 [`rlt_ac`](../../rl/algorithms/rlt_ac/) 实现，冻结特征与窗口采集见 [`rl/rlt`](../../rl/rlt/README.md)。本目录不负责加载真机或单独启动在线学习。
