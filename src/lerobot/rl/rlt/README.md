# RLT 运行时与 replay

本模块负责冻结 Pi0.5 特征、固定执行窗口、执行回执、replay 与完整 checkpoint；算法更新在 [`rl/algorithms/rlt_ac`](../algorithms/rlt_ac/) 中，远端服务适配在 `async_inference` 中。

- [训练、导出、离线学习与远端采集指令](../../../../docs/advanced/rlt.md#workflow)
- [模块边界、数据坐标与窗口约定](../../../../docs/development/architecture.md#rlt)
- [模型身份、checkpoint、时延与兼容限制](../../../../docs/advanced/rlt.md#problems)

`features.py` 管理 `rlinf_env` / `vla_normalized` 坐标合同，`replay.py` 管理窗口、完整 episode 和每轮训练的数据视图，`rollout.py` 提供同步采集接口，`rtc.py` 管理承诺前缀与 journal，`checkpoint.py` 保存 / 恢复 learner、持续梯度、replay 和 RNG。`online.py` 默认在回放就绪后持续运行每轮 8 次更新，默认每轮同步、最多 8000 轮；调度配置和已完成轮数随 checkpoint 保存。`notify_replay()` 仅唤醒就绪检查，`schedule=episode` 才按新回合增加更新额度，`notify_episode()` 保留为兼容别名。

接入后台 rollout 时传入 `require_rollout_ack=True` 和唤醒回调 `on_snapshot`，由推理 owner 在两次推理调用之间安装 `snapshot()`，再调用 `acknowledge_snapshot(version)`；默认每轮收到确认后才开始下一轮。独立 learner 不接入 rollout 时可省略确认，只发布快照。同步使用时仍可显式调用 `train_cycle()` 并自行安装快照。已返回的动作计划及回执不能随新权重改变。硬件连接、观测准备和奖励回调由调用者提供。
