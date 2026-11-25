# 远程机器人客户端

从仓库根目录用 `python -m` 启动。顶层的四个 `robot_client*.py` 都是可运行入口。

| 你要做什么 | 运行哪个入口 | 启动或采集要点 |
| --- | --- | --- |
| 让策略控制机器人，或运行在线 RLT | [robot_client_deployment.py](robot_client_deployment.py) | 在线 RLT 用 `--rlt.enabled=true` 启用 |
| 用 DAgger 采集人工纠正片段 | [robot_client_dagger.py](robot_client_dagger.py) | `--dagger_dataset_root`，一个纠正窗口保存为一个 episode |
| 用 RECAP 采集整轮任务并标记成功或失败 | [robot_client_recap.py](robot_client_recap.py) | `--recap_dataset_root`，一个任务保存为一个 episode |
| 运行基础异步推理教程或 Unitree 示例 | [robot_client.py](robot_client.py) | 使用基础 `policy_server` 协议 |

下列命令分别查看 DAgger 的采集参数和使用已有 JSON 启动远程部署。

```bash
uv run --no-sync python -m lerobot.async_inference.client.robot_client_dagger --help
uv run --no-sync python -m lerobot.async_inference.client.robot_client_deployment \
  --config_path=src/lerobot/async_inference/config/robot_client_deployment.json
```

## 改配置和找实现

| 要改什么 | 去哪里 |
| --- | --- |
| 本次部署的地址、模型、相机、任务 | 修改传给 `--config_path` 的 JSON，或用同名命令行参数覆盖。[现有部署 JSON](../config/robot_client_deployment.json) |
| 本次接管用哪种本体、示教器或 CAN 口 | 修改该本体的接管 JSON。[Piper 双 CAN](interventions/piper/dual_can.json) · [Franka Panda 仿真](interventions/panda/mujoco.json) · [Reacher 仿真](interventions/reacher/mujoco.json) |
| 参数字段、默认值和校验 | [configs/](configs/) 中的 Python 定义。[部署](configs/deployment.py) · [DAgger](configs/dagger.py) · [RECAP](configs/collection_recap.py) |
| 机器人如何执行、暂停、复位，或如何运行 RLT | [runtime/](runtime/) 中的控制循环和操作员交互。[部署](runtime/deployment.py) · [DAgger](runtime/dagger.py) · [RECAP](runtime/collection_recap.py) · [RLT](runtime/rlt.py) |
| 每一帧写什么、何时保存 episode | [recording/](recording/) 中的记录器。[DAgger 纠正片段](recording/corrections.py) · [RECAP 整轮轨迹](recording/rollout_recap.py) |
| 给另一种机械臂增加接管方式 | [interventions/](interventions/) 中的公共接口、通用示教控制器和各本体目录。[接管接口](interventions/base.py) · [新机械臂接入指南](../../../../docs/robot-integration.md) |

基础异步协议和在线 RLT 的双端配置定义在共用目录中。[基础异步参数](../shared/configs.py) · [RLT 参数](../shared/rlt_config.py)

远程部署时，机器人电脑需要同版本的 `async_inference/__init__.py`、`shared/` 和完整的 `client/`。使用外部部署 JSON 时，同时复制所选文件。用 `rsync -av` 增量更新已有副本时，目标端会保留已退役的文件，可按下表核对。[双机部署步骤](../../../../docs/deployment.md#connection)

<details>
<summary>已有 Python 脚本如何更新导入</summary>

下表的模块名都以 `lerobot.async_inference.client.` 开头。

| 原模块 | 当前模块 |
| --- | --- |
| `piper_hil_dagger` | Piper 双臂控制用 `interventions.piper.controller.PiperInterventionController`，CAN 桥用 `interventions.piper.bridge.PiperCANBridge`，纠正片段用 `recording.corrections.DaggerCorrectionRecorder` |
| `piper_hil_recap`、`recording_recap` | `recording.rollout_recap` |
| `dagger_recording` | `recording.corrections` |
| `intervention`、`piper_intervention_config`、`teleoperator_intervention` | 公共接口用 `interventions`，Piper 硬件配置用 `interventions.piper.config.PiperHardwareConfig`，通用示教用 `interventions.teleoperator` |
| `intervention_config`、`interventions.cli` | `configs.intervention` 中的 `parse_intervention_client` |
| `intervention_compat`、`interventions.legacy_options` | 旧参数映射用 `configs.legacy_options`，自定义控制器实现 `interventions.InterventionController` |
| `rlt_runtime` | `runtime.rlt` |

</details>
