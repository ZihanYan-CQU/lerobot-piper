# 数据集工具

- `review.py`：多相机可视化、逐集审核和另存过滤副本。
- `merge.py`：合并入口、目录发现、输出校验及 Qt / Tk / Zenity 后端选择。
- `merge_window.py`：Qt 合并窗口与后台任务。
- `audit.py`：只读检查原始 Parquet 索引、时间戳、动作数值与关节连续性。

在仓库根目录启动：

```bash
uv run --no-sync python -m lerobot.yzh.dataset_tools.review
uv run --no-sync python -m lerobot.yzh.dataset_tools.merge
uv run --no-sync python -m lerobot.yzh.dataset_tools.audit /path/to/dataset
```

依赖、完整操作与排错统一见[数据手册](../../../../docs/datasets.md)，实现说明见[开发参考](../../../../docs/development/architecture.md#datasets)。
