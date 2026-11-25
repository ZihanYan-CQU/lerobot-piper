# GitHub 上传工具模块

此目录提供代码上传后端、PyQt5 窗口、本机参数保存和桌面图标安装。

- [直接启动、参数配置与上传步骤](../../../../docs/tools.md#github)
- [模块职责、调用关系与开发验证](../../../../docs/development/architecture.md#github)
- [工具问题与排错](../../../../docs/tools.md#problems)
- [随工具提供的图标来源](assets/README.md)

在仓库根目录运行 `uv run --no-sync python -m lerobot.yzh.github_upload`。
`upload.py` 管 CLI 与 Git 操作，`window.py` 管界面，`config.py` 管配置和图标，`start.sh` 供桌面快捷方式调用。

完整操作命令统一在手册维护；示例参数为 `config.example.toml`，
实际配置位于项目之外，不放在源码目录。
