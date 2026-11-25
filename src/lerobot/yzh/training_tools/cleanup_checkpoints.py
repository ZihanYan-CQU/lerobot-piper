"""Preview or prune numeric checkpoint directories at a configurable step interval."""

import argparse
import shutil
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    """Preview checkpoint pruning, or apply it with an explicit --delete flag."""
    parser = argparse.ArgumentParser(description="按训练步数间隔保留 checkpoint，默认只预览。")
    parser.add_argument("--checkpoints", type=Path, required=True, help="要整理的 checkpoints 文件夹路径")
    parser.add_argument(
        "--keep-every", type=int, default=5000, help="保留步数为此正整数倍数的目录，默认 5000"
    )
    parser.add_argument("--delete", action="store_true", help="实际删除；不加此参数时只预览")
    args = parser.parse_args(argv)

    if args.keep_every <= 0:
        parser.error("--keep-every 必须是正整数")
    checkpoints = args.checkpoints.expanduser()
    if not checkpoints.is_dir():
        parser.error(f"文件夹不存在或不是目录: {checkpoints}")

    count = 0
    for folder in sorted(checkpoints.iterdir()):
        # 只处理直接子目录；跳过符号链接、普通文件和非数字名称。
        if folder.is_symlink() or not folder.is_dir():
            continue
        if not (folder.name.isascii() and folder.name.isdecimal()):
            continue

        # int("001000") == 1000，前导零不影响判断。
        if int(folder.name) % args.keep_every == 0:
            print(f"保留: {folder.name}")
            continue

        if args.delete:
            shutil.rmtree(folder)
            print(f"已删除: {folder}")
        else:
            print(f"[预览] 将删除: {folder}")
        count += 1

    if args.delete:
        print(f"完成，共删除 {count} 个模型文件夹。")
    else:
        print(f"预览完成，共 {count} 个模型文件夹待删除。添加 --delete 才会实际删除。")


if __name__ == "__main__":
    main()
