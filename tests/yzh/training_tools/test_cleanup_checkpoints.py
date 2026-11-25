"""Checkpoint cleanup must preview by default and stay within the selected directories."""

from pathlib import Path

import pytest

from lerobot.yzh.training_tools.cleanup_checkpoints import main


def _checkpoint(root: Path, name: str) -> Path:
    checkpoint = root / name
    checkpoint.mkdir(parents=True)
    (checkpoint / "weights.bin").write_bytes(b"checkpoint contents")
    return checkpoint


def test_default_interval_only_previews_and_preserves_checkpoint_contents(tmp_path, capsys):
    checkpoints = tmp_path / "checkpoints"
    paths = [_checkpoint(checkpoints, name) for name in ("001000", "005000", "007500", "010000")]

    main(["--checkpoints", str(checkpoints)])

    output = capsys.readouterr().out
    assert "保留: 005000" in output
    assert "保留: 010000" in output
    assert f"[预览] 将删除: {paths[0]}" in output
    assert f"[预览] 将删除: {paths[2]}" in output
    assert "共 2 个模型文件夹待删除" in output
    assert all((path / "weights.bin").read_bytes() == b"checkpoint contents" for path in paths)


def test_delete_honors_custom_interval_and_skips_files_links_and_other_directories(tmp_path, capsys):
    checkpoints = tmp_path / "checkpoints"
    for name in ("001000", "002000", "005000", "006000", "１０００", "notes/001000"):
        _checkpoint(checkpoints, name)
    (checkpoints / "007000").write_text("ordinary file")
    outside = _checkpoint(tmp_path, "outside")
    (checkpoints / "009000").symlink_to(outside, target_is_directory=True)
    (checkpoints / "011000").symlink_to(tmp_path / "missing", target_is_directory=True)
    (checkpoints / "last").symlink_to("006000", target_is_directory=True)

    main(["--checkpoints", str(checkpoints), "--keep-every", "2000", "--delete"])

    assert {path.name for path in checkpoints.iterdir()} == {
        "002000",
        "006000",
        "007000",
        "009000",
        "011000",
        "１０００",
        "notes",
        "last",
    }
    for path in (
        checkpoints / "002000",
        checkpoints / "006000",
        checkpoints / "１０００",
        checkpoints / "notes/001000",
        outside,
    ):
        assert (path / "weights.bin").read_bytes() == b"checkpoint contents"
    assert (checkpoints / "007000").read_text() == "ordinary file"
    assert all((checkpoints / name).is_symlink() for name in ("009000", "011000", "last"))
    assert "共删除 2 个模型文件夹" in capsys.readouterr().out


@pytest.mark.parametrize("interval", ["0", "-5", "invalid"])
def test_invalid_interval_fails_before_deleting_anything(tmp_path, interval):
    checkpoint = _checkpoint(tmp_path, "001000")

    with pytest.raises(SystemExit) as error:
        main(["--checkpoints", str(tmp_path), "--keep-every", interval, "--delete"])

    assert error.value.code == 2
    assert (checkpoint / "weights.bin").read_bytes() == b"checkpoint contents"


def test_directory_must_be_explicit_even_with_delete(capsys):
    with pytest.raises(SystemExit) as error:
        main(["--delete"])

    assert error.value.code == 2
    assert "--checkpoints" in capsys.readouterr().err


@pytest.mark.parametrize("regular_file", [False, True])
def test_invalid_checkpoint_directory_fails(tmp_path, regular_file, capsys):
    path = tmp_path / "not-a-directory"
    if regular_file:
        path.write_text("ordinary file")

    with pytest.raises(SystemExit) as error:
        main(["--checkpoints", str(path), "--delete"])

    assert error.value.code == 2
    assert "文件夹不存在或不是目录" in capsys.readouterr().err
    if regular_file:
        assert path.read_text() == "ordinary file"
