# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

import json
from pathlib import Path

import pytest

from lerobot.datasets.recap.cli import main
from lerobot.datasets.recap.snapshot import SourceSnapshot

from .conftest import reviewed_data

PROTOCOL = Path(__file__).resolve().parents[3] / "examples/offline_rl/config/recap/protocol_v1.json"


def test_inspect_then_review_then_prepare_is_explicit_and_read_only(source, protocol, tmp_path, capsys):
    draft = tmp_path / "inspection"
    main(
        [
            "inspect",
            "--dataset-root",
            str(source.root),
            "--protocol",
            str(PROTOCOL),
            "--output-dir",
            str(draft),
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "source_inspected_only"
    review_path = draft / "review.json"
    template = json.loads(review_path.read_text())
    assert all(
        item["start_frame_inclusive"] is None and not item["reviewed"] for item in template["episodes"]
    )
    output = tmp_path / "prepared"
    args = [
        "prepare",
        "--dataset-root",
        str(source.root),
        "--protocol",
        str(PROTOCOL),
        "--review",
        str(review_path),
        "--action-horizon",
        "4",
        "--output-dir",
        str(output),
    ]
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2 and not output.exists()
    capsys.readouterr()
    review_path.write_text(json.dumps(reviewed_data(source, protocol)))
    main(args)
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "data_contract_validated" and result["training_implemented"] is False
    assert (output / "audit.json").is_file() and (output / "frames.parquet").is_file()
    assert SourceSnapshot.capture(source.root).snapshot_id == source.snapshot.snapshot_id


def test_inspect_refuses_incomplete_local_data_without_download(tmp_path, monkeypatch, capsys):
    import huggingface_hub

    def forbidden(*args, **kwargs):
        pytest.fail("RECAP inspection attempted a Hub download")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", forbidden)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit) as error:
        main(
            [
                "inspect",
                "--dataset-root",
                str(empty),
                "--protocol",
                str(PROTOCOL),
                "--output-dir",
                str(tmp_path / "output"),
            ]
        )
    assert error.value.code == 2
    assert "complete local" in capsys.readouterr().err
    assert list(empty.iterdir()) == []
