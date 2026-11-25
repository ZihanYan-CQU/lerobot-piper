# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Validate the opt-in recipe without accessing datasets, weights, or hardware."""

import json
import re
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from lerobot.rl.recap.configs import RLINF_REFERENCE_COMMIT, RecapProtocolConfig, main

CONFIG_DIR = Path(__file__).resolve().parents[2] / "examples/offline_rl/config/recap"


def test_published_config_reference_and_review_template_agree():
    config = RecapProtocolConfig.load(CONFIG_DIR / "protocol_v1.json")
    reference = json.loads((CONFIG_DIR / "rlinf_reference.lock.json").read_text())
    review = json.loads((CONFIG_DIR / "dataset_review.example.json").read_text())

    assert config.reference_commit == reference["commit"] == RLINF_REFERENCE_COMMIT
    assert config.value.include_state is False
    assert review["protocol_id"] == config.protocol_id
    assert review["protocol_fingerprint"] == config.fingerprint()
    assert review["manual_home"] == config.data.manual_home == "part_of_task"
    assert review["raw_return_max"] == config.value.raw_return_max == 0.0
    assert review["status"] == "template_not_a_validated_dataset"
    assert review["dataset_type"] == "rollout"
    assert review["source_sampling_acknowledged"] is False
    assert all(episode["reviewed"] is False for episode in review["episodes"])
    assert review["dataset_snapshot_id"] is None

    paths = [item["path"] for item in reference["files"]]
    assert len(paths) == len(set(paths))
    assert "examples/offline_rl/config/cfg_rl_openpi.yaml" in paths
    assert "rlinf/data/datasets/recap/value_dataset.py" in paths
    for item in reference["files"]:
        assert re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
        assert item["url"] == f"{reference['repository']}/blob/{config.reference_commit}/{item['path']}"


@pytest.mark.parametrize("section", [None, "reward", "data"])
@pytest.mark.parametrize("change", ["missing", "unknown"])
def test_loading_refuses_silent_defaults_or_ignored_fields(section, change):
    data = RecapProtocolConfig().to_dict()
    target = data if section is None else data[section]
    if change == "missing":
        target.pop(next(iter(target)))
    else:
        target["obsolete_option"] = True
    with pytest.raises(ValueError, match="fields"):
        RecapProtocolConfig.from_dict(data)


@pytest.mark.parametrize(
    "section, field, value",
    [
        ("reward", "gamma", 0.99),
        ("reward", "failure_terminal", -301.0),
        ("value", "raw_return_max", -300.0),
        ("value", "include_state", True),
        ("advantage", "lookahead", 50),
        ("advantage", "force_intervention_positive", True),
        ("advantage", "force_demo_positive", False),
        ("policy", "positive_only_conditional", False),
        ("policy", "unconditional_probability", 0.3),
        ("policy", "use_rlt", True),
        ("data", "source_read_only", False),
    ],
)
def test_loading_refuses_unversioned_recipe_changes(section, field, value):
    data = RecapProtocolConfig().to_dict()
    data[section][field] = value
    with pytest.raises(ValueError, match=re.escape(f"{section}.{field}")):
        RecapProtocolConfig.from_dict(data)


def test_loading_refuses_a_floating_reference():
    data = RecapProtocolConfig().to_dict()
    data["reference_commit"] = "main"
    with pytest.raises(ValueError, match="new version"):
        RecapProtocolConfig.from_dict(data)


@pytest.mark.parametrize(
    "section, field, value",
    [
        ("reward", "gamma", True),
        ("value", "num_bins", 201.0),
        ("policy", "use_rlt", 0),
        ("data", "max_gap_factor", float("nan")),
        ("data", "max_gap_factor", float("inf")),
        ("data", "max_gap_factor", "2.0"),
    ],
)
def test_loading_refuses_ambiguous_types_and_nonfinite_numbers(section, field, value):
    data = RecapProtocolConfig().to_dict()
    data[section][field] = value
    with pytest.raises(ValueError, match="invalid type or non-finite"):
        RecapProtocolConfig.from_dict(data)


@pytest.mark.parametrize("field, value", [("manual_home", "auto"), ("max_gap_factor", 0.5)])
def test_invalid_local_boundary_choices_are_rejected(field, value):
    config = RecapProtocolConfig()
    with pytest.raises(ValueError, match=re.escape(f"data.{field}")):
        replace(config, data=replace(config.data, **{field: value}))


def test_loading_refuses_duplicate_json_keys(tmp_path):
    payload = json.dumps(RecapProtocolConfig().to_dict())
    payload = payload.replace(
        '"manual_home": "part_of_task"', '"manual_home": "exclude_reset", "manual_home": "part_of_task"'
    )
    path = tmp_path / "conflicting.json"
    path.write_text(payload)
    with pytest.raises(ValueError, match="Duplicate JSON key: manual_home"):
        RecapProtocolConfig.load(path)


def test_fingerprint_tracks_boundary_choices_and_ignores_json_numeric_spelling():
    config = RecapProtocolConfig()
    home_excluded = replace(config, data=replace(config.data, manual_home="exclude_reset"))
    gap_changed = replace(config, data=replace(config.data, max_gap_factor=3.0))
    assert len({config.fingerprint(), home_excluded.fingerprint(), gap_changed.fingerprint()}) == 3

    data = config.to_dict()
    data["reward"]["gamma"] = 1
    data["value"]["raw_return_max"] = 0
    data["data"]["max_gap_factor"] = 2
    reordered = dict(reversed(list(data.items())))
    assert RecapProtocolConfig.from_dict(reordered).fingerprint() == config.fingerprint()
    with pytest.raises(FrozenInstanceError):
        config.data.manual_home = "exclude_reset"


def test_config_cli_validates_only_and_leaves_inputs_untouched(tmp_path, monkeypatch, capsys):
    source = (CONFIG_DIR / "protocol_v1.json").read_bytes()
    path = tmp_path / "protocol.json"
    path.write_bytes(source)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["recap-config", "--config", str(path)])
    main()

    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "configuration_valid_only"
    assert result["dataset_validated"] is False
    assert result["value_training_implemented"] is True
    assert result["policy_extension_implemented"] is True
    assert result["policy_training_implemented"] is True
    assert result["policy_deployment_implemented"] is True
    assert result["fingerprint"] == RecapProtocolConfig.load(path).fingerprint()
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == source
