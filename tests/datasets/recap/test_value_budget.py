# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Value runner limits, finite epochs, and actual sample consumption."""

import json
from pathlib import Path

import pytest
import torch

from lerobot.rl.recap.returns import ReturnTargets
from lerobot.rl.recap.training import ValueTrainConfig, resolve_value_budget, train_value
from lerobot.rl.recap.value_data import ValueFrames
from tests.datasets.recap.test_offline_stages import collection as collection, tiny_value as tiny_value  # noqa: F401


def test_example_and_defaults_use_pinned_rlinf_runner_settings():
    example = (
        Path(__file__).resolve().parents[3] / "examples/offline_rl/config/recap/value_train.example.json"
    )
    for config in (ValueTrainConfig("unused", "unused", "unused"), ValueTrainConfig.load(example)):
        assert config.steps is None
        assert (config.max_epochs, config.max_steps) == (30000, -1)
        assert (config.batch_size, config.gradient_accumulation) == (32, 8)
        assert (config.eval_interval, config.checkpoint_interval) == (500, 3000)
        assert (config.learning_rate, config.value_learning_rate, config.warmup_steps) == (5e-5, 1e-4, 500)
        budget = resolve_value_budget(config, 25600)
        assert budget["updates_per_epoch"] == 100
        assert budget["total_steps"] == 3000000
        assert budget["total_sample_presentations"] == 768000000


@pytest.mark.parametrize(
    "frames, micro_batches, updates, dropped",
    [(256, 8, 1, 0), (511, 15, 1, 255), (512, 16, 2, 0), (25700, 803, 100, 100)],
)
def test_epoch_counts_discard_partial_microbatches_and_incomplete_accumulations(
    frames, micro_batches, updates, dropped
):
    config = ValueTrainConfig("unused", "unused", "unused", max_epochs=2)
    budget = resolve_value_budget(config, frames)
    assert budget["micro_batches_per_epoch"] == micro_batches
    assert budget["updates_per_epoch"] == updates
    assert budget["dropped_frames_per_epoch"] == dropped
    assert budget["used_frames_per_epoch"] + dropped == frames
    assert budget["total_steps"] == 2 * updates
    assert budget["total_sample_presentations"] == 2 * updates * 256


@pytest.mark.parametrize(
    "limits, expected",
    [
        ({"max_epochs": 2, "max_steps": -1}, 8),
        ({"max_epochs": 2, "max_steps": 3}, 3),
        ({"max_epochs": 2, "max_steps": 10}, 8),
        ({"max_epochs": -1, "max_steps": 10}, 10),
        ({"max_epochs": -1, "max_steps": -1}, 4),
        ({"max_epochs": 0, "max_steps": -1}, 4),
        ({"max_steps": 0}, 0),
        ({"steps": 8000}, 8000),
        ({"steps": 10, "max_epochs": 2}, 8),
    ],
)
def test_runner_uses_first_limit_or_one_epoch_fallback(limits, expected):
    config = ValueTrainConfig("unused", "unused", "unused", **limits)
    assert resolve_value_budget(config, 1024)["total_steps"] == expected


@pytest.mark.parametrize("frames", [0, 31, 255])
def test_insufficient_frames_fail_before_partial_optimizer_update(frames):
    config = ValueTrainConfig("unused", "unused", "unused")
    with pytest.raises(ValueError, match="at least one full global batch"):
        resolve_value_budget(config, frames)


@pytest.mark.parametrize(
    "settings",
    [
        {"max_epochs": True},
        {"max_steps": False},
        {"max_epochs": 1.5},
        {"max_steps": -2},
        {"max_epochs": None},
        {"steps": 0},
        {"steps": True},
        {"steps": 2, "max_steps": 3},
    ],
)
def test_invalid_or_conflicting_budget_settings_fail(settings):
    with pytest.raises(ValueError):
        ValueTrainConfig("unused", "unused", "unused", **settings)


def test_legacy_json_keeps_its_explicit_step_cap(tmp_path):
    path = tmp_path / "legacy.json"
    path.write_text(
        json.dumps({"siglip_path": "vision", "gemma3_path": "text", "tokenizer_path": "text", "steps": 2})
    )
    config = ValueTrainConfig.load(path)
    assert resolve_value_budget(config, 1024)["total_steps"] == 2
    assert config.siglip_path == str(tmp_path / "vision")


@pytest.mark.parametrize("max_steps, completed", [(-1, 6), (4, 4), (8, 6), (0, 0)])
def test_actual_training_resets_epoch_and_saves_final_progress(
    collection, tiny_value, tmp_path, monkeypatch, max_steps, completed
):
    # Fourteen reviewed training frames: three updates of four frames, two unused.
    consumed = []
    getitem = ValueFrames.__getitem__

    def record(self, index):
        sample = getitem(self, index)
        if sample["identity"]["split"] == "train":
            consumed.append(sample["row"])
        return sample

    monkeypatch.setattr(ValueFrames, "__getitem__", record)
    returns = ReturnTargets(collection).export(tmp_path / "returns")
    model, processor = tiny_value
    before = model.value_head.weight.detach().clone()
    config = ValueTrainConfig(
        "unused",
        "unused",
        "unused",
        max_epochs=2,
        max_steps=max_steps,
        batch_size=2,
        gradient_accumulation=2,
        warmup_steps=1,
        device="cpu",
        precision="float32",
        eval_interval=5,
        checkpoint_interval=5,
        log_interval=1,
    )
    run = train_value(
        collection,
        returns.root,
        tmp_path / "train",
        config,
        model=model,
        processor=processor,
        allow_test_model=True,
    )
    metadata = run.manifest["metadata"]
    assert metadata["completed_steps"] == completed
    assert metadata["completed_epochs"] == completed // 3
    assert metadata["consumed_samples"] == len(consumed) == completed * 4
    assert metadata["training_budget"]["dropped_frames_per_epoch"] == 2
    assert json.loads((run.root / "run.json").read_text())["training_budget"] == metadata["training_budget"]
    expected_order = []
    for epoch in range(2):
        generator = torch.Generator().manual_seed(config.seed + epoch)
        expected_order.extend(torch.randperm(14, generator=generator).tolist()[:12])
    assert consumed == expected_order[: completed * 4]
    metrics = [json.loads(line) for line in (run.root / "metrics.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in metrics] == [1, 1, 1, 2, 2, 2][:completed]
    assert [row["step_in_epoch"] for row in metrics] == [1, 2, 3, 1, 2, 3][:completed]
    if not completed:
        assert torch.equal(before, model.value_head.weight)
        assert metadata["latest_checkpoint"] is None
        assert metadata["latest_checkpoint_id"] is None
        assert not list(run.root.glob("checkpoint-*"))
        return
    assert not torch.equal(before, model.value_head.weight)
    assert metrics[0]["learning_rates"] == [0.0, 0.0]
    assert all(
        row["learning_rates"] == [config.learning_rate, config.value_learning_rate] for row in metrics[1:]
    )
    assert metrics[-1]["consumed_samples"] == completed * 4
    assert metrics[-1]["validation"]["frames"] == 13
    expected_checkpoints = {5, completed} if completed >= 5 else {completed}
    assert {path.name for path in run.root.glob("checkpoint-*")} == {
        f"checkpoint-{step:08d}" for step in expected_checkpoints
    }
    checkpoint = run.root / metadata["latest_checkpoint"]
    checkpoint_meta = json.loads((checkpoint / "manifest.json").read_text())["metadata"]
    assert checkpoint_meta["step"] == completed
    assert checkpoint_meta["completed_epochs"] == completed // 3
    assert checkpoint_meta["consumed_samples"] == completed * 4


def test_small_dataset_rejected_before_loading_backbones_or_creating_output(collection, tmp_path):
    returns = ReturnTargets(collection).export(tmp_path / "returns")
    output = tmp_path / "train"
    config = ValueTrainConfig("missing", "missing", "missing", batch_size=8, gradient_accumulation=2)
    with pytest.raises(ValueError, match="14 training frames, global batch 16"):
        train_value(collection, returns.root, output, config)
    assert not output.exists()
