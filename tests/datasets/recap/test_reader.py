# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch.utils.data import DataLoader

from lerobot.datasets.recap.dataset import RecapDataset
from lerobot.datasets.recap.reader import RecapDataIndex, RecapSource
from lerobot.datasets.recap.review import DatasetReview
from lerobot.datasets.recap.snapshot import SourceSnapshot
from lerobot.datasets.recap.windows import MaskReason

from .conftest import reviewed_data


def test_cross_shard_cropping_pauses_home_and_splits(source, review, protocol, tmp_path):
    index = RecapDataIndex(source, review, protocol, action_horizon=4)
    rows = [index.describe(i) for i in range(len(index.rows))]
    training = [row for row in rows if row["split"] == "train"]
    assert [row["frame_index"] for row in training] == list(range(1, 15))
    assert len(index.selected_indices(split="train", view="value")) == 14
    assert [row["frame_index"] for row in training if row["policy_eligible"]] == [11, 12, 13, 14]
    paused = next(row for row in training if row["frame_index"] == 5)
    assert paused["value_eligible"] and not paused["policy_eligible"]
    assert paused["action_loss_mask"] == [False] * 4
    before_pause = next(row for row in training if row["frame_index"] == 4)
    assert before_pause["action_loss_mask"] == [True, False, False, False]
    assert before_pause["action_mask_reason"][1] & MaskReason.INVALID_ACTION
    before_gap = next(row for row in training if row["frame_index"] == 10)
    assert before_gap["n_step_reason"] == MaskReason.TIME_GAP
    assert not before_gap["terminal"]
    home = training[-1]
    assert home["intervention"] and home["policy_eligible"] and home["terminal"]
    assert home["action_frame_indices"] == [14, -1, -1, -1]
    assert rows[-1]["episode_index"] == 1 and rows[-1]["source_outcome"] == "failure"
    output = index.export(tmp_path / "prepared")
    saved = pq.read_table(output / "frames.parquet").to_pylist()
    assert saved == rows
    report = json.loads((output / "audit.json").read_text())
    assert report["reviewed_frames"] == 27 and report["counts"]["train"] == {"value": 14, "policy": 4}
    assert report["selection"] == {
        "source_frames": 29,
        "selected_episode_source_frames": 29,
        "cropped_frames": 2,
        "unselected_episode_frames": 0,
    }
    assert report["returns_computed"] is False and report["camera_payloads_decoded"] is False
    source.snapshot.assert_unchanged()


def test_dataset_decodes_real_images_and_never_exposes_result_as_model_input(source, review, protocol):
    index = RecapDataIndex(source, review, protocol, action_horizon=4)
    dataset = RecapDataset(index, split="train", view="policy")
    first = dataset[0]
    assert set(first["model_inputs"]) == {"observation.state", "observation.images.front", "task"}
    assert first["metadata"]["frame_index"] == 11
    assert torch.equal(first["model_inputs"]["observation.state"], torch.tensor([11.0, -11.0]))
    assert first["model_inputs"]["observation.images.front"].shape == (3, 8, 8)
    assert first["model_inputs"]["observation.images.front"].mean().item() == pytest.approx(11 / 255)
    assert first["action"].tolist() == [[11.0, -11.0], [12.0, -12.0], [13.0, -13.0], [14.0, -14.0]]
    final = dataset[-1]
    assert final["action_loss_mask"].tolist() == [True, False, False, False]
    assert final["action"][1:].count_nonzero() == 0
    value = RecapDataset(index, split="train", view="value")
    pause = value[4]
    assert pause["metadata"]["frame_index"] == 5
    assert not pause["action_loss_mask"].any() and not pause["action"].any()
    batch = next(iter(DataLoader(dataset, batch_size=2)))
    assert batch["action"].shape == (2, 4, 2)
    assert batch["action_loss_mask"].shape == (2, 4)
    assert not set(batch["model_inputs"]) & {"outcome", "elapsed_s", "frame_index", "intervention"}
    assert len(RecapDataset(index, split="validation", view="value")) == 13
    with pytest.raises(ValueError, match="No eligible"):
        RecapDataset(index, split="test", view="policy")


@pytest.mark.parametrize(
    "mutation", ["template", "ack", "home", "end", "duplicate", "recipe", "sft", "missing", "scale"]
)
def test_review_requires_explicit_compatible_decisions(source, protocol, mutation):
    data = reviewed_data(source, protocol)
    if mutation == "template":
        data["status"] = "template_not_a_validated_dataset"
    elif mutation == "ack":
        data["source_sampling_acknowledged"] = False
    elif mutation == "home":
        data["episodes"][0].update(home_completed=False, home_completion_frame=None)
    elif mutation == "end":
        data["episodes"][0]["end_frame_inclusive"] = 13
    elif mutation == "duplicate":
        data["episodes"].append(data["episodes"][0])
    elif mutation == "recipe":
        data["protocol_fingerprint"] = "sha256:" + "0" * 64
    elif mutation == "sft":
        data["dataset_type"] = "sft"
    elif mutation == "missing":
        data["episodes"][0].pop("split")
    else:
        data["return_scale"] = 300
    with pytest.raises(ValueError):
        DatasetReview.from_dict(data, protocol)


@pytest.mark.parametrize("mutation", ["snapshot", "task", "fps", "range", "rollout", "outcome"])
def test_review_is_bound_to_source_and_revised_outcomes_need_notes(source, protocol, mutation):
    data = reviewed_data(source, protocol)
    if mutation == "snapshot":
        data["dataset_snapshot_id"] = "sha256:" + "0" * 64
    elif mutation == "task":
        data["task_instruction"] = "another task"
    elif mutation == "fps":
        data["nominal_fps"] = 30
    elif mutation == "range":
        data["episodes"][0].update(end_frame_inclusive=99, home_completion_frame=99)
    elif mutation == "rollout":
        data["episodes"][0]["rollout_id"] = "different-rollout"
    else:
        data["episodes"][0]["outcome"] = "failure"
    review = DatasetReview.from_dict(data, protocol)
    with pytest.raises(ValueError):
        RecapDataIndex(source, review, protocol, action_horizon=4)
    if mutation == "outcome":
        data["episodes"][0]["review_notes"] = "The manipulation failed; only home was completed."
        index = RecapDataIndex(source, DatasetReview.from_dict(data, protocol), protocol, action_horizon=4)
        assert index.describe(0)["source_outcome"] == "success"
        assert index.describe(0)["outcome"] == "failure"


def test_changed_source_and_output_overwrite_are_rejected(source, review, protocol, tmp_path):
    index = RecapDataIndex(source, review, protocol, action_horizon=4)
    with pytest.raises(ValueError, match="outside"):
        index.export(source.root / "labels")
    destination = tmp_path / "prepared"
    index.export(destination)
    original = (destination / "audit.json").read_bytes()
    with pytest.raises(FileExistsError):
        index.export(destination)
    assert (destination / "audit.json").read_bytes() == original
    path = source.root / "meta/recap/rollout-0.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="changed"):
        RecapDataset(index, split="train", view="policy")
    changed = RecapSource(source.root)
    assert changed.snapshot.snapshot_id != source.snapshot.snapshot_id
    with pytest.raises(ValueError, match="snapshot"):
        RecapDataIndex(changed, review, protocol, action_horizon=4)


@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "saving"),
        ("success", False),
        ("schema_version", 1),
        ("frame_count", 2),
        ("sampling", "raw policy chunk"),
    ],
)
def test_invalid_or_uncommitted_sidecars_fail_closed(source_root, field, value):
    path = source_root / "meta/recap/rollout-0.json"
    record = json.loads(path.read_text())
    record[field] = value
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        RecapSource(source_root)


@pytest.mark.parametrize(
    "field,value",
    [
        ("frame_index", 1),
        ("index", 1),
        ("recap.elapsed_s", -1.0),
        ("recap.action_valid", True),
        ("action", [float("nan"), 0.0]),
    ],
)
def test_bad_rows_are_rejected_across_parquet_shards(source_root, field, value):
    path = source_root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    values = table[field].to_pylist()
    target = 5 if field == "recap.action_valid" else 0
    previous = values[target]
    values[target] = [value] if isinstance(previous, list) and not isinstance(value, list) else value
    table = table.set_column(
        table.schema.get_field_index(field), field, pa.array(values, type=table[field].type)
    )
    pq.write_table(table, path)
    with pytest.raises(ValueError):
        RecapSource(source_root)


def test_snapshot_identity_depends_on_content_not_source_directory(source_root, tmp_path):
    import shutil

    first = SourceSnapshot.capture(source_root)
    second_path = tmp_path / "copy"
    shutil.copytree(source_root, second_path)
    assert SourceSnapshot.capture(second_path).snapshot_id == first.snapshot_id
    (second_path / "meta/extra.json").write_text("{}")
    assert SourceSnapshot.capture(second_path).snapshot_id != first.snapshot_id
