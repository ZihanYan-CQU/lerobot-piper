# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Train and reload a real small policy over independently reviewed sources."""

import json
import math
import shutil
from dataclasses import replace
from io import BytesIO

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file

from lerobot.datasets.recap.artifacts import inventory
from lerobot.datasets.recap.collection import PreparedCollection
from lerobot.datasets.recap.policy import RecapPolicyDataset
from lerobot.datasets.recap.reader import RecapDataIndex, RecapSource
from lerobot.datasets.recap.review import DatasetReview
from lerobot.policies.pi05.rlinf.recap.policy_checkpoint import load_policy_checkpoint
from lerobot.rl.recap.policy_training import PolicyMixtureSampler, train_policy
from tests.datasets.recap.conftest import reviewed_data
from tests.datasets.recap.test_policy import labeled as labeled, tiny_network as tiny_network  # noqa: F401
from tests.datasets.recap.test_policy_training import initialization as initialization  # noqa: F401


@pytest.fixture(params=[8, 16], ids=["same_resolution", "mixed_resolutions"])
def collection(source, review, protocol, tmp_path, request):
    width = request.param
    prepared = RecapDataIndex(source, review, protocol, action_horizon=4).export(tmp_path / "prepared")
    alternate = tmp_path / "alternate-source"
    shutil.copytree(source.root, alternate)
    info_path = alternate / "meta/info.json"
    info = json.loads(info_path.read_text())
    camera = "observation.images.front"
    info["features"][camera]["shape"] = [8, width, 3]
    info_path.write_text(json.dumps(info))
    for path in (alternate / "data").rglob("*.parquet"):
        table = pq.read_table(path)
        payloads = []
        for item in table[camera].to_pylist():
            with Image.open(BytesIO(item["bytes"])) as image:
                stream = BytesIO()
                image.resize((width, 8)).save(stream, format="PNG")
                payloads.append({"bytes": stream.getvalue(), "path": None})
        table = table.set_column(
            table.schema.get_field_index(camera),
            camera,
            pa.array(payloads, type=table.schema.field(camera).type),
        )
        pq.write_table(table, path, row_group_size=4)
    for path in (alternate / "meta/recap").glob("*.json"):
        record = json.loads(path.read_text())
        record["rollout_id"] = "alternate-" + record["rollout_id"]
        path.write_text(json.dumps(record))
        path.rename(path.with_name(record["rollout_id"] + ".json"))
    second_source = RecapSource(alternate)
    second_review = DatasetReview.from_dict(reviewed_data(second_source, protocol), protocol)
    second_prepared = RecapDataIndex(second_source, second_review, protocol, action_horizon=4).export(
        tmp_path / "alternate-prepared"
    )
    mixed = PreparedCollection([(source.root, prepared), (alternate, second_prepared)])
    yield mixed
    mixed.assert_unchanged()


def test_two_source_policy_training_validation_and_reload(collection, initialization, labeled, tmp_path):
    config, _ = initialization
    config = replace(config, batch_size=8, gradient_accumulation=1, steps=1, image_augmentation=True)
    initial_files = inventory(tmp_path / "initial")
    before = load_file(tmp_path / "initial/model.safetensors")["model.action_out_proj.weight"]
    returns, advantages = labeled
    frames = RecapPolicyDataset(
        collection, returns.root, advantages.root, split="train", allow_test_model=True
    )
    indices = next(iter(PolicyMixtureSampler(frames, config.batch_size, config.seed)))
    assert len({frames.rows[index][0] for index in indices}) == 2
    # This is exactly the trainer's first batch: both resolutions must occur in it.
    samples = [frames[index] for index in indices]
    assert {tuple(sample["model_inputs"]["observation.images.front"].shape) for sample in samples} == {
        (3, *index.source.features["observation.images.front"]["shape"][:2]) for index in collection.indices
    }
    run = train_policy(
        collection, returns.root, advantages.root, tmp_path / "policy-run", config, allow_test_model=True
    )
    assert run.manifest["metadata"]["completed_steps"] == 1
    metrics = json.loads((run.root / "metrics.jsonl").read_text())
    assert math.isfinite(metrics["train_loss"]) and math.isfinite(metrics["validation"]["loss"])
    assert metrics["validation"]["anchors"] > 0
    policy, processor, checkpoint = load_policy_checkpoint(
        run.root / run.manifest["metadata"]["latest_checkpoint"], allow_test_model=True
    )
    assert not torch.equal(before, policy.base_policy.model.action_out_proj.weight)
    batch = processor.prepare_observations([sample["model_inputs"] for sample in samples])
    actions = processor.postprocess(policy.predict_action_chunk(batch))
    assert actions.shape == (8, 4, 2) and torch.isfinite(actions).all()
    assert inventory(tmp_path / "initial") == initial_files
    for artifact in (returns, advantages, checkpoint, run):
        artifact.assert_unchanged()
