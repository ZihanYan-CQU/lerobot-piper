# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Continuous N-step advantages and training-mixture percentile indicators."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from lerobot.datasets.recap.artifacts import create_output, seal_artifact
from lerobot.datasets.recap.collection import frame_key
from lerobot.policies.pi05.rlinf.recap.checkpoint import load_value_checkpoint

from .returns import load_returns
from .training import checked_device, data_loader, precision_context
from .value_data import ValueFrames


def advantage_labels(collection, targets, value_rows: list[dict]) -> tuple[list[dict], dict]:
    """Join by identity, not Parquet row order; invalid windows have null labels."""
    by_key = {frame_key(row): row for row in value_rows}
    if len(by_key) != len(value_rows) or len(value_rows) != len(collection.rows):
        raise ValueError("Value rows are duplicated or missing")
    values = []
    for identity in targets.identities:
        row = by_key.get(frame_key(identity))
        if row is None or row.get("split") != identity["split"]:
            raise ValueError("Value identity/split does not match the reviewed collection")
        value = row["value"]
        if type(value) not in (float, int) or not np.isfinite(value) or not -1.0 <= value <= 0.0:
            raise ValueError("Predicted values must be finite and use the checkpoint's [-1, 0] scale")
        values.append(float(value))
    rows, training_values, cursor = [], [], 0
    recipe = collection.protocol
    for index in collection.indices:
        for episode in index.episodes:
            length = episode.stop - episode.start
            rewards = targets.rewards[cursor : cursor + length] / targets.scale
            for offset in range(length):
                window = episode.windows.n_step(offset, recipe.advantage.lookahead)
                advantage = reward_sum = bootstrap = None
                if window.valid:
                    reward_sum = float(
                        sum(recipe.reward.gamma**j * rewards[offset + j] for j in range(window.steps))
                    )
                    bootstrap = 0.0 if window.terminal else values[cursor + window.bootstrap_index]
                    advantage = (
                        reward_sum + recipe.reward.gamma**window.steps * bootstrap - values[cursor + offset]
                    )
                    if targets.identities[cursor + offset]["split"] == "train":
                        training_values.append(advantage)
                rows.append(
                    {
                        **targets.identities[cursor + offset],
                        "value": values[cursor + offset],
                        "n_step_valid": window.valid,
                        "n_step_count": window.steps,
                        "n_step_terminal": window.terminal,
                        "n_step_mask_reason": window.reason,
                        "bootstrap_frame_index": episode.review.start_frame_inclusive + window.bootstrap_index
                        if window.bootstrap_index >= 0
                        else None,
                        "normalized_reward_sum": reward_sum,
                        "bootstrap_value": bootstrap,
                        "advantage": advantage,
                        "positive": None,
                    }
                )
            cursor += length
    if not training_values:
        raise ValueError("No valid N-step training anchors; cannot fit the advantage threshold")
    threshold = float(
        np.percentile(training_values, 100 * (1 - recipe.advantage.positive_fraction), method="linear")
    )
    for row in rows:
        if row["n_step_valid"]:
            row["positive"] = row["advantage"] >= threshold
    statistics = {
        "threshold": threshold,
        "threshold_percentile": 70.0,
        "threshold_method": "linear",
        "threshold_comparison": "greater_equal",
        "threshold_population": "valid_training_anchors",
        "training_anchor_count": len(training_values),
        "return_scale": targets.scale,
        "splits": {
            split: {
                "frames": sum(row["split"] == split for row in rows),
                "valid": sum(row["split"] == split and row["n_step_valid"] for row in rows),
                "positive": sum(row["split"] == split and row["positive"] is True for row in rows),
            }
            for split in ("train", "validation", "test")
        },
    }
    return rows, statistics


@torch.no_grad()
def label_advantages(
    collection,
    returns_dir,
    checkpoint_dir,
    output_dir,
    *,
    device="cuda",
    precision=None,
    batch_size=32,
    num_workers=0,
    video_backend="pyav",
    allow_test_model=False,
):
    if type(batch_size) is not int or batch_size <= 0 or type(num_workers) is not int or num_workers < 0:
        raise ValueError("Invalid inference batch size or worker count")
    returns_artifact, targets = load_returns(returns_dir, collection)
    # Load on CPU first so provenance errors fail before allocating GPU memory.
    model, processor, checkpoint = load_value_checkpoint(checkpoint_dir, allow_test_model=allow_test_model)
    metadata = checkpoint.manifest["metadata"]
    for key, expected in {
        "collection_id": collection.identity,
        "returns_artifact_id": returns_artifact.identity,
        "return_scale": targets.scale,
        "protocol_fingerprint": collection.protocol.fingerprint(),
    }.items():
        if metadata.get(key) != expected:
            raise ValueError(f"Value checkpoint has incompatible {key}")
    if processor.camera_keys != tuple(sorted(collection.indices[0].source.camera_keys)):
        raise ValueError("Value checkpoint camera names differ from this collection")
    precision = metadata["training_config"]["precision"] if precision is None else precision
    if precision not in ("float32", "bfloat16"):
        raise ValueError("Unsupported inference precision")
    device = checked_device(device, precision)
    destination = create_output(output_dir, [*collection.input_paths, returns_artifact.root, checkpoint.root])
    frames = ValueFrames(collection, targets, video_backend=video_backend)
    loader = data_loader(frames, batch_size=batch_size, num_workers=num_workers)
    model.to(device).eval()
    values = []
    for samples in loader:
        batch = processor([sample["model_inputs"] for sample in samples], device=device)
        with precision_context(device, precision):
            predicted = model(**batch)["values"].float().cpu().tolist()
        values.extend(
            {**sample["identity"], "value": value} for sample, value in zip(samples, predicted, strict=True)
        )
    rows, statistics = advantage_labels(collection, targets, values)
    pq.write_table(pa.Table.from_pylist(values), destination / "values.parquet")
    pq.write_table(pa.Table.from_pylist(rows), destination / "advantages.parquet")
    collection.assert_unchanged()
    returns_artifact.assert_unchanged()
    checkpoint.assert_unchanged()
    return seal_artifact(
        destination,
        "advantages",
        {
            **collection.metadata(),
            **statistics,
            "returns_artifact_id": returns_artifact.identity,
            "value_checkpoint_id": checkpoint.identity,
            "value_checkpoint_step": metadata["step"],
            "model_profile": model.profile,
            "inference_precision": precision,
        },
    )
