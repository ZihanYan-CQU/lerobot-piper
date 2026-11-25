# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Episode Monte Carlo targets in the fixed RECAP reward and normalization scale."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.datasets.recap.artifacts import Artifact, create_output, seal_artifact
from lerobot.datasets.recap.collection import PreparedCollection, frame_key

from .configs import RewardRecipe


def episode_returns(length: int, outcome: str, recipe: RewardRecipe) -> tuple[np.ndarray, np.ndarray]:
    if type(length) is not int or length <= 0 or outcome not in ("success", "failure"):
        raise ValueError("Return computation needs a nonempty episode with a known outcome")
    rewards = np.full(length, recipe.step, dtype=np.float64)
    rewards[-1] = recipe.success_terminal if outcome == "success" else recipe.failure_terminal
    returns = np.empty_like(rewards)
    future = 0.0
    for index in range(length - 1, -1, -1):
        future = rewards[index] + recipe.gamma * future
        returns[index] = future
    return rewards, returns


class ReturnTargets:
    def __init__(self, collection: PreparedCollection):
        self.collection = collection
        rewards, returns, terminal = [], [], []
        for index in collection.indices:
            for episode in index.episodes:
                length = episode.stop - episode.start
                r, g = episode_returns(length, episode.review.outcome, collection.protocol.reward)
                rewards.extend(r)
                returns.extend(g)
                terminal.extend([False] * (length - 1) + [True])
        self.rewards, self.returns = np.asarray(rewards), np.asarray(returns)
        self.terminal = np.asarray(terminal)
        self.identities = [collection.identity_row(i) for i in range(len(collection.rows))]
        training = np.asarray([row["split"] == "train" for row in self.identities])
        if not training.any():
            raise ValueError("Training episodes are required to determine the return scale")
        self.raw_return_min = float(self.returns[training].min())
        self.scale = abs(self.raw_return_min)
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Degenerate return scale: training returns must have a negative minimum")
        self.normalized = self.returns / self.scale
        value = collection.protocol.value
        self.value_targets = np.clip(self.normalized, value.v_min, value.v_max)
        self.clipped = self.normalized != self.value_targets

    def rows(self) -> list[dict]:
        return [
            {
                **identity,
                "reward": float(self.rewards[i]),
                "return": float(self.returns[i]),
                "normalized_return": float(self.normalized[i]),
                "value_target": float(self.value_targets[i]),
                "value_clipped": bool(self.clipped[i]),
                "task_terminal": bool(self.terminal[i]),
            }
            for i, identity in enumerate(self.identities)
        ]

    def statistics(self) -> dict:
        return {
            "return_scale": self.scale,
            "raw_return_min": self.raw_return_min,
            "raw_return_max": 0.0,
            "scale_population": "all_reviewed_training_frames",
            "splits": {
                split: {
                    "frames": sum(row["split"] == split for row in self.identities),
                    "clipped": sum(
                        bool(self.clipped[i])
                        for i, row in enumerate(self.identities)
                        if row["split"] == split
                    ),
                }
                for split in ("train", "validation", "test")
            },
        }

    def export(self, output_dir) -> Artifact:
        self.collection.assert_unchanged()
        destination = create_output(output_dir, self.collection.input_paths)
        pq.write_table(pa.Table.from_pylist(self.rows()), destination / "returns.parquet")
        self.collection.assert_unchanged()
        return seal_artifact(destination, "returns", {**self.collection.metadata(), **self.statistics()})


def load_returns(path, collection: PreparedCollection) -> tuple[Artifact, ReturnTargets]:
    artifact = Artifact.open(path, "returns")
    targets = ReturnTargets(collection)
    if artifact.manifest["metadata"] != {**collection.metadata(), **targets.statistics()}:
        raise ValueError("Return artifact uses a different mixture, protocol, or scale")
    saved = pq.read_table(artifact.root / "returns.parquet").to_pylist()
    by_key = {frame_key(row): row for row in saved}
    expected = targets.rows()
    if (
        len(by_key) != len(saved)
        or len(saved) != len(expected)
        or any(by_key.get(frame_key(row)) != row for row in expected)
    ):
        raise ValueError("Returns are missing, duplicated, or differ from reviewed episode targets")
    return artifact, targets
