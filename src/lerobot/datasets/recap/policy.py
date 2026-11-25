# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Reviewed policy frames joined to verified step-three advantage artifacts."""

import pyarrow.parquet as pq
from torch.utils.data import Dataset

from lerobot.rl.recap.advantages import advantage_labels
from lerobot.rl.recap.returns import load_returns

from .artifacts import Artifact
from .collection import PreparedCollection, frame_key
from .dataset import RecapDataset


class RecapPolicyDataset(Dataset):
    def __init__(
        self,
        collection: PreparedCollection,
        returns_dir,
        advantages_dir,
        *,
        split: str,
        video_backend: str = "pyav",
        allow_test_model: bool = False,
        allow_empty: bool = False,
    ):
        if split not in ("train", "validation", "test"):
            raise ValueError("Unknown policy split")
        self.collection = collection
        self.returns, targets = load_returns(returns_dir, collection)
        self.advantages = Artifact.open(advantages_dir, "advantages")
        metadata = self.advantages.manifest["metadata"]
        if metadata.get("model_profile") != "rlinf" and not (
            allow_test_model and metadata.get("model_profile") == "test_only"
        ):
            raise ValueError(
                "Policy labels require a production value model (test_only needs explicit opt-in)"
            )
        expected, statistics = advantage_labels(
            collection, targets, pq.read_table(self.advantages.root / "values.parquet").to_pylist()
        )
        for key, value in {
            **collection.metadata(),
            **statistics,
            "returns_artifact_id": self.returns.identity,
        }.items():
            if metadata.get(key) != value:
                raise ValueError(f"Advantage artifact has incompatible {key}")
        if (
            not isinstance(metadata.get("value_checkpoint_id"), str)
            or not metadata["value_checkpoint_id"].startswith("sha256:")
            or type(metadata.get("value_checkpoint_step")) is not int
            or metadata["value_checkpoint_step"] < 0
        ):
            raise ValueError("Missing value checkpoint provenance")
        saved = pq.read_table(self.advantages.root / "advantages.parquet").to_pylist()
        by_key = {frame_key(row): row for row in saved}
        if (
            len(by_key) != len(saved)
            or len(saved) != len(expected)
            or any(by_key.get(frame_key(row)) != row for row in expected)
        ):
            raise ValueError(
                "Advantage rows are missing, duplicated, or disagree with values/threshold/masks"
            )
        self.datasets, self.rows = [], []
        for index in collection.indices:
            if not index.selected_indices(split=split, view="policy"):
                continue
            dataset = RecapDataset(index, split=split, view="policy", video_backend=video_backend)
            source = len(self.datasets)
            self.datasets.append(dataset)
            for position, local_row in enumerate(dataset.indices):
                label = by_key[frame_key(index.describe(local_row))]
                if type(label["positive"]) is not bool or not label["n_step_valid"]:
                    raise ValueError("A policy anchor must have a valid, non-null advantage indicator")
                self.rows.append((source, position, label["positive"]))
        if not self.rows and not allow_empty:
            raise ValueError(f"No eligible policy anchors in split={split}")
        self.assert_unchanged()

    def assert_unchanged(self) -> None:
        self.collection.assert_unchanged()
        self.returns.assert_unchanged()
        self.advantages.assert_unchanged()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        source, row, positive = self.rows[index]
        sample = self.datasets[source][row]
        return {
            **sample,
            "positive": positive,
            "metadata": {
                **sample["metadata"],
                "protocol_fingerprint": self.collection.protocol.fingerprint(),
                "advantages_artifact_id": self.advantages.identity,
            },
        }
