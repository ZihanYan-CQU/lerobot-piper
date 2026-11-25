# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Reload reviewed stage-two outputs and join every stage by original frame identity."""

from pathlib import Path

import pyarrow.parquet as pq

from lerobot.rl.recap.configs import RecapProtocolConfig

from .artifacts import file_hash
from .reader import RecapDataIndex, RecapSource
from .review import DatasetReview
from .snapshot import fingerprint, load_json

KEY_COLUMNS = ("dataset_snapshot_id", "rollout_id", "episode_index", "frame_index")


def frame_key(row: dict) -> tuple:
    return tuple(row[name] for name in KEY_COLUMNS)


class PreparedCollection:
    """A single-task mixture; scale and thresholds use its training split only."""

    def __init__(self, selections: list[tuple[Path, Path]]):
        if not selections:
            raise ValueError("At least one reviewed source is required")
        self.indices = []
        self.prepared = []
        self.prepared_hashes = []
        rollouts = set()
        for source_root, prepared in selections:
            prepared = Path(prepared).resolve(strict=True)
            audit_path, frames_path = prepared / "audit.json", prepared / "frames.parquet"
            hashes = file_hash(audit_path), file_hash(frames_path)
            audit = load_json(audit_path)
            if audit.get("status") != "data_contract_validated":
                raise ValueError("A completed stage-two preparation is required")
            protocol = RecapProtocolConfig.from_dict(audit["protocol"])
            source = RecapSource(source_root)
            review = DatasetReview.from_dict(audit["review"], protocol)
            index = RecapDataIndex(source, review, protocol, action_horizon=audit["action_horizon"])
            if (
                audit["view_id"] != index.view_id
                or audit["dataset_snapshot_id"] != source.snapshot.snapshot_id
                or audit["protocol_fingerprint"] != protocol.fingerprint()
                or audit["review_fingerprint"] != review.fingerprint()
            ):
                raise ValueError("Prepared identity does not match the current source/review/protocol")
            cursor = 0
            for batch in pq.ParquetFile(frames_path).iter_batches(batch_size=1024):
                for row in batch.to_pylist():
                    if cursor >= len(index.rows) or row != index.describe(cursor):
                        raise ValueError("Prepared frames/masks differ from the audited view")
                    cursor += 1
            if cursor != len(index.rows):
                raise ValueError("Missing prepared frames")
            if self.indices:
                first = self.indices[0]
                if (
                    first.protocol.fingerprint() != protocol.fingerprint()
                    or first.review.task_instruction != review.task_instruction
                    or first.source.fps != source.fps
                    or first.source.camera_keys != source.camera_keys
                ):
                    raise ValueError("A mixture must share protocol, task, fps, and camera names/order")
            for episode in index.episodes:
                if episode.review.rollout_id in rollouts:
                    raise ValueError("A rollout cannot occur twice in a mixture or cross splits")
                rollouts.add(episode.review.rollout_id)
            self.indices.append(index)
            self.prepared.append(prepared)
            self.prepared_hashes.append(hashes)
        self.protocol = self.indices[0].protocol
        self.identity = fingerprint({"views": [index.view_id for index in self.indices]})
        self.rows = [
            (source, row) for source, index in enumerate(self.indices) for row in range(len(index.rows))
        ]
        self.assert_unchanged()

    @classmethod
    def load(cls, path: str | Path) -> "PreparedCollection":
        path = Path(path).resolve(strict=True)
        data = load_json(path)
        if (
            set(data) != {"schema_version", "sources"}
            or type(data["schema_version"]) is not int
            or data["schema_version"] != 1
        ):
            raise ValueError("Unsupported collection manifest")
        if not isinstance(data["sources"], list):
            raise ValueError("sources must be a list")
        selections = []
        for item in data["sources"]:
            if not isinstance(item, dict) or set(item) != {"dataset_root", "prepared_dir"}:
                raise ValueError("Each source needs dataset_root and prepared_dir")
            if not all(isinstance(value, str) and value for value in item.values()):
                raise ValueError("Source paths must be nonempty strings")
            selections.append((path.parent / item["dataset_root"], path.parent / item["prepared_dir"]))
        return cls(selections)

    @property
    def input_paths(self) -> list[Path]:
        return [*(index.source.root for index in self.indices), *self.prepared]

    def assert_unchanged(self) -> None:
        for index, prepared, hashes in zip(self.indices, self.prepared, self.prepared_hashes, strict=True):
            index.source.snapshot.assert_unchanged()
            if (file_hash(prepared / "audit.json"), file_hash(prepared / "frames.parquet")) != hashes:
                raise ValueError("Prepared input changed during processing")

    def identity_row(self, row: int) -> dict:
        source, local_row = self.rows[row]
        index = self.indices[source]
        ep, offset = index.rows[local_row]
        review = index.episodes[ep].review
        return {
            "dataset_snapshot_id": index.source.snapshot.snapshot_id,
            "rollout_id": review.rollout_id,
            "episode_index": review.episode_index,
            "frame_index": review.start_frame_inclusive + offset,
            "split": review.split,
        }

    def metadata(self) -> dict:
        return {
            "collection_id": self.identity,
            "protocol": self.protocol.to_dict(),
            "protocol_fingerprint": self.protocol.fingerprint(),
            "views": [index.view_id for index in self.indices],
            "task_instruction": self.indices[0].review.task_instruction,
            "nominal_fps": self.indices[0].source.fps,
            "dataset_types": [index.review.dataset_type for index in self.indices],
        }
