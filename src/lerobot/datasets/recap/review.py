# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Explicit review of task boundaries; never infer success or home completion."""

import math
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from lerobot.rl.recap.configs import RecapProtocolConfig

from .snapshot import fingerprint, load_json


def _exact_fields(data: dict, cls: type) -> None:
    expected = {item.name for item in fields(cls)}
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError(f"{cls.__name__} fields must exactly match the review schema")


@dataclass(frozen=True)
class EpisodeReview:
    rollout_id: str
    episode_index: int
    start_frame_inclusive: int
    end_frame_inclusive: int
    outcome: str
    home_completed: bool
    home_completion_frame: int | None
    split: str
    reviewed: bool
    review_notes: str

    def __post_init__(self):
        for name in ("episode_index", "start_frame_inclusive", "end_frame_inclusive"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be an explicit nonnegative integer")
        if self.end_frame_inclusive < self.start_frame_inclusive:
            raise ValueError("Review end precedes start")
        if not isinstance(self.rollout_id, str) or not self.rollout_id:
            raise ValueError("Missing rollout_id")
        if self.outcome not in ("success", "failure"):
            raise ValueError("Each reviewed episode needs success/failure")
        if self.reviewed is not True or type(self.home_completed) is not bool:
            raise ValueError("Explicit episode review and home completion decision are required")
        if self.home_completed:
            if type(self.home_completion_frame) is not int or self.home_completion_frame < 0:
                raise ValueError("Completed home needs its recorded frame index")
        elif self.home_completion_frame is not None:
            raise ValueError("Incomplete home must not have a completion frame")
        if self.split not in ("train", "validation", "test"):
            raise ValueError("split must be train, validation, or test")
        if not isinstance(self.review_notes, str):
            raise ValueError("review_notes must be text")


@dataclass(frozen=True)
class DatasetReview:
    schema_version: int
    status: str
    protocol_id: str
    protocol_fingerprint: str
    dataset_snapshot_id: str
    source_sampling_acknowledged: bool
    task_instruction: str
    nominal_fps: float
    manual_home: str
    return_scale: float | None
    raw_return_min: float | None
    raw_return_max: float
    episodes: tuple[EpisodeReview, ...]
    dataset_type: str

    @classmethod
    def from_dict(cls, data: dict, protocol: RecapProtocolConfig) -> "DatasetReview":
        _exact_fields(data, cls)
        if type(data["schema_version"]) is not int or data["schema_version"] != 1:
            raise ValueError("Unsupported review schema")
        if data["status"] != "reviewed":
            raise ValueError("A template is not an approved review: set status=reviewed after inspection")
        if (
            data["protocol_id"] != protocol.protocol_id
            or data["protocol_fingerprint"] != protocol.fingerprint()
        ):
            raise ValueError("Review protocol fingerprint does not match the selected recipe")
        snapshot_id = data["dataset_snapshot_id"]
        if not isinstance(snapshot_id, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", snapshot_id):
            raise ValueError("Review requires the inspected dataset_snapshot_id")
        if data["source_sampling_acknowledged"] is not True:
            raise ValueError("Acknowledge the source observation/command sampling semantics explicitly")
        if not isinstance(data["task_instruction"], str) or not data["task_instruction"].strip():
            raise ValueError("Review requires one explicit task_instruction")
        fps = data["nominal_fps"]
        if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
            raise ValueError("nominal_fps must be finite and positive")
        if data["manual_home"] != protocol.data.manual_home:
            raise ValueError("Review manual_home differs from the protocol")
        if data["dataset_type"] != "rollout":
            raise ValueError(
                "This adapter supports schema-2 rollout only; SFT needs a separate audited adapter"
            )
        if data["return_scale"] is not None or data["raw_return_min"] is not None:
            raise ValueError("Return statistics belong to the subsequent return stage; leave them null")
        if type(data["raw_return_max"]) not in (int, float) or data["raw_return_max"] != 0:
            raise ValueError("raw_return_max must remain zero")
        if not isinstance(data["episodes"], list) or not data["episodes"]:
            raise ValueError("Review requires at least one complete episode selection")
        episodes = []
        for item in data["episodes"]:
            _exact_fields(item, EpisodeReview)
            episode = EpisodeReview(**item)
            if protocol.data.manual_home == "part_of_task":
                if episode.outcome == "success" and not episode.home_completed:
                    raise ValueError("Success requires completed home in this task")
                if episode.home_completed and episode.home_completion_frame != episode.end_frame_inclusive:
                    raise ValueError("Keep the task through home completion, then exclude the waiting tail")
            elif episode.home_completed and episode.home_completion_frame <= episode.end_frame_inclusive:
                raise ValueError("exclude_reset requires the reviewed task to end before home completion")
            episodes.append(episode)
        if len({item.episode_index for item in episodes}) != len(episodes):
            raise ValueError("Duplicate episode selection/split")
        if len({item.rollout_id for item in episodes}) != len(episodes):
            raise ValueError("Duplicate rollout_id")
        return cls(**{**data, "nominal_fps": float(fps), "raw_return_max": 0.0, "episodes": tuple(episodes)})

    @classmethod
    def load(cls, path: str | Path, protocol: RecapProtocolConfig) -> "DatasetReview":
        return cls.from_dict(load_json(Path(path)), protocol)

    def fingerprint(self) -> str:
        return fingerprint(asdict(self))
