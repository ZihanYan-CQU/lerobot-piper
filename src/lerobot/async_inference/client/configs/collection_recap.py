# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Remote RECAP rollout collection and result labeling settings."""

from dataclasses import dataclass
from pathlib import Path

from .dagger import DaggerDatasetConfig, RobotClientDaggerConfig


@dataclass(frozen=True)
class RecapDatasetConfig(DaggerDatasetConfig):
    def __post_init__(self):
        super().__post_init__()
        if not self.repo_id or self.root is None:
            raise ValueError("RECAP requires both dataset repo_id and an explicit local root")
        if self.image_writer_processes:
            raise ValueError("RECAP uses image writer threads; use threads in the live robot process")


@dataclass
class RobotClientRecapConfig(RobotClientDaggerConfig):
    recap_dataset_repo_id: str | None = None
    recap_dataset_root: str | Path | None = None
    recap_dataset_fps: int = 0
    recap_dataset_video: bool = True
    recap_dataset_resume: bool = False
    recap_dataset_push_to_hub: bool = False
    recap_dataset_private: bool | None = None
    recap_image_writer_threads_per_camera: int = 4
    recap_num_episodes: int = 0
    recap_success_key: str = "s"
    recap_failure_key: str = "f"

    def __post_init__(self):
        super().__post_init__()
        if self.dagger_dataset_repo_id or self.dagger_dataset_root or self.dagger_num_episodes:
            raise ValueError("Use recap_dataset_* / recap_num_episodes for the RECAP entry point")
        if not self.recap_dataset_repo_id or self.recap_dataset_root is None:
            raise ValueError("RECAP requires recap_dataset_repo_id and recap_dataset_root")
        if self.recap_dataset_fps < 0 or self.recap_num_episodes < 0:
            raise ValueError("RECAP fps and episode target must be non-negative")
        if self.recap_image_writer_threads_per_camera < 0:
            raise ValueError("RECAP image writer thread count must be non-negative")
        if self.dagger_input_device == "pedal":
            raise ValueError("RECAP currently requires keyboard or prompt for explicit task outcome labels")
        keys = (
            self.dagger_advance_key,
            self.dagger_reset_key,
            self.dagger_stop_key,
            self.recap_success_key,
            self.recap_failure_key,
        )
        if any(not key for key in keys) or len(set(keys)) != len(keys):
            raise ValueError("RECAP operator keys must be nonempty and distinct")
