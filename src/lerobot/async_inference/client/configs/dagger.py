# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Remote DAgger takeover and correction dataset settings."""

from dataclasses import dataclass, field
from pathlib import Path

import draccus

from lerobot.light import StatusIndicatorConfig

from ..interventions import InterventionConfig
from .deployment import RobotClientDeploymentConfig
from .intervention import decode_intervention_client
from .legacy_options import InterventionClientCompatibility


@dataclass(frozen=True)
class DaggerDatasetConfig:
    """Correction-only LeRobot dataset settings.

    ``repo_id=None`` disables recording while retaining the complete takeover
    state machine.  This is useful for hardware validation before collecting a
    real DAgger dataset.
    """

    repo_id: str | None = None
    root: str | Path | None = None
    fps: int = 30
    use_videos: bool = True
    resume: bool = False
    push_to_hub: bool = False
    private: bool | None = None
    image_writer_processes: int = 0
    image_writer_threads_per_camera: int = 4

    def __post_init__(self) -> None:
        if self.fps <= 0:
            raise ValueError("DAgger dataset fps must be positive")
        if self.image_writer_processes < 0:
            raise ValueError("image_writer_processes must be non-negative")
        if self.image_writer_threads_per_camera < 0:
            raise ValueError("image_writer_threads_per_camera must be non-negative")
        if self.resume and self.root is None:
            raise ValueError("resuming a DAgger dataset requires an explicit root")


@dataclass
class RobotClientDaggerConfig(RobotClientDeploymentConfig, InterventionClientCompatibility):
    """Remote RTC, intervention, operator-input, and dataset settings."""

    intervention: InterventionConfig | None = field(default=None, kw_only=True)

    dagger_input_device: str = field(
        default="keyboard",
        metadata={"help": "Operator input: prompt, keyboard, or pedal"},
    )
    dagger_advance_key: str = field(
        default="right",
        metadata={"help": "Advance READY -> AUTONOMOUS -> PAUSED -> CORRECTING -> save/reset"},
    )
    dagger_reset_key: str = field(
        default="left",
        metadata={"help": "Abort PAUSED/CORRECTING, discard unsaved data, and reset the task"},
    )
    dagger_stop_key: str = field(default="esc")
    dagger_pedal_device_path: str = field(default="/dev/input/by-id/usb-PCsensor_FootSwitch-event-kbd")
    dagger_pedal_advance: str = field(default="KEY_A")
    dagger_pedal_reset: str = field(default="KEY_B")

    status_indicator: StatusIndicatorConfig = field(default_factory=StatusIndicatorConfig)

    dagger_dataset_repo_id: str | None = field(
        default=None,
        metadata={
            "help": (
                "LeRobot repo id for correction-only DAgger recording. "
                "None disables recording for takeover dry-runs."
            )
        },
    )
    dagger_dataset_root: str | Path | None = field(default=None)
    dagger_dataset_fps: int = field(
        default=0,
        metadata={"help": "Correction recording FPS; 0 inherits the policy FPS"},
    )
    dagger_dataset_video: bool = field(default=True)
    dagger_dataset_resume: bool = field(default=False)
    dagger_dataset_push_to_hub: bool = field(default=False)
    dagger_dataset_private: bool | None = field(default=None)
    dagger_dataset_image_writer_processes: int = field(default=0)
    dagger_dataset_image_writer_threads_per_camera: int = field(default=4)
    dagger_num_episodes: int | None = field(
        default=0,
        metadata={
            "help": (
                "Number of correction episodes to save during this client run. "
                "0 or None collects without a limit; a positive target exits "
                "automatically after the final episode is saved."
            )
        },
    )
    dagger_save_partial_correction_on_stop: bool = field(
        default=False,
        metadata={"help": "Save an interrupted correction window during terminal shutdown"},
    )

    def __post_init__(self) -> None:
        if self.intervention is not None:
            self.intervention.configure_client(self)
        super().__post_init__()
        if self.dagger_input_device not in ("prompt", "keyboard", "pedal"):
            raise ValueError("dagger_input_device must be 'prompt', 'keyboard', or 'pedal'")
        if self.dagger_dataset_fps < 0:
            raise ValueError("dagger_dataset_fps must be non-negative")
        if self.dagger_num_episodes is not None and self.dagger_num_episodes < 0:
            raise ValueError("dagger_num_episodes must be non-negative or None")
        DaggerDatasetConfig(
            repo_id=self.dagger_dataset_repo_id,
            root=self.dagger_dataset_root,
            fps=self.dagger_dataset_fps or self.fps,
            use_videos=self.dagger_dataset_video,
            resume=self.dagger_dataset_resume,
            push_to_hub=self.dagger_dataset_push_to_hub,
            private=self.dagger_dataset_private,
            image_writer_processes=self.dagger_dataset_image_writer_processes,
            image_writer_threads_per_camera=self.dagger_dataset_image_writer_threads_per_camera,
        )

    def to_dict(self) -> dict:
        return draccus.encode(self)

    @classmethod
    def from_dict(cls, config_dict: dict):
        if isinstance(config_dict.get("robot"), dict):
            return draccus.decode(cls, config_dict)
        return super().from_dict(config_dict)


draccus.decode.register(RobotClientDaggerConfig, decode_intervention_client, include_subclasses=True)
