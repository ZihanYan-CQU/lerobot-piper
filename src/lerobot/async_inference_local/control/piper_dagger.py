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

"""Local Piper aliases and fault-stop behavior for the shared dual-CAN controller."""

import logging
import math
from dataclasses import dataclass

from lerobot.robots.intervention.piper.bridge import (
    PIPER_ACTION_KEYS,
    PIPER_CONTROL_IDS,
    PIPER_EXPERT_CONTROL_IDS,
    PIPER_FEEDBACK_IDS,
    PIPER_POSE_FEEDBACK_IDS,
    PiperCANBridge as PiperCANBridgeDagger,
    PiperHandoverAlignmentError,
    PiperHardwareError as PiperDaggerHardwareError,
)
from lerobot.robots.intervention.piper.config import PiperHardwareConfig
from lerobot.robots.intervention.piper.controller import PiperControlMode, PiperInterventionController

__all__ = [
    "PIPER_ACTION_KEYS",
    "PIPER_CONTROL_IDS",
    "PIPER_EXPERT_CONTROL_IDS",
    "PIPER_FEEDBACK_IDS",
    "PIPER_POSE_FEEDBACK_IDS",
    "PiperCANBridgeDagger",
    "PiperControlMode",
    "PiperDaggerController",
    "PiperDaggerHardwareConfig",
    "PiperDaggerHardwareError",
    "PiperHandoverAlignmentError",
]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PiperDaggerHardwareConfig(PiperHardwareConfig):
    """Reject nonfinite timing and tolerance values before connecting local CAN."""

    def __post_init__(self):
        """Validate the shared hardware settings and the local timing contract."""
        super().__post_init__()
        for name in (
            "bridge_receive_timeout_s",
            "feedback_timeout_s",
            "master_enable_timeout_s",
            "handover_alignment_timeout_s",
            "handover_joint_tolerance",
            "handover_gripper_tolerance",
            "handover_gripper_settle_s",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")


class PiperDaggerController(PiperInterventionController):
    """Use the joint controller with the local master's latched stop on failed initialization."""

    def _close_failed_initialization(self):
        try:
            self.emergency_close()
        except Exception:
            logger.exception("Failed to release a partially initialized Piper master")

    def _action_values(self, action):
        values = super()._action_values(action)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Piper action must contain finite positions")
        return values

    def read_expert_action(self):
        """Validate the physical master's sample before publishing it to the recorder."""
        return self._action_dict(self._action_values(super().read_expert_action()))

    def emergency_close(self) -> None:
        """Close the bridge and latch the master stop without any homing or mode reset."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            errors = []
            for action in (
                self.bridge.disable,
                self.bridge.close,
                lambda: self.master_bus.piper.electronic_emergency_stop(),
                lambda: self.master_bus.piper.disconnect(),
            ):
                try:
                    action()
                except Exception as exc:
                    errors.append(exc)
            self._mode = PiperControlMode.CLOSED
            if errors:
                raise ExceptionGroup("Piper master fault cleanup failed", errors)
