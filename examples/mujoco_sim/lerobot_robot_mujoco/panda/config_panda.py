"""LeRobot device configuration for the Menagerie Franka Emika Panda."""

import math
from dataclasses import dataclass
from pathlib import Path

from lerobot.robots import RobotConfig
from lerobot.teleoperators import TeleoperatorConfig

from ..assets import MenagerieModel

PANDA_MODEL = MenagerieModel("panda", "franka_emika_panda", "panda.xml", "scene.xml")
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
ACTION_KEYS = (*(f"{name}.pos" for name in ARM_JOINTS), "gripper.pos")
MAX_GRIPPER_WIDTH = 0.08  # Total separation of the two fingers in metres.


def default_panda_model_path() -> Path:
    return PANDA_MODEL.default_path()


def _validate_keys(keys: tuple[str, ...]) -> None:
    if (
        not isinstance(keys, (tuple, list))
        or len(keys) != len(ACTION_KEYS)
        or not all(isinstance(k, str) and k.strip() for k in keys)
    ):
        raise ValueError("Panda requires eight nonempty feature names, in joint and finger-width order")
    if len(set(keys)) != len(keys):
        raise ValueError("Panda feature names must be distinct within each set of keys")


@RobotConfig.register_subclass("mujoco_panda")
@dataclass
class PandaMujocoConfig(RobotConfig):
    model_path: Path | None = None
    control_hz: int = 60
    viewer: bool = False
    # Seven arm joints in radians followed by the total finger opening in metres.
    action_keys: tuple[str, ...] = ACTION_KEYS
    observation_keys: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_keys(self.action_keys)
        if self.observation_keys is not None:
            _validate_keys(self.observation_keys)
        if self.control_hz <= 0:
            raise ValueError("control_hz must be positive")

    def validate_reset_gripper_open_position(self, position: float) -> None:
        if not math.isfinite(position) or not 0 <= position <= MAX_GRIPPER_WIDTH:
            raise ValueError("Panda reset_gripper_open_position must be between 0 and 0.08 metres")


@TeleoperatorConfig.register_subclass("scripted_panda")
@dataclass
class ScriptedPandaTeleopConfig(TeleoperatorConfig):
    # Absolute targets in robot order: seven radians, then full finger opening in metres.
    target: tuple[float, ...] = (-0.12, 0.12, -0.10, -1.67, 0.11, 1.48, -0.68, 0.046)
    action_keys: tuple[str, ...] = ACTION_KEYS

    def __post_init__(self) -> None:
        _validate_keys(self.action_keys)
        if len(self.target) != len(ACTION_KEYS) or not all(math.isfinite(v) for v in self.target):
            raise ValueError("scripted_panda requires seven finite joint angles and one finite opening")
