"""Register the remote simulation devices without importing a physics engine."""

from dataclasses import dataclass

from lerobot.robots import RobotConfig
from lerobot.teleoperators import TeleoperatorConfig

JOINT_KEYS = ("shoulder.pos", "elbow.pos")


@RobotConfig.register_subclass("mujoco_reacher")
@dataclass
class ReacherConfig(RobotConfig):
    pass


@TeleoperatorConfig.register_subclass("scripted_reacher")
@dataclass
class ScriptedReacherTeleopConfig(TeleoperatorConfig):
    target: tuple[float, float] = (-0.12, 0.10)
