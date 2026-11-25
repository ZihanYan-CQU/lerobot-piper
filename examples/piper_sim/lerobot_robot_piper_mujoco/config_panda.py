"""Compatibility imports for saved Panda configurations."""

from lerobot_robot_mujoco.panda.config_panda import (
    ACTION_KEYS,
    ARM_JOINTS,
    MAX_GRIPPER_WIDTH,
    PandaMujocoConfig,
    ScriptedPandaTeleopConfig,
    default_panda_model_path,
)

__all__ = [
    "ACTION_KEYS",
    "ARM_JOINTS",
    "MAX_GRIPPER_WIDTH",
    "PandaMujocoConfig",
    "ScriptedPandaTeleopConfig",
    "default_panda_model_path",
]
