"""Register configuration only; importing the plugin never connects CAN or opens a viewer."""

from .config import PiperMujocoConfig, PiperMujocoEnvConfig
from .config_panda import PandaMujocoConfig, ScriptedPandaTeleopConfig
from .config_reacher import ReacherConfig, ScriptedReacherTeleopConfig

__all__ = [
    "PandaMujocoConfig",
    "PiperMujoco",
    "PiperMujocoConfig",
    "PiperMujocoEnvConfig",
    "ReacherConfig",
    "ScriptedPandaTeleopConfig",
    "ScriptedReacherTeleopConfig",
]


def __getattr__(name: str):
    if name == "PiperMujoco":
        from .robot import PiperMujoco

        return PiperMujoco
    raise AttributeError(name)
