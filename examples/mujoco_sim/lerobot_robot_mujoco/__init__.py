"""Register simulation device choices without loading physics engines or hardware drivers."""

from .panda.config_panda import PandaMujocoConfig, ScriptedPandaTeleopConfig
from .reacher.config_reacher import ReacherConfig, ScriptedReacherTeleopConfig

__all__ = ["PandaMujocoConfig", "ReacherConfig", "ScriptedPandaTeleopConfig", "ScriptedReacherTeleopConfig"]
