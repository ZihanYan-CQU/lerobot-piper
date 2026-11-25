from typing import TYPE_CHECKING

from .config_piper_leader import PIPERLeaderConfig

if TYPE_CHECKING:
    from .piper_leader_PyAgxArm import PIPERLeader

__all__ = ["PIPERLeader", "PIPERLeaderConfig"]


def __getattr__(name: str) -> type:
    if name == "PIPERLeader":
        from .piper_leader_PyAgxArm import PIPERLeader

        return PIPERLeader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
