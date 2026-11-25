from typing import TYPE_CHECKING

from .config_piper_follower import PIPERFollowerConfig

if TYPE_CHECKING:
    from .piper_follower_PyAgxArm import PIPERFollower

__all__ = ["PIPERFollower", "PIPERFollowerConfig"]


def __getattr__(name: str) -> type:
    if name == "PIPERFollower":
        from .piper_follower_PyAgxArm import PIPERFollower

        return PIPERFollower
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
