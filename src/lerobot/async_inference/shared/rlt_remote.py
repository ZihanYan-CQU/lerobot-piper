"""Explicit RLT deployment protocol; ordinary deployment RTC remains unchanged."""

from dataclasses import dataclass

from lerobot.rl.rlt import types as windows

from .helpers import RemotePolicyConfig

__all__ = [
    "RLT_PROTOCOL_VERSION",
    "RLTFailure",
    "RLTFinished",
    "RLTPlan",
    "RLTReceipt",
    "RLTRequest",
    "RLTSetup",
    "RLTStepReceipt",
]

RLT_PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class RLTSetup:
    session: str
    policy: RemotePolicyConfig
    action_names: tuple[str, ...]
    fps: float
    execution_horizon: int = 10
    prefix_steps: int = 3
    version: int = RLT_PROTOCOL_VERSION
    client_image_resize: bool = True
    image_transport_mode: str = "lerobot_float32"


@dataclass(frozen=True)
class RLTFailure:
    message: str


# Keep the protocol-v1 pickle names stable for deployed peers.
@dataclass(frozen=True)
class RLTStepReceipt(windows.RLTStepReceipt):
    """Wire representation of a dispatched interval."""


@dataclass(frozen=True)
class RLTReceipt(windows.RLTReceipt):
    """Wire representation of a completed window."""


@dataclass(frozen=True)
class RLTPlan(windows.RLTPlan):
    """Wire representation of a planned window."""


@dataclass(frozen=True)
class RLTFinished(windows.RLTFinished):
    """Wire representation of a final acknowledgement."""


@dataclass(frozen=True)
class RLTRequest(windows.RLTRequest):
    """Retain protocol-v1 reply types even when submitted directly to the planner."""

    plan_type = RLTPlan
    finished_type = RLTFinished
