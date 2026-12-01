"""Policy-window plans and executed-step receipts for RLT rollouts."""

from dataclasses import dataclass
from typing import ClassVar

import torch


@dataclass(frozen=True)
class RLTStepReceipt:
    """One policy interval, after interpolation, using the controller's actual command."""

    action: torch.Tensor
    reward: float
    terminated: bool = False
    truncated: bool = False
    intervention: bool = False


@dataclass(frozen=True)
class RLTReceipt:
    window: int
    start_step: int
    policy_version: int
    steps: tuple[RLTStepReceipt, ...]


@dataclass(frozen=True)
class RLTPlan:
    session: str
    generation: int
    window: int
    start_step: int
    actions: torch.Tensor
    execution_horizon: int
    prefix_steps: int
    policy_version: int
    replay_spec: dict


@dataclass(frozen=True)
class RLTFinished:
    session: str
    generation: int
    window: int
    replay_windows: int


@dataclass(frozen=True)
class RLTRequest:
    """A window request and the reply types accepted by its caller."""

    plan_type: ClassVar[type[RLTPlan]] = RLTPlan
    finished_type: ClassVar[type[RLTFinished]] = RLTFinished

    session: str
    generation: int
    window: int
    start_step: int
    observation: dict
    committed_prefix: torch.Tensor | None = None
    previous: RLTReceipt | None = None
    final: bool = False
    dry_run: bool = False
