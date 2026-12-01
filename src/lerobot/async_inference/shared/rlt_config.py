"""Opt-in RLT deployment settings, independent of ordinary RTC chunk refill settings."""

import math
from dataclasses import dataclass

from lerobot.rl.rlt.deployment_config import RLTRolloutConfig, validate_window
from lerobot.rl.rlt.online import RLTOnlineConfig as RLTOnlineConfig


@dataclass
class RLTServerConfig(RLTRolloutConfig):
    enabled: bool = False


@dataclass
class RLTClientConfig:
    enabled: bool = False
    execution_horizon: int = 10
    prefix_steps: int = 3
    reward_provider: str | None = None
    budget_margin_s: float = 0.005

    def __post_init__(self):
        validate_window(self.execution_horizon, self.prefix_steps)
        if not math.isfinite(self.budget_margin_s) or self.budget_margin_s < 0:
            raise ValueError("RLT budget_margin_s must be finite and nonnegative")
        if self.enabled and not self.reward_provider:
            raise ValueError("RLT needs reward_provider='manual' or 'module:function' returning RewardSignal")
