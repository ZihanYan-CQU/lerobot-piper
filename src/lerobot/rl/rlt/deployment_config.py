"""Opt-in RLT deployment settings, independent of ordinary RTC chunk refill settings."""

from dataclasses import dataclass, field

from lerobot.rl.rlt.online import RLTOnlineConfig


def validate_window(window, prefix):
    if type(window) is not int or window < 2 or type(prefix) is not int or not 0 < prefix < window:
        raise ValueError("RLT requires 0 < prefix_steps < execution_horizon (default 3 < 10)")


@dataclass
class RLTRolloutConfig:
    enabled: bool = False
    execution_horizon: int = 10
    prefix_steps: int = 3
    actor_checkpoint: str | None = None
    warmstart_stage2_actor: bool = False
    actor_version: int = 0
    replay_dir: str = "outputs/rlt_rtc"
    replay_capacity: int = 100_000
    io_contract: str = "rlinf_env"
    online: RLTOnlineConfig = field(default_factory=RLTOnlineConfig)

    def __post_init__(self):
        validate_window(self.execution_horizon, self.prefix_steps)
        if self.io_contract not in {"rlinf_env", "vla_normalized"}:
            raise ValueError("RLT io_contract must be 'rlinf_env' or 'vla_normalized'")
        if type(self.actor_version) is not int or self.actor_version < 0:
            raise ValueError("RLT actor_version must be a nonnegative integer")
        if type(self.replay_capacity) is not int or self.replay_capacity < 1 or not self.replay_dir:
            raise ValueError("RLT requires a replay directory and positive ring capacity")
        if self.online.enabled and self.actor_checkpoint and self.online.resume_checkpoint:
            raise ValueError("Online resume restores the actor; do not also set actor_checkpoint")
