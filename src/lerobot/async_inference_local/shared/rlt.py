"""Settings for one local RLT planner, robot and optional learner."""

import math
from dataclasses import dataclass, field
from typing import ClassVar

from lerobot.rl.rlt.deployment_config import RLTRolloutConfig

from .configs import InferenceConfig, LocalRobotConfig


@dataclass
class RLTInferenceConfig(InferenceConfig):
    """Load Stage 1 weights with their native precision and processor contract."""

    precision_profile: str = "checkpoint"
    image_mode: str = "lerobot_float32"
    compile_model: bool = False


@dataclass
class RLTConfig(RLTRolloutConfig):
    """Configure a fixed-window rollout, reward source and optional online updates."""

    enabled: ClassVar[bool] = True
    reward_provider: str = "manual"
    budget_margin_s: float = 0.005


@dataclass(kw_only=True)
class LocalRLTConfig(LocalRobotConfig):
    """Combine a local robot with one RLT planner and learner."""

    inference: RLTInferenceConfig = field(default_factory=RLTInferenceConfig)
    rlt: RLTConfig = field(default_factory=RLTConfig)
    continuous_observation: bool = False

    def __post_init__(self):
        """Validate the committed prefix duration and identified Stage 1 inputs."""
        super().__post_init__()
        if (
            not math.isfinite(self.rlt.budget_margin_s)
            or not 0 <= self.rlt.budget_margin_s < self.rlt.prefix_steps / self.fps
        ):
            raise ValueError("RLT timing margin must fit inside its committed prefix")
        if self.inference.precision_profile != "checkpoint" or self.inference.tokenizer_path:
            raise ValueError("RLT uses the identified Stage 1 precision and bundled tokenizer")
