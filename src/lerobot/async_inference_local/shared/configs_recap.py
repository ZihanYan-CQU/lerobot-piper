"""Explicit RECAP defaults; ordinary local deployment configuration is unchanged."""

from dataclasses import dataclass, field

from .configs import InferenceConfig, LocalDeploymentConfig


@dataclass
class RecapInferenceConfig(InferenceConfig):
    """Retain RECAP defaults even when the CLI overrides a single nested field."""

    precision_profile: str = "checkpoint"
    compile_model: bool = False
    image_mode: str = "lerobot_float32"


@dataclass(kw_only=True)
class LocalRecapConfig(LocalDeploymentConfig):
    """Opt-in local RECAP configuration with matched image and tokenizer semantics."""

    inference: RecapInferenceConfig = field(default_factory=RecapInferenceConfig)

    def __post_init__(self):
        """Reject deployment modes absent from the locked RECAP training protocol."""
        super().__post_init__()
        if self.rtc.mode != "guided":
            raise ValueError("RECAP v1 requires guided RTC; trained RTC is outside this protocol")
        if self.inference.image_mode != "lerobot_float32" or self.inference.tokenizer_path is not None:
            raise ValueError("RECAP requires lerobot_float32 and the bundled tokenizer")
