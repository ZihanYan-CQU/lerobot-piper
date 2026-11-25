# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Explicit RECAP composition config; never registered as an ordinary PI05 config."""

from dataclasses import dataclass, field

from lerobot.configs import NormalizationMode
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.rl.recap.configs import RecapProtocolConfig
from lerobot.utils.constants import OBS_IMAGES

OPENPI_NUMERICS = "rlinf_openpi_v1"
LEGACY_NUMERICS = "local_pi05_v1"


@dataclass(frozen=True)
class RecapPolicyConfig:
    pi05: PI05Config
    protocol: RecapProtocolConfig = field(default_factory=RecapProtocolConfig)
    numerics_profile: str = OPENPI_NUMERICS

    def __post_init__(self) -> None:
        if self.numerics_profile not in (OPENPI_NUMERICS, LEGACY_NUMERICS):
            raise ValueError("Unknown RECAP numerics_profile")
        if type(self.pi05) is not PI05Config or type(self.protocol) is not RecapProtocolConfig:
            raise ValueError("RECAP requires explicit PI05Config and RecapProtocolConfig objects")
        if self.pi05.backend != "rlinf" or self.pi05.use_rlt:
            raise ValueError("RECAP v1 requires backend='rlinf' and use_rlt=False")
        if self.pi05.rtc_training_max_delay:
            raise ValueError("RECAP v1 does not define RTC prefix training; rtc_training_max_delay must be 0")
        if self.pi05.use_visual_memory or self.pi05.use_proprioceptive_memory:
            raise ValueError("RECAP v1 requires current-frame observations")
        if self.pi05.normalization_mapping != {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.QUANTILES,
            "ACTION": NormalizationMode.QUANTILES,
        }:
            raise ValueError("RECAP PI05 requires identity images and quantile-normalized state/actions")
        if type(self.pi05.tokenizer_max_length) is not int or self.pi05.tokenizer_max_length <= 0:
            raise ValueError("tokenizer_max_length must be a positive integer")
        if type(self.pi05.empty_cameras) is not int or self.pi05.empty_cameras < 0:
            raise ValueError("empty_cameras must be a nonnegative integer")
        if (
            type(self.pi05.n_action_steps) is not int
            or not 0 < self.pi05.n_action_steps <= self.pi05.chunk_size
        ):
            raise ValueError("n_action_steps must be a positive integer within chunk_size")
        if (
            not (self.pi05.image_features.keys() - self.empty_camera_keys)
            or self.pi05.robot_state_feature is None
        ):
            raise ValueError("RECAP policy requires explicit image and state features")
        if self.pi05.action_feature is None:
            raise ValueError("RECAP policy requires an explicit action feature")
        if (
            len(self.pi05.robot_state_feature.shape) != 1
            or not 0 < self.pi05.robot_state_feature.shape[0] <= self.pi05.max_state_dim
            or len(self.pi05.action_feature.shape) != 1
            or not 0 < self.pi05.action_feature.shape[0] <= self.pi05.max_action_dim
        ):
            raise ValueError("RECAP state/action feature dimensions exceed the PI05 contract")

    @property
    def empty_camera_keys(self) -> frozenset[str]:
        """Only explicitly declared placeholders may be absent from observations."""
        return frozenset(f"{OBS_IMAGES}.empty_camera_{i}" for i in range(self.pi05.empty_cameras))
