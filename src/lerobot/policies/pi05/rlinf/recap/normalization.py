# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Explicit numeric contract, shared by RECAP training and deployment."""

import torch

from lerobot.configs import FeatureType, NormalizationMode
from lerobot.processor import NormalizerProcessorStep, UnnormalizerProcessorStep
from lerobot.utils.constants import ACTION, OBS_STATE


class _OpenPIQuantiles:
    """Same quantile arithmetic for training, action inversion and RTC prefixes."""

    def _apply_transform(
        self, tensor: torch.Tensor, key: str, feature_type: FeatureType, *, inverse: bool = False
    ) -> torch.Tensor:
        if self.norm_map.get(feature_type, NormalizationMode.IDENTITY) != NormalizationMode.QUANTILES:
            return super()._apply_transform(tensor, key, feature_type, inverse=inverse)
        stats = self._tensor_stats.get(key, {})
        if "q01" not in stats or "q99" not in stats:
            raise ValueError(f"RECAP quantile normalization requires q01 and q99 for {key}")
        q01 = stats["q01"].to(device=tensor.device, dtype=tensor.dtype)
        q99 = stats["q99"].to(device=tensor.device, dtype=tensor.dtype)
        if inverse and q01.shape[-1] < tensor.shape[-1]:
            dimension = q01.shape[-1]
            restored = (tensor[..., :dimension] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01
            return torch.cat([restored, tensor[..., dimension:]], dim=-1)
        q01, q99 = q01[..., : tensor.shape[-1]], q99[..., : tensor.shape[-1]]
        if inverse:
            return (tensor + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01
        return (tensor - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0


# Deliberately not registered: ordinary processors retain their implementations.
class OpenPIQuantileNormalizer(_OpenPIQuantiles, NormalizerProcessorStep):
    pass


class OpenPIQuantileUnnormalizer(_OpenPIQuantiles, UnnormalizerProcessorStep):
    pass


def validate_normalization(data: dict, config) -> dict:
    """Require quantiles AND their feature order/action meaning, never infer them."""
    expected = {
        "schema_version",
        "use_relative_actions",
        "relative_exclude_joints",
        "action_feature_names",
        "state_feature_names",
        "stats",
    }
    if set(data) != expected or type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("Unsupported RECAP normalization contract")
    cfg = config.pi05
    if (
        type(data["use_relative_actions"]) is not bool
        or data["use_relative_actions"] != cfg.use_relative_actions
    ):
        raise ValueError("Normalization absolute/relative action semantics differ from the policy")
    if data["relative_exclude_joints"] != cfg.relative_exclude_joints:
        raise ValueError("Normalization relative_exclude_joints differs from the policy")
    for key, size in (
        ("state_feature_names", cfg.robot_state_feature.shape[0]),
        ("action_feature_names", cfg.action_feature.shape[0]),
    ):
        names = data[key]
        if (
            not isinstance(names, list)
            or len(names) != size
            or not all(isinstance(name, str) and name.strip() for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError(f"Explicit ordered {key} must match the policy dimension")
    if data["action_feature_names"] != cfg.action_feature_names:
        raise ValueError("Normalization action_feature_names differs from the policy order")
    if cfg.use_relative_actions and data["state_feature_names"] != data["action_feature_names"]:
        raise ValueError("Relative actions require matching state/action feature order")
    stats = data["stats"]
    if not isinstance(stats, dict) or set(stats) != {OBS_STATE, ACTION}:
        raise ValueError("Normalization requires explicit state and action quantiles")
    for key, size in ((OBS_STATE, cfg.robot_state_feature.shape[0]), (ACTION, cfg.action_feature.shape[0])):
        if not isinstance(stats[key], dict) or set(stats[key]) != {"q01", "q99"}:
            raise ValueError(f"Expected q01 and q99 statistics for {key}")
        bounds = []
        for quantile in ("q01", "q99"):
            values = stats[key][quantile]
            if not isinstance(values, list) or any(type(v) not in (int, float) for v in values):
                raise ValueError(f"Invalid numeric quantiles: {key}")
            value = torch.tensor(values, dtype=torch.float32)
            if value.shape != (size,) or not torch.isfinite(value).all():
                raise ValueError(f"Quantiles must be finite vectors of length {size}: {key}")
            bounds.append(value)
        if (bounds[0] > bounds[1]).any():
            raise ValueError(f"q01 exceeds q99: {key}")
    return data
