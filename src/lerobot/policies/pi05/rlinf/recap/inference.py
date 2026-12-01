# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Explicit adapters for existing inference engines; no policy registration."""

import torch
from torch import nn

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.utils.constants import OBS_STATE


class RecapInferencePolicy(nn.Module):
    """Expose the existing RTC interface while always using positive conditioning."""

    def __init__(self, policy):
        super().__init__()
        self.recap = policy
        self.rtc_processor = policy.base_policy.rtc_processor

    @property
    def config(self):
        return self.recap.base_policy.config

    @property
    def model(self):
        return self.recap.base_policy.model

    @staticmethod
    def supports_rtc():
        return True

    def init_rtc_processor(self):
        self.recap.base_policy.init_rtc_processor()
        self.rtc_processor = self.recap.base_policy.rtc_processor

    def reset(self):
        self.recap.reset()

    @torch.no_grad()
    def predict_action_chunk(self, batch, **kwargs):
        self.recap.base_policy.rtc_processor = self.rtc_processor
        self.model.rtc_processor = self.rtc_processor
        return self.recap.predict_action_chunk(batch, **kwargs)


class RecapObservationAdapter:
    """Existing engines supply batched tensors; the RECAP processor takes rows."""

    def __init__(self, processor, rename_map=None):
        self.processor = processor
        self.rename_map = dict(rename_map or {})
        self.steps = processor.numeric_preprocessor.steps

    def __call__(self, batch):
        renamed = {self.rename_map.get(key, key): value for key, value in batch.items()}
        if len(renamed) != len(batch):
            raise ValueError("Duplicate observation names after RECAP camera renaming")
        state = renamed[OBS_STATE]
        if not isinstance(state, torch.Tensor) or state.ndim != 2:
            raise ValueError("Inference requires batched state [B,D]")
        tasks = renamed.get("task")
        if isinstance(tasks, str):
            tasks = [tasks] * len(state)
        if not isinstance(tasks, list) or len(tasks) != len(state):
            raise ValueError("Inference requires one task per observation")
        observations = []
        for i, task in enumerate(tasks):
            obs = {key: renamed[key][i] for key in self.processor.observation_keys if key in renamed}
            obs["task"] = task
            observations.append(obs)
        return self.processor.prepare_observations(observations)

    def reset(self):
        self.processor.reset()


def validate_feature_order(actual, expected, label):
    if actual is None or [k.removesuffix(".pos") for k in actual] != [
        k.removesuffix(".pos") for k in expected
    ]:
        raise ValueError(f"Robot {label} order differs from the RECAP checkpoint")


def raw_camera_features(shapes, policy_config, rename_map):
    """Check the complete robot camera schema against the sealed policy before rollout."""
    features = {}
    for key, shape in shapes.items():
        if len(shape) != 3 or shape[2] != 3 or min(shape[:2]) < 1:
            raise ValueError("RECAP requires HWC RGB cameras")
        height, width, channels = shape
        features[key] = PolicyFeature(FeatureType.VISUAL, (channels, height, width))
    mapped = [rename_map.get(key, key) for key in features]
    expected = policy_config.pi05.image_features.keys() - policy_config.empty_camera_keys
    if len(set(mapped)) != len(mapped) or set(mapped) != expected:
        raise ValueError("Robot cameras/rename_map differ from the RECAP checkpoint")
    return features
