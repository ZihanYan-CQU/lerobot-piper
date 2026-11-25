# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Guidance prompt placement follows RLinf (Apache-2.0; see ../LICENSE), commit
# cce237cbe8ae6f2887766056998369e1694bbbfd, datasets/recap/cfg_model.py.

"""Paired guidance prompts and explicitly versioned RECAP numeric preprocessing."""

from copy import deepcopy

import torch

from lerobot.configs import NormalizationMode
from lerobot.lerobot_types import TransitionKey
from lerobot.policies.common.vla_utils import resize_with_pad_torch
from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    RelativeActionsProcessorStep,
    make_default_policy_processor_steps,
    make_policy_processor_pipelines,
)
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE
from lerobot.utils.import_utils import _transformers_available, require_package

from .configuration import OPENPI_NUMERICS, RecapPolicyConfig
from .normalization import OpenPIQuantileNormalizer, OpenPIQuantileUnnormalizer
from .policy import POSITIVE_MASK, POSITIVE_TOKENS

if _transformers_available:
    from transformers import AutoTokenizer


class RecapPolicyProcessor:
    """Own numeric pipelines; no shared processor registration or tokenizer mutation.

    Input is a list of reviewed samples. Call prepare_observations for inference,
    then postprocess the corresponding output before preparing another observation
    (the ordinary relative-action processor caches the current raw state).
    """

    def __init__(self, config: RecapPolicyConfig, tokenizer, dataset_stats: dict):
        self.config = deepcopy(config)
        self.config.__post_init__()
        cfg = self.config.pi05
        # Saved PI05 configs include placeholder features; fresh configs may not
        # contain them until model construction. Both must use the same real inputs.
        self.observation_keys = tuple(
            key for key in cfg.input_features if key not in self.config.empty_camera_keys
        )
        self.tokenizer = tokenizer
        # Plain numeric data is retained for the independent checkpoint format.
        self.dataset_stats = deepcopy(dataset_stats)
        if type(tokenizer.pad_token_id) is not int:
            raise ValueError("The PI05 tokenizer must define a padding token")
        for key in (OBS_STATE, ACTION):
            feature = ({**cfg.input_features, **cfg.output_features})[key]
            if cfg.normalization_mapping[feature.type] != NormalizationMode.IDENTITY and (
                not dataset_stats or key not in dataset_stats or not dataset_stats[key]
            ):
                raise ValueError(f"Explicit normalization statistics are required for {key}")
        steps = make_default_policy_processor_steps(cfg, deepcopy(dataset_stats))
        if self.config.numerics_profile == OPENPI_NUMERICS:
            steps.normalize = OpenPIQuantileNormalizer(
                features={**cfg.input_features, **cfg.output_features},
                norm_map=cfg.normalization_mapping,
                stats=deepcopy(dataset_stats),
            )
            steps.unnormalize = OpenPIQuantileUnnormalizer(
                features=cfg.output_features,
                norm_map=cfg.normalization_mapping,
                stats=deepcopy(dataset_stats),
            )
        relative = RelativeActionsProcessorStep(
            enabled=cfg.use_relative_actions,
            exclude_joints=cfg.relative_exclude_joints,
            action_names=cfg.action_feature_names,
        )
        self.relative = relative
        self.numeric_preprocessor, self.postprocess = make_policy_processor_pipelines(
            input_steps=[
                steps.rename_observations,
                steps.add_batch_dim,
                relative,
                steps.normalize,
                steps.to_device,
            ],
            output_steps=[
                steps.unnormalize,
                AbsoluteActionsProcessorStep(enabled=cfg.use_relative_actions, relative_step=relative),
                steps.to_cpu,
            ],
        )
        self.format_prompt = Pi05PrepareStateTokenizerProcessorStep(max_state_dim=cfg.max_state_dim)

    @classmethod
    def from_local_tokenizer(cls, path, config: RecapPolicyConfig, dataset_stats: dict):
        require_package("transformers", extra="pi")
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        return cls(config, tokenizer, dataset_stats)

    def _prompts(self, tasks: list[str], normalized_state: torch.Tensor) -> list[str]:
        transition = {
            TransitionKey.OBSERVATION: {OBS_STATE: normalized_state},
            TransitionKey.COMPLEMENTARY_DATA: {"task": list(tasks)},
        }
        return self.format_prompt(transition)[TransitionKey.COMPLEMENTARY_DATA]["task"]

    def _tokenize(self, tasks: list[str], state: torch.Tensor) -> dict:
        suffix = self.config.protocol.policy.positive_prompt_suffix
        prompts = self._prompts(tasks, state) + self._prompts([task + suffix for task in tasks], state)
        # Tokenize complete prompts without truncation, then pad ourselves. This
        # cannot silently discard the guidance suffix or mutate a shared tokenizer.
        encoded = self.tokenizer(prompts, padding=False, truncation=False, return_attention_mask=False)[
            "input_ids"
        ]
        limit = self.config.pi05.tokenizer_max_length
        if len(encoded) != len(prompts) or any(not ids or len(ids) > limit for ids in encoded):
            raise ValueError(
                f"Complete RECAP task/state/guidance prompt exceeds tokenizer_max_length={limit}"
            )
        tokens = torch.full((len(prompts), limit), self.tokenizer.pad_token_id, dtype=torch.long)
        masks = torch.zeros_like(tokens, dtype=torch.bool)
        for row, ids in enumerate(encoded):
            tokens[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            masks[row, : len(ids)] = True
        n = len(tasks)
        if ((tokens[:n] == tokens[n:]) & (masks[:n] == masks[n:])).all(-1).any():
            raise ValueError("Tokenizer discarded positive guidance")
        return {
            OBS_LANGUAGE_TOKENS: tokens[:n].to(state.device),
            OBS_LANGUAGE_ATTENTION_MASK: masks[:n].to(state.device),
            POSITIVE_TOKENS: tokens[n:].to(state.device),
            POSITIVE_MASK: masks[n:].to(state.device),
        }

    def _prepare(self, observations: list[dict], actions: torch.Tensor | None = None) -> dict:
        if not observations:
            raise ValueError("A nonempty observation batch is required")
        tasks = [obs["task"] for obs in observations]
        if not all(isinstance(task, str) and task.strip() for task in tasks):
            raise ValueError("Every RECAP observation needs a nonempty task")
        cfg = self.config.pi05
        # An explicit allowlist excludes success/value/frame metadata even if a
        # caller accidentally nests those fields inside model_inputs.
        for index, obs in enumerate(observations):
            if missing := set(self.observation_keys) - obs.keys():
                raise ValueError(f"Missing required RECAP observations in sample {index}: {sorted(missing)}")
        # Omit declared empty cameras even if supplied by a caller. The backbone
        # creates their padded images and, critically, their false attention mask.
        raw = {}
        for key in self.observation_keys:
            values = []
            for obs in observations:
                value = obs[key]
                if (
                    not isinstance(value, torch.Tensor)
                    or not value.is_floating_point()
                    or not torch.isfinite(value).all()
                ):
                    raise ValueError(f"Expected finite floating point observations: {key}")
                if key in cfg.image_features:
                    if (
                        value.ndim != 3
                        or value.shape[0] != 3
                        or min(value.shape[1:]) <= 0
                        or (value < 0).any()
                        or (value > 1).any()
                    ):
                        raise ValueError(f"Expected CHW RGB observations in [0, 1]: {key}")
                    # Sources may have different raw resolutions. Match PI05's
                    # device, float32 and BHWC resize/pad path before stacking;
                    # the backbone still owns the subsequent [-1, 1] scaling.
                    value = value.to(device=cfg.device, dtype=torch.float32)
                    if value.shape[1:] != cfg.image_resolution:
                        value = value.permute(1, 2, 0)[None]
                        value = resize_with_pad_torch(value, *cfg.image_resolution)[0].permute(2, 0, 1)
                values.append(value)
            raw[key] = torch.stack(values)
        if raw[OBS_STATE].shape != (len(tasks), cfg.robot_state_feature.shape[0]):
            raise ValueError("State shape does not match the configured current-frame features")
        raw["task"] = tasks
        if actions is not None:
            raw[ACTION] = actions
        normalized = self.numeric_preprocessor(raw)
        for key in (*self.observation_keys, *((ACTION,) if actions is not None else ())):
            if not torch.isfinite(normalized[key]).all():
                raise ValueError(f"Normalization produced nonfinite values: {key}")
        result = {key: normalized[key] for key in self.observation_keys}
        result.update(self._tokenize(tasks, normalized[OBS_STATE]))
        if actions is not None:
            result[ACTION] = normalized[ACTION]
        return result

    def prepare_observations(self, observations: list[dict]) -> dict:
        return self._prepare(observations)

    def reset(self) -> None:
        self.numeric_preprocessor.reset()
        self.postprocess.reset()
        # The ordinary relative step has no reset override. This object is owned
        # by RECAP; clear its cached reference at our explicit rollout boundary.
        self.relative._last_state = None

    def __call__(self, samples: list[dict]) -> dict:
        if not samples or not all(type(sample["positive"]) is bool for sample in samples):
            raise ValueError("Policy samples require explicit boolean advantage indicators")
        if any(
            sample.get("metadata", {}).get("protocol_fingerprint") != self.config.protocol.fingerprint()
            for sample in samples
        ):
            raise ValueError("Policy samples and processor must use the same reviewed protocol")
        actions = torch.stack([sample[ACTION] for sample in samples])
        mask = torch.stack([sample["action_loss_mask"] for sample in samples])
        cfg = self.config.pi05
        if (
            tuple(actions.shape[1:]) != (cfg.chunk_size, cfg.action_feature.shape[0])
            or mask.dtype != torch.bool
            or mask.shape != actions.shape[:2]
        ):
            raise ValueError("Prepared action horizon/dimension or validity mask does not match the policy")
        actions = torch.where(mask[..., None], actions, 0.0)
        result = self._prepare([sample["model_inputs"] for sample in samples], actions)
        device = result[ACTION].device
        result["action_loss_mask"] = mask.to(device)
        result["positive"] = torch.tensor([sample["positive"] for sample in samples], device=device)
        # Numeric normalization may turn a zero placeholder into a nonzero value.
        result[ACTION] = torch.where(result["action_loss_mask"][..., None], result[ACTION], 0.0)
        return result
