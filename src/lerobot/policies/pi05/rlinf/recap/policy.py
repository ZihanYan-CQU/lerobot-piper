# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Routing adapted from RLinf (Apache-2.0; see ../LICENSE), commit
# cce237cbe8ae6f2887766056998369e1694bbbfd, openpi_cfg_action_model.py.

"""Advantage conditioning around the existing RLinf PI05, with explicit masked loss.

This is a model component, not a registered policy type or a training/deployment
entry point. The wrapped PI05 only receives the chosen text and observations.
"""

from collections import deque
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from lerobot.datasets.recap.windows import masked_action_mean
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

from .configuration import LEGACY_NUMERICS, RecapPolicyConfig
from .modeling import RecapBackbonePolicy
from .processor import augment_images

POSITIVE_TOKENS = "observation.language.positive_tokens"
POSITIVE_MASK = "observation.language.positive_attention_mask"


def conditional_routes(positive: torch.Tensor, probability: float, random_values=None) -> torch.Tensor:
    """Pinned RLinf rule: positive & (uniform > p); negatives remain unconditional."""
    if positive.dtype != torch.bool or positive.ndim != 1 or not 0 <= probability <= 1:
        raise ValueError("Expected boolean positive labels [B] and a dropout probability in [0, 1]")
    if random_values is None:
        random_values = torch.rand(positive.shape, device=positive.device)
    if (
        random_values.shape != positive.shape
        or not random_values.is_floating_point()
        or not torch.isfinite(random_values).all()
        or (random_values < 0).any()
        or (random_values >= 1).any()
    ):
        raise ValueError("Routing noise must be finite uniform values in [0, 1), shape [B]")
    return positive & (random_values.to(positive.device) > probability)


class RecapPI05Policy(nn.Module):
    def __init__(self, config: RecapPolicyConfig, *, base_policy: PI05Policy | None = None):
        super().__init__()
        self.config = deepcopy(config)
        self.config.__post_init__()
        backbone_class = PI05Policy if config.numerics_profile == LEGACY_NUMERICS else RecapBackbonePolicy
        if base_policy is not None and (
            type(base_policy) is not backbone_class or base_policy.config != config.pi05
        ):
            raise ValueError("The base policy must match the explicit RECAP PI05 config")
        self.base_policy = base_policy if base_policy is not None else backbone_class(self.config.pi05)
        self._action_queue: deque[torch.Tensor] = deque(maxlen=self.config.pi05.n_action_steps)
        self._queue_batch_size: int | None = None

    @classmethod
    def from_pretrained(cls, path: str | Path, config: RecapPolicyConfig) -> "RecapPI05Policy":
        """Read a local ordinary PI05 checkpoint as initialization, without altering it."""
        path = Path(path).resolve(strict=True)
        config = deepcopy(config)
        config.__post_init__()
        backbone_class = PI05Policy if config.numerics_profile == LEGACY_NUMERICS else RecapBackbonePolicy
        base = backbone_class.from_pretrained(path, config=config.pi05, local_files_only=True, strict=True)
        return cls(config, base_policy=base)

    def _route_inputs(self, batch: dict, conditional: torch.Tensor) -> dict:
        tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
        positive_tokens, positive_masks = batch[POSITIVE_TOKENS], batch[POSITIVE_MASK]
        if (
            tokens.ndim != 2
            or tokens.dtype != torch.long
            or positive_tokens.dtype != torch.long
            or masks.dtype != torch.bool
            or positive_masks.dtype != torch.bool
            or not (tokens.shape == masks.shape == positive_tokens.shape == positive_masks.shape)
            or conditional.shape != tokens.shape[:1]
            or not masks.any(-1).all()
            or not positive_masks.any(-1).all()
        ):
            raise ValueError("RECAP needs paired tokenized prompts [B, L] with boolean attention masks")
        if ((tokens == positive_tokens) & (masks == positive_masks)).all(-1).any():
            raise ValueError("Positive conditioning was lost during tokenization")
        device = next(self.parameters()).device
        route = conditional.to(device)[:, None]
        # Result labels, episode outcome, value and audit metadata never reach the backbone.
        result = {key: batch[key] for key in self.config.pi05.input_features if key in batch}
        result[OBS_LANGUAGE_TOKENS] = torch.where(route, positive_tokens.to(device), tokens.to(device))
        result[OBS_LANGUAGE_ATTENTION_MASK] = torch.where(route, positive_masks.to(device), masks.to(device))
        return result

    def forward(
        self,
        batch: dict,
        *,
        noise=None,
        time=None,
        random_values=None,
        augment: bool = False,
        wrist_camera_keys: tuple[str, ...] = (),
    ) -> tuple[torch.Tensor, dict]:
        """Global mean over valid real action dimensions; keep both label classes."""
        actions, mask, positive = batch[ACTION], batch["action_loss_mask"], batch["positive"]
        cfg = self.config.pi05
        if (
            actions.ndim != 3
            or tuple(actions.shape[1:]) != (cfg.chunk_size, cfg.action_feature.shape[0])
            or not actions.is_floating_point()
            or mask.dtype != torch.bool
            or mask.shape != actions.shape[:2]
            or positive.dtype != torch.bool
            or positive.shape != actions.shape[:1]
        ):
            raise ValueError("Expected action [B,H,D], action_loss_mask bool [B,H], positive bool [B]")
        if not mask.any(-1).all() or ((~mask[:, :-1]) & mask[:, 1:]).any():
            raise ValueError("Every policy anchor needs a nonempty contiguous valid action prefix")
        if not torch.isfinite(actions[mask]).all():
            raise ValueError("Valid action targets must be finite")
        device = next(self.parameters()).device
        actions, mask, positive = actions.to(device).float(), mask.to(device), positive.to(device)
        conditional = conditional_routes(
            positive, self.config.protocol.policy.unconditional_probability, random_values
        )
        model_inputs = self._route_inputs(batch, conditional)
        images, image_masks = self.base_policy._preprocess_images(model_inputs)
        if augment:
            present = [key for key in cfg.image_features if key in model_inputs]
            for i, key in enumerate(present):
                images[i] = augment_images(images[i], wrist=key in wrist_camera_keys)
        # Suffix attention mixes action positions. Remove invalid targets BEFORE
        # constructing x_t too, so they cannot leak into another position's loss.
        actions = torch.where(mask[..., None], actions, 0.0)
        actions = self.base_policy.prepare_action({ACTION: actions})
        model = self.base_policy.model
        noise = model.sample_noise(actions.shape, device) if noise is None else noise.to(device).float()
        time = model.sample_time(len(actions), device) if time is None else time.to(device).float()
        if noise.shape != actions.shape or not torch.isfinite(noise).all():
            raise ValueError("Flow noise must be finite and match the padded action shape")
        if (
            time.shape != actions.shape[:1]
            or not torch.isfinite(time).all()
            or (time < 0).any()
            or (time > 1).any()
        ):
            raise ValueError("Flow time must be finite in [0, 1], shape [B]")
        losses = model(
            images,
            image_masks,
            model_inputs[OBS_LANGUAGE_TOKENS],
            model_inputs[OBS_LANGUAGE_ATTENTION_MASK],
            actions,
            noise,
            time,
        )[..., : cfg.action_feature.shape[0]]
        loss = masked_action_mean(losses, mask)
        return loss, {
            "loss": loss.detach().item(),
            "valid_action_steps": mask.sum().item(),
            "valid_action_elements": mask.sum().item() * cfg.action_feature.shape[0],
            "positive_label_count": positive.sum().item(),
            "negative_label_count": (~positive).sum().item(),
            "positive_conditional_count": conditional.sum().item(),
            "positive_unconditional_count": (positive & ~conditional).sum().item(),
            "negative_unconditional_count": (~positive).sum().item(),
        }

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict, **kwargs) -> torch.Tensor:
        """Return normalized actions; v1 positive guidance at scale=1 needs one pass."""
        self.eval()
        positive = torch.ones(batch[POSITIVE_TOKENS].shape[0], dtype=torch.bool)
        return self.base_policy.predict_action_chunk(self._route_inputs(batch, positive), **kwargs)

    @torch.no_grad()
    def select_action(
        self,
        batch: dict,
        *,
        postprocessor: Callable[[torch.Tensor], torch.Tensor],
        **kwargs,
    ) -> torch.Tensor:
        """Return a physical absolute action; do NOT postprocess this output again.

        Unlike predict_action_chunk, this method postprocesses a whole chunk
        before queueing it. Relative actions thus keep their generation-time
        reference even when the processor sees newer observations on later calls.
        Pass the postprocessor paired with this batch's observation preprocessor.
        """
        if self.base_policy._rtc_enabled():
            raise ValueError("RTC requires predict_action_chunk, not the single-action queue")
        if not callable(postprocessor):
            raise TypeError("select_action requires the paired action postprocessor")
        self.eval()
        batch_size = batch[POSITIVE_TOKENS].shape[0]
        if self._action_queue and batch_size != self._queue_batch_size:
            raise ValueError("Queued action batch size changed; call policy.reset() before a new rollout")
        if not self._action_queue:
            cfg = self.config.pi05
            normalized = self.predict_action_chunk(batch, **kwargs)[:, : cfg.n_action_steps]
            actions = postprocessor(normalized)
            if (
                not isinstance(actions, torch.Tensor)
                or actions.shape != normalized.shape
                or not torch.isfinite(actions).all()
            ):
                raise ValueError("Action postprocessor must return a finite tensor matching the whole chunk")
            # Own the queued data; later processor calls or output mutations must
            # not modify another action in this chunk.
            self._action_queue.extend(actions.detach().clone().transpose(0, 1))
            self._queue_batch_size = batch_size
        return self._action_queue.popleft()

    def reset(self) -> None:
        self._action_queue.clear()
        self._queue_batch_size = None
        self.base_policy.reset()
