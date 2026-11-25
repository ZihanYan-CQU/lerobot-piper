# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Time embedding follows rlinf-openpi 0.1.1 (Apache-2.0; see ../LICENSE).

"""Pinned OpenPI numerics on the existing network, scoped to RECAP instances."""

import math

import torch
import torch.nn.functional as F  # noqa: N812

from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.import_utils import require_package

from ..modeling import RLinfPI05Pytorch


class RecapRLinfPI05Pytorch(RLinfPI05Pytorch):
    """Keep all network weights/methods; specialize only the time features."""

    def embed_suffix(self, noisy_actions: torch.Tensor, timestep: torch.Tensor):
        # Preserve the pinned OpenPI operation order as well as FP64 precision.
        # Broadcasting also supports the base network's per-action time shape.
        fraction = torch.linspace(
            0.0,
            1.0,
            self.action_in_proj.out_features // 2,
            device=timestep.device,
            dtype=torch.float64,
        )
        period = self.config.min_period * (self.config.max_period / self.config.min_period) ** fraction
        scaling_factor = 1.0 / period * 2 * math.pi
        angles = scaling_factor * timestep[..., None]
        time_embedding = torch.cat([angles.sin(), angles.cos()], dim=-1).to(timestep.dtype)
        time_embedding = time_embedding.to(self.time_mlp_in.weight.dtype)
        condition = F.silu(self.time_mlp_out(F.silu(self.time_mlp_in(time_embedding))))
        actions = self.action_in_proj(noisy_actions.to(self.action_in_proj.weight.dtype))
        padding = torch.ones(actions.shape[:2], dtype=torch.bool, device=actions.device)
        autoregressive = torch.zeros_like(padding)
        autoregressive[:, 0] = True
        return actions, padding, autoregressive, condition


class RecapBackbonePolicy(PI05Policy):
    """Use PI05's checkpoint/RTC/sampling interfaces without changing its factory."""

    def __init__(self, config, **kwargs):
        require_package("transformers", extra="pi")
        if config.backend != "rlinf" or config.use_rlt:
            raise ValueError("The RECAP backbone requires plain RLinf PI05")
        # PI05Policy hard-codes its core constructor. Repeat only its short
        # initialization scaffold, inheriting loading, inference and RTC logic.
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.init_rtc_processor()
        self.model = RecapRLinfPI05Pytorch(config, rtc_processor=self.rtc_processor)
        if config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        self.model.to(config.device)
        self.reset()
