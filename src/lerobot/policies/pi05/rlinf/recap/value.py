# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Copyright 2026 The RLinf Authors. Licensed under Apache-2.0; see ../LICENSE.
# Architecture adapted from RLinf (Apache-2.0), commit
# cce237cbe8ae6f2887766056998369e1694bbbfd, value_model/recap.

"""Image/text categorical critic with a Gemma expert attending to Gemma3's KV.

This is an independent model, not a PI05 subclass. Only the explicit offline
entry points import it. HF 5.4/5.5 APIs replace RLinf's older cache plumbing;
the full bidirectional prefix and differentiable KV connection are preserved.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from packaging.version import Version
from torch import nn

from lerobot.utils.import_utils import _transformers_available, require_package

if _transformers_available:
    import transformers
    from transformers import (
        Gemma3ForCausalLM,
        Gemma3TextConfig,
        Gemma3TextModel,
        GemmaConfig,
        GemmaModel,
        SiglipVisionConfig,
        SiglipVisionModel,
    )
    from transformers.cache_utils import DynamicCache


def require_value_dependencies() -> None:
    require_package("transformers", "transformers-dep")
    if not Version("5.4.0") <= Version(transformers.__version__) < Version("5.6.0"):
        raise ImportError("RECAP value requires the repository's transformers >=5.4,<5.6 extra")


def load_local_backbone(model_class, path):
    """Never silently initialize missing pretrained tensors as a fresh backbone."""
    model, report = model_class.from_pretrained(
        path,
        local_files_only=True,
        attn_implementation="eager",
        dtype=torch.float32,
        output_loading_info=True,
    )
    problems = {
        key: report.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs") if report.get(key)
    }
    if problems:
        raise ValueError(f"Incomplete pretrained backbone at {path}: {problems}")
    # A full SigLIP checkpoint also contains a text tower, intentionally unused here.
    return model


def project_targets(targets: torch.Tensor, bins: int = 201) -> torch.Tensor:
    """Project a Dirac target to its two neighbouring atoms on [-1, 0]."""
    if targets.ndim != 1 or not torch.isfinite(targets).all() or bins < 2:
        raise ValueError("Expected finite scalar value targets and at least two bins")
    positions = (targets.float().clamp(-1.0, 0.0) + 1.0) * (bins - 1)
    lower, upper = positions.floor().long(), positions.ceil().long()
    upper_weight = positions - lower
    result = torch.zeros((len(targets), bins), device=targets.device, dtype=torch.float32)
    result.scatter_add_(1, lower[:, None], (1 - upper_weight)[:, None])
    result.scatter_add_(1, upper[:, None], upper_weight[:, None])
    return result


def categorical_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 2 or targets.shape != logits.shape[:1] or not torch.isfinite(logits).all():
        raise ValueError("Value logits/targets must have matching batches and finite logits")
    probabilities = project_targets(targets, logits.shape[-1])
    return -(probabilities * F.log_softmax(logits.float(), dim=-1)).sum(-1).mean()


class RecapValueModel(nn.Module):
    """SigLIP2 SO400M + Gemma3 270M prefix, four-layer Gemma1m value expert."""

    def __init__(self, vision, text, expert_config, *, profile: str = "rlinf"):
        super().__init__()
        require_value_dependencies()
        if profile not in ("rlinf", "test_only"):
            raise ValueError("Unknown value architecture profile")
        vc, tc, ec = vision.config, text.config, expert_config
        if not isinstance(vc, SiglipVisionConfig) or not isinstance(tc, Gemma3TextConfig):
            raise ValueError("Expected SiglipVisionModel and Gemma3TextModel")
        if ec.num_hidden_layers > tc.num_hidden_layers or (ec.head_dim, ec.num_key_value_heads) != (
            tc.head_dim,
            tc.num_key_value_heads,
        ):
            raise ValueError("Expert layers and KV head dimensions must match the prefix cache")
        if profile == "rlinf":
            if (vc.hidden_size, vc.image_size, vc.patch_size, tc.hidden_size, tc.head_dim) != (
                1152,
                224,
                14,
                640,
                256,
            ):
                raise ValueError("Use the locked SigLIP2 SO400M/224 and Gemma3 270M backbones")
            if (
                ec.hidden_size,
                ec.intermediate_size,
                ec.num_hidden_layers,
                ec.num_attention_heads,
                ec.num_key_value_heads,
                ec.head_dim,
            ) != (128, 448, 4, 1, 1, 256):
                raise ValueError("The locked value expert is gemma_1m")
        self.profile = profile
        self.vision = vision
        self.text = text
        self.vision.config._attn_implementation = "eager"
        self.text.config._attn_implementation = "eager"
        expert_config._attn_implementation = "eager"
        self.expert = GemmaModel(expert_config)
        # The expert consumes the learned CLS vector, never vocabulary embeddings.
        self.expert.embed_tokens = None
        self.projector = nn.Linear(vc.hidden_size, tc.hidden_size)
        self.cls = nn.Embedding(1, ec.hidden_size)
        self.value_head = nn.Linear(ec.hidden_size, 201)
        self.register_buffer("atoms", torch.linspace(-1.0, 0.0, 201), persistent=False)
        # RLinf uses normal initialization for the projector/CLS and the normal
        # nn.Linear default for the categorical head.
        for module in (self.projector, self.cls):
            nn.init.normal_(module.weight, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    @classmethod
    def from_backbones(cls, siglip_path, gemma3_path) -> RecapValueModel:
        require_value_dependencies()
        vision = load_local_backbone(SiglipVisionModel, siglip_path)
        text = load_local_backbone(Gemma3ForCausalLM, gemma3_path).model
        expert = GemmaConfig(
            hidden_size=128,
            intermediate_size=448,
            num_hidden_layers=4,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=256,
            vocab_size=text.config.vocab_size,
            hidden_activation="gelu_pytorch_tanh",
            attention_dropout=0.0,
        )
        return cls(vision, text, expert)

    def architecture(self) -> dict:
        return {
            "profile": self.profile,
            "vision": self.vision.config.to_dict(),
            "text": self.text.config.to_dict(),
            "expert": self.expert.config.to_dict(),
            "num_bins": 201,
            "v_min": -1.0,
            "v_max": 0.0,
            "include_state": False,
        }

    @classmethod
    def from_architecture(cls, config: dict, *, allow_test_model: bool = False) -> RecapValueModel:
        require_value_dependencies()
        if config["profile"] == "test_only" and not allow_test_model:
            raise ValueError("A tiny test checkpoint cannot be used as an RLinf reproduction")
        if (config["num_bins"], config["v_min"], config["v_max"], config["include_state"]) != (
            201,
            -1,
            0,
            False,
        ):
            raise ValueError("Value support or inputs differ from the locked protocol")
        vision = SiglipVisionModel(SiglipVisionConfig(**config["vision"]))
        text = Gemma3TextModel(Gemma3TextConfig(**config["text"]))
        return cls(vision, text, GemmaConfig(**config["expert"]), profile=config["profile"])

    @staticmethod
    def _attention_mask(valid: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        # The finite negative constant follows the pinned critic and avoids NaNs
        # for fully masked padding queries. Valid queries never see those tokens.
        return torch.where(valid[:, None], 0.0, -2.3819763e38).to(dtype=dtype)

    def forward(
        self, *, images: dict[str, torch.Tensor], input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if not images or input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("Value input requires cameras and matching text tokens/masks")
        if attention_mask.dtype != torch.bool or not attention_mask.any(-1).all():
            raise ValueError("Each task must have at least one valid token")
        embeddings, masks = [], []
        batch = input_ids.shape[0]
        for key in sorted(images):
            image = images[key]
            if image.shape != (batch, 3, self.vision.config.image_size, self.vision.config.image_size):
                raise ValueError(f"Unexpected camera tensor: {key}")
            encoded = self.projector(self.vision(pixel_values=image).last_hidden_state)
            embeddings.append(encoded)
            masks.append(torch.ones(encoded.shape[:2], device=encoded.device, dtype=torch.bool))
        embeddings.append(self.text.embed_tokens(input_ids))
        masks.append(attention_mask)
        prefix, valid = torch.cat(embeddings, dim=1), torch.cat(masks, dim=1)
        prefix_mask = self._attention_mask(valid[:, :, None] & valid[:, None, :], prefix.dtype)
        # No config: a sliding-window DynamicCache would truncate the prefix.
        # Pre-create it in train mode, and never detach it from autograd.
        cache = DynamicCache()
        prefix_output = self.text(
            inputs_embeds=prefix,
            attention_mask=prefix_mask,
            position_ids=valid.long().cumsum(-1) - 1,
            past_key_values=cache,
            use_cache=True,
        )
        suffix = self.cls.weight[None].expand(batch, -1, -1)
        # Transformers 4.x GemmaModel scaled *all* inputs_embeds. HF 5 moved
        # that multiplication into embed_tokens, which this expert never uses.
        # Preserve the reference's CLS scale explicitly when adapting to HF 5.
        suffix = suffix * torch.tensor(
            self.expert.config.hidden_size**0.5, device=suffix.device, dtype=suffix.dtype
        )
        suffix_valid = torch.cat((valid, torch.ones((batch, 1), dtype=torch.bool, device=valid.device)), -1)
        hidden = self.expert(
            inputs_embeds=suffix,
            attention_mask=self._attention_mask(suffix_valid[:, None, :], suffix.dtype),
            position_ids=valid.sum(-1, keepdim=True),
            past_key_values=cache,
            use_cache=False,
        ).last_hidden_state[:, -1]
        logits = self.value_head(hidden).float()
        # Keep the complete prefix graph participating, as in the reference.
        if self.training:
            logits = logits + prefix_output.last_hidden_state.float().mean() * 0.0
        probabilities = logits.softmax(-1)
        return {"logits": logits, "values": (probabilities * self.atoms).sum(-1)}
