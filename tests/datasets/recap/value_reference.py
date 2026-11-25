# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Tiny FP32 oracle using RLinf's two-stage forward on transformers 4.53.2.

Run this module only in a separate HF 4.53.2 environment to regenerate the
committed numerical fixture. It never imports the local RECAP implementation.
Shapes are intentionally tiny; weights are deterministic per parameter name.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812


def fill_reference_weights(named_parameters):
    with torch.no_grad():
        for name, parameter in named_parameters:
            generator = torch.Generator().manual_seed(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
            values = torch.randn(parameter.shape, generator=generator) * 0.05
            if name.startswith("vision.") and "norm" in name and name.endswith("weight"):
                values += 1.0
            parameter.copy_(values)


def reference_inputs():
    generator = torch.Generator().manual_seed(4321)
    return {
        "images": {"front": torch.rand((2, 3, 8, 8), generator=generator) * 2 - 1},
        "input_ids": torch.tensor([[2, 3, 0], [2, 3, 4]]),
        "attention_mask": torch.tensor([[True, True, False], [True, True, True]]),
    }


def reference_forward(modules, inputs, root):
    from transformers.cache_utils import DynamicCache
    from transformers.modeling_outputs import ModelOutput

    from tests.datasets.recap.policy_reference import extract

    lock_path = (
        Path(__file__).resolve().parents[3] / "examples/offline_rl/config/recap/rlinf_reference.lock.json"
    )
    lock = json.loads(lock_path.read_text())
    sources = {}
    for local, suffix in (
        ("value_expert.py", "recap/value_expert.py"),
        ("value_critic.py", "recap/modeling_critic.py"),
    ):
        source = (root / local).read_text()
        entry = next(item for item in lock["files"] if item["path"].endswith(suffix))
        if hashlib.sha256(source.encode()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Value source does not match the reference lock: {local}")
        sources[local] = source
    namespace = {
        "torch": torch,
        "nn": torch.nn,
        "F": F,
        "dataclass": dataclass,
        "DynamicCache": DynamicCache,
        "ModelOutput": ModelOutput,
    }
    extract(sources["value_expert.py"], ["ValueExpert"], namespace)
    extract(
        sources["value_critic.py"],
        ["ValueHead", "ValueCriticModel", "CriticOutput", "make_att_2d_masks", "prepare_target_values"],
        namespace,
    )
    m = SimpleNamespace(**dict(modules.items()))
    expert = namespace["ValueExpert"].__new__(namespace["ValueExpert"])
    torch.nn.Module.__init__(expert)
    expert.vision_tower, expert.multi_modal_proj = m.vision, m.projector
    expert.gemma3 = SimpleNamespace(model=m.text)
    expert.experts = {"value": SimpleNamespace(model=m.expert)}
    expert.expert_names = ["value"]
    head = namespace["ValueHead"](8, 201, -1.0, 0.0)
    head.cls_embedding, head.value_proj = m.cls, m.value_head
    model = namespace["ValueCriticModel"].__new__(namespace["ValueCriticModel"])
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(stop_gradient_to_vlm=False)
    model.value_expert, model.value_head = expert, head
    model.gradient_checkpointing_enabled = False
    model.num_bins, model.v_min, model.v_max, model.delta_z = 201, -1.0, 0.0, 1 / 200
    result = model(
        {
            "images": inputs["images"],
            "tokenized_prompt": inputs["input_ids"],
            "tokenized_prompt_mask": inputs["attention_mask"],
        },
        target_values=torch.tensor([-0.75, -0.25]),
    )
    return result, {name: hashlib.sha256(source.encode()).hexdigest() for name, source in sources.items()}


def generate(root):
    import transformers
    from transformers import (
        Gemma3TextConfig,
        Gemma3TextModel,
        GemmaConfig,
        GemmaModel,
        SiglipVisionConfig,
        SiglipVisionModel,
    )

    if transformers.__version__ != "4.53.2":
        raise ValueError("The oracle must run under transformers 4.53.2, separately from this repository")
    torch.set_num_threads(2)
    vision_config = SiglipVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=8,
        patch_size=4,
    )
    text_config = Gemma3TextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        sliding_window=2,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"],
    )
    expert_config = GemmaConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=8,
    )
    for config in (vision_config, text_config, expert_config):
        config._attn_implementation = "eager"
    modules = torch.nn.ModuleDict(
        {
            "vision": SiglipVisionModel(vision_config),
            "text": Gemma3TextModel(text_config),
            "expert": GemmaModel(expert_config),
            "projector": torch.nn.Linear(16, 16),
            "cls": torch.nn.Embedding(1, 8),
            "value_head": torch.nn.Linear(8, 201),
        }
    )
    modules["expert"].embed_tokens = None
    fill_reference_weights(modules.named_parameters())
    inputs = reference_inputs()
    output, source_hashes = reference_forward(modules, inputs, root)
    logits, loss = output.logits, output.loss
    loss.backward()
    gradient_names = [
        "vision.vision_model.embeddings.patch_embedding.weight",
        "text.layers.0.self_attn.k_proj.weight",
        "expert.layers.0.self_attn.q_proj.weight",
        "cls.weight",
    ]
    result = {
        "reference_commit": "cce237cbe8ae6f2887766056998369e1694bbbfd",
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "sources": source_hashes,
        "purpose": "tiny FP32 CPU RLinf forward/backward/AdamW regression; not pretrained model quality",
        "logits": logits.detach().tolist(),
        "values": output.predicted_values.detach().tolist(),
        "gradient_abs_sums": {
            name: dict(modules.named_parameters())[name].grad.abs().sum().item() for name in gradient_names
        },
    }
    # Keep full tensors so a checksum/gradient norm cannot hide elementwise
    # errors or an optimizer step that silently leaves the weights unchanged.
    step = {
        f"gradient/{name}": parameter.grad.detach().numpy().copy()
        for name, parameter in modules.named_parameters()
        if parameter.grad is not None
    }
    head, backbone = [], []
    for name, parameter in modules.named_parameters():
        (head if name.startswith(("cls.", "value_head.")) else backbone).append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": 5e-5}, {"params": head, "lr": 1e-4}],
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=1e-10,
    )
    step["loss"] = loss.detach().numpy().copy()
    step["grad_norm"] = torch.nn.utils.clip_grad_norm_(modules.parameters(), 1.0).numpy().copy()
    optimizer.step()
    step.update(
        {
            f"updated/{name}": parameter.detach().numpy().copy()
            for name, parameter in modules.named_parameters()
        }
    )
    path = Path(__file__).resolve().parents[2] / "fixtures/recap_value/transformers4_oracle.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(path.with_name("transformers4_step.npz"), **step)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, type=Path)
    generate(parser.parse_args().sources)
