# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Generate an independent, tiny RLinf/OpenPI numerical oracle in an HF 4 environment.

This generator never imports lerobot. It executes hash-verified upstream methods
and the OpenPI wheel's patched Transformers layers. Only model sizes, supplied
random inputs and the optional Piper masked objective are test adaptations.
Run with --sources pointing to the audited RLinf source cache and --output to a
new directory. The ordinary project environment must not be patched to run it.
"""

import argparse
import ast
import hashlib
import json
import logging
import math
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn


def extract(source, names, namespace, *, parent=None, base=None):
    """Execute original AST nodes; do not rewrite any arithmetic or attention."""
    tree = ast.parse(source)
    nodes = tree.body
    if parent is not None:
        nodes = next(node.body for node in nodes if isinstance(node, ast.ClassDef) and node.name == parent)
    selected = [node for node in nodes if getattr(node, "name", None) in names]
    if {node.name for node in selected} != set(names):
        raise ValueError(f"Missing reference definitions: {names}")
    if base is not None:
        selected = [
            ast.ClassDef(
                name="ReferenceCFG",
                bases=[ast.Name(id=base, ctx=ast.Load())],
                keywords=[],
                body=selected,
                decorator_list=[],
            )
        ]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, *selected], type_ignores=[]))
    exec(compile(module, "<hash-verified RLinf/OpenPI reference>", "exec"), namespace)


def load_sources(root):
    import transformers

    if transformers.__version__ != "4.53.2":
        raise ValueError("Use an isolated HF 4.53.2 environment")
    lock_path = (
        Path(__file__).resolve().parents[3] / "examples/offline_rl/config/recap/rlinf_reference.lock.json"
    )
    lock = json.loads(lock_path.read_text())
    package = lock["external_sources"][0]
    wheel_path = root / "rlinf_openpi-0.1.1-py3-none-any.whl"
    if hashlib.sha256(wheel_path.read_bytes()).hexdigest() != package["artifact_sha256"]:
        raise ValueError("OpenPI wheel does not match the reference lock")
    source = (root / "policy_model.py").read_text()
    entry = next(item for item in lock["files"] if item["path"].endswith("openpi_cfg_action_model.py"))
    if hashlib.sha256(source.encode()).hexdigest() != entry["sha256"]:
        raise ValueError("RLinf policy source does not match the reference lock")
    with zipfile.ZipFile(wheel_path) as wheel:
        replacement_prefix = "openpi/models_pytorch/transformers_replace/"
        for path in wheel.namelist():
            if path.startswith(replacement_prefix) and path.endswith(".py"):
                installed = Path(transformers.__file__).parent / path.removeprefix(replacement_prefix)
                if not installed.is_file() or installed.read_bytes() != wheel.read(path):
                    raise ValueError(f"Installed Transformers patch differs from the locked wheel: {path}")
        sources = {
            key: wheel.read(path).decode()
            for key, path in {
                "gemma": "openpi/models_pytorch/gemma_pytorch.py",
                "pi0": "openpi/models_pytorch/pi0_pytorch.py",
                "images": "openpi/models_pytorch/preprocessing_pytorch.py",
                "resize": "openpi/shared/image_tools.py",
                "tokenizer": "openpi/models/tokenizer.py",
                "transforms": "openpi/transforms.py",
            }.items()
        }
    sources["cfg"] = source
    return sources, lock


def reference_network(sources):
    import transformers
    from transformers import GemmaConfig, GemmaForCausalLM, PaliGemmaConfig, PaliGemmaForConditionalGeneration
    from transformers.models.gemma import modeling_gemma
    from transformers.models.siglip import check

    if (
        transformers.__version__ != "4.53.2"
        or not check.check_whether_transformers_replace_is_installed_correctly()
    ):
        raise ValueError("Use an isolated HF 4.53.2 environment with the locked OpenPI replacement modules")
    namespace = {
        "torch": torch,
        "nn": nn,
        "F": F,
        "math": math,
        "logging": logging,
        "modeling_gemma": modeling_gemma,
    }
    extract(sources["resize"], ["resize_with_pad_torch"], namespace)
    namespace.update(
        IMAGE_KEYS=("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"),
        IMAGE_RESOLUTION=(224, 224),
        image_tools=SimpleNamespace(resize_with_pad_torch=namespace["resize_with_pad_torch"]),
        logger=logging.getLogger("reference"),
    )
    extract(sources["images"], ["preprocess_observation_pytorch"], namespace)
    original_preprocess = namespace["preprocess_observation_pytorch"]
    namespace["_preprocessing"] = SimpleNamespace(preprocess_observation_pytorch=original_preprocess)
    extract(sources["gemma"], ["PaliGemmaWithExpertModel"], namespace)
    extract(
        sources["pi0"],
        [
            "get_safe_dtype",
            "create_sinusoidal_pos_embedding",
            "sample_beta",
            "make_att_2d_masks",
            "PI0Pytorch",
        ],
        namespace,
    )
    extract(sources["cfg"], ["compute_cfg_routing_masks"], namespace)
    extract(
        sources["cfg"],
        ["_compute_flow_losses", "_masked_loss_sum", "forward", "_preprocess_observation"],
        namespace,
        parent="OpenPi0ForCFGActionPrediction",
        base="PI0Pytorch",
    )
    network = namespace["ReferenceCFG"].__new__(namespace["ReferenceCFG"])
    nn.Module.__init__(network)
    network.pi05 = True
    network.gradient_checkpointing_enabled = False
    network.config = SimpleNamespace(action_horizon=4, positive_only_conditional=True, unconditional_prob=0.1)
    text = {
        "vocab_size": 512,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "hidden_activation": "gelu_pytorch_tanh",
    }
    config = PaliGemmaConfig(
        text_config={**text, "use_adarms": False},
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "image_size": 224,
            "patch_size": 32,
        },
        projection_dim=32,
        hidden_size=32,
        vocab_size=512,
        image_token_index=511,
    )
    config.text_config._attn_implementation = "eager"
    config.vision_config._attn_implementation = "eager"
    pair = namespace["PaliGemmaWithExpertModel"].__new__(namespace["PaliGemmaWithExpertModel"])
    nn.Module.__init__(pair)
    pair.paligemma = PaliGemmaForConditionalGeneration(config)
    expert = GemmaConfig(**text, use_adarms=True, adarms_cond_dim=32)
    expert._attn_implementation = "eager"
    pair.gemma_expert = GemmaForCausalLM(expert)
    pair.gemma_expert.model.embed_tokens = None
    network.paligemma_with_expert = pair
    network.action_in_proj, network.action_out_proj = nn.Linear(32, 32), nn.Linear(32, 32)
    network.time_mlp_in, network.time_mlp_out = nn.Linear(32, 32), nn.Linear(32, 32)
    return network.float(), namespace, original_preprocess


def initialize_weights(network):
    with torch.no_grad():
        for name, parameter in network.named_parameters():
            generator = torch.Generator().manual_seed(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
            value = torch.randn(parameter.shape, generator=generator) * 0.04
            if "vision_tower" in name and "norm" in name and name.endswith("weight"):
                value += 1
            parameter.copy_(value)


def make_tokenizer(output, sources):
    import sentencepiece as spm
    from transformers import GemmaTokenizerFast

    corpus = [
        f"Task: pick cube and return home Advantage: positive, State: {i} {255 - i} 128 96 32; Action: "
        for i in range(256)
    ]
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(corpus),
        model_prefix=str(output / "tokenizer"),
        model_type="bpe",
        vocab_size=384,
        hard_vocab_limit=False,
        pad_id=0,
        unk_id=3,
        bos_id=2,
        eos_id=1,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<bos>",
        eos_piece="<eos>",
        num_threads=1,
        shuffle_input_sentence=False,
        minloglevel=2,
        normalization_rule_name="identity",
        add_dummy_prefix=False,
        remove_extra_whitespaces=False,
        allow_whitespace_only_pieces=True,
        byte_fallback=True,
        split_digits=True,
    )
    backend = spm.SentencePieceProcessor(model_file=str(output / "tokenizer.model"))
    fast = GemmaTokenizerFast(
        vocab_file=str(output / "tokenizer.model"), add_bos_token=True, add_eos_token=False
    )
    fast.save_pretrained(output / "tokenizer")
    namespace = {"np": np, "logging": logging}
    extract(sources["tokenizer"], ["tokenize"], namespace, parent="PaligemmaTokenizer")
    obj = SimpleNamespace(_tokenizer=backend, _max_len=200)
    return lambda prompt, state: namespace["tokenize"](obj, prompt, state)


def array(tensor):
    return tensor.detach().cpu().contiguous().numpy().copy()


def preprocessing_oracle(output, sources, tokenize, resize):
    namespace = {"np": np}
    extract(sources["transforms"], ["_normalize_quantile"], namespace, parent="Normalize")
    normalize = namespace["_normalize_quantile"]
    extract(sources["transforms"], ["_unnormalize_quantile"], namespace, parent="Unnormalize")
    unnormalize = namespace["_unnormalize_quantile"]
    extract(sources["transforms"], ["__call__"], namespace, parent="DeltaActions")
    delta = namespace["__call__"]
    extract(sources["transforms"], ["__call__"], namespace, parent="AbsoluteActions")
    absolute = namespace["__call__"]
    state_stats = SimpleNamespace(
        q01=np.array([-2, -1, 0, -3, -4, -1, -2], np.float32), q99=np.array([2, 3, 4, 1, 0, 3, 2], np.float32)
    )
    action_stats = SimpleNamespace(q01=np.full(7, -1, np.float32), q99=np.full(7, 3, np.float32))
    state = np.linspace(-0.73, 0.79, 21, dtype=np.float32).reshape(3, 7)
    state = (state + 1) * 2 + state_stats.q01
    offsets = np.linspace(-0.62, 0.67, 3 * 4 * 7, dtype=np.float32).reshape(3, 4, 7)
    raw_actions = offsets + state[:, None]
    raw_actions[..., -1] = np.linspace(0.2, 0.8, 12).reshape(3, 4)
    selection = SimpleNamespace(mask=[True] * 6 + [False])
    relative = delta(selection, {"state": state.copy(), "actions": raw_actions.copy()})["actions"]
    normalized_state = normalize(None, state, state_stats)
    normalized_actions = normalize(None, relative, action_stats)
    restored = absolute(
        selection, {"state": state.copy(), "actions": unnormalize(None, normalized_actions, action_stats)}
    )["actions"]
    tasks = [" pick_cube\nand return home ", "pick cube and return home", "pick_cube and return home"]
    tokens = [tokenize(task, row) for task, row in zip(tasks, normalized_state, strict=True)]
    positives = [
        tokenize(task + "\nAdvantage: positive", row)
        for task, row in zip(tasks, normalized_state, strict=True)
    ]
    saved = {
        "raw_state": state,
        "raw_actions": raw_actions,
        "relative_actions": relative,
        "normalized_state": normalized_state,
        "normalized_actions": normalized_actions,
        "restored_actions": restored,
        "state_q01": state_stats.q01,
        "state_q99": state_stats.q99,
        "action_q01": action_stats.q01,
        "action_q99": action_stats.q99,
        "tokens": np.stack([item[0] for item in tokens]),
        "token_mask": np.stack([item[1] for item in tokens]),
        "positive_tokens": np.stack([item[0] for item in positives]),
        "positive_mask": np.stack([item[1] for item in positives]),
        "boundary_state": state_stats.q01 + 2,
        "boundary_upstream_state": normalize(None, state_stats.q01 + 2, state_stats),
    }
    boundary_tokens, boundary_mask = tokenize("pick cube", saved["boundary_upstream_state"])
    saved["boundary_upstream_tokens"] = boundary_tokens
    saved["boundary_upstream_token_mask"] = boundary_mask
    edge_stats = SimpleNamespace(
        q01=np.zeros(4, np.float32),
        q99=np.array([0, 1e-8, 1e-6, 4], np.float32),
    )
    edge_raw = np.array([[0, 1e-8, 1e-6, 2], [1e-6, 2e-8, -1e-6, 4]], np.float32)
    edge_normalized = normalize(None, edge_raw, edge_stats)
    edge_padded = np.concatenate([edge_normalized, np.full((2, 2), 0.375, np.float32)], axis=-1)
    saved.update(
        {
            "edge_q01": edge_stats.q01,
            "edge_q99": edge_stats.q99,
            "edge_raw": edge_raw,
            "edge_normalized": edge_normalized,
            "edge_padded": edge_padded,
            "edge_restored": unnormalize(None, edge_padded, edge_stats),
        }
    )
    for i, (height, width) in enumerate([(8, 16), (17, 9), (257, 463)]):
        front = torch.linspace(0.03, 0.97, 3 * height * width).reshape(3, height, width)
        for key, image in [("front", front), ("wrist", front.transpose(1, 2))]:
            saved[f"raw_image/{i}/{key}"] = array(image)
            saved[f"signed_image/{i}/{key}"] = array(resize(image[None] * 2 - 1, 224, 224)[0])
    np.savez_compressed(output / "preprocessing.npz", **saved)


def generate(root, output):
    output.mkdir(parents=True, exist_ok=False)
    sources, lock = load_sources(root)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    model, namespace, preprocess = reference_network(sources)
    transform_namespace = {"np": np}
    extract(sources["transforms"], ["_normalize_quantile"], transform_namespace, parent="Normalize")
    normalize = transform_namespace["_normalize_quantile"]
    initialize_weights(model)
    tokenize = make_tokenizer(output, sources)
    preprocessing_oracle(output, sources, tokenize, namespace["resize_with_pad_torch"])
    initial = {name: value.detach().clone() for name, value in model.state_dict().items()}
    np.savez_compressed(output / "initial.npz", **{name: array(value) for name, value in initial.items()})
    generator = torch.Generator().manual_seed(963)
    images = {
        key: torch.rand(3, 3, 14, 14, generator=generator).repeat_interleave(16, -2).repeat_interleave(16, -1)
        * 1.6
        - 0.8
        for key in ("base_0_rgb", "left_wrist_0_rgb")
    }
    images["right_wrist_0_rgb"] = torch.full_like(images["base_0_rgb"], -1)
    image_masks = {key: torch.full((3,), key != "right_wrist_0_rgb") for key in images}
    noise = torch.randn(3, 4, 32, generator=generator)
    route_noise = torch.tensor([0.9, 0.05, 0.9])
    labels = torch.tensor([True, True, False])
    routing = namespace["compute_cfg_routing_masks"]
    namespace["compute_cfg_routing_masks"] = lambda advantage, **kwargs: routing(
        advantage, **kwargs, random_values=route_noise
    )
    summaries = {}
    for name, dimension, augmented in [
        ("full", 32, False),
        ("masked", 7, False),
        ("augmented", 7, True),
        ("time_boundary", 32, False),
    ]:
        model.load_state_dict(initial, strict=True)
        model.zero_grad(set_to_none=True)
        model.train()
        times = torch.tensor(
            [0.23, 0.51, 0.81] if name == "time_boundary" else [0.234567, 0.513579, 0.817231]
        )
        state = torch.linspace(-0.73, 0.79, 3 * dimension).reshape(3, dimension)
        actions = torch.linspace(-0.62, 0.67, 3 * 4 * dimension).reshape(3, 4, dimension)
        valid = torch.ones(3, 4, dtype=torch.bool)
        if dimension < 32:
            valid[1, 2:] = False
            valid[2, 1:] = False
        actions = torch.where(valid[..., None], actions, 0)
        raw_state, raw_actions = state.clone(), actions.clone()
        statistics = SimpleNamespace(
            q01=np.full(dimension, -1, dtype=np.float32),
            q99=np.full(dimension, 1, dtype=np.float32),
        )
        state = torch.from_numpy(normalize(None, array(raw_state), statistics))
        actions = torch.from_numpy(normalize(None, array(raw_actions), statistics))
        actions = torch.where(valid[..., None], actions, 0)
        padded = F.pad(actions, (0, 32 - dimension))
        tasks = [" pick_cube\nand return home ", "pick cube and return home", "pick_cube and return home"]
        plain = [tokenize(task, row.numpy()) for task, row in zip(tasks, state, strict=True)]
        positive = [
            tokenize(task + "\nAdvantage: positive", row.numpy())
            for task, row in zip(tasks, state, strict=True)
        ]
        observation = SimpleNamespace(
            images=images,
            image_masks=image_masks,
            state=state,
            tokenized_prompt=torch.tensor(np.stack([item[0] for item in plain]), dtype=torch.long),
            tokenized_prompt_mask=torch.tensor(np.stack([item[1] for item in plain]), dtype=torch.bool),
            tokenized_positive_guidance_prompt=torch.tensor(
                np.stack([item[0] for item in positive]), dtype=torch.long
            ),
            tokenized_positive_guidance_prompt_mask=torch.tensor(
                np.stack([item[1] for item in positive]), dtype=torch.bool
            ),
            tokenized_negative_guidance_prompt=None,
            tokenized_negative_guidance_prompt_mask=None,
            token_ar_mask=None,
            token_loss_mask=None,
        )
        namespace["_preprocessing"].preprocess_observation_pytorch = lambda obs, *, train, augment=augmented: (
            preprocess(obs, train=augment)
        )
        velocity = []
        handle = model.action_out_proj.register_forward_hook(
            lambda module, args, result, values=velocity: values.append(result)
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10
        )
        torch.manual_seed(71)
        upstream_loss, metrics = model(
            {"observation": observation, "actions": padded, "advantage": labels}, time=times, noise=noise
        )
        handle.remove()
        squared = (velocity[-1] - (noise - padded)).square()
        loss = upstream_loss if dimension == 32 else squared[..., :dimension][valid].mean()
        loss.backward()
        gradients = {
            key: array(parameter.grad)
            for key, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        saved = {
            "raw_state": array(raw_state),
            "raw_actions": array(raw_actions),
            "state": array(state),
            "actions": array(actions),
            "valid": array(valid),
            "noise": array(noise),
            "time": array(times),
            "route_noise": array(route_noise),
            "labels": array(labels),
            "tokens": array(observation.tokenized_prompt),
            "token_mask": array(observation.tokenized_prompt_mask),
            "positive_tokens": array(observation.tokenized_positive_guidance_prompt),
            "positive_mask": array(observation.tokenized_positive_guidance_prompt_mask),
            "velocity": array(velocity[-1]),
            "loss": array(loss),
            "grad_norm": array(norm),
            "time_features": array(
                namespace["create_sinusoidal_pos_embedding"](
                    times, 32, 4e-3, 4.0, device=times.device
                ).float()
            ),
            **{f"images/{key}": array(value) for key, value in images.items()},
        }
        np.savez_compressed(output / f"{name}_batch.npz", **saved)
        np.savez_compressed(output / f"{name}_gradients.npz", **gradients)
        np.savez_compressed(
            output / f"{name}_updated.npz", **{key: array(value) for key, value in model.state_dict().items()}
        )
        summaries[name] = {
            "action_dim": dimension,
            "augment": augmented,
            "loss": float(loss.detach()),
            "upstream_unmasked_loss": float(upstream_loss.detach()),
            "grad_norm": float(norm),
            "gradient_tensors": len(gradients),
            "routing": {key: metrics[key] for key in metrics if key.endswith("count")},
        }
    metadata = {
        "reference_commit": lock["commit"],
        "openpi_wheel_sha256": lock["external_sources"][0]["artifact_sha256"],
        "sources": {key: hashlib.sha256(value.encode()).hexdigest() for key, value in sources.items()},
        "torch": torch.__version__,
        "transformers": "4.53.2",
        "scope": "tiny FP32 CPU conformance; no pretrained-model or robot-quality claim",
        "test_adaptations": [
            "Tiny vision/text/expert widths and depths, plus a locally trained Gemma-compatible SentencePiece tokenizer",
            "Deterministic synthetic initial weights, images, actions, noise, times, and condition-routing draws",
            "Preprocessing augmentation explicitly enabled or disabled per case",
            "Dimension-32 cases use the original upstream loss; dimension-7 cases apply the Piper valid-element objective to upstream velocities",
            "CPU FP32 with nonzero learning rates, no warmup, and no distributed worker",
            "Outer PI0 checkpointing disabled; upstream expert retains its own forced training checkpointing",
        ],
        "optimizer": {
            "name": "AdamW",
            "learning_rate": 1e-5,
            "betas": [0.9, 0.95],
            "eps": 1e-8,
            "weight_decay": 1e-10,
            "grad_clip": 1.0,
        },
        "cases": summaries,
    }
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    generate(arguments.sources, arguments.output)
