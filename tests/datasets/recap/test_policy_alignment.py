# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Compare the actual RECAP path against independently generated RLinf outputs."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.rlinf.checkpoint import to_rlinf_state_dict
from lerobot.policies.pi05.rlinf.recap.configuration import (
    LEGACY_NUMERICS,
    OPENPI_NUMERICS,
    RecapPolicyConfig,
)
from lerobot.policies.pi05.rlinf.recap.policy import POSITIVE_MASK, POSITIVE_TOKENS, RecapPI05Policy
from lerobot.policies.pi05.rlinf.recap.policy_processor import RecapPolicyProcessor
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures/recap_policy"


def load_arrays(name):
    with np.load(FIXTURES / name, allow_pickle=False) as arrays:
        return {key: torch.from_numpy(value.copy()) for key, value in arrays.items()}


@pytest.fixture
def alignment_model(monkeypatch):
    transformers = pytest.importorskip("transformers", minversion="5.4")
    from lerobot.policies.pi05.rlinf import gemma, siglip

    monkeypatch.setattr(gemma, "PALIGEMMA_VOCAB_SIZE", 512)
    monkeypatch.setattr(gemma, "get_config", lambda _: gemma.Config(32, 2, 64, 8, 1, 4))
    monkeypatch.setattr(
        siglip,
        "_decode_variant",
        lambda _: {"width": 16, "depth": 2, "num_heads": 2, "mlp_dim": 32, "patch_size": (32, 32)},
    )
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    tokenizer = transformers.AutoTokenizer.from_pretrained(FIXTURES / "tokenizer", local_files_only=True)
    initial = to_rlinf_state_dict(load_arrays("initial.npz"))

    def make(dimension, *, relative=False, statistics=None, numerics_profile=OPENPI_NUMERICS):
        config = RecapPolicyConfig(
            PI05Config(
                device="cpu",
                backend="rlinf",
                dtype="float32",
                chunk_size=4,
                n_action_steps=4,
                max_action_dim=32,
                max_state_dim=32,
                empty_cameras=1,
                use_relative_actions=relative,
                action_feature_names=[*(f"joint_{i}" for i in range(dimension - 1)), "gripper"],
                input_features={
                    OBS_STATE: PolicyFeature(FeatureType.STATE, (dimension,)),
                    "observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 224, 224)),
                    "observation.images.wrist": PolicyFeature(FeatureType.VISUAL, (3, 224, 224)),
                },
                output_features={ACTION: PolicyFeature(FeatureType.ACTION, (dimension,))},
            ),
            numerics_profile=numerics_profile,
        )
        model = RecapPI05Policy(config)
        model.base_policy.model.load_state_dict(initial, strict=True)
        if statistics is None:
            statistics = {
                key: {"q01": [-1.0] * dimension, "q99": [1.0] * dimension} for key in (OBS_STATE, ACTION)
            }
        return model, RecapPolicyProcessor(config, tokenizer, statistics)

    try:
        yield make
    finally:
        torch.set_num_threads(previous)


def processed_batch(processor, reference):
    tasks = [" pick_cube\nand return home ", "pick cube and return home", "pick_cube and return home"]
    samples = [
        {
            "model_inputs": {
                OBS_STATE: reference["raw_state"][i],
                "task": task,
                "observation.images.front": reference["images/base_0_rgb"][i] / 2 + 0.5,
                "observation.images.wrist": reference["images/left_wrist_0_rgb"][i] / 2 + 0.5,
            },
            "action": reference["raw_actions"][i],
            "positive": bool(reference["labels"][i]),
            "action_loss_mask": reference["valid"][i],
            "metadata": {"protocol_fingerprint": processor.config.protocol.fingerprint()},
        }
        for i, task in enumerate(tasks)
    ]
    batch = processor(samples)
    torch.testing.assert_close(batch[OBS_STATE], reference["state"], rtol=0, atol=0)
    for local, expected in (
        (OBS_LANGUAGE_TOKENS, "tokens"),
        (OBS_LANGUAGE_ATTENTION_MASK, "token_mask"),
        (POSITIVE_TOKENS, "positive_tokens"),
        (POSITIVE_MASK, "positive_mask"),
    ):
        torch.testing.assert_close(batch[local], reference[expected], rtol=0, atol=0)
    torch.testing.assert_close(batch[ACTION], reference["actions"], rtol=0, atol=0)
    return batch


@pytest.mark.parametrize("case", ["full", "masked", "augmented", "time_boundary"])
def test_policy_forward_gradients_and_adamw_match_independent_rlinf(case, alignment_model):
    metadata = json.loads((FIXTURES / "manifest.json").read_text())["cases"][case]
    reference = load_arrays(f"{case}_batch.npz")
    model, processor = alignment_model(metadata["action_dim"])
    batch = processed_batch(processor, reference)
    before = model.base_policy.model.action_out_proj.weight.detach().clone()
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10
    )
    velocities = []
    time_features = []
    time_handle = model.base_policy.model.time_mlp_in.register_forward_pre_hook(
        lambda module, args: time_features.append(args[0].detach().clone())
    )
    handle = model.base_policy.model.action_out_proj.register_forward_hook(
        lambda module, args, result: velocities.append(result)
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        loss, metrics = model(
            batch,
            noise=reference["noise"],
            time=reference["time"],
            random_values=reference["route_noise"],
            augment=metadata["augment"],
            wrist_camera_keys=("observation.images.wrist",),
        )
    handle.remove()
    time_handle.remove()
    torch.testing.assert_close(time_features[0], reference["time_features"], rtol=0, atol=0)
    torch.testing.assert_close(velocities[-1], reference["velocity"], rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(loss, reference["loss"], rtol=2e-5, atol=1e-6)
    assert [
        metrics[key]
        for key in (
            "positive_conditional_count",
            "positive_unconditional_count",
            "negative_unconditional_count",
        )
    ] == [1, 1, 1]
    loss.backward()
    expected_gradients = to_rlinf_state_dict(load_arrays(f"{case}_gradients.npz"))
    gradients = {
        name: parameter.grad
        for name, parameter in model.base_policy.model.named_parameters()
        if parameter.grad is not None
    }
    assert gradients.keys() == expected_gradients.keys()
    gradient_error = max(
        float((gradient - expected_gradients[name]).abs().max()) for name, gradient in gradients.items()
    )
    for name, actual in gradients.items():
        torch.testing.assert_close(actual, expected_gradients[name], rtol=3e-4, atol=1e-6, msg=name)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    torch.testing.assert_close(norm, reference["grad_norm"], rtol=2e-4, atol=2e-6)
    optimizer.step()
    assert (model.base_policy.model.action_out_proj.weight.detach() - before).abs().max() > 1e-6
    expected_weights = to_rlinf_state_dict(load_arrays(f"{case}_updated.npz"))
    update_error = 0.0
    for name, actual in model.base_policy.model.state_dict().items():
        error = (actual.detach() - expected_weights[name]).abs()
        update_error = max(update_error, float(error.max()))
        torch.testing.assert_close(actual, expected_weights[name], rtol=0, atol=1e-6, msg=name)
    print(
        json.dumps(
            {
                "case": case,
                "loss_error": float((loss.detach() - reference["loss"]).abs()),
                "velocity_max_error": float((velocities[-1].detach() - reference["velocity"]).abs().max()),
                "gradient_max_error": gradient_error,
                "update_max_error": update_error,
                "time_feature_max_error": float((time_features[0] - reference["time_features"]).abs().max()),
            }
        )
    )


def test_raw_images_relative_actions_and_tokens_match_reference_contract(alignment_model):
    reference = load_arrays("preprocessing.npz")
    stats = {
        key: {"q01": reference[f"{prefix}_q01"].tolist(), "q99": reference[f"{prefix}_q99"].tolist()}
        for key, prefix in ((OBS_STATE, "state"), (ACTION, "action"))
    }
    model, processor = alignment_model(7, relative=True, statistics=stats)
    tasks = [" pick_cube\nand return home ", "pick cube and return home", "pick_cube and return home"]
    samples = [
        {
            "model_inputs": {
                OBS_STATE: reference["raw_state"][i],
                "task": task,
                **{
                    f"observation.images.{key}": reference[f"raw_image/{i}/{key}"]
                    for key in ("front", "wrist")
                },
            },
            "action": reference["raw_actions"][i],
            "action_loss_mask": torch.ones(4, dtype=torch.bool),
            "positive": True,
            "metadata": {"protocol_fingerprint": processor.config.protocol.fingerprint()},
        }
        for i, task in enumerate(tasks)
    ]
    batch = processor(samples)
    torch.testing.assert_close(batch[OBS_STATE], reference["normalized_state"], rtol=0, atol=0)
    torch.testing.assert_close(batch[ACTION], reference["normalized_actions"], rtol=0, atol=0)
    for key, expected in [
        (OBS_LANGUAGE_TOKENS, "tokens"),
        (OBS_LANGUAGE_ATTENTION_MASK, "token_mask"),
        (POSITIVE_TOKENS, "positive_tokens"),
        (POSITIVE_MASK, "positive_mask"),
    ]:
        torch.testing.assert_close(batch[key], reference[expected], rtol=0, atol=0)
    images, masks = model.base_policy._preprocess_images(batch)
    for camera, key in enumerate(("front", "wrist")):
        for row in range(3):
            torch.testing.assert_close(
                images[camera][row], reference[f"signed_image/{row}/{key}"], rtol=0, atol=7e-7
            )
        assert masks[camera].all()
    assert not masks[2].any() and torch.all(images[2] == -1)
    restored = processor.postprocess(batch[ACTION])
    torch.testing.assert_close(restored, reference["restored_actions"], rtol=0, atol=5e-7)
    torch.testing.assert_close(restored, reference["raw_actions"], rtol=0, atol=5e-7)


def test_quantile_bin_boundary_matches_upstream_tokens(alignment_model):
    reference = load_arrays("preprocessing.npz")
    stats = {
        key: {"q01": reference[f"{prefix}_q01"].tolist(), "q99": reference[f"{prefix}_q99"].tolist()}
        for key, prefix in ((OBS_STATE, "state"), (ACTION, "action"))
    }
    _, processor = alignment_model(7, statistics=stats)
    observation = {
        OBS_STATE: reference["boundary_state"],
        "task": "pick cube",
        "observation.images.front": reference["raw_image/0/front"],
        "observation.images.wrist": reference["raw_image/0/wrist"],
    }
    batch = processor.prepare_observations([observation])
    torch.testing.assert_close(batch[OBS_STATE][0], reference["boundary_upstream_state"], rtol=0, atol=0)
    upstream = reference["boundary_upstream_state"].numpy()
    bins = np.linspace(-1, 1, 257)[:-1]
    assert (np.digitize(upstream, bins) - 1).tolist() == [127] * 7
    assert (np.digitize(batch[OBS_STATE][0].numpy(), bins) - 1).tolist() == [127] * 7
    actual = batch[OBS_LANGUAGE_TOKENS][0]
    expected = reference["boundary_upstream_tokens"]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert "State: " + " ".join(["127"] * 7) in processor.tokenizer.decode(actual, skip_special_tokens=True)
    assert "State: " + " ".join(["127"] * 7) in processor.tokenizer.decode(expected, skip_special_tokens=True)


def test_trainer_accumulation_matches_independent_reference_update(alignment_model):
    from lerobot.rl.recap.policy_training import PolicyTrainConfig, policy_update

    reference = load_arrays("masked_batch.npz")
    model, processor = alignment_model(7)
    batch = processed_batch(processor, reference)

    class FixedInputs(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.policy = model
            self.config = model.config
            self.index = 0

        def forward(self, microbatch, **kwargs):
            row = slice(self.index, self.index + 1)
            self.index += 1
            return self.policy(
                microbatch,
                noise=reference["noise"][row],
                time=reference["time"][row],
                random_values=reference["route_noise"][row],
                **kwargs,
            )

    config = PolicyTrainConfig(
        initial_checkpoint="unused",
        steps=1,
        warmup_steps=0,
        batch_size=1,
        gradient_accumulation=3,
        device="cpu",
        precision="float32",
        image_augmentation=False,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10
    )
    iterator = iter([{key: value[i : i + 1] for key, value in batch.items()} for i in range(3)])
    metrics = policy_update(FixedInputs(), lambda value: value, iterator, optimizer, config)
    # Microbatches have 28, 14, and 7 valid elements. A mean of microbatch
    # means would fail this comparison against the upstream full-batch graph.
    assert metrics["valid_action_elements"] == 49
    assert metrics["train_loss"] == pytest.approx(float(reference["loss"]), abs=1e-6)
    assert metrics["grad_norm"] == pytest.approx(float(reference["grad_norm"]), abs=2e-6)
    assert [
        metrics[key]
        for key in (
            "positive_conditional_count",
            "positive_unconditional_count",
            "negative_unconditional_count",
        )
    ] == [1, 1, 1]
    expected = to_rlinf_state_dict(load_arrays("masked_updated.npz"))
    for name, parameter in model.base_policy.model.state_dict().items():
        torch.testing.assert_close(parameter, expected[name], rtol=0, atol=1e-6, msg=name)


def test_zero_and_small_quantile_ranges_and_padded_inverse_match_upstream():
    from lerobot.configs import NormalizationMode
    from lerobot.policies.pi05.rlinf.recap.normalization import (
        OpenPIQuantileNormalizer,
        OpenPIQuantileUnnormalizer,
    )

    reference = load_arrays("preprocessing.npz")
    kwargs = {
        "features": {ACTION: PolicyFeature(FeatureType.ACTION, (4,))},
        "norm_map": {FeatureType.ACTION: NormalizationMode.QUANTILES},
        "stats": {ACTION: {key: reference[f"edge_{key}"] for key in ("q01", "q99")}},
    }
    normalizer, inverse = OpenPIQuantileNormalizer(**kwargs), OpenPIQuantileUnnormalizer(**kwargs)
    result = normalizer._apply_transform(reference["edge_raw"], ACTION, FeatureType.ACTION)
    torch.testing.assert_close(result, reference["edge_normalized"], rtol=0, atol=0)
    restored = inverse._apply_transform(reference["edge_padded"], ACTION, FeatureType.ACTION, inverse=True)
    torch.testing.assert_close(restored, reference["edge_restored"], rtol=0, atol=0)
    assert torch.isfinite(result).all() and torch.isfinite(restored).all()


def test_legacy_profile_retains_ordinary_pi05_numerics(alignment_model):
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.pi05.rlinf.modeling import RLinfPI05Pytorch
    from lerobot.processor import NormalizerProcessorStep

    reference = load_arrays("preprocessing.npz")
    stats = {
        key: {"q01": reference[f"{prefix}_q01"].tolist(), "q99": reference[f"{prefix}_q99"].tolist()}
        for key, prefix in ((OBS_STATE, "state"), (ACTION, "action"))
    }
    model, processor = alignment_model(7, statistics=stats, numerics_profile=LEGACY_NUMERICS)
    assert type(model.base_policy) is PI05Policy
    assert type(model.base_policy.model) is RLinfPI05Pytorch
    normalizer = next(
        step for step in processor.numeric_preprocessor.steps if isinstance(step, NormalizerProcessorStep)
    )
    assert type(normalizer) is NormalizerProcessorStep
    batch = processor.prepare_observations(
        [
            {
                OBS_STATE: reference["boundary_state"],
                "task": "pick cube",
                "observation.images.front": reference["raw_image/0/front"],
                "observation.images.wrist": reference["raw_image/0/wrist"],
            }
        ]
    )
    torch.testing.assert_close(batch[OBS_STATE], torch.zeros(1, 7), rtol=0, atol=0)
    assert "State: " + " ".join(["128"] * 7) in processor.tokenizer.decode(
        batch[OBS_LANGUAGE_TOKENS][0], skip_special_tokens=True
    )
