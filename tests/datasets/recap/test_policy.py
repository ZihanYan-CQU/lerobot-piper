# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

from copy import deepcopy
from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.datasets.recap.artifacts import create_output, seal_artifact
from lerobot.datasets.recap.policy import RecapPolicyDataset
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.rlinf.recap.configuration import RecapPolicyConfig
from lerobot.policies.pi05.rlinf.recap.policy import (
    POSITIVE_MASK,
    POSITIVE_TOKENS,
    RecapPI05Policy,
    conditional_routes,
)
from lerobot.policies.pi05.rlinf.recap.policy_processor import RecapPolicyProcessor
from lerobot.rl.recap.advantages import advantage_labels
from lerobot.rl.recap.returns import ReturnTargets
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE
from tests.datasets.recap.test_offline_stages import collection as collection  # noqa: F401


def policy_config(**kwargs):
    return RecapPolicyConfig(
        PI05Config(
            device="cpu",
            backend="rlinf",
            chunk_size=4,
            n_action_steps=2,
            num_inference_steps=2,
            max_action_dim=4,
            max_state_dim=4,
            input_features={
                OBS_STATE: PolicyFeature(FeatureType.STATE, (2,)),
                "observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 224, 224)),
            },
            output_features={ACTION: PolicyFeature(FeatureType.ACTION, (2,))},
            **kwargs,
        )
    )


class Tokenizer:
    pad_token_id = 0

    def __call__(self, prompts, **kwargs):
        self.prompts = prompts
        assert kwargs == {"padding": False, "truncation": False, "return_attention_mask": False}
        return {"input_ids": [[1, *(ord(char) + 2 for char in prompt)] for prompt in prompts]}


def processor(config=None):
    stats = {key: {"q01": [-2.0, -2.0], "q99": [2.0, 2.0]} for key in (OBS_STATE, ACTION)}
    return RecapPolicyProcessor(config or policy_config(), Tokenizer(), stats)


def samples():
    obs = {
        OBS_STATE: torch.tensor([0.0, 1.0]),
        "observation.images.front": torch.full((3, 8, 8), 0.5),
        "task": "pick_cube\nand return home",
        "success": True,
        "value": 0.0,
    }
    return [
        {
            "model_inputs": deepcopy(obs),
            "action": torch.tensor([[0.2, 0.4], [0.3, 0.5], [50.0, 50.0], [50.0, 50.0]]),
            "action_loss_mask": torch.tensor([True, True, False, False]),
            "positive": label,
            "metadata": {
                "outcome": "success",
                "frame_index": 12,
                "protocol_fingerprint": policy_config().protocol.fingerprint(),
            },
        }
        for label in (True, False)
    ]


@pytest.fixture
def tiny_network(monkeypatch):
    pytest.importorskip("transformers")
    from lerobot.policies.pi05.rlinf import gemma, siglip

    monkeypatch.setattr(gemma, "PALIGEMMA_VOCAB_SIZE", 512)
    monkeypatch.setattr(gemma, "get_config", lambda _: gemma.Config(32, 2, 64, 8, 1, 4))
    monkeypatch.setattr(
        siglip,
        "_decode_variant",
        lambda _: {"width": 32, "depth": 2, "num_heads": 4, "mlp_dim": 64, "patch_size": (14, 14)},
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"backend": "lerobot"},
        {"use_rlt": True},
        {"rtc_training_max_delay": 1},
        {"empty_cameras": -1},
        {"n_action_steps": 0},
    ],
)
def test_explicit_config_rejects_incompatible_paths(overrides):
    with pytest.raises(ValueError):
        replace(policy_config(), pi05=replace(policy_config().pi05, **overrides))


def test_pinned_positive_only_routing_keeps_negative_samples():
    positive = torch.tensor([True, True, True, True, False, False])
    random = torch.tensor([0.0, 0.1, 0.10001, 0.99, 0.2, 0.99])
    assert conditional_routes(positive, 0.1, random).tolist() == [False, False, True, True, False, False]
    with pytest.raises(ValueError, match="boolean"):
        conditional_routes(positive.float(), 0.1)
    with pytest.raises(ValueError, match="uniform"):
        conditional_routes(positive, 0.1, torch.full((6,), float("nan")))


def test_guidance_precedes_state_normalization_and_metadata_stays_out():
    proc = processor()
    data = samples()
    original = deepcopy(data)
    batch = proc(data)
    assert proc.tokenizer.prompts == [
        "Task: pick cube and return home, State: 127 191;\nAction: ",
        "Task: pick cube and return home, State: 127 191;\nAction: ",
        "Task: pick cube and return home Advantage: positive, State: 127 191;\nAction: ",
        "Task: pick cube and return home Advantage: positive, State: 127 191;\nAction: ",
    ]
    assert set(batch) == {
        OBS_STATE,
        "observation.images.front",
        ACTION,
        OBS_LANGUAGE_TOKENS,
        OBS_LANGUAGE_ATTENTION_MASK,
        POSITIVE_TOKENS,
        POSITIVE_MASK,
        "positive",
        "action_loss_mask",
    }
    assert batch["positive"].tolist() == [True, False]
    assert batch["action_loss_mask"].tolist() == [[True, True, False, False]] * 2
    torch.testing.assert_close(batch[ACTION][0, 0], torch.tensor([0.1, 0.2]))
    assert torch.count_nonzero(batch[ACTION][:, 2:]) == 0
    assert data[0]["model_inputs"]["task"] == original[0]["model_inputs"]["task"]
    torch.testing.assert_close(data[0][ACTION], original[0][ACTION])
    inferred = proc.prepare_observations([data[0]["model_inputs"]])
    assert ACTION not in inferred and "positive" not in inferred
    torch.testing.assert_close(inferred[POSITIVE_TOKENS], batch[POSITIVE_TOKENS][:1])


def test_relative_action_normalization_and_inverse_share_current_state():
    proc = processor(policy_config(use_relative_actions=True, action_feature_names=["joint", "gripper"]))
    data = samples()
    data[0]["model_inputs"][OBS_STATE] = torch.tensor([0.5, 1.0])
    batch = proc([data[0]])
    torch.testing.assert_close(batch[ACTION][0, 0], torch.tensor([-0.15, 0.2]))
    restored = proc.postprocess(batch[ACTION])
    torch.testing.assert_close(restored[:, :2], data[0][ACTION][None, :2])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))],
)
def test_mixed_image_sizes_match_existing_pi05_preprocessing(tiny_network, dtype, device):
    cfg = policy_config()
    cfg.pi05.device = device
    wrist = "observation.images.wrist"
    cfg.pi05.input_features[wrist] = PolicyFeature(FeatureType.VISUAL, (3, 224, 224))
    proc = processor(cfg)
    base = RecapPI05Policy(cfg).to(device).base_policy
    data = []
    for index, (height, width) in enumerate(((8, 16), (17, 9), (224, 224), (257, 463))):
        sample = deepcopy(samples()[index % 2])
        image = torch.linspace(0, 1, 3 * height * width).reshape(3, height, width).to(dtype)
        sample["model_inputs"]["observation.images.front"] = image
        sample["model_inputs"][wrist] = image.transpose(1, 2)
        data.append(sample)
    original = deepcopy(data)
    # Use the unchanged PI05 model's single-image path as the reference, including
    # device placement, float32 conversion, centered padding and [-1, 1] scaling.
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        batch = proc(data)
        actual, masks = base._preprocess_images(batch)
        for row, sample in enumerate(data):
            observation = sample["model_inputs"]
            raw = {key: observation[key][None] for key in cfg.pi05.image_features}
            expected, expected_masks = base._preprocess_images(raw)
            single = proc.prepare_observations([observation])
            for camera, key in enumerate(cfg.pi05.image_features):
                assert batch[key].shape == (len(data), 3, 224, 224)
                assert batch[key].dtype == torch.float32 and batch[key].device.type == device
                torch.testing.assert_close(actual[camera][row : row + 1], expected[camera], rtol=0, atol=0)
                torch.testing.assert_close(batch[key][row : row + 1], single[key], rtol=0, atol=0)
                torch.testing.assert_close(masks[camera][row : row + 1], expected_masks[camera])
                torch.testing.assert_close(
                    observation[key], original[row]["model_inputs"][key], rtol=0, atol=0
                )


@pytest.mark.parametrize("invalid", ["nan", "out_of_range", "integer", "channels", "empty"])
def test_processor_validates_raw_images_before_resize(invalid):
    data = samples()
    # An isolated invalid pixel could disappear through interpolation/clamping.
    image = torch.zeros(3, 257, 463)
    if invalid == "nan":
        image[0, 1, 1] = float("nan")
    elif invalid == "out_of_range":
        image[0, 1, 1] = 2.0
    elif invalid == "integer":
        image = image.to(torch.uint8)
    elif invalid == "channels":
        image = image[:2]
    else:
        image = image[:, :0]
    data[0]["model_inputs"]["observation.images.front"] = image
    with pytest.raises(ValueError, match="observations.*observation.images.front"):
        processor()(data)


@pytest.mark.parametrize("saved_features", [False, True])
def test_processor_omits_declared_placeholders_but_requires_real_cameras(saved_features):
    cfg = policy_config(empty_cameras=2)
    if saved_features:
        cfg.pi05.validate_features()  # Saved checkpoints already contain these features.
    original_features = deepcopy(cfg.pi05.input_features)
    proc = processor(cfg)
    data = samples()
    # Placeholder payloads must never turn an empty view into a valid camera.
    data[0]["model_inputs"]["observation.images.empty_camera_0"] = torch.full((3, 8, 8), float("nan"))
    batch = proc(data)
    assert not (cfg.empty_camera_keys & batch.keys())
    inference = proc.prepare_observations([data[0]["model_inputs"]])
    assert not (cfg.empty_camera_keys & inference.keys())
    assert cfg.pi05.input_features == original_features
    missing = deepcopy(data[0]["model_inputs"])
    del missing["observation.images.front"]
    with pytest.raises(ValueError, match="Missing required.*observation.images.front"):
        proc.prepare_observations([missing])


def test_prompt_overflow_and_missing_statistics_fail_closed():
    data = samples()
    data[0]["model_inputs"]["task"] = "a" * 200
    with pytest.raises(ValueError, match="exceeds"):
        processor()(data)
    with pytest.raises(ValueError, match="statistics"):
        RecapPolicyProcessor(policy_config(), Tokenizer(), {})
    data = samples()
    data[0]["positive"] = None
    with pytest.raises(ValueError, match="boolean"):
        processor()(data)
    data = samples()
    data[0]["action_loss_mask"] = torch.ones(4)
    with pytest.raises(ValueError, match="mask"):
        processor()(data)
    data = samples()
    data[0]["metadata"]["protocol_fingerprint"] = "another-task-boundary"
    with pytest.raises(ValueError, match="protocol"):
        processor()(data)
    data = samples()
    data[0]["action"] = torch.ones(3, 2)
    with pytest.raises(ValueError, match="horizon"):
        processor()([data[0]])


@pytest.fixture
def labeled(collection, tmp_path):
    targets = ReturnTargets(collection)
    returns = targets.export(tmp_path / "policy-returns")
    values = [{**identity, "value": -0.5} for identity in targets.identities]
    rows, statistics = advantage_labels(collection, targets, values)
    destination = create_output(tmp_path / "policy-labels", collection.input_paths)
    # Deliberately reverse physical order: association must use original identity.
    pq.write_table(pa.Table.from_pylist(values[::-1]), destination / "values.parquet")
    pq.write_table(pa.Table.from_pylist(rows[::-1]), destination / "advantages.parquet")
    metadata = {
        **collection.metadata(),
        **statistics,
        "returns_artifact_id": returns.identity,
        "value_checkpoint_id": "sha256:" + "1" * 64,
        "value_checkpoint_step": 1,
        "model_profile": "test_only",
        "inference_precision": "float32",
    }
    artifact = seal_artifact(destination, "advantages", metadata)
    return returns, artifact


def test_policy_dataset_joins_original_frames_keeps_negatives_and_home(collection, labeled):
    returns, labels = labeled
    frames = RecapPolicyDataset(collection, returns.root, labels.root, split="train", allow_test_model=True)
    assert [frames[i]["metadata"]["frame_index"] for i in range(len(frames))] == [11, 12, 13, 14]
    assert [frames[i]["positive"] for i in range(len(frames))] == [False, False, False, True]
    assert frames[-1]["action_loss_mask"].tolist() == [True, False, False, False]
    batch = processor()([frames[i] for i in range(len(frames))])
    assert batch["positive"].tolist() == [False, False, False, True]
    frames.assert_unchanged()
    with pytest.raises(ValueError, match="test_only"):
        RecapPolicyDataset(collection, returns.root, labels.root, split="train")


@pytest.mark.parametrize(
    "change", ["indicator", "missing", "duplicate", "split", "threshold", "protocol", "returns", "scale"]
)
def test_policy_dataset_rejects_even_resealed_inconsistent_labels(collection, labeled, change):
    returns, labels = labeled
    path = labels.root / "advantages.parquet"
    rows = pq.read_table(path).to_pylist()
    meta = deepcopy(labels.manifest["metadata"])
    if change == "indicator":
        rows[0]["positive"] = not rows[0]["positive"]
    elif change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows[-1] = rows[0]
    elif change == "split":
        rows[0]["split"] = "train"
    elif change == "threshold":
        meta["threshold"] += 1
    elif change == "protocol":
        meta["protocol_fingerprint"] = "old-include-state-true"
    elif change == "returns":
        meta["returns_artifact_id"] = "another-run"
    elif change == "scale":
        meta["return_scale"] *= 2
    pq.write_table(pa.Table.from_pylist(rows), path)
    seal_artifact(labels.root, "advantages", meta)
    with pytest.raises(ValueError, match="rows|incompatible"):
        RecapPolicyDataset(collection, returns.root, labels.root, split="train", allow_test_model=True)


@pytest.mark.parametrize("checkpointing", [False, True])
def test_real_network_mask_removes_invalid_target_influence_and_gradients(tiny_network, checkpointing):
    torch.manual_seed(31)
    policy = RecapPI05Policy(policy_config(gradient_checkpointing=checkpointing))
    batch = processor()(samples())
    batch[ACTION] = batch[ACTION].detach().requires_grad_()
    noise = torch.randn(2, 4, 4)
    time = torch.tensor([0.3, 0.6])
    routing = torch.tensor([0.9, 0.9])
    loss, metrics = policy(batch, noise=noise, time=time, random_values=routing)
    loss.backward()
    assert torch.isfinite(loss)
    assert (batch[ACTION].grad[:, :2].abs().sum((1, 2)) > 0).all()  # Includes the negative sample.
    assert batch[ACTION].grad[:, 2:].count_nonzero() == 0
    gradients = {name: p.grad.clone() for name, p in policy.named_parameters() if p.grad is not None}
    assert any("action_out_proj" in name and grad.abs().sum() > 0 for name, grad in gradients.items())
    assert any("llm" in name and grad.abs().sum() > 0 for name, grad in gradients.items())
    assert policy.base_policy.model.action_out_proj.weight.grad[2:].count_nonzero() == 0
    changed = {**batch, ACTION: batch[ACTION].detach().clone()}
    changed[ACTION][:, 2:] = float("nan")
    policy.zero_grad(set_to_none=True)
    second, _ = policy(changed, noise=noise, time=time, random_values=routing)
    torch.testing.assert_close(second, loss, rtol=0, atol=0)
    second.backward()
    for name, p in policy.named_parameters():
        if name in gradients:
            torch.testing.assert_close(p.grad, gradients[name], rtol=0, atol=0)
    assert metrics["negative_label_count"] == metrics["negative_unconditional_count"] == 1
    assert metrics["positive_conditional_count"] == 1 and metrics["valid_action_elements"] == 8
    with pytest.raises(ValueError, match="nonempty"):
        policy({**batch, "action_loss_mask": torch.zeros(2, 4, dtype=torch.bool)})


def test_full_valid_loss_matches_existing_flow_and_scale_one_positive_sampling(tiny_network):
    torch.manual_seed(16)
    policy = RecapPI05Policy(policy_config())
    data = samples()
    for sample in data:
        sample["action_loss_mask"] = torch.ones(4, dtype=torch.bool)
    batch = processor()(data)
    noise, time = torch.randn(2, 4, 4), torch.tensor([0.3, 0.6])
    # Force the positive label to drop its condition; both samples must use the
    # unconditioned backbone, just as the pinned RLinf routing specifies.
    loss, metrics = policy(batch, noise=noise, time=time, random_values=torch.zeros(2))
    images, masks = policy.base_policy._preprocess_images(batch)
    expected = policy.base_policy.model(
        images,
        masks,
        batch[OBS_LANGUAGE_TOKENS],
        batch[OBS_LANGUAGE_ATTENTION_MASK],
        policy.base_policy.prepare_action(batch),
        noise,
        time,
    )[..., :2].mean()
    torch.testing.assert_close(loss, expected)
    assert metrics["positive_unconditional_count"] == 1 and metrics["positive_conditional_count"] == 0
    original_tokens = batch[OBS_LANGUAGE_TOKENS].clone()
    actual = policy.predict_action_chunk(batch, noise=noise)
    positive_batch = {
        **batch,
        OBS_LANGUAGE_TOKENS: batch[POSITIVE_TOKENS],
        OBS_LANGUAGE_ATTENTION_MASK: batch[POSITIVE_MASK],
    }
    expected_actions = policy.base_policy.predict_action_chunk(positive_batch, noise=noise)
    torch.testing.assert_close(actual, expected_actions, rtol=0, atol=0)
    assert actual.shape == (2, 4, 2) and torch.isfinite(actual).all()
    torch.testing.assert_close(batch[OBS_LANGUAGE_TOKENS], original_tokens)


def test_reviewed_dataset_to_actual_policy_optimizer_and_local_initialization(
    collection, labeled, tiny_network, tmp_path
):
    from safetensors.torch import save_file

    returns, labels = labeled
    frames = RecapPolicyDataset(collection, returns.root, labels.root, split="train", allow_test_model=True)
    policy = RecapPI05Policy(policy_config())
    batch = processor()([frames[i] for i in range(len(frames))])
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3)
    before = policy.base_policy.model.action_out_proj.weight.detach().clone()
    loss, _ = policy(batch)
    loss.backward()
    optimizer.step()
    assert not torch.equal(before, policy.base_policy.model.action_out_proj.weight)
    assert all(torch.isfinite(p).all() for p in policy.parameters())
    # Initialization reads an ordinary local checkpoint; no RECAP save/export
    # format or full trainer is claimed by this component test.
    root = tmp_path / "ordinary-base"
    root.mkdir()
    save_file(policy.base_policy.state_dict(), root / "model.safetensors")
    restored = RecapPI05Policy.from_pretrained(root, policy.config)
    for name, value in policy.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)
    frames.assert_unchanged()


def test_empty_camera_config_works_with_real_training_and_sampling(tiny_network):
    cfg = policy_config(empty_cameras=1)
    cfg.pi05.validate_features()
    proc = processor(cfg)
    policy = RecapPI05Policy(cfg)
    batch = proc(samples())
    images, masks = policy.base_policy._preprocess_images(batch)
    assert len(images) == 2 and masks[0].all() and not masks[1].any()
    assert (images[1] == -1).all()
    loss, _ = policy(batch)
    loss.backward()
    assert torch.isfinite(loss)
    actions = policy.predict_action_chunk(batch)
    assert actions.shape == (2, 4, 2) and torch.isfinite(actions).all()


@pytest.mark.parametrize("relative", [False, True])
def test_single_action_queue_keeps_generation_reference_through_refill_and_reset(tiny_network, relative):
    cfg = policy_config(use_relative_actions=relative, action_feature_names=["joint", "gripper"])
    policy, proc = RecapPI05Policy(cfg), processor(cfg)
    observations = [sample["model_inputs"] for sample in samples()]
    observations[1][OBS_STATE] = torch.tensor([-0.5, 0.2])
    batch = proc.prepare_observations(observations)
    noise = torch.randn(2, 4, 4, generator=torch.Generator().manual_seed(71))
    expected = proc.postprocess(policy.predict_action_chunk(batch, noise=noise))
    with pytest.raises(TypeError, match="postprocessor"):
        policy.select_action(batch)  # The old normalized-queue API must not silently persist.
    actual_first = policy.select_action(batch, postprocessor=proc.postprocess, noise=noise)
    torch.testing.assert_close(actual_first, expected[:, 0], rtol=0, atol=0)

    # New preprocessing updates the raw reference while the original chunk has
    # one queued action left. Before the fix this adds 0.4/-0.2 to the joint.
    observations[0][OBS_STATE] += torch.tensor([0.4, 0.3])
    observations[1][OBS_STATE] += torch.tensor([-0.2, 0.1])
    next_batch = proc.prepare_observations(observations)
    second = policy.select_action(next_batch, postprocessor=proc.postprocess, noise=-noise)
    torch.testing.assert_close(second, expected[:, 1], rtol=0, atol=0)

    # Once consumed, a new chunk must use the latest state and new sampling noise.
    expected_refill = proc.postprocess(policy.predict_action_chunk(next_batch, noise=-noise))
    refilled = policy.select_action(next_batch, postprocessor=proc.postprocess, noise=-noise)
    torch.testing.assert_close(refilled, expected_refill[:, 0], rtol=0, atol=0)

    # Reset while a chunk is pending; no old action may cross the episode boundary.
    policy.reset()
    observations[0][OBS_STATE] += 0.25
    reset_batch = proc.prepare_observations(observations)
    expected_reset = proc.postprocess(policy.predict_action_chunk(reset_batch, noise=noise))
    reset_action = policy.select_action(reset_batch, postprocessor=proc.postprocess, noise=noise)
    torch.testing.assert_close(reset_action, expected_reset[:, 0], rtol=0, atol=0)


def test_single_action_queue_rejects_bad_outputs_and_batch_changes(tiny_network):
    cfg = policy_config(use_relative_actions=True, action_feature_names=["joint", "gripper"])
    policy, proc = RecapPI05Policy(cfg), processor(cfg)
    observations = [sample["model_inputs"] for sample in samples()]
    batch = proc.prepare_observations(observations)
    with pytest.raises(TypeError, match="postprocessor"):
        policy.select_action(batch, postprocessor=None)
    for bad in (lambda chunk: chunk[:, 0], lambda chunk: torch.full_like(chunk, float("nan"))):
        with pytest.raises(ValueError, match="finite tensor matching"):
            policy.select_action(batch, postprocessor=bad)
    # Failed postprocessing must leave the queue empty and allow a valid retry.
    policy.select_action(batch, postprocessor=proc.postprocess)
    smaller_batch = proc.prepare_observations(observations[:1])
    with pytest.raises(ValueError, match="batch size changed"):
        policy.select_action(smaller_batch, postprocessor=proc.postprocess)
    policy.reset()
    action = policy.select_action(smaller_batch, postprocessor=proc.postprocess)
    assert action.shape == (1, 2) and torch.isfinite(action).all()


def test_single_action_queue_preserves_rtc_restriction(tiny_network):
    from lerobot.policies.rtc import RTCConfig

    cfg = policy_config(rtc_config=RTCConfig(enabled=True))
    policy, proc = RecapPI05Policy(cfg), processor(cfg)
    batch = proc.prepare_observations([samples()[0]["model_inputs"]])
    with pytest.raises(ValueError, match="RTC requires predict_action_chunk"):
        policy.select_action(batch, postprocessor=proc.postprocess)
