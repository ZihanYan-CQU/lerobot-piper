# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

import json
import shutil
import time
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot.datasets.recap.artifacts import Artifact, inventory, seal_artifact
from lerobot.datasets.recap.snapshot import load_json, write_new_json
from lerobot.policies.pi05.rlinf.recap.configuration import LEGACY_NUMERICS, OPENPI_NUMERICS
from lerobot.policies.pi05.rlinf.recap.normalization import validate_normalization
from lerobot.policies.pi05.rlinf.recap.policy import RecapPI05Policy
from lerobot.policies.pi05.rlinf.recap.policy_checkpoint import load_policy_checkpoint
from lerobot.rl.recap.policy_training import (
    PolicyMixtureSampler,
    PolicyTrainConfig,
    cosine_factor,
    evaluate_policy,
    initialize_policy,
    policy_update,
    train_policy,
    validate_collection_policy,
)
from tests.datasets.recap.test_offline_stages import collection as collection  # noqa: F401
from tests.datasets.recap.test_policy import labeled as labeled, policy_config, tiny_network as tiny_network  # noqa: F401


@pytest.fixture
def initialization(tiny_network, collection, tmp_path):
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    root = tmp_path / "initial"
    root.mkdir()
    words = [
        "[PAD]",
        "[UNK]",
        "Task",
        ":",
        "State",
        "Action",
        "Advantage",
        "positive",
        "pick",
        "the",
        "cube",
        "and",
        "return",
        "home",
    ]
    backend = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]")
    tokenizer.save_pretrained(root / "tokenizer")
    cfg = policy_config(action_feature_names=["x", "y"], use_relative_actions=True)
    cfg.pi05.text_tokenizer_name = str(root / "tokenizer")
    policy = RecapPI05Policy(cfg)
    policy.config.pi05.save_pretrained(root)
    save_file(policy.base_policy.state_dict(), root / "model.safetensors")
    normalization = {
        "schema_version": 1,
        "use_relative_actions": True,
        "relative_exclude_joints": ["gripper"],
        "action_feature_names": ["x", "y"],
        "state_feature_names": ["x", "y"],
        "stats": {
            key: {"q01": [-200.0, -200.0], "q99": [200.0, 200.0]} for key in ("observation.state", "action")
        },
    }
    write_new_json(root / "normalization.json", normalization)
    config = PolicyTrainConfig(
        initial_checkpoint=str(root),
        tokenizer_path=str(root / "tokenizer"),
        normalization_path=str(root / "normalization.json"),
        steps=2,
        warmup_steps=0,
        batch_size=1,
        gradient_accumulation=2,
        learning_rate=1e-3,
        device="cpu",
        precision="float32",
        gradient_checkpointing=True,
        image_augmentation=False,
        checkpoint_interval=1,
        eval_interval=1,
        log_interval=1,
    )
    yield config, normalization
    torch.set_num_threads(previous)


def test_policy_config_and_scheduler_reject_ambiguous_settings(tmp_path):
    assert [cosine_factor(i, 2, 6) for i in (0, 1, 2, 4, 6)] == pytest.approx([0, 0.5, 1, 0.5, 0])
    for change in (
        {"steps": True},
        {"warmup_steps": 30000},
        {"learning_rate": float("nan")},
        {"source_weights": [0]},
        {"image_augmentation": "yes"},
    ):
        with pytest.raises(ValueError):
            PolicyTrainConfig("local", **change)
    config = tmp_path / "train.json"
    config.write_text(
        json.dumps(
            {"initial_checkpoint": "initial", "normalization_path": "stats.json", "tokenizer_path": "tokens"}
        )
    )
    loaded = PolicyTrainConfig.load(config)
    assert loaded.initial_checkpoint == str(tmp_path / "initial")
    assert loaded.normalization_path == str(tmp_path / "stats.json")
    config.write_text(json.dumps({"initial_checkpoint": "initial", "typo": 1}))
    with pytest.raises(ValueError, match="Unknown"):
        PolicyTrainConfig.load(config)


def test_partial_local_cli_overrides_keep_recap_defaults():
    import draccus
    from draccus.utils import ParsingError

    from lerobot.async_inference_local.shared.configs_recap import LocalRecapConfig
    from tests.mocks.mock_robot import MockRobotConfig  # noqa: F401

    data = {
        "robot": {"type": "mock_robot"},
        "pretrained_name_or_path": "local-recap",
        "task": "pick",
        "inference": {"device": "cpu"},
    }
    cfg = draccus.decode(LocalRecapConfig, data)
    assert cfg.inference.image_mode == "lerobot_float32"
    assert cfg.inference.precision_profile == "checkpoint" and not cfg.inference.compile_model
    with pytest.raises(ParsingError) as error:
        draccus.decode(LocalRecapConfig, {**data, "rtc": {"mode": "trained"}})
    assert "guided RTC" in str(error.value.__cause__)


def test_gradient_accumulation_uses_valid_element_count_not_microbatch_count():
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.0))
            self.config = SimpleNamespace(
                pi05=SimpleNamespace(chunk_size=4, action_feature=SimpleNamespace(shape=(1,)))
            )

        def forward(self, targets, **kwargs):
            return (self.weight - targets).square().mean(), {"valid_action_elements": targets.numel()}

    config = PolicyTrainConfig(
        "unused",
        steps=2,
        warmup_steps=0,
        batch_size=1,
        gradient_accumulation=2,
        device="cpu",
        precision="float32",
        grad_clip=100,
    )
    model = Toy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    info = policy_update(
        model, lambda x: x, iter([torch.tensor([1.0]), torch.tensor([3.0, 3.0, 3.0, 3.0])]), optimizer, config
    )
    assert model.weight.item() == pytest.approx(0.52)
    assert info["train_loss"] == pytest.approx(7.4)
    assert info["valid_action_elements"] == 5


@pytest.mark.parametrize("weights, probabilities", [(None, [1 / 11, 10 / 11]), ([1, 3], [1 / 31, 30 / 31])])
def test_source_sampling_matches_rlinf_length_weighted_mixture(weights, probabilities):
    # RLinf cce237c: ReCapMixtureDataset with balance_dataset_weights=True.
    # A raw source weight multiplies every eligible frame, not the whole source.
    indices = [object(), object()]
    dataset = SimpleNamespace(
        collection=SimpleNamespace(indices=indices),
        datasets=[SimpleNamespace(index=i) for i in indices],
        rows=[(0, i, False) for i in range(10)] + [(1, i, True) for i in range(100)],
    )
    sampler = PolicyMixtureSampler(dataset, 2000, 41, weights)
    assert (sampler.weights / sampler.weights.sum()).tolist() == pytest.approx(probabilities)
    rows = next(iter(sampler))
    expected = len(rows) * probabilities[0]
    std = (expected * (1 - probabilities[0])) ** 0.5
    assert abs(sum(i < 10 for i in rows) - expected) < 5 * std
    assert all(0 <= row < 110 for row in rows)
    assert rows == next(iter(sampler))
    with pytest.raises(ValueError, match="one entry"):
        PolicyMixtureSampler(dataset, 1, 1, [1])


def test_source_sampling_uses_collection_order_and_excludes_empty_sources():
    indices = [object() for _ in range(4)]
    dataset = SimpleNamespace(
        collection=SimpleNamespace(indices=indices),
        datasets=[SimpleNamespace(index=indices[3]), SimpleNamespace(index=indices[1])],
        rows=[(0, i, False) for i in range(10)] + [(1, i, True) for i in range(100)],
    )
    sampler = PolicyMixtureSampler(dataset, 2000, 41, [100, 3, 100, 1])
    assert sampler.weights.tolist() == [0, 300, 0, 10]
    assert all(0 <= row < 110 for row in next(iter(sampler)))
    dataset.rows = []
    with pytest.raises(ValueError, match="No training anchors"):
        PolicyMixtureSampler(dataset, 1, 41)


def test_numeric_contract_and_collection_reject_wrong_semantics(initialization, collection):
    config, normalization = initialization
    policy, _, _ = initialize_policy(collection, config)
    for change in (
        {"use_relative_actions": False},
        {"state_feature_names": ["y", "x"]},
        {"action_feature_names": ["y", "x"]},
    ):
        with pytest.raises(ValueError):
            validate_normalization({**normalization, **change}, policy.config)
    invalid = deepcopy(normalization)
    invalid["stats"]["action"]["q01"] = [float("nan"), 0]
    with pytest.raises(ValueError, match="finite"):
        validate_normalization(invalid, policy.config)
    bad_policy = replace(policy.config, pi05=replace(policy.config.pi05, chunk_size=5))
    with pytest.raises(ValueError, match="horizon"):
        validate_collection_policy(collection, bad_policy, normalization)


@pytest.fixture
def trained(initialization, collection, labeled, tmp_path):
    config, normalization = initialization
    returns, labels = labeled
    before = inventory(tmp_path / "initial")
    artifact = train_policy(
        collection, returns.root, labels.root, tmp_path / "policy-run", config, allow_test_model=True
    )
    assert before == inventory(tmp_path / "initial")
    checkpoint = artifact.root / artifact.manifest["metadata"]["latest_checkpoint"]
    return artifact, checkpoint, config, normalization


def test_real_training_checkpoint_and_next_iteration_are_self_contained(
    trained, collection, labeled, tmp_path
):
    artifact, checkpoint, config, _ = trained
    assert artifact.manifest["metadata"]["completed_steps"] == 2
    metadata = artifact.manifest["metadata"]
    assert metadata["source_sampling_rule"] == "source_weight_times_eligible_anchor_count"
    assert metadata["source_sampling_weights"] == metadata["source_eligible_anchors"]
    assert sum(metadata["source_eligible_anchors"]) > 0
    assert not (checkpoint / "config.json").exists()
    assert not (checkpoint / "model.safetensors").exists()
    with pytest.raises(ValueError, match="test_only"):
        load_policy_checkpoint(checkpoint)
    policy, processor, saved = load_policy_checkpoint(checkpoint, allow_test_model=True)
    stored_config = load_json(checkpoint / "recap_policy.json")
    assert stored_config["schema_version"] == 2
    assert stored_config["numerics_profile"] == policy.config.numerics_profile == OPENPI_NUMERICS
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    with pytest.raises((ValueError, FileNotFoundError, OSError)):
        PI05Policy.from_pretrained(checkpoint, config=policy.config.pi05, local_files_only=True)
    assert policy.base_policy.model.gradient_checkpointing_enabled
    from lerobot.datasets.recap.policy import RecapPolicyDataset

    returns, labels = labeled
    frames = RecapPolicyDataset(collection, returns.root, labels.root, split="train", allow_test_model=True)
    batch = processor([frames[0]])
    noise = torch.randn(1, 4, 4)
    prediction = policy.predict_action_chunk(batch, noise=noise)
    # Moving the initialization inputs proves reload uses the exported local assets.
    (tmp_path / "initial").rename(tmp_path / "initial-moved")
    restored, proc, _ = load_policy_checkpoint(checkpoint, allow_test_model=True)
    torch.testing.assert_close(
        restored.predict_action_chunk(proc([frames[0]]), noise=noise), prediction, rtol=0, atol=0
    )
    lines = [json.loads(line) for line in (artifact.root / "metrics.jsonl").read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["valid_action_elements"] > 0
    assert lines[-1]["validation"]["anchors"] > 0
    next_config = replace(
        config,
        initial_checkpoint=str(checkpoint),
        tokenizer_path=None,
        normalization_path=None,
        steps=1,
        gradient_checkpointing=False,
    )
    next_run = train_policy(
        collection, returns.root, labels.root, tmp_path / "next-run", next_config, allow_test_model=True
    )
    next_model, _, _ = load_policy_checkpoint(next_run.root / "checkpoint-00000001", allow_test_model=True)
    assert not next_model.base_policy.model.gradient_checkpointing_enabled
    assert next_model.config.numerics_profile == OPENPI_NUMERICS
    assert any(not torch.equal(p, next_model.state_dict()[n]) for n, p in policy.state_dict().items())
    assert Artifact.open(checkpoint, "policy_checkpoint").identity == saved.identity
    collection.assert_unchanged()


def test_schema1_checkpoint_keeps_legacy_inference_and_explicit_new_training_can_upgrade(
    trained, collection, tmp_path
):
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.pi05.rlinf.recap.modeling import RecapRLinfPI05Pytorch

    _, checkpoint, config, _ = trained
    before = inventory(checkpoint)
    legacy_path = tmp_path / "schema1-policy"
    shutil.copytree(checkpoint, legacy_path, ignore=shutil.ignore_patterns("manifest.json"))
    saved = load_json(legacy_path / "recap_policy.json")
    saved["schema_version"] = 1
    saved.pop("numerics_profile")
    (legacy_path / "recap_policy.json").write_text(json.dumps(saved))
    metadata = Artifact.open(checkpoint, "policy_checkpoint").manifest["metadata"]
    artifact = seal_artifact(legacy_path, "policy_checkpoint", metadata)
    legacy, legacy_processor, _ = load_policy_checkpoint(legacy_path, allow_test_model=True)
    assert legacy.config.numerics_profile == legacy_processor.config.numerics_profile == LEGACY_NUMERICS
    assert type(legacy.base_policy) is PI05Policy
    inputs = {
        "observation.state": torch.tensor([1.0, 2.0]),
        "task": "pick the cube and return home",
        "observation.images.front": torch.full((3, 8, 8), 0.5),
    }
    batch = legacy_processor.prepare_observations([inputs])
    noise = torch.randn(1, 4, 4)
    prediction = legacy.predict_action_chunk(batch, noise=noise)
    ordinary = PI05Policy(deepcopy(legacy.config.pi05))
    ordinary.load_state_dict(legacy.base_policy.state_dict(), strict=True)
    routed = legacy._route_inputs(batch, torch.ones(1, dtype=torch.bool))
    torch.testing.assert_close(ordinary.predict_action_chunk(routed, noise=noise), prediction, rtol=0, atol=0)
    next_config = replace(
        config, initial_checkpoint=str(legacy_path), tokenizer_path=None, normalization_path=None
    )
    upgraded, processor, _ = initialize_policy(collection, next_config, allow_test_model=True)
    assert upgraded.config.numerics_profile == processor.config.numerics_profile == OPENPI_NUMERICS
    assert isinstance(upgraded.base_policy.model, RecapRLinfPI05Pytorch)
    for name, tensor in legacy.state_dict().items():
        torch.testing.assert_close(upgraded.state_dict()[name], tensor, rtol=0, atol=0)
    retained, _, _ = initialize_policy(
        collection,
        replace(next_config, numerics_profile=LEGACY_NUMERICS),
        allow_test_model=True,
    )
    assert retained.config.numerics_profile == LEGACY_NUMERICS
    artifact.assert_unchanged()
    assert inventory(checkpoint) == before


@pytest.mark.parametrize("profile", [None, "unknown", True])
def test_training_rejects_unknown_numerics_profile(profile):
    with pytest.raises(ValueError, match="numerics_profile"):
        PolicyTrainConfig(initial_checkpoint="unused", numerics_profile=profile)


def test_validation_restores_rng_mode_and_uses_same_noise(initialization, collection, labeled):
    from lerobot.datasets.recap.policy import RecapPolicyDataset
    from lerobot.rl.recap.training import data_loader

    config, _ = initialization
    policy, processor, _ = initialize_policy(collection, config)
    returns, labels = labeled
    frames = RecapPolicyDataset(
        collection, returns.root, labels.root, split="validation", allow_test_model=True
    )
    loader = data_loader(frames, batch_size=2)
    policy.train()
    rng = torch.get_rng_state().clone()
    first = evaluate_policy(policy, processor, loader, config)
    assert policy.training and torch.equal(rng, torch.get_rng_state())
    assert first == evaluate_policy(policy, processor, loader, config)
    assert first["anchors"] == len(frames)
    assert evaluate_policy(policy, processor, [], config) is None


def test_checkpoint_tampering_is_rejected_before_model_load(trained):
    _, checkpoint, _, _ = trained
    path = checkpoint / "normalization.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="changed"):
        load_policy_checkpoint(checkpoint, allow_test_model=True)


def test_export_ordinary_statistics_and_fail_if_inverse_disagrees(initialization, collection, tmp_path):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.rl.recap.policy_cli import export_normalization

    config, normalization = initialization
    policy, _, _ = initialize_policy(collection, config)
    pre, post = make_pre_post_processors(policy.config.pi05, dataset_stats=normalization["stats"])
    pre.save_pretrained(config.initial_checkpoint, config_filename="policy_preprocessor.json")
    post.save_pretrained(config.initial_checkpoint, config_filename="policy_postprocessor.json")
    path = export_normalization(
        collection, config.initial_checkpoint, config.tokenizer_path, tmp_path / "exported.json"
    )
    assert load_json(path) == normalization
    with pytest.raises(FileExistsError):
        export_normalization(collection, config.initial_checkpoint, config.tokenizer_path, path)
    from lerobot.processor import UnnormalizerProcessorStep

    inverse = next(step for step in post.steps if isinstance(step, UnnormalizerProcessorStep))
    inverse._tensor_stats["action"]["q99"] = torch.tensor([201.0, 200.0])
    post.save_pretrained(config.initial_checkpoint, config_filename="policy_postprocessor.json")
    with pytest.raises(ValueError, match="inverse statistics"):
        export_normalization(
            collection, config.initial_checkpoint, config.tokenizer_path, tmp_path / "bad.json"
        )
    assert not (tmp_path / "bad.json").exists()


def test_bf16_augmented_training_keeps_fp32_parameters(initialization, collection, labeled, tmp_path):
    config, _ = initialization
    returns, labels = labeled
    config = replace(config, precision="bfloat16", image_augmentation=True, steps=1)
    run = train_policy(
        collection, returns.root, labels.root, tmp_path / "augmented", config, allow_test_model=True
    )
    policy, _, _ = load_policy_checkpoint(run.root / "checkpoint-00000001", allow_test_model=True)
    assert all(p.dtype == torch.float32 and torch.isfinite(p).all() for p in policy.parameters())


def test_resealed_checkpoint_with_inconsistent_protocol_is_rejected(trained):
    artifact, checkpoint, _, _ = trained
    metadata = deepcopy(Artifact.open(checkpoint, "policy_checkpoint").manifest["metadata"])
    metadata["protocol"]["value"]["include_state"] = True
    seal_artifact(checkpoint, "policy_checkpoint", metadata)
    with pytest.raises(ValueError, match="protocol"):
        load_policy_checkpoint(checkpoint, allow_test_model=True)


def test_train_rejects_test_labels_before_creating_output(initialization, collection, labeled, tmp_path):
    config, _ = initialization
    returns, labels = labeled
    with pytest.raises(ValueError, match="test_only"):
        train_policy(collection, returns.root, labels.root, tmp_path / "blocked", config)
    assert not (tmp_path / "blocked").exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable in this execution environment")
def test_cuda_policy_training_and_inference_precision_profiles(initialization, collection, labeled, tmp_path):
    from lerobot.datasets.recap.policy import RecapPolicyDataset

    config, _ = initialization
    returns, labels = labeled
    config = replace(config, device="cuda:0", precision="bfloat16", image_augmentation=True, steps=1)
    run = train_policy(
        collection, returns.root, labels.root, tmp_path / "cuda-policy", config, allow_test_model=True
    )
    frames = RecapPolicyDataset(
        collection, returns.root, labels.root, split="validation", allow_test_model=True
    )
    for profile in ("checkpoint", "lerobot", "openpi"):
        policy, proc, _ = load_policy_checkpoint(
            run.root / "checkpoint-00000001",
            device="cuda:0",
            precision_profile=profile,
            allow_test_model=True,
        )
        batch = proc([frames[0]])
        normalized = policy.predict_action_chunk(batch)
        actions = proc.postprocess(normalized)
        assert actions.shape == (1, 4, 2) and torch.isfinite(actions).all()
        assert policy.config.pi05.precision_profile == profile
    torch.cuda.synchronize()


def test_real_local_and_remote_engines_use_positive_condition_and_reanchor(trained, monkeypatch, tmp_path):
    from dataclasses import fields

    from lerobot.async_inference.server import policy_server_conditioned_recap as remote
    from lerobot.async_inference.shared.helpers import RemotePolicyConfig
    from lerobot.async_inference.shared.image_transport import prepare_remote_observation
    from lerobot.async_inference.shared.metadata_recap import validate_policy_identity
    from lerobot.async_inference_local.control.intervention import PositionIntervention
    from lerobot.async_inference_local.inference import engine_recap
    from lerobot.async_inference_local.recording.correction import DaggerDatasetConfig
    from lerobot.async_inference_local.runtime.collection_recap import load_collection_policy
    from lerobot.async_inference_local.shared.collection_recap import LocalCollectionRecapConfig
    from lerobot.async_inference_local.shared.configs import InferenceConfig
    from lerobot.async_inference_local.shared.configs_recap import LocalRecapConfig
    from lerobot.async_inference_local.shared.types import Observation, PlanSlice, Prefix, Request
    from lerobot.policies.rtc import RTCConfig
    from lerobot.teleoperators.xtrainer_leader import XTrainerLeaderConfig
    from tests.mocks.mock_robot import MockRobotConfig

    _, checkpoint, _, normalization = trained

    def test_load(path, **kwargs):
        return load_policy_checkpoint(path, allow_test_model=True, **kwargs)

    monkeypatch.setattr(engine_recap, "load_policy_checkpoint", test_load)
    monkeypatch.setattr(remote, "load_policy_checkpoint", test_load)
    cfg = LocalRecapConfig(
        robot=MockRobotConfig(),
        pretrained_name_or_path=str(checkpoint),
        task="pick the cube and return home",
        inference=InferenceConfig(
            device="cpu",
            precision_profile="checkpoint",
            compile_model=False,
            image_mode="lerobot_float32",
            warmup_runs=0,
        ),
        rtc=RTCConfig(execution_horizon=2),
        actions_per_chunk=4,
        fps=10,
        rename_map={"observation.images.camera": "observation.images.front"},
    )
    collection_config = LocalCollectionRecapConfig(
        **{field.name: getattr(cfg, field.name) for field in fields(cfg)},
        policy_kind="conditioned",
        intervention=PositionIntervention(XTrainerLeaderConfig(), 1.0),
        dataset=DaggerDatasetConfig(repo_id="test/conditioned", root=tmp_path / "next-round"),
    )
    engine = load_collection_policy(
        collection_config, {"x": float, "y": float, "camera": (8, 16, 3)}, ["x", "y"]
    )
    raw = {"x": 0.2, "y": 0.3, "camera": np.arange(8 * 16 * 3, dtype=np.uint8).reshape(8, 16, 3)}
    observation = Observation(1, time.monotonic(), time.monotonic(), raw)
    request = Request(1, observation, Prefix(0, ()), cfg.task, time.monotonic())
    torch.manual_seed(55)
    first = engine.predict(request, 0)
    assert first.chunk.cpu.shape == (4, 2) and np.isfinite(first.chunk.cpu).all()
    assert engine.prepare(raw, cfg.task)["observation.images.camera"].shape == (1, 3, 8, 16)
    # RECAP's paired processor must retain the current raw state for RTC prefix reanchoring.
    shifted = {**raw, "x": 0.8, "y": -0.1}
    engine.preprocessor(engine.prepare(shifted, cfg.task))
    prefix = Prefix(0, (PlanSlice(first.chunk, 0, 4),))
    normalized = engine._model_prefix(prefix)
    expected = (first.chunk.absolute - torch.tensor([0.8, -0.1])) / 200
    torch.testing.assert_close(normalized, expected, atol=2e-7, rtol=1e-5)
    second_request = Request(
        1, Observation(2, time.monotonic(), time.monotonic(), shifted), prefix, cfg.task, time.monotonic()
    )
    second = engine.predict(second_request, 0.1)
    assert np.isfinite(second.chunk.cpu).all()
    engine.reset()
    assert engine.relative.get_cached_state() is None

    server = remote.PolicyServerConditionedRecap(
        remote.PolicyServerConditionedRecapConfig(
            host="localhost", port=9999, fps=10, rtc=RTCConfig(execution_horizon=2)
        )
    )
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
        "observation.images.camera": {
            "dtype": "image",
            "shape": (8, 16, 3),
            "names": ["height", "width", "channels"],
        },
    }
    specs = RemotePolicyConfig("pi05", str(checkpoint), features, 4, "cpu", cfg.rename_map)
    server._load_or_reuse_policy(specs)
    server._setup = SimpleNamespace(action_feature_names=("x", "y"))
    server._configure_policy_rtc()
    identity = validate_policy_identity(server.recap_policy_identity)
    assert identity["model_version"] == Artifact.open(checkpoint, "policy_checkpoint").identity
    assert engine.policy_identity["model_version"] == identity["model_version"]
    assert engine.policy_identity["identity_source"] == "local_checkpoint_files"
    # Drivers can deliver a frame at a different resolution from their advertised RGB mode.
    changed = {**raw, "camera": raw["camera"][::2, 1::2]}
    remote_input = prepare_remote_observation(
        {**changed, "task": cfg.task}, features, server.policy_image_features
    )
    torch.testing.assert_close(
        engine.prepare(changed, cfg.task)["observation.images.camera"],
        remote_input["observation.images.camera"],
        rtol=0,
        atol=0,
    )
    # Same raw RGB, same seed and same positive condition must agree across engines.
    batch = server.preprocessor(
        prepare_remote_observation({**raw, "task": cfg.task}, features, server.policy_image_features)
    )
    torch.manual_seed(55)
    output = server.postprocessor(
        server.policy.predict_action_chunk(batch, inference_delay=0, prev_chunk_left_over=None)
    )
    torch.testing.assert_close(output[0], first.chunk.absolute, atol=0, rtol=0)
    with pytest.raises(ValueError, match="state.*order"):
        engine_recap.LocalRecapEngine(
            replace(cfg, state_keys=["y", "x"]), {"x": float, "y": float, "camera": (8, 16, 3)}, ["x", "y"]
        )
    for cameras in ({"camera": (8, 16, 3), "extra": (8, 16, 3)}, {"camera": (8, 16, 1)}):
        remote_features = {"observation.state": features["observation.state"]}
        remote_features.update(
            {f"observation.images.{name}": {"shape": shape} for name, shape in cameras.items()}
        )
        with pytest.raises(ValueError, match="cameras"):
            server._load_or_reuse_policy(replace(specs, lerobot_features=remote_features))
        with pytest.raises(ValueError, match="cameras"):
            engine_recap.LocalRecapEngine(cfg, {"x": float, "y": float, **cameras}, ["x", "y"])
