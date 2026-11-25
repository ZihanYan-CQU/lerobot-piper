# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from lerobot.datasets.recap.artifacts import Artifact, create_output, seal_artifact
from lerobot.datasets.recap.collection import PreparedCollection
from lerobot.datasets.recap.reader import RecapDataIndex
from lerobot.datasets.recap.snapshot import fingerprint
from lerobot.datasets.recap.windows import EpisodeWindows
from lerobot.policies.pi05.rlinf.recap.processor import (
    RecapValueProcessor,
    augment_images,
    resize_image,
    task_prefix,
)
from lerobot.policies.pi05.rlinf.recap.value import categorical_loss, project_targets
from lerobot.rl.recap.advantages import advantage_labels, label_advantages
from lerobot.rl.recap.configs import RecapProtocolConfig, RewardRecipe
from lerobot.rl.recap.returns import ReturnTargets, episode_returns, load_returns
from lerobot.rl.recap.training import ValueTrainConfig, precision_context, train_value


@pytest.fixture
def collection(source, review, protocol, tmp_path):
    prepared = RecapDataIndex(source, review, protocol, action_horizon=4).export(tmp_path / "prepared")
    return PreparedCollection([(source.root, prepared)])


def numeric_collection(specs):
    """Small numeric episodes for independently checkable N-step examples."""
    episodes, identities = [], []
    for number, (length, split, outcome) in enumerate(specs):
        episode = SimpleNamespace(
            start=0,
            stop=length,
            review=SimpleNamespace(outcome=outcome, start_frame_inclusive=100, split=split),
            windows=EpisodeWindows(
                np.ones(length, bool),
                np.zeros(length),
                np.zeros(length),
                np.arange(length) / 10,
                fps=10,
                max_gap_factor=2,
            ),
        )
        episodes.append(episode)
        identities.extend(
            {
                "dataset_snapshot_id": "numeric-fixture",
                "rollout_id": f"episode-{number}",
                "episode_index": number,
                "frame_index": 100 + i,
                "split": split,
            }
            for i in range(length)
        )
    return SimpleNamespace(
        protocol=RecapProtocolConfig(),
        indices=[SimpleNamespace(episodes=episodes)],
        rows=list(range(len(identities))),
        identity_row=identities.__getitem__,
    )


@pytest.mark.parametrize(
    "outcome, expected", [("success", [-3, -2, -1, 0]), ("failure", [-303, -302, -301, -300])]
)
def test_terminal_reward_replaces_step_and_mc_counts_recorded_frames(outcome, expected):
    rewards, returns = episode_returns(4, outcome, RewardRecipe())
    assert returns.tolist() == expected
    assert rewards.tolist() == [-1, -1, -1, expected[-1]]


def test_crop_home_pause_and_heldout_clipping_do_not_change_training_scale(collection, tmp_path):
    targets = ReturnTargets(collection)
    assert targets.scale == 13
    assert targets.returns.tolist() == list(range(-13, 1)) + list(range(-312, -299))
    assert targets.identities[0]["frame_index"] == 1
    assert targets.identities[13]["frame_index"] == 14
    assert targets.rows()[4]["return"] == -9  # Paused original frame 5 is retained.
    assert targets.rows()[13]["task_terminal"]
    assert targets.statistics()["splits"] == {
        "train": {"frames": 14, "clipped": 0},
        "validation": {"frames": 13, "clipped": 13},
        "test": {"frames": 0, "clipped": 0},
    }
    artifact = targets.export(tmp_path / "returns")
    loaded, same = load_returns(artifact.root, collection)
    assert loaded.identity == artifact.identity and same.rows() == targets.rows()
    collection.assert_unchanged()
    with pytest.raises(FileExistsError):
        targets.export(artifact.root)
    with pytest.raises(ValueError, match="outside"):
        targets.export(collection.indices[0].source.root / "labels")


@pytest.mark.parametrize("specs", [[(1, "train", "success")], [(4, "validation", "failure")]])
def test_degenerate_or_missing_training_scale_fails(specs):
    with pytest.raises(ValueError, match="scale|Training"):
        ReturnTargets(numeric_collection(specs))


def test_collection_requires_current_protocol_and_untampered_prepared_masks(collection):
    audit_path = collection.prepared[0] / "audit.json"
    audit = json.loads(audit_path.read_text())
    audit["protocol"]["value"]["include_state"] = True
    audit_path.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="include_state"):
        PreparedCollection([(collection.indices[0].source.root, collection.prepared[0])])


def test_returns_cli_resolves_collection_relative_paths(collection, tmp_path, capsys):
    from lerobot.rl.recap.cli import main

    manifest = tmp_path / "collection.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "sources": [
                    {"dataset_root": "source", "prepared_dir": "prepared"},
                ],
            }
        )
    )
    output = tmp_path / "cli-returns"
    main(["returns", "--collection", str(manifest), "--output", str(output)])
    result = json.loads(capsys.readouterr().out)
    assert result["artifact_id"] == Artifact.open(output, "returns").identity
    collection.assert_unchanged()


def test_collection_rejects_duplicate_episodes_and_modified_masks(collection):
    pair = (collection.indices[0].source.root, collection.prepared[0])
    with pytest.raises(ValueError, match="twice"):
        PreparedCollection([pair, pair])
    path = pair[1] / "frames.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[0]["action_loss_mask"][0] = not rows[0]["action_loss_mask"][0]
    pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises(ValueError, match="frames/masks"):
        PreparedCollection([pair])


def test_return_loading_joins_identity_and_detects_tampering(collection, tmp_path):
    targets = ReturnTargets(collection)
    destination = create_output(tmp_path / "permuted", collection.input_paths)
    pq.write_table(pa.Table.from_pylist(list(reversed(targets.rows()))), destination / "returns.parquet")
    seal_artifact(destination, "returns", {**collection.metadata(), **targets.statistics()})
    assert load_returns(destination, collection)[1].rows() == targets.rows()
    with (destination / "returns.parquet").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        load_returns(destination, collection)


def test_advantages_use_true_terminal_and_training_only_percentile():
    collection = numeric_collection([(12, "train", "success"), (15, "validation", "failure")])
    targets = ReturnTargets(collection)
    values = [{**identity, "value": -0.5} for identity in targets.identities]
    rows, statistics = advantage_labels(collection, targets, list(reversed(values)))
    # t=0: ten -1 rewards, plus V(s10)-V(s0), all scaled by TRAIN minimum -11.
    assert rows[0]["advantage"] == pytest.approx(-10 / 11)
    assert rows[0]["bootstrap_frame_index"] == 110
    assert not rows[0]["n_step_terminal"]
    # t=2 reaches the true end: nine -1 rewards then success 0, no bootstrap.
    assert rows[2]["advantage"] == pytest.approx(-9 / 11 + 0.5)
    assert rows[2]["bootstrap_value"] == 0 and rows[2]["bootstrap_frame_index"] is None
    assert rows[-1]["advantage"] == pytest.approx(-300 / 11 + 0.5)  # Never clip N-step rewards.
    expected = np.percentile([row["advantage"] for row in rows[:12]], 70, method="linear")
    assert statistics["threshold"] == expected and statistics["training_anchor_count"] == 12
    changed_values = [
        {**row, "value": -0.99 if row["split"] == "validation" else row["value"]} for row in values
    ]
    assert advantage_labels(collection, targets, changed_values)[1]["threshold"] == expected


def test_masks_are_null_labels_and_interventions_are_not_forced_positive(collection):
    targets = ReturnTargets(collection)
    values = [{**identity, "value": -0.5} for identity in targets.identities]
    rows, statistics = advantage_labels(collection, targets, values)
    training = rows[:14]
    assert [row["frame_index"] for row in training if row["n_step_valid"]] == [11, 12, 13, 14]
    assert statistics["training_anchor_count"] == 4
    assert all(row["positive"] is None and row["advantage"] is None for row in training[:10])
    # These are all human-control frames in the source; the weaker anchors stay negative.
    assert training[-4]["positive"] is False and training[-1]["positive"] is True
    assert not training[9]["n_step_terminal"]  # The gap is not an artificial terminal.


def test_percentile_ties_are_inclusive_and_bad_values_fail():
    collection = numeric_collection([(12, "train", "success")])
    targets = ReturnTargets(collection)
    values = [
        {**identity, "value": float(targets.normalized[i])} for i, identity in enumerate(targets.identities)
    ]
    rows, statistics = advantage_labels(collection, targets, values)
    assert statistics["threshold"] == pytest.approx(0)
    assert rows[-1]["positive"] is True
    values[0]["value"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        advantage_labels(collection, targets, values)
    with pytest.raises(ValueError, match="duplicated"):
        advantage_labels(collection, targets, values[1:] + [values[1]])

    tied = numeric_collection([(1, "train", "failure"), (1, "train", "success")])
    targets = ReturnTargets(tied)
    values = [
        {**identity, "value": float(targets.normalized[i])} for i, identity in enumerate(targets.identities)
    ]
    rows, statistics = advantage_labels(tied, targets, values)
    assert statistics["threshold"] == 0 and all(row["positive"] for row in rows)


def test_no_valid_training_anchor_cannot_fit_a_threshold(collection):
    targets = ReturnTargets(collection)
    for index in collection.indices:
        for episode in index.episodes:
            if episode.review.split == "train":
                episode.windows.run_end[:] = np.arange(len(episode.windows.run_end))
    with pytest.raises(ValueError, match="No valid"):
        advantage_labels(
            collection, targets, [{**identity, "value": -0.5} for identity in targets.identities]
        )


def test_projection_preserves_two_neighbours_and_finite_gradients():
    targets = torch.tensor([-1.2, -0.9975, -0.5, 0, 0.1])
    projected = project_targets(targets)
    assert torch.allclose(projected.sum(-1), torch.ones(5))
    assert projected[1, :2].tolist() == pytest.approx([0.5, 0.5], abs=1e-5)
    assert projected[0, 0] == projected[2, 100] == projected[3, 200] == projected[4, 200] == 1
    logits = torch.zeros(5, 201, requires_grad=True)
    loss = categorical_loss(logits, targets)
    loss.backward()
    assert torch.isfinite(logits.grad).all() and loss.item() == pytest.approx(np.log(201))
    with pytest.raises(ValueError, match="finite"):
        project_targets(torch.tensor([float("nan")]))


def test_text_and_image_preprocessing_match_reference_contract():
    assert task_prefix("  Pick_Cube!\n") == "Task: pick cube."
    image = resize_image(torch.ones(3, 4, 8), 8)
    assert torch.all(image[:, :2] == -1) and torch.all(image[:, 2:6] == 1)
    with pytest.raises(ValueError, match="finite"):
        resize_image(torch.full((3, 8, 8), float("nan")), 8)


def test_color_augmentation_matches_pinned_value_and_openpi_outputs():
    # Independently evaluated on CPU from RLinf cce237c's
    # BaseMultiViewImageProcessor.apply_augmentations and its installation pin
    # rlinf-openpi==0.1.1's preprocess_observation_pytorch; both give these RGBs.
    images = torch.tensor([[0.1, 0.2, 0.3], [0.6, 0.7, 0.8]])[:, :, None, None]
    images = images.expand(-1, -1, 16, 16) * 2 - 1
    expected = torch.tensor(
        [[-0.7435276508, -0.6008984447, -0.4582691789], [0.2542263269, 0.3968555927, 0.5394847393]]
    )[:, :, None, None].expand_as(images)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        actual = augment_images(images, wrist=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=2e-7)


@pytest.mark.parametrize("camera", ["observation.images.front", "observation.images.wrist"])
def test_value_training_augmentation_is_independent_of_other_images_in_batch(camera):
    processor = RecapValueProcessor(
        SimpleNamespace(encode=lambda text, **kwargs: [1]), [camera], image_size=16, max_tokens=4
    )
    first = {camera: torch.linspace(0.05, 0.35, 3 * 16 * 16).reshape(3, 16, 16), "task": "pick cube"}
    second = {camera: torch.full((3, 16, 16), 0.8), "task": "pick cube"}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        mixed = processor([first, second], train=True)["images"][camera]
        torch.manual_seed(0)
        repeated = processor([first, first], train=True)["images"][camera]
    torch.testing.assert_close(mixed[0], repeated[0], rtol=0, atol=0)


@pytest.fixture
def tiny_value():
    transformers = pytest.importorskip("transformers", minversion="5.4")
    tokenizers = pytest.importorskip("tokenizers")
    from lerobot.policies.pi05.rlinf.recap.value import RecapValueModel

    torch.manual_seed(9)
    vision = transformers.SiglipVisionModel(
        transformers.SiglipVisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            image_size=8,
            patch_size=4,
        )
    )
    text = transformers.Gemma3TextModel(
        transformers.Gemma3TextConfig(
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
    )
    expert = transformers.GemmaConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=8,
    )
    model = RecapValueModel(vision, text, expert, profile="test_only")
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(
            {
                "[PAD]": 0,
                "[UNK]": 1,
                "Task": 2,
                ":": 3,
                "pick": 4,
                "the": 5,
                "cube": 6,
                "and": 7,
                "return": 8,
                "home": 9,
                ".": 10,
            },
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]"
    )
    processor = RecapValueProcessor(tokenizer, ["observation.images.front"], image_size=8, max_tokens=16)
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield model, processor
    torch.set_num_threads(previous)


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_real_transformers_cache_gradients_padding_and_input_allowlist(tiny_value, precision):
    model, processor = tiny_value
    samples = [
        {
            "observation.images.front": torch.rand(3, 8, 8),
            "task": "pick the cube",
            "observation.state": torch.tensor([99]),
        },
        {"observation.images.front": torch.rand(3, 8, 8), "task": "pick the cube and return home"},
    ]
    batch = processor(samples)
    assert set(batch) == {"images", "input_ids", "attention_mask"}
    with precision_context("cpu", precision):
        output = model(**batch)
        loss = categorical_loss(output["logits"], torch.tensor([-0.75, -0.25]))
    loss.backward()
    for name in (
        "vision.vision_model.embeddings.patch_embedding.weight",
        "projector.weight",
        "text.layers.0.self_attn.k_proj.weight",
        "text.layers.0.self_attn.v_proj.weight",
        "expert.layers.0.self_attn.q_proj.weight",
        "value_head.weight",
        "cls.weight",
    ):
        gradient = dict(model.named_parameters())[name].grad
        assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0, name
    model.eval()
    with torch.no_grad():
        before = model(**batch)["values"]
        batch["input_ids"][~batch["attention_mask"]] = 31
        after = model(**batch)["values"]
        assert torch.allclose(before, after, atol=1e-7)
        samples[0].update(outcome="failure", frame_index=9000, **{"observation.state": torch.tensor([-99])})
        assert torch.allclose(before, model(**processor(samples))["values"], atol=1e-7)


def test_hf5_adaptation_matches_independent_hf4_forward_and_backward_oracle(tiny_value):
    from .value_reference import fill_reference_weights, reference_inputs

    model, _ = tiny_value
    fill_reference_weights(model.named_parameters())
    reference = json.loads(
        (Path(__file__).resolve().parents[2] / "fixtures/recap_value/transformers4_oracle.json").read_text()
    )
    output = model(**reference_inputs())
    assert torch.allclose(output["logits"], torch.tensor(reference["logits"]), atol=2e-6, rtol=2e-5)
    assert torch.allclose(output["values"], torch.tensor(reference["values"]), atol=1e-7)
    categorical_loss(output["logits"], torch.tensor([-0.75, -0.25])).backward()
    for name, expected in reference["gradient_abs_sums"].items():
        actual = dict(model.named_parameters())[name].grad.abs().sum().item()
        assert actual == pytest.approx(expected, rel=2e-4, abs=1e-7), name


def test_value_all_gradients_and_adamw_update_match_independent_hf4(tiny_value):
    from .value_reference import fill_reference_weights, reference_inputs

    model, _ = tiny_value
    fill_reference_weights(model.named_parameters())
    before = model.value_head.weight.detach().clone()
    fixture = Path(__file__).resolve().parents[2] / "fixtures/recap_value/transformers4_step.npz"
    with np.load(fixture, allow_pickle=False) as arrays:
        expected = {key: torch.from_numpy(value.copy()) for key, value in arrays.items()}
    output = model(**reference_inputs())
    loss = categorical_loss(output["logits"], torch.tensor([-0.75, -0.25]))
    torch.testing.assert_close(loss, expected["loss"], rtol=1e-6, atol=1e-6)
    loss.backward()
    gradients = {
        name: parameter.grad for name, parameter in model.named_parameters() if parameter.grad is not None
    }
    assert {f"gradient/{name}" for name in gradients} == {
        key for key in expected if key.startswith("gradient/")
    }
    for name, gradient in gradients.items():
        torch.testing.assert_close(gradient, expected[f"gradient/{name}"], rtol=2e-4, atol=2e-7, msg=name)
    gradient_error = max(
        float((gradient - expected[f"gradient/{name}"]).abs().max()) for name, gradient in gradients.items()
    )
    head, backbone = [], []
    for name, parameter in model.named_parameters():
        (head if name.startswith(("cls.", "value_head.")) else backbone).append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": 5e-5}, {"params": head, "lr": 1e-4}],
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=1e-10,
    )
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    torch.testing.assert_close(norm, expected["grad_norm"], rtol=2e-4, atol=1e-7)
    optimizer.step()
    assert (model.value_head.weight.detach() - before).abs().max() > 1e-6
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, expected[f"updated/{name}"], rtol=0, atol=1e-6, msg=name)
    print(
        json.dumps(
            {
                "case": "value",
                "loss_error": float((loss.detach() - expected["loss"]).abs()),
                "gradient_max_error": gradient_error,
                "update_max_error": max(
                    float((parameter.detach() - expected[f"updated/{name}"]).abs().max())
                    for name, parameter in model.named_parameters()
                ),
            }
        )
    )


def test_local_pretrained_load_rejects_missing_tensors(tiny_value, tmp_path):
    from safetensors.torch import load_file, save_file
    from transformers import Gemma3ForCausalLM

    from lerobot.policies.pi05.rlinf.recap.value import load_local_backbone

    model, _ = tiny_value
    directory = tmp_path / "vision"
    model.vision.save_pretrained(directory)
    restored = load_local_backbone(type(model.vision), directory)
    assert torch.equal(
        restored.vision_model.embeddings.patch_embedding.weight,
        model.vision.vision_model.embeddings.patch_embedding.weight,
    )
    weights_path = directory / "model.safetensors"
    weights = load_file(weights_path)
    weights.pop("vision_model.embeddings.patch_embedding.weight")
    save_file(weights, weights_path)
    with pytest.raises(ValueError, match="Incomplete pretrained"):
        load_local_backbone(type(model.vision), directory)
    language = Gemma3ForCausalLM(model.text.config)
    language.save_pretrained(tmp_path / "text")
    restored_text = load_local_backbone(Gemma3ForCausalLM, tmp_path / "text")
    assert torch.equal(restored_text.model.embed_tokens.weight, language.model.embed_tokens.weight)


def test_tiny_cpu_training_checkpoint_reload_and_labeling(collection, tiny_value, tmp_path):
    from lerobot.policies.pi05.rlinf.recap.checkpoint import load_value_checkpoint

    model, processor = tiny_value
    before = model.value_head.weight.detach().clone()
    targets = ReturnTargets(collection)
    returns = targets.export(tmp_path / "returns")
    config = ValueTrainConfig(
        "unused",
        "unused",
        "unused",
        steps=2,
        batch_size=2,
        gradient_accumulation=2,
        warmup_steps=1,
        device="cpu",
        precision="float32",
        checkpoint_interval=2,
        eval_interval=2,
        log_interval=1,
    )
    run = train_value(
        collection,
        returns.root,
        tmp_path / "train",
        config,
        model=model,
        processor=processor,
        allow_test_model=True,
    )
    assert not torch.equal(before, model.value_head.weight)
    metrics = [json.loads(line) for line in (run.root / "metrics.jsonl").read_text().splitlines()]
    assert metrics[0]["learning_rates"] == [0.0, 0.0]
    assert metrics[1]["learning_rates"] == [config.learning_rate, config.value_learning_rate]
    checkpoint = run.root / run.manifest["metadata"]["latest_checkpoint"]
    with pytest.raises(ValueError, match="tiny test"):
        load_value_checkpoint(checkpoint)
    restored, loaded_processor, _ = load_value_checkpoint(checkpoint, allow_test_model=True)
    inputs = [{"observation.images.front": torch.rand(3, 8, 8), "task": "pick the cube"}]
    model.eval()
    with torch.no_grad():
        assert torch.equal(
            model(**processor(inputs))["values"], restored(**loaded_processor(inputs))["values"]
        )
    labels = label_advantages(
        collection,
        returns.root,
        checkpoint,
        tmp_path / "labels",
        device="cpu",
        batch_size=4,
        allow_test_model=True,
    )
    assert Artifact.open(run.root, "value_training").identity == run.identity
    assert Artifact.open(labels.root, "advantages").identity == labels.identity
    assert labels.manifest["metadata"]["model_profile"] == "test_only"
    assert labels.manifest["metadata"]["returns_artifact_id"] == returns.identity
    assert len(pq.read_table(labels.root / "values.parquet")) == 27
    rows = pq.read_table(labels.root / "advantages.parquet").to_pylist()
    assert rows[0]["advantage"] is None and rows[0]["positive"] is None
    assert rows[13]["frame_index"] == 14 and rows[13]["n_step_terminal"]
    collection.assert_unchanged()
    # A self-consistent hash does not authorize a different return scale.
    manifest_path = checkpoint / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["metadata"]["return_scale"] *= 2
    manifest["artifact_id"] = fingerprint(
        {key: value for key, value in manifest.items() if key != "artifact_id"}
    )
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="return_scale"):
        label_advantages(
            collection, returns.root, checkpoint, tmp_path / "bad-labels", device="cpu", allow_test_model=True
        )
    assert not (tmp_path / "bad-labels").exists()
