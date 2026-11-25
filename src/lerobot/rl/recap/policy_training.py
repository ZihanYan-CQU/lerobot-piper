# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Opt-in, single-process RECAP policy optimization with verified stage inputs."""

import json
import logging
import math
from dataclasses import asdict, dataclass, fields, replace
from importlib.metadata import version
from pathlib import Path

import draccus
import torch
from torch.utils.data import Sampler

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.datasets.recap.artifacts import create_output, file_hash, inventory, seal_artifact
from lerobot.datasets.recap.policy import RecapPolicyDataset
from lerobot.datasets.recap.snapshot import fingerprint, load_json, write_new_json
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.rlinf.recap.configuration import (
    LEGACY_NUMERICS,
    OPENPI_NUMERICS,
    RecapPolicyConfig,
)
from lerobot.policies.pi05.rlinf.recap.normalization import validate_normalization
from lerobot.policies.pi05.rlinf.recap.policy import RecapPI05Policy
from lerobot.policies.pi05.rlinf.recap.policy_checkpoint import load_policy_checkpoint, save_policy_checkpoint
from lerobot.policies.pi05.rlinf.recap.policy_processor import RecapPolicyProcessor
from lerobot.utils.constants import ACTION, OBS_STATE

from .training import checked_device, data_loader, precision_context


@dataclass(frozen=True)
class PolicyTrainConfig:
    initial_checkpoint: str
    tokenizer_path: str | None = None
    normalization_path: str | None = None
    numerics_profile: str = OPENPI_NUMERICS
    steps: int = 30000
    batch_size: int = 32
    gradient_accumulation: int = 16
    learning_rate: float = 1e-5
    warmup_steps: int = 5000
    weight_decay: float = 1e-10
    grad_clip: float = 1.0
    device: str = "cuda"
    precision: str = "bfloat16"
    gradient_checkpointing: bool = True
    image_augmentation: bool = True
    # None follows the pinned name-based wrist rule; an explicit list overrides it.
    wrist_camera_keys: list[str] | None = None
    # Per-frame multiplier per collection source; None samples eligible frames uniformly.
    source_weights: list[float] | None = None
    seed: int = 0
    num_workers: int = 0
    checkpoint_interval: int = 3000
    eval_interval: int = 3000
    log_interval: int = 10
    video_backend: str = "pyav"

    def __post_init__(self):
        if self.numerics_profile not in (OPENPI_NUMERICS, LEGACY_NUMERICS):
            raise ValueError("Unknown RECAP numerics_profile")
        for name in (
            "steps",
            "batch_size",
            "gradient_accumulation",
            "checkpoint_interval",
            "eval_interval",
            "log_interval",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("warmup_steps", "seed", "num_workers"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.warmup_steps >= self.steps:
            raise ValueError("warmup_steps must be smaller than steps")
        for name in ("learning_rate", "grad_clip", "weight_decay"):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
                or (name != "weight_decay" and value == 0)
            ):
                raise ValueError(f"Invalid {name}")
        for name in ("initial_checkpoint", "device"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("normalization_path", "tokenizer_path"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{name} must be a local path")
        for name in ("gradient_checkpointing", "image_augmentation"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if self.precision not in ("float32", "bfloat16") or self.video_backend not in ("pyav", "torchcodec"):
            raise ValueError("Unsupported precision or video backend")
        if self.source_weights is not None and (
            not isinstance(self.source_weights, list)
            or not self.source_weights
            or any(type(w) not in (int, float) or not math.isfinite(w) or w <= 0 for w in self.source_weights)
        ):
            raise ValueError("source_weights must be finite positive numbers")
        if self.wrist_camera_keys is not None and (
            not isinstance(self.wrist_camera_keys, list)
            or not all(isinstance(k, str) and k for k in self.wrist_camera_keys)
            or len(set(self.wrist_camera_keys)) != len(self.wrist_camera_keys)
        ):
            raise ValueError("wrist_camera_keys must be distinct camera names")

    @classmethod
    def load(cls, path):
        path = Path(path).resolve(strict=True)
        data = load_json(path)
        if set(data) - {field.name for field in fields(cls)}:
            raise ValueError("Unknown policy-training settings")
        for key in ("initial_checkpoint", "normalization_path", "tokenizer_path"):
            if data.get(key) is not None:
                if not isinstance(data[key], str) or not data[key]:
                    raise ValueError(f"A local {key} is required")
                data[key] = str(path.parent / data[key])
        return cls(**data)


class PolicyMixtureSampler(Sampler):
    """RLinf balance_dataset_weights=True: source mass = weight * eligible length."""

    def __init__(self, dataset, batch_size, seed, weights=None):
        count = len(dataset.collection.indices)
        if weights is not None and len(weights) != count:
            raise ValueError("source_weights must have one entry per collection source")
        self.groups = [[] for _ in range(count)]
        for row, (source, _, _) in enumerate(dataset.rows):
            index = dataset.datasets[source].index
            self.groups[dataset.collection.indices.index(index)].append(row)
        self.weights = torch.tensor(
            [(1.0 if weights is None else weights[i]) * len(group) for i, group in enumerate(self.groups)],
            dtype=torch.float64,
        )
        if not self.weights.sum() > 0:
            raise ValueError("No training anchors")
        self.batch_size, self.seed = batch_size, seed

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed)
        while True:
            sources = torch.multinomial(self.weights, self.batch_size, replacement=True, generator=generator)
            yield [
                self.groups[s][int(torch.randint(len(self.groups[s]), (), generator=generator))]
                for s in sources
            ]


def cosine_factor(update: int, warmup: int, total: int) -> float:
    """LambdaLR order: optimizer's first update sees schedule step zero."""
    if update < warmup:
        return update / max(1, warmup)
    progress = min(max((update - warmup) / (total - warmup), 0.0), 1.0)
    return 0.5 * (1 + math.cos(math.pi * progress))


def validate_collection_policy(collection, config, normalization):
    validate_normalization(normalization, config)
    cfg = config.pi05
    for index in collection.indices:
        if index.action_horizon != cfg.chunk_size:
            raise ValueError("Prepared action_horizon differs from policy chunk_size")
        if set(index.source.camera_keys) != cfg.image_features.keys() - config.empty_camera_keys:
            raise ValueError("Prepared cameras differ from the policy")
        for key, names, size in (
            (OBS_STATE, "state_feature_names", cfg.robot_state_feature.shape[0]),
            (ACTION, "action_feature_names", cfg.action_feature.shape[0]),
        ):
            feature = index.source.features[key]
            if feature["shape"] != [size] or feature.get("names") != normalization[names]:
                raise ValueError(f"Prepared {key} dimension/order differs from normalization")
    if collection.protocol.fingerprint() != config.protocol.fingerprint():
        raise ValueError("Policy and collection protocols differ")


def collection_policy_config(
    cfg, collection, normalization, *, gradient_checkpointing, numerics_profile=OPENPI_NUMERICS
):
    """Bind generic PI05 weights to the explicitly reviewed robot feature contract."""
    if (
        cfg.use_rlt
        or cfg.use_peft
        or cfg.rtc_training_max_delay
        or cfg.use_visual_memory
        or cfg.use_proprioceptive_memory
        or cfg.n_obs_steps != 1
    ):
        raise ValueError("RECAP initialization requires merged PI05 without RLT/history/trained RTC")
    if cfg.action_feature_names is not None and cfg.action_feature_names != normalization.get(
        "action_feature_names"
    ):
        raise ValueError("Initialization checkpoint action order differs from normalization")
    source = collection.indices[0].source
    features = {OBS_STATE: PolicyFeature(FeatureType.STATE, tuple(source.features[OBS_STATE]["shape"]))}
    for key in source.camera_keys:
        h, w, c = source.features[key]["shape"]
        features[key] = PolicyFeature(FeatureType.VISUAL, (c, h, w))
    cfg = replace(
        cfg,
        backend="rlinf",
        dtype="float32",
        precision_profile="checkpoint",
        input_features=features,
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, tuple(source.features[ACTION]["shape"]))},
        action_feature_names=normalization.get("action_feature_names"),
        n_action_steps=cfg.chunk_size,
        compile_model=False,
        rtc_config=None,
        train_expert_only=False,
        freeze_vision_encoder=False,
        push_to_hub=False,
        gradient_checkpointing=gradient_checkpointing,
    )
    recap = RecapPolicyConfig(cfg, collection.protocol, numerics_profile)
    validate_collection_policy(collection, recap, normalization)
    return recap


def initialize_policy(collection, config, *, allow_test_model=False):
    root = Path(config.initial_checkpoint).resolve(strict=True)
    if (root / "recap_policy.json").is_file():
        if config.normalization_path is not None or config.tokenizer_path is not None:
            raise ValueError("RECAP initialization uses its bundled tokenizer and statistics")
        policy, processor, artifact = load_policy_checkpoint(
            root,
            device=config.device,
            allow_test_model=allow_test_model,
            numerics_profile=config.numerics_profile,
        )
        normalization = load_json(root / "normalization.json")
        if artifact.manifest["metadata"].get("task_instruction") != collection.metadata()["task_instruction"]:
            raise ValueError("Initial RECAP checkpoint was trained for a different task")
        if artifact.manifest["metadata"].get("nominal_fps") != collection.metadata()["nominal_fps"]:
            raise ValueError("Initial RECAP checkpoint has a different action timebase")
    else:
        if config.tokenizer_path is None or config.normalization_path is None:
            raise ValueError("Ordinary initialization requires local tokenizer_path and normalization_path")
        saved = load_json(root / "config.json")
        if saved.pop("type", "pi05") != "pi05":
            raise ValueError("Initial checkpoint must be PI05")
        cfg = draccus.decode(PI05Config, {**saved, "device": config.device})
        normalization = load_json(Path(config.normalization_path))
        recap = collection_policy_config(
            cfg,
            collection,
            normalization,
            gradient_checkpointing=config.gradient_checkpointing,
            numerics_profile=config.numerics_profile,
        )
        policy = RecapPI05Policy.from_pretrained(root, recap)
        processor = RecapPolicyProcessor.from_local_tokenizer(
            config.tokenizer_path, policy.config, normalization["stats"]
        )
    validate_collection_policy(collection, policy.config, normalization)
    # Prior-round weights initialize a NEW optimization run, not an implicit resume.
    policy.config.pi05.gradient_checkpointing = config.gradient_checkpointing
    if config.gradient_checkpointing:
        policy.base_policy.model.gradient_checkpointing_enable()
    else:
        policy.base_policy.model.gradient_checkpointing_disable()
    processor.config.pi05.gradient_checkpointing = config.gradient_checkpointing
    policy.requires_grad_(True)
    return policy, processor, normalization


def policy_update(policy, processor, iterator, optimizer, config, wrist_camera_keys=()):
    """Accumulate the global valid-element mean without retaining all microbatches."""
    policy.train()
    optimizer.zero_grad(set_to_none=True)
    denominator = (
        config.batch_size
        * config.gradient_accumulation
        * policy.config.pi05.chunk_size
        * policy.config.pi05.action_feature.shape[0]
    )
    loss_sum, count, metrics = 0.0, 0, {}
    for _ in range(config.gradient_accumulation):
        batch = processor(next(iterator))
        with precision_context(config.device, config.precision):
            loss, info = policy(batch, augment=config.image_augmentation, wrist_camera_keys=wrist_camera_keys)
        elements = info["valid_action_elements"]
        (loss * (elements / denominator)).backward()
        loss_sum += loss.detach().item() * elements
        count += elements
        for key, value in info.items():
            if key != "loss":
                metrics[key] = metrics.get(key, 0) + value
    parameters = [p for p in policy.parameters() if p.requires_grad]
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.mul_(denominator / count)
    norm = torch.nn.utils.clip_grad_norm_(parameters, config.grad_clip, error_if_nonfinite=True)
    optimizer.step()
    return {"train_loss": loss_sum / count, "grad_norm": float(norm), **metrics}


@torch.no_grad()
def evaluate_policy(policy, processor, loader, config):
    """Fixed stochastic validation; never advances training's routing/noise RNG."""
    device = torch.device(config.device)
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    was_training = policy.training
    loss_sum, count, anchors = 0.0, 0, 0
    try:
        policy.eval()
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(config.seed + 1)
            for samples in loader:
                batch = processor(samples)
                with precision_context(device, config.precision):
                    loss, info = policy(batch)
                loss_sum += loss.item() * info["valid_action_elements"]
                count += info["valid_action_elements"]
                anchors += len(samples)
    finally:
        policy.train(was_training)
    return {"anchors": anchors, "valid_action_elements": count, "loss": loss_sum / count} if count else None


def train_policy(
    collection, returns_dir, advantages_dir, output_dir, config: PolicyTrainConfig, *, allow_test_model=False
):
    device = torch.device(config.device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(device)
    checked_device(config.device, config.precision)
    torch.manual_seed(config.seed)
    input_paths = [Path(config.initial_checkpoint).resolve(strict=True)]
    if config.tokenizer_path is not None:
        input_paths.append(Path(config.tokenizer_path).resolve(strict=True))
    if config.normalization_path is not None:
        input_paths.append(Path(config.normalization_path).resolve(strict=True))

    def content(path):
        if path.is_dir():
            manifest = file_hash(path / "manifest.json") if (path / "manifest.json").is_file() else None
            return fingerprint({"files": inventory(path), "manifest": manifest})
        return file_hash(path)

    initial_files = {path: content(path) for path in input_paths}
    datasets = {
        split: RecapPolicyDataset(
            collection,
            returns_dir,
            advantages_dir,
            split=split,
            video_backend=config.video_backend,
            allow_test_model=allow_test_model,
            allow_empty=split == "validation",
        )
        for split in ("train", "validation")
    }
    policy, processor, normalization = initialize_policy(
        collection, config, allow_test_model=allow_test_model
    )
    if any(p.dtype != torch.float32 for p in policy.parameters()):
        raise ValueError("Policy optimization requires FP32 master parameters")
    cameras = set(policy.config.pi05.image_features) - policy.config.empty_camera_keys
    wrists = (
        tuple(config.wrist_camera_keys)
        if config.wrist_camera_keys is not None
        else tuple(k for k in cameras if "wrist" in k)
    )
    if not set(wrists) <= cameras:
        raise ValueError("wrist_camera_keys contains a non-camera feature")
    sampler = PolicyMixtureSampler(datasets["train"], config.batch_size, config.seed, config.source_weights)
    loader = data_loader(
        datasets["train"], batch_size=config.batch_size, num_workers=config.num_workers, sampler=sampler
    )
    validation = data_loader(
        datasets["validation"], batch_size=config.batch_size, num_workers=config.num_workers
    )
    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=config.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=config.weight_decay,
    )
    inputs = [
        *collection.input_paths,
        datasets["train"].returns.root,
        datasets["train"].advantages.root,
        *input_paths,
    ]
    destination = create_output(output_dir, inputs)
    metadata = {
        **collection.metadata(),
        "model_profile": "test_only" if allow_test_model else "rlinf",
        "returns_artifact_id": datasets["train"].returns.identity,
        "advantages_artifact_id": datasets["train"].advantages.identity,
        "value_checkpoint_id": datasets["train"].advantages.manifest["metadata"]["value_checkpoint_id"],
        "return_scale": datasets["train"].advantages.manifest["metadata"]["return_scale"],
        "advantage_threshold": datasets["train"].advantages.manifest["metadata"]["threshold"],
        "training_config": asdict(config),
        "wrist_camera_keys": sorted(wrists),
        "source_sampling_rule": "source_weight_times_eligible_anchor_count",
        "source_eligible_anchors": [len(group) for group in sampler.groups],
        "source_sampling_weights": sampler.weights.tolist(),
        "initial_inputs": {str(path): value for path, value in initial_files.items()},
        "runtime": {name: version(name) for name in ("torch", "transformers", "safetensors")},
        "execution": "single_process_fp32_parameters_with_optional_bf16_autocast",
        "loss_reduction": "global_valid_action_element_mean",
    }
    write_new_json(destination / "run.json", metadata)

    def assert_unchanged():
        datasets["train"].assert_unchanged()
        if any(content(path) != original for path, original in initial_files.items()):
            raise ValueError("Policy initialization inputs changed during training")

    iterator, latest, validation_metrics = iter(loader), None, None
    with (destination / "metrics.jsonl").open("x", encoding="utf-8") as log:
        for step in range(1, config.steps + 1):
            rate = config.learning_rate * cosine_factor(step - 1, config.warmup_steps, config.steps)
            for group in optimizer.param_groups:
                group["lr"] = rate
            metrics = {
                "step": step,
                "learning_rate": rate,
                **policy_update(policy, processor, iterator, optimizer, config, wrists),
            }
            if step % config.eval_interval == 0 or step == config.steps:
                validation_metrics = evaluate_policy(policy, processor, validation, config)
                metrics["validation"] = validation_metrics
            if step % config.log_interval == 0 or "validation" in metrics or step == 1:
                log.write(json.dumps(metrics, allow_nan=False) + "\n")
                log.flush()
                logging.info("RECAP policy %s", metrics)
            if step % config.checkpoint_interval == 0 or step == config.steps:
                assert_unchanged()
                latest = save_policy_checkpoint(
                    destination / f"checkpoint-{step:08d}",
                    policy,
                    processor,
                    normalization,
                    {**metadata, "step": step, "validation": validation_metrics},
                    inputs=inputs,
                    optimizer=optimizer,
                )
    assert_unchanged()
    return seal_artifact(
        destination,
        "policy_training",
        {
            **metadata,
            "completed_steps": config.steps,
            "latest_checkpoint": latest.root.name,
            "latest_checkpoint_id": latest.identity,
        },
    )
