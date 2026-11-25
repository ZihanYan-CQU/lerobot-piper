# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Independent single-process value training with explicit RECAP data and checkpoints."""

import json
import logging
import math
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields
from importlib.metadata import version
from pathlib import Path

import torch
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler

from lerobot.datasets.recap.artifacts import create_output, inventory, seal_artifact
from lerobot.datasets.recap.snapshot import fingerprint, load_json, write_new_json
from lerobot.policies.pi05.rlinf.recap.checkpoint import save_value_checkpoint
from lerobot.policies.pi05.rlinf.recap.processor import RecapValueProcessor
from lerobot.policies.pi05.rlinf.recap.value import RecapValueModel, categorical_loss

from .returns import load_returns
from .value_data import ValueFrames, collate_samples


@dataclass(frozen=True)
class ValueTrainConfig:
    siglip_path: str
    gemma3_path: str
    tokenizer_path: str
    # Compatibility alias for an explicit max_steps; new configs use the runner limits.
    steps: int | None = None
    max_epochs: int = 30000
    max_steps: int = -1
    batch_size: int = 32
    gradient_accumulation: int = 8
    learning_rate: float = 5e-5
    value_learning_rate: float = 1e-4
    warmup_steps: int = 500
    weight_decay: float = 1e-10
    grad_clip: float = 1.0
    device: str = "cuda"
    precision: str = "bfloat16"
    seed: int = 0
    num_workers: int = 0
    checkpoint_interval: int = 3000
    eval_interval: int = 500
    log_interval: int = 10
    video_backend: str = "pyav"

    def __post_init__(self):
        for name in (
            "batch_size",
            "gradient_accumulation",
            "checkpoint_interval",
            "eval_interval",
            "log_interval",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("max_epochs", "max_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) < -1:
                raise ValueError(f"{name} must be an integer >= -1")
        if self.steps is not None:
            if type(self.steps) is not int or self.steps <= 0:
                raise ValueError("steps must be a positive integer or null")
            if self.max_steps != -1:
                raise ValueError("Use either steps or max_steps, not both")
        for name in ("warmup_steps", "seed", "num_workers"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("learning_rate", "value_learning_rate", "grad_clip", "weight_decay"):
            value = getattr(self, name)
            if (
                type(value) not in (float, int)
                or not math.isfinite(value)
                or value < 0
                or (name != "weight_decay" and value == 0)
            ):
                raise ValueError(f"Invalid {name}")
        if self.precision not in ("float32", "bfloat16") or self.video_backend not in ("pyav", "torchcodec"):
            raise ValueError("Unsupported precision or video backend")
        for name in ("siglip_path", "gemma3_path", "tokenizer_path", "device"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be a nonempty string")

    @classmethod
    def load(cls, path):
        path = Path(path).resolve(strict=True)
        data = load_json(path)
        if set(data) - {field.name for field in fields(cls)}:
            raise ValueError("Unknown value-training settings")
        for key in ("siglip_path", "gemma3_path", "tokenizer_path"):
            if not isinstance(data.get(key), str) or not data[key]:
                raise ValueError(f"A local {key} is required")
            data[key] = str(path.parent / data[key])
        return cls(**data)


def checked_device(name: str, precision: str) -> torch.device:
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("This value trainer supports CPU or CUDA")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is not available; use CPU for a small validation run")
        if precision == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise ValueError("This GPU does not support bfloat16")
    return device


def precision_context(device, precision):
    return (
        torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16)
        if precision == "bfloat16"
        else nullcontext()
    )


def resolve_value_budget(config: ValueTrainConfig, training_frames: int) -> dict[str, int]:
    """RLinf SFTRunner limits and ValueSftWorker epoch size for one process.

    The upstream loader drops partial microbatches and is reset at each epoch,
    so any microbatches left after the last complete optimizer update are unused.
    Reject undersized datasets instead of exhausting an iterator mid-update.
    """
    global_batch_size = config.batch_size * config.gradient_accumulation
    micro_batches = training_frames // config.batch_size
    updates_per_epoch = micro_batches // config.gradient_accumulation
    if updates_per_epoch < 1:
        raise ValueError(
            f"Value training needs at least one full global batch: {training_frames} training frames, "
            f"global batch {global_batch_size}. Reduce batch_size or gradient_accumulation."
        )
    max_steps = config.max_steps if config.steps is None else config.steps
    limits = []
    if config.max_epochs > 0:
        limits.append(updates_per_epoch * config.max_epochs)
    if max_steps >= 0:
        limits.append(max_steps)
    total_steps = min(limits) if limits else updates_per_epoch
    return {
        "training_frames": training_frames,
        "global_batch_size": global_batch_size,
        "micro_batches_per_epoch": micro_batches,
        "updates_per_epoch": updates_per_epoch,
        "used_frames_per_epoch": updates_per_epoch * global_batch_size,
        "dropped_frames_per_epoch": training_frames - updates_per_epoch * global_batch_size,
        "max_epochs": config.max_epochs,
        "max_steps": max_steps,
        "total_steps": total_steps,
        "total_sample_presentations": total_steps * global_batch_size,
    }


def data_loader(dataset, *, batch_size, num_workers=0, sampler=None):
    options = {
        "num_workers": num_workers,
        "collate_fn": collate_samples,
        "generator": torch.Generator().manual_seed(0),
    }
    if num_workers:
        options["multiprocessing_context"] = "spawn"
    if sampler is not None:
        options["batch_sampler"] = sampler
    else:
        options["batch_size"] = batch_size
    return DataLoader(dataset, **options)


@torch.no_grad()
def evaluate_value(model, processor, loader, *, device, precision):
    model.eval()
    loss_sum, error_sum, count = 0.0, 0.0, 0
    for samples in loader:
        inputs = processor([sample["model_inputs"] for sample in samples], device=device)
        targets = torch.tensor([sample["target"] for sample in samples], device=device)
        with precision_context(device, precision):
            output = model(**inputs)
            loss = categorical_loss(output["logits"], targets)
        loss_sum += loss.item() * len(samples)
        error_sum += (output["values"] - targets).abs().sum().item()
        count += len(samples)
    return (
        {"frames": count, "loss": loss_sum / count, "mae_clipped_target": error_sum / count}
        if count
        else None
    )


def train_value(
    collection,
    returns_dir,
    output_dir,
    config: ValueTrainConfig,
    *,
    model=None,
    processor=None,
    allow_test_model: bool = False,
):
    returns_artifact, targets = load_returns(returns_dir, collection)
    training = ValueFrames(collection, targets, split="train", video_backend=config.video_backend)
    validation = ValueFrames(collection, targets, split="validation", video_backend=config.video_backend)
    budget = resolve_value_budget(config, len(training))
    total_steps, updates_per_epoch = budget["total_steps"], budget["updates_per_epoch"]
    logging.info("RECAP value training budget %s", budget)
    device = checked_device(config.device, config.precision)
    torch.manual_seed(config.seed)
    inputs = [*collection.input_paths, returns_artifact.root]
    backbone_files = {}
    if (model is None) != (processor is None):
        raise ValueError("Supply both model and processor, or neither")
    if model is None:
        for name in ("siglip_path", "gemma3_path", "tokenizer_path"):
            root = Path(getattr(config, name)).resolve(strict=True)
            inputs.append(root)
            backbone_files[str(root)] = inventory(root)
        model = RecapValueModel.from_backbones(config.siglip_path, config.gemma3_path)
        processor = RecapValueProcessor.from_local_tokenizer(
            config.tokenizer_path, collection.indices[0].source.camera_keys
        )
    elif not allow_test_model or model.profile != "test_only":
        raise ValueError("Model injection is reserved for explicit tiny integration tests")
    if processor.camera_keys != tuple(sorted(collection.indices[0].source.camera_keys)):
        raise ValueError("Processor cameras do not match the reviewed collection")
    if processor.image_size != model.vision.config.image_size:
        raise ValueError("Processor resolution does not match the vision model")
    model.to(device)
    # Explicit rank/world size keeps the pinned worker's epoch shuffle without
    # starting a distributed process group or changing ordinary training.
    sampler = DistributedSampler(
        training, num_replicas=1, rank=0, shuffle=True, seed=config.seed, drop_last=True
    )
    loader = data_loader(
        training,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        sampler=BatchSampler(sampler, config.batch_size, drop_last=True),
    )
    validation_loader = data_loader(validation, batch_size=config.batch_size, num_workers=config.num_workers)
    head, backbone = [], []
    for name, parameter in model.named_parameters():
        (head if name.startswith(("cls.", "value_head.")) else backbone).append(parameter)
    rates = (config.learning_rate, config.value_learning_rate)
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": rates[0]}, {"params": head, "lr": rates[1]}],
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=config.weight_decay,
    )
    destination = create_output(output_dir, inputs)
    metadata = {
        **collection.metadata(),
        "returns_artifact_id": returns_artifact.identity,
        "return_scale": targets.scale,
        "training_config": asdict(config),
        "training_sampler": "uniform_reviewed_training_frames_epoch_shuffle_drop_last_complete_updates",
        "training_budget": budget,
        "initial_weights": {path: fingerprint(files) for path, files in backbone_files.items()},
        "runtime": {name: version(name) for name in ("torch", "transformers", "safetensors")},
        "execution": "single_process_fp32_parameters_with_optional_bf16_autocast",
    }
    write_new_json(destination / "run.json", metadata)

    def assert_inputs_unchanged():
        collection.assert_unchanged()
        returns_artifact.assert_unchanged()
        for path, files in backbone_files.items():
            if inventory(Path(path)) != files:
                raise ValueError("Pretrained backbone files changed during training")

    latest, validation_metrics = None, None
    with (destination / "metrics.jsonl").open("x", encoding="utf-8") as log:
        for step in range(1, total_steps + 1):
            epoch, step_in_epoch = divmod(step - 1, updates_per_epoch)
            if step_in_epoch == 0:
                sampler.set_epoch(epoch)
                iterator = iter(loader)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            # RLinf's constant scheduler is LambdaLR: the first optimizer update
            # uses step 0 (zero LR during warmup), then the scheduler advances.
            factor = min((step - 1) / config.warmup_steps, 1.0) if config.warmup_steps else 1.0
            for group, rate in zip(optimizer.param_groups, rates, strict=True):
                group["lr"] = rate * factor
            total_loss = 0.0
            for _ in range(config.gradient_accumulation):
                samples = next(iterator)
                batch = processor([sample["model_inputs"] for sample in samples], train=True, device=device)
                target = torch.tensor([sample["target"] for sample in samples], device=device)
                with precision_context(device, config.precision):
                    output = model(**batch)
                    loss = categorical_loss(output["logits"], target) / config.gradient_accumulation
                loss.backward()
                total_loss += loss.item()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.grad_clip, error_if_nonfinite=True
            )
            optimizer.step()
            metrics = {
                "step": step,
                "epoch": epoch + 1,
                "step_in_epoch": step_in_epoch + 1,
                "consumed_samples": step * budget["global_batch_size"],
                "train_loss": total_loss,
                "grad_norm": float(norm),
                "learning_rates": [group["lr"] for group in optimizer.param_groups],
            }
            if step % config.eval_interval == 0 or step == total_steps:
                validation_metrics = evaluate_value(
                    model, processor, validation_loader, device=device, precision=config.precision
                )
                metrics["validation"] = validation_metrics
            if step % config.log_interval == 0 or "validation" in metrics or step == 1:
                log.write(json.dumps(metrics, allow_nan=False) + "\n")
                log.flush()
                logging.info("RECAP value %s", metrics)
            if step % config.checkpoint_interval == 0 or step == total_steps:
                assert_inputs_unchanged()
                latest = save_value_checkpoint(
                    destination / f"checkpoint-{step:08d}",
                    model,
                    processor,
                    {
                        **metadata,
                        "step": step,
                        "completed_epochs": step // updates_per_epoch,
                        "consumed_samples": step * budget["global_batch_size"],
                        "validation": validation_metrics,
                    },
                    inputs=inputs,
                    optimizer=optimizer,
                )
    assert_inputs_unchanged()
    return seal_artifact(
        destination,
        "value_training",
        {
            **metadata,
            "latest_checkpoint": latest.root.name if latest else None,
            "latest_checkpoint_id": latest.identity if latest else None,
            "completed_steps": total_steps,
            "completed_epochs": total_steps // updates_per_epoch,
            "consumed_samples": total_steps * budget["global_batch_size"],
        },
    )
