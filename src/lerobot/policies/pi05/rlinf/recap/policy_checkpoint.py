# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Self-contained RECAP policy artifacts, deliberately not ordinary PI05 exports."""

import math
from copy import deepcopy

import draccus
import torch
from safetensors.torch import load_file, save_file

from lerobot.datasets.recap.artifacts import Artifact, create_output, seal_artifact
from lerobot.datasets.recap.snapshot import load_json, write_new_json
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.rl.recap.configs import RecapProtocolConfig

from .configuration import LEGACY_NUMERICS, RecapPolicyConfig
from .normalization import validate_normalization
from .policy import RecapPI05Policy
from .policy_processor import RecapPolicyProcessor


def validate_metadata(metadata, config):
    if metadata.get("model_profile") not in ("rlinf", "test_only"):
        raise ValueError("A production or explicit test_only model profile is required")
    if (
        metadata.get("protocol_fingerprint") != config.protocol.fingerprint()
        or metadata.get("protocol") != config.protocol.to_dict()
    ):
        raise ValueError("Checkpoint provenance does not match the policy protocol")
    if type(metadata.get("step")) is not int or metadata["step"] < 1:
        raise ValueError("Checkpoint requires a completed optimizer step")
    fps = metadata.get("nominal_fps")
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Checkpoint requires its recorded action timebase")
    if not isinstance(metadata.get("task_instruction"), str) or not metadata["task_instruction"].strip():
        raise ValueError("Checkpoint requires its training task")


def save_policy_checkpoint(path, policy, processor, normalization, metadata, *, inputs=(), optimizer=None):
    if policy.config != processor.config:
        raise ValueError("Policy and processor configurations differ")
    validate_normalization(normalization, policy.config)
    if processor.dataset_stats != normalization["stats"]:
        raise ValueError("Processor statistics differ from the saved normalization contract")
    validate_metadata(metadata, policy.config)
    destination = create_output(path, list(inputs))
    state = {key: value.detach().cpu().contiguous() for key, value in policy.state_dict().items()}
    if any(not torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Refusing to save nonfinite policy weights")
    # There is intentionally no config.json or model.safetensors at this root.
    # Ordinary PI05 loading must not silently discard the positive condition.
    save_file(state, destination / "policy.safetensors")
    cfg = deepcopy(policy.config.pi05)
    cfg.device, cfg.compile_model, cfg.rtc_config = "cpu", False, None
    cfg.pretrained_path, cfg.text_tokenizer_name = None, None
    cfg.push_to_hub = False
    write_new_json(
        destination / "recap_policy.json",
        {
            "schema_version": 2,
            "model_profile": metadata["model_profile"],
            "pi05": draccus.encode(cfg),
            "protocol": policy.config.protocol.to_dict(),
            "image_preprocessing": "pi05_float_resize_with_pad",
            "numerics_profile": policy.config.numerics_profile,
        },
    )
    write_new_json(destination / "normalization.json", normalization)
    processor.tokenizer.save_pretrained(destination / "tokenizer")
    if optimizer is not None:
        # Inference reads safetensors only; this file is diagnostic training state.
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            },
            destination / "training_state.pt",
        )
    return seal_artifact(destination, "policy_checkpoint", metadata)


def load_policy_checkpoint(
    path,
    *,
    device="cpu",
    allow_test_model=False,
    precision_profile="checkpoint",
    compile_model=False,
    compile_mode="max-autotune",
    numerics_profile=None,
):
    """Load sealed assets; an explicit numerics override is for new training runs.

    Deployment leaves the override unset, preserving schema-1 checkpoint behavior.
    """
    target = torch.device(device)
    if target.type not in ("cpu", "cuda") or (target.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("RECAP policy requires an available CPU/CUDA device")
    artifact = Artifact.open(path, "policy_checkpoint")
    saved = load_json(artifact.root / "recap_policy.json")
    schema = saved.get("schema_version")
    keys = {"schema_version", "model_profile", "pi05", "protocol", "image_preprocessing"}
    if schema == 2:
        keys.add("numerics_profile")
    if (
        set(saved) != keys
        or type(schema) is not int
        or schema not in (1, 2)
        or saved["image_preprocessing"] != "pi05_float_resize_with_pad"
        or saved["model_profile"] != artifact.manifest["metadata"].get("model_profile")
    ):
        raise ValueError("Incompatible RECAP policy architecture/metadata")
    if saved["model_profile"] != "rlinf" and not (allow_test_model and saved["model_profile"] == "test_only"):
        raise ValueError("test_only policies cannot be used by production entry points")
    pi05 = draccus.decode(PI05Config, {**saved["pi05"], "device": str(target)})
    if pi05.compile_model or pi05.rtc_config is not None or pi05.dtype != "float32":
        raise ValueError("Stored policy must use uncompiled FP32 weights without a deployment RTC override")
    if pi05.use_peft or pi05.train_expert_only or pi05.freeze_vision_encoder:
        raise ValueError("RECAP policy checkpoints require merged, fully trained PI05 weights")
    if precision_profile not in ("checkpoint", "lerobot", "openpi") or type(compile_model) is not bool:
        raise ValueError("Unsupported RECAP inference precision/compilation settings")
    if compile_mode not in ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"):
        raise ValueError("Unknown torch.compile mode")
    if target.type == "cpu" and (compile_model or precision_profile != "checkpoint"):
        raise ValueError("CPU RECAP deployment uses uncompiled FP32 checkpoint precision")
    if target.type == "cuda" and precision_profile != "checkpoint":
        with torch.cuda.device(target):
            if not torch.cuda.is_bf16_supported():
                raise ValueError("This GPU does not support bfloat16 inference")
    pi05.precision_profile = precision_profile
    pi05.dtype = "float32" if precision_profile == "checkpoint" else "bfloat16"
    pi05.compile_model, pi05.compile_mode = compile_model, compile_mode
    config = RecapPolicyConfig(
        pi05,
        RecapProtocolConfig.from_dict(saved["protocol"]),
        saved.get("numerics_profile", LEGACY_NUMERICS),
    )
    # Validate the saved profile even when a training run requests another one.
    if numerics_profile is not None:
        config = RecapPolicyConfig(pi05, config.protocol, numerics_profile)
    validate_metadata(artifact.manifest["metadata"], config)
    normalization = validate_normalization(load_json(artifact.root / "normalization.json"), config)
    policy = RecapPI05Policy(config)
    policy.load_state_dict(load_file(artifact.root / "policy.safetensors"), strict=True)
    if any(not torch.isfinite(parameter).all() for parameter in policy.parameters()):
        raise ValueError("Nonfinite policy checkpoint parameters")
    processor = RecapPolicyProcessor.from_local_tokenizer(
        artifact.root / "tokenizer", policy.config, normalization["stats"]
    )
    policy.eval()
    artifact.assert_unchanged()
    return policy, processor, artifact
