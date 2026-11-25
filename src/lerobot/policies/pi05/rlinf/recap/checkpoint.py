# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Self-contained, hashed value checkpoints; no PI05 save/load hooks."""

import torch
from safetensors.torch import load_file, save_file

from lerobot.datasets.recap.artifacts import Artifact, create_output, seal_artifact
from lerobot.datasets.recap.snapshot import load_json, write_new_json
from lerobot.utils.import_utils import _transformers_available

from .processor import RecapValueProcessor
from .value import RecapValueModel, require_value_dependencies

if _transformers_available:
    from transformers import AutoTokenizer


def save_value_checkpoint(path, model, processor, metadata: dict, *, inputs=(), optimizer=None) -> Artifact:
    destination = create_output(path, list(inputs))
    state = {name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()}
    if any(not torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Refusing to save a non-finite value model")
    save_file(state, destination / "model.safetensors")
    write_new_json(destination / "architecture.json", model.architecture())
    write_new_json(destination / "processor.json", processor.configuration())
    processor.tokenizer.save_pretrained(destination / "tokenizer")
    if optimizer is not None:
        # Local training state only; inference uses safetensors and never unpickles this file.
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            },
            destination / "training_state.pt",
        )
    return seal_artifact(destination, "value_checkpoint", {**metadata, "model_profile": model.profile})


def load_value_checkpoint(path, *, device="cpu", allow_test_model: bool = False):
    require_value_dependencies()
    artifact = Artifact.open(path, "value_checkpoint")
    architecture = load_json(artifact.root / "architecture.json")
    if architecture["profile"] != artifact.manifest["metadata"]["model_profile"]:
        raise ValueError("Checkpoint architecture identity mismatch")
    model = RecapValueModel.from_architecture(architecture, allow_test_model=allow_test_model)
    model.load_state_dict(load_file(artifact.root / "model.safetensors"), strict=True)
    if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise ValueError("Non-finite checkpoint parameters")
    tokenizer = AutoTokenizer.from_pretrained(artifact.root / "tokenizer", local_files_only=True)
    processor = RecapValueProcessor(tokenizer, **load_json(artifact.root / "processor.json"))
    model.to(device).eval()
    artifact.assert_unchanged()
    return model, processor, artifact
