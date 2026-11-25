"""Atomic Stage 2 snapshots: actor, critics/targets, optimizers, replay, and RNG."""

import json
import random
import shutil
import tempfile
from pathlib import Path

import torch

from lerobot.policies.rlt_actor import RLTActorConfig, RLTActorPolicy
from lerobot.rl.algorithms.rlt_ac import RLTACAlgorithm

from .replay import FixedWindowReplayBuffer, replay_spec


def save_checkpoint(
    directory: str | Path,
    algorithm: RLTACAlgorithm,
    replay: FixedWindowReplayBuffer,
    *,
    online_config: dict | None = None,
    online_state: dict | None = None,
) -> Path:
    directory = Path(directory).expanduser().resolve()
    if directory.exists():
        raise FileExistsError(f"Checkpoint destination must be new: {directory}")
    if replay_spec(algorithm.policy.config) != replay_spec(replay.config):
        raise ValueError("Actor/replay contracts differ")
    algorithm.make_optimizers_and_scheduler()
    directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=directory.name + ".", dir=directory.parent))
    try:
        algorithm.policy.save_pretrained(temporary / "actor")
        algorithm.save_pretrained(temporary / "algorithm")
        replay.save(temporary / "replay.pt")
        torch.save(
            {
                "optimization_step": algorithm.optimization_step,
                "optimizers": {
                    key: optimizer.state_dict() for key, optimizer in algorithm.get_optimizers().items()
                },
                "gradients": {
                    group: {
                        name: param.grad.detach().cpu().clone()
                        for name, param in module.named_parameters()
                        if param.grad is not None
                    }
                    for group, module in (("actor", algorithm.policy), ("critic", algorithm.critic))
                },
                "torch_rng": torch.get_rng_state(),
                "python_rng": random.getstate(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
                "learner_rng": None
                if algorithm.generator is None
                else {
                    "device_type": algorithm.device.type,
                    "state": algorithm.generator.get_state(),
                },
            },
            temporary / "training_state.pt",
        )
        (temporary / "manifest.json").write_text(
            json.dumps(
                {
                    "format_version": 3,
                    "rlinf_revision": "061c4cce80bbab998ef90585475d3f51290a2dfa",
                    "spec": replay_spec(replay.config),
                    "optimization_step": algorithm.optimization_step,
                    "online_config": online_config,
                    "online_state": online_state,
                },
                indent=2,
            )
        )
        temporary.rename(directory)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return directory


def load_checkpoint(
    directory: str | Path,
    *,
    device: str = "cpu",
    restore_rng: bool = True,
    learner_seed: int | None = None,
):
    """Restore training, optionally isolating an offline checkpoint's RNG for online use.

    With ``learner_seed``, a checkpoint without a private learner RNG migrates
    its saved device RNG into one. A device with no saved state starts from the
    supplied seed. Existing private RNG states always take precedence.
    """
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["format_version"] != 3:
        raise ValueError(
            "Legacy RLT critic/optimizer checkpoints cannot resume the RLinf-aligned networks/objective; "
            "retrain actor and critics with --replay ... from compatible executed replay."
        )
    config = RLTActorConfig.from_pretrained(directory / "actor")
    config.device = device
    if manifest["spec"] != replay_spec(config):
        raise ValueError("Checkpoint actor/replay feature contracts differ")
    policy = RLTActorPolicy.from_pretrained(directory / "actor", config=config, strict=True)
    algorithm = RLTACAlgorithm.from_pretrained(directory / "algorithm", policy=policy, device=device)
    replay = FixedWindowReplayBuffer.load(directory / "replay.pt", config)
    training = torch.load(directory / "training_state.pt", map_location="cpu", weights_only=True)
    if training["optimization_step"] != manifest["optimization_step"]:
        raise ValueError("Checkpoint optimizer step differs from manifest")
    optimizers = algorithm.make_optimizers_and_scheduler()
    if set(training["optimizers"]) != set(optimizers):
        raise ValueError("Checkpoint must contain both actor and critic optimizer states")
    for key, optimizer in optimizers.items():
        optimizer.load_state_dict(training["optimizers"][key])
    algorithm.optimization_step = training["optimization_step"]
    if training["learner_rng"] is not None:
        if training["learner_rng"]["device_type"] != torch.device(device).type:
            raise ValueError(
                "Exact online RNG resume requires the same device type; use an actor/replay warm start"
            )
        algorithm.generator = torch.Generator(device=device)
        algorithm.generator.set_state(training["learner_rng"]["state"])
    elif learner_seed is not None:
        algorithm.generator = torch.Generator(device=device).manual_seed(learner_seed)
        if algorithm.device.type == "cpu":
            algorithm.generator.set_state(training["torch_rng"])
        elif algorithm.device.type == "cuda":
            index = algorithm.device.index
            if index is None:
                index = torch.cuda.current_device()
            if index < len(training["cuda_rng"]):
                algorithm.generator.set_state(training["cuda_rng"][index])
    for group, module in (("actor", algorithm.policy), ("critic", algorithm.critic)):
        gradients = training["gradients"][group]
        params = dict(module.named_parameters())
        if gradients.keys() - params.keys():
            raise ValueError("Unknown parameters in saved RLT gradients")
        for name, gradient in gradients.items():
            param = params[name]
            if (
                gradient.shape != param.shape
                or gradient.dtype != param.dtype
                or not torch.isfinite(gradient).all()
            ):
                raise ValueError(f"Invalid saved RLT gradient: {group}.{name}")
            param.grad = gradient.to(param.device).clone()
    if restore_rng:
        torch.set_rng_state(training["torch_rng"])
        random.setstate(training["python_rng"])
        if training["cuda_rng"] and torch.device(device).type == "cuda":
            torch.cuda.set_rng_state_all(training["cuda_rng"])
    return algorithm, replay
