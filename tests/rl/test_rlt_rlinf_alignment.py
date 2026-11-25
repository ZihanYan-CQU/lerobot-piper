"""Numerical oracles from unmodified, pinned RLinf sources (no RLinf runtime)."""

import ast
import copy
import hashlib
import json
import math
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as functional
from torch import nn

from lerobot.policies.rlt_actor.configuration_rlt_actor import OBS_REFERENCE, OBS_RLT
from lerobot.policies.rlt_actor.networks import actor_mlp, critic_mlp
from lerobot.utils.constants import OBS_STATE
from tests.rl.test_rlt_ac import batch, learner
from tests.rl.test_rlt_replay import config

SOURCES = Path(__file__).parents[1] / "fixtures" / "rlt_rlinf"


class Config(dict):
    __getattr__ = dict.__getitem__


@pytest.fixture(scope="module")
def upstream():
    manifest = json.loads((SOURCES / "manifest.json").read_text())
    for name, metadata in manifest["files"].items():
        assert hashlib.sha256((SOURCES / name).read_bytes()).hexdigest() == metadata["sha256"]
    namespace = {
        "torch": torch,
        "nn": nn,
        "F": functional,
        "np": np,
        "math": math,
        "Normal": torch.distributions.Normal,
        "BasePolicy": type("BasePolicy", (), {}),
        "ForwardType": SimpleNamespace(DEFAULT=0, SAC=1, SAC_Q=2, SFT=3, CROSSQ=4, CROSSQ_Q=5),
        "Worker": SimpleNamespace(timer=lambda label: lambda method: method),
        "use_simulator_transition_replay": lambda cfg: False,
    }

    def definitions(file, names):
        tree = ast.parse((SOURCES / f"{file}.py.txt").read_text())
        tree.body = [
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *[node for node in tree.body if getattr(node, "name", None) in names],
        ]
        exec(compile(ast.fix_missing_locations(tree), str(SOURCES / file), "exec"), namespace)  # nosec B102

    definitions("modules_utils", {"layer_init", "get_act_func", "make_mlp"})
    definitions("q_head", {"QHead", "MultiQHead"})
    definitions("mlp_policy", {"MLPPolicy"})
    definitions("rlt_mlp_policy", {"RLTMLPPolicy"})
    definitions("rlt_loss", {"RLTACLossMixin"})
    definitions("transition", {"apply_rlt_interventions"})
    token_tree = ast.parse((SOURCES / "rlt_token_transformer.py.txt").read_text())
    definitions("rlt_token_transformer", {getattr(node, "name", "") for node in token_tree.body})
    # Execute the actual upstream optimizer-step ordering, with single-rank
    # adapters only for transport, logging and FSDP's norm API.
    tree = ast.parse((SOURCES / "sac_worker.py.txt").read_text())
    klass = next(node for node in tree.body if getattr(node, "name", "") == "EmbodiedSACFSDPPolicy")
    method = next(node for node in klass.body if getattr(node, "name", "") == "update_one_epoch")
    namespace.update(
        split_dict_to_chunk=lambda batch, chunks: [batch],
        put_tensor_device=lambda batch, device: batch,
        append_to_dict=lambda target, values: [
            target.setdefault(key, []).append(value) for key, value in values.items()
        ],
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), "upstream_update_one_epoch", "exec"), namespace)  # nosec B102
    return SimpleNamespace(**namespace)


def paired_models(upstream, **kwargs):
    cfg = config(hidden_dims=(256, 256, 256), exploration_std=0.02)
    local = learner(cfg, **kwargs)
    reference = upstream.RLTMLPPolicy(
        cfg.z_dim,
        cfg.proprio_dim,
        cfg.action_dim,
        cfg.execution_horizon,
        cfg.reference_horizon,
        fixed_std=cfg.exploration_std,
    )
    with torch.no_grad():
        for i in range(len(cfg.hidden_dims)):
            reference.backbone[2 * i].load_state_dict(local.policy.actor[2 * i].state_dict())
        reference.actor_mean.load_state_dict(local.policy.actor[-1].state_dict())
        for source, target in zip(local.critic.heads, reference.q_head.qs, strict=True):
            target.net.load_state_dict(source.state_dict())
    worker = upstream.RLTACLossMixin()
    worker.model, worker.target_model = reference, copy.deepcopy(reference)
    worker.cfg = Config(
        algorithm=Config(
            gamma=local.config.discount,
            q_weight=local.config.q_weight,
            bc_weight=local.config.bc_weight,
            reference_dropout_prob=local.config.reference_dropout_prob,
        ),
        actor=Config(model=Config(num_action_chunks=cfg.execution_horizon, action_dim=cfg.action_dim)),
    )
    worker.torch_dtype = torch.float32
    worker.update_step = 0
    return local, worker


def reference_batch(upstream, raw):
    def observation(state):
        return {
            "z_rl": state[OBS_RLT].clone(),
            "proprio": state[OBS_STATE].clone(),
            "ref_chunk": state[OBS_REFERENCE].clone(),
        }

    result = {
        "curr_obs": observation(raw["state"]),
        "next_obs": observation(raw["next_state"]),
        "actions": raw["action"],
        "rewards": raw["reward"],
        "terminations": raw["done"],
        "intervene_flags": raw["complementary_info"]["intervention"][..., None].expand_as(raw["action"]),
    }
    upstream.apply_rlt_interventions(
        result["curr_obs"], raw["action"], raw["complementary_info"]["intervention"]
    )
    return result


@pytest.mark.parametrize("masked", [False, True])
def test_token_features_global_loss_and_gradients_match_upstream(upstream, masked):
    # Import the standalone module without importing optional PI05 dependencies.
    import importlib.util

    path = Path(__file__).parents[2] / "src/lerobot/policies/pi05/rlinf/rlt.py"
    spec = importlib.util.spec_from_file_location("local_rlt_oracle", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kwargs = {
        "input_dim": 8,
        "embed_dim": 8,
        "prefix_seq_len": 8,
        "num_layers": 2,
        "num_heads": 2,
        "mlp_ratio": 2,
    }
    original, local = upstream.RLTTokenTransformer(**kwargs), module.RLTTokenTransformer(**kwargs)
    local.load_state_dict(original.state_dict(), strict=True)
    inputs = torch.randn(2, 5, 8, requires_grad=True)
    mask = (
        torch.tensor([[True, False, True, False, False], [True, True, True, True, True]]) if masked else None
    )
    expected, outputs = original.loss(inputs, mask)
    actual, local_outputs = local.loss(inputs, mask, reduction="mean")
    torch.testing.assert_close(local_outputs["z_rl"], outputs["z_rl"], rtol=0, atol=0)
    torch.testing.assert_close(actual.mean(), expected)
    expected.backward()
    actual.mean().backward()
    assert inputs.grad is None
    for name, param in original.named_parameters():
        torch.testing.assert_close(dict(local.named_parameters())[name].grad, param.grad)


def test_default_actor_and_critic_initialization_match_upstream(upstream):
    torch.manual_seed(23)
    original = upstream.MLPPolicy(27, 20, 1, False, False)
    torch.manual_seed(23)
    actor = actor_mlp(27, (256, 256, 256), 20)
    for i in (0, 2, 4):
        torch.testing.assert_close(actor[i].weight, original.backbone[i].weight, rtol=0, atol=0)
        assert isinstance(actor[i + 1], nn.Tanh)
    torch.testing.assert_close(actor[-1].weight, original.actor_mean.weight, rtol=0, atol=0)
    torch.manual_seed(17)
    q = upstream.QHead(7, 20, [256, 256, 256])
    torch.manual_seed(17)
    critic = critic_mlp(27, (256, 256, 256))
    for name, value in q.net.state_dict().items():
        torch.testing.assert_close(critic.state_dict()[name], value, rtol=0, atol=0)


@pytest.mark.parametrize("dropout", [0.0, 0.5, 1.0])
def test_human_conditioning_stochastic_losses_and_gradients_match_upstream(upstream, dropout):
    local, worker = paired_models(upstream, reference_dropout_prob=dropout)
    raw = batch(local)
    raw["state"][OBS_RLT].normal_()
    raw["next_state"][OBS_RLT].normal_()
    raw["action"][:, 1:4] = -0.3
    raw["complementary_info"]["intervention"][:, 1:4] = True
    ref_batch = reference_batch(upstream, raw)
    prepared = local._prepare_batch(raw)
    original_reference = raw["state"][OBS_REFERENCE].clone()
    torch.manual_seed(101)
    expected_critic, _ = worker.forward_critic(ref_batch)
    torch.manual_seed(101)
    target = local.target_values(prepared)
    actual_critic = functional.mse_loss(
        local.critic(prepared["state"], prepared["critic_action"]), target[:, None].expand(-1, 2)
    )
    torch.testing.assert_close(actual_critic, expected_critic, rtol=1e-6, atol=1e-7)
    expected_critic.backward()
    actual_critic.backward()
    for q_local, q_ref in zip(local.critic.heads, worker.model.q_head.qs, strict=True):
        for name, param in q_local.named_parameters():
            torch.testing.assert_close(param.grad, dict(q_ref.net.named_parameters())[name].grad)
    torch.manual_seed(103)
    expected_actor, _, metrics = worker.forward_actor(ref_batch)
    torch.manual_seed(103)
    actual_actor, local_metrics = local.actor_loss(prepared)
    torch.testing.assert_close(actual_actor, expected_actor, rtol=1e-6, atol=1e-7)
    assert local_metrics["bc_loss"] == pytest.approx(metrics["bc_loss"])
    torch.testing.assert_close(raw["state"][OBS_REFERENCE], original_reference, rtol=0, atol=0)
    expected_actor.backward()
    actual_actor.backward()
    for i in (0, 2, 4):
        torch.testing.assert_close(local.policy.actor[i].weight.grad, worker.model.backbone[i].weight.grad)
    torch.testing.assert_close(local.policy.actor[-1].weight.grad, worker.model.actor_mean.weight.grad)


def test_zero_based_delayed_actor_and_target_updates():
    local = learner(target_update_freq=3)
    data = batch(local)
    actor_steps, target_steps = [], []
    for step in range(9):
        before = copy.deepcopy(local.critic_target.state_dict())
        stats = local.update(iter([data]))
        if "actor_loss" in stats.losses:
            actor_steps.append(step)
        if any(
            not torch.equal(value, before[name]) for name, value in local.critic_target.state_dict().items()
        ):
            target_steps.append(step)
    assert actor_steps == [0, 4, 8]
    assert target_steps == [0, 3, 6]


@pytest.mark.parametrize("clip", [10.0, 0.05])
def test_optimizer_steps_match_pinned_upstream_including_clipping(upstream, clip):
    local, worker = paired_models(upstream, grad_clip_norm=clip)
    raw = batch(local)
    raw["reward"] *= 10
    ref_batch = reference_batch(upstream, raw)
    model = worker.model
    worker._world_size = 1
    worker.cfg.actor.update(global_batch_size=2, micro_batch_size=2)
    worker.cfg.actor.update(optim=Config(clip_grad=clip), critic_optim=Config(clip_grad=clip))
    worker.cfg.algorithm.update(target_update_freq=1)
    worker.worker_timer = lambda label: nullcontext()
    worker.enable_drq = False
    worker.device = torch.device("cpu")
    worker.gradient_accumulation = 1
    worker.critic_actor_ratio = 4
    worker.target_model_initialized = True
    worker.alpha_optimizer = None
    worker.entropy_temp = SimpleNamespace(alpha=0)
    worker.optimizer = torch.optim.Adam(
        [*model.backbone.parameters(), *model.actor_mean.parameters()], lr=3e-4
    )
    worker.qf_optimizer = torch.optim.Adam(model.q_head.parameters(), lr=3e-4)
    worker.lr_scheduler = worker.qf_lr_scheduler = SimpleNamespace(step=lambda: None)
    model.clip_grad_norm_ = lambda max_norm: nn.utils.clip_grad_norm_(model.parameters(), max_norm)

    @torch.no_grad()
    def soft_update():
        for target, param in zip(worker.target_model.parameters(), model.parameters(), strict=True):
            target.lerp_(param, local.config.target_update_weight)

    worker.soft_update_target_model = soft_update
    for step in range(6):
        worker.buffer_dataloader_iter = iter([ref_batch])
        torch.manual_seed(41 + step)
        upstream.update_one_epoch(worker)
        worker.update_step += 1
        torch.manual_seed(41 + step)
        local.update(iter([raw]))
        for i in (0, 2, 4):
            torch.testing.assert_close(
                local.policy.actor[i].weight, model.backbone[i].weight, rtol=1e-5, atol=1e-7
            )
        torch.testing.assert_close(
            local.policy.actor[-1].weight, model.actor_mean.weight, rtol=1e-5, atol=1e-7
        )
        for q_local, q_ref in zip(local.critic.heads, model.q_head.qs, strict=True):
            for name, param in q_local.named_parameters():
                torch.testing.assert_close(
                    param, dict(q_ref.net.named_parameters())[name], rtol=1e-5, atol=1e-7
                )
