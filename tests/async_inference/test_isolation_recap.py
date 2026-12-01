# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Keep RECAP opt-in without changing the existing deployment/training paths."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

SOURCE_ROOT = Path(__file__).resolve().parents[2] / "src"


def _run_isolated(script: str, *args: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", script, str(SOURCE_ROOT), *args],
        capture_output=True,
        text=True,
        timeout=45,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1"},
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "modules",
    [
        (
            "lerobot.async_inference.client.robot_client_deployment",
            "lerobot.async_inference.client.robot_client_dagger",
            "lerobot.async_inference.server.policy_server_deployment",
            "lerobot.async_inference.server.policy_server_dagger",
        ),
        (
            "lerobot.async_inference_local.scripts.deploy",
            "lerobot.async_inference_local.scripts.dagger",
            "lerobot.async_inference_local.scripts.rlt",
        ),
        ("lerobot.scripts.lerobot_train", "lerobot.datasets.factory"),
    ],
    ids=["remote-deployment-and-dagger", "local-deployment-and-dagger", "ordinary-training"],
)
def test_existing_paths_import_with_recap_unavailable(modules):
    _run_isolated(
        """
import importlib
import importlib.abc
import sys

sys.path.insert(0, sys.argv[1])
attempted = []

def is_recap(name):
    return any(part == 'recap' or part.endswith('_recap') for part in name.split('.'))

class BlockRecap(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if is_recap(fullname):
            attempted.append(fullname)
            raise AssertionError('Ordinary workflow imported RECAP: ' + fullname)

sys.meta_path.insert(0, BlockRecap())
for name in sys.argv[2:]:
    importlib.import_module(name)

from lerobot.policies.factory import get_policy_class
assert get_policy_class('pi05').__module__ == 'lerobot.policies.pi05.modeling_pi05'
# Also catch imports that were attempted but swallowed by an optional-import guard.
assert not attempted, attempted
assert not any(is_recap(name) for name in sys.modules)
""",
        *modules,
    )


def test_loading_recap_does_not_replace_existing_configs_or_implementations():
    _run_isolated(
        """
import importlib
import sys
from dataclasses import fields

sys.path.insert(0, sys.argv[1])
from lerobot.async_inference.client.robot_client_deployment import (
    RobotClientDeployment, RobotClientDeploymentConfig,
)
from lerobot.async_inference.client.robot_client_dagger import RobotClientDagger, RobotClientDaggerConfig
from lerobot.async_inference.server.policy_server_deployment import PolicyServerDeploymentConfig
from lerobot.async_inference.server.policy_server_dagger import PolicyServerDaggerConfig
from lerobot.async_inference_local.shared.configs import LocalDeploymentConfig
from lerobot.async_inference_local.shared.dagger_configs import LocalDaggerConfig
from lerobot.configs import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.dataset_reader import DatasetReader
from lerobot.policies.factory import get_policy_class
from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
from lerobot.policies.pi05.rlinf.modeling import RLinfPI05Pytorch
from lerobot.processor import ProcessorStepRegistry
from lerobot.processor.normalize_processor import _NormalizationMixin
from lerobot.scripts import lerobot_train

policy = get_policy_class('pi05')
registry = dict(PreTrainedConfig.get_known_choices())
processor_registry = {name: ProcessorStepRegistry.get(name) for name in ProcessorStepRegistry.list()}
configs = (
    RobotClientDeploymentConfig, RobotClientDaggerConfig,
    PolicyServerDeploymentConfig, PolicyServerDaggerConfig,
    LocalDeploymentConfig, LocalDaggerConfig, TrainPipelineConfig,
    PreTrainedConfig.get_choice_class('pi05'),
)
def config_defaults():
    return tuple(tuple((f.name, f.default, f.default_factory) for f in fields(cls)) for cls in configs)

defaults = config_defaults()
methods = (
    (policy, 'forward'), (policy, 'predict_action_chunk'),
    (RLinfPI05Pytorch, 'forward'), (Pi05PrepareStateTokenizerProcessorStep, '__call__'),
    (RLinfPI05Pytorch, 'embed_suffix'), (_NormalizationMixin, '_apply_transform'),
    (DatasetReader, '_get_query_indices'), (lerobot_train, 'update_policy'),
    (RobotClientDeployment, 'control_loop_action'), (RobotClientDagger, 'control_loop_action'),
)
original = [getattr(owner, name) for owner, name in methods]
for name in (
    'lerobot.async_inference.client.robot_client_recap',
    'lerobot.async_inference.server.policy_server_recap',
    'lerobot.rl.recap.configs',
    'lerobot.datasets.recap.cli',
    'lerobot.datasets.recap.dataset',
    'lerobot.rl.recap.cli',
    'lerobot.policies.pi05.rlinf.recap.value',
    'lerobot.policies.pi05.rlinf.recap.checkpoint',
    'lerobot.policies.pi05.rlinf.recap.configuration',
    'lerobot.policies.pi05.rlinf.recap.policy',
    'lerobot.policies.pi05.rlinf.recap.policy_processor',
    'lerobot.datasets.recap.policy',
    'lerobot.rl.recap.policy_cli',
    'lerobot.policies.pi05.rlinf.recap.policy_checkpoint',
    'lerobot.policies.pi05.rlinf.recap.inference',
    'lerobot.async_inference_local.scripts.deploy_recap',
    'lerobot.async_inference_local.scripts.collect_recap',
    'lerobot.async_inference.server.policy_server_conditioned_recap',
):
    importlib.import_module(name)

assert get_policy_class('pi05') is policy
for name, cls in registry.items():
    assert PreTrainedConfig.get_choice_class(name) is cls, name
assert config_defaults() == defaults
assert {name: ProcessorStepRegistry.get(name) for name in ProcessorStepRegistry.list()} == processor_registry
for (owner, name), method in zip(methods, original, strict=True):
    assert getattr(owner, name) is method, name
"""
    )


def test_local_recap_does_not_import_remote_async_runtime():
    _run_isolated(
        """
import importlib.abc
import sys
sys.path.insert(0, sys.argv[1])
class BlockRemote(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'lerobot.async_inference' or fullname.startswith('lerobot.async_inference.'):
            raise AssertionError('Local RECAP imported the remote runtime: ' + fullname)
sys.meta_path.insert(0, BlockRemote())
import lerobot.async_inference_local.scripts.deploy_recap
import lerobot.async_inference_local.scripts.collect_recap
assert not any(n.startswith('lerobot.async_inference.') for n in sys.modules)
"""
    )
