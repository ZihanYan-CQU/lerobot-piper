"""The simulation plugin can resolve its own devices without any Piper installation."""

import subprocess
import sys


def test_device_factories_work_without_the_piper_plugin_or_sdk():
    code = """
import sys
from importlib.metadata import entry_points

# Simulate missing optional packages even in a developer environment with real hardware extras.
# find_spec() still reports them as unavailable to LeRobot's dependency checks.
sys.modules.update(dict.fromkeys(['lerobot_robot_piper_mujoco', 'pyAgxArm', 'can']))
import lerobot_robot_mujoco
from lerobot.robots import RobotConfig, make_robot_from_config
from lerobot.teleoperators import TeleoperatorConfig, make_teleoperator_from_config
assert 'mujoco' not in sys.modules
for name in ('panda', 'reacher'):
    robot = make_robot_from_config(RobotConfig.get_choice_class(f'mujoco_{name}')())
    teleop = make_teleoperator_from_config(TeleoperatorConfig.get_choice_class(f'scripted_{name}')())
    assert robot.action_features == teleop.action_features
model, = entry_points(group='lerobot_mujoco.models', name='panda')
assert model.load().default_path().name == 'scene.xml'

from lerobot.async_inference.client.configs.intervention import parse_intervention_client
from lerobot.async_inference.client.robot_client_dagger import RobotClientDaggerConfig
from lerobot.async_inference.client.robot_client_recap import RobotClientRecapConfig
args = ['--robot.type=mujoco_panda', '--intervention.teleop.type=scripted_panda',
        '--intervention.alignment_tolerance=0.1', '--policy_type=smolvla',
        '--pretrained_name_or_path=test', '--actions_per_chunk=4']
for cls, extra in [(RobotClientDaggerConfig, []),
                   (RobotClientRecapConfig, ['--recap_dataset_repo_id=test/run', '--recap_dataset_root=/tmp/run'])]:
    cfg = parse_intervention_client(cls, [*args, *extra])
    assert cfg.to_dict()['intervention']['type'] == 'teleoperator'
client = 'lerobot.async_inference.client'
assert {f'{client}.interventions.piper.controller', f'{client}.interventions.piper.bridge'}.isdisjoint(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True)
