"""Run the remote DAgger and RECAP collectors one control/sample tick at a time."""

import json
import time

import numpy as np
import pytest
import torch
from lerobot_robot_mujoco.panda.config_panda import (
    ACTION_KEYS as PANDA_KEYS,
    PandaMujocoConfig,
    ScriptedPandaTeleopConfig,
)

from examples.mujoco_sim.tests.reacher import JOINT_KEYS, ReacherConfig, ScriptedOperator
from lerobot.async_inference.client.interventions.teleoperator import TeleoperatorInterventionConfig
from lerobot.async_inference.client.recording.rollout_recap import RecapPhase
from lerobot.async_inference.client.robot_client_dagger import RobotClientDagger, RobotClientDaggerConfig
from lerobot.async_inference.client.robot_client_recap import RobotClientRecap, RobotClientRecapConfig
from lerobot.async_inference.shared.helpers import TimedAction
from lerobot.async_inference.shared.rtc_remote import RemoteRTCActionChunk, encode_rollout_observation_id
from lerobot.datasets import LeRobotDataset
from lerobot.light.status_indicator import NullStatusIndicator
from lerobot.utils.constants import ACTION, OBS_STATE

EXPERT_TARGETS = ((-0.11, 0.10), (-0.12, 0.11), (-0.25, 0.12))


@pytest.fixture
def client_options(tmp_path):
    return {
        "robot": ReacherConfig(calibration_dir=tmp_path),
        "policy_type": "smolvla",
        "pretrained_name_or_path": "scripted-reacher",
        "actions_per_chunk": 4,
        "fps": 30,
        "interpolation_multiplier": 2,
        "task": "Move the Reacher joints",
    }


def _policy_chunk(generation, sequence, target):
    stamp = time.time()
    return RemoteRTCActionChunk(
        source_observation_id=encode_rollout_observation_id(generation, sequence),
        chunk_start_step=0,
        observation_timestamp=stamp,
        actions=[
            TimedAction(timestamp=stamp + i / 30, timestep=i, action=torch.tensor(target)) for i in range(4)
        ],
        conditioned_delay=0,
        prefix_length=0,
    )


def _exercise_takeover(client, operator, recorder):
    robot = client._follower_robot
    operator.robot = robot
    previous_generation = client.rollout_generation
    assert client.start_rollout()
    generation = client.rollout_generation
    # Check the generation fence even when the client is accepting autonomous actions.
    assert not client._handle_action_chunk(_policy_chunk(previous_generation, 1, (0.17, 0.16)))
    assert client._handle_action_chunk(_policy_chunk(generation, 0, (0.13, -0.09)))
    # A different outstanding observation's response arrives only after takeover.
    delayed = _policy_chunk(generation, 1, (0.17, 0.16))
    for _ in range(2):
        for _ in range(client.config.interpolation_multiplier):
            assert client.control_loop_action() is not None
        recorder._record_one()
    measured = robot.get_observation()
    assert 0 < measured["shoulder.pos"] < 0.13
    assert -0.09 < measured["elbow.pos"] < 0

    assert client.pause_autonomy()
    recorder._record_one()
    assert client.start_correction()
    assert client.rollout_generation > generation
    sim_time = robot.data.time
    assert not client._handle_action_chunk(delayed)
    assert client.control_loop_action() is None
    assert robot.data.time == sim_time  # no motor tick from the old plan

    expert_states = []
    for target in EXPERT_TARGETS:
        for _ in range(client.config.interpolation_multiplier):
            applied = operator.operate(target)
        observed = robot.get_observation()
        expert_states.append([observed[key] for key in JOINT_KEYS])
        recorder._record_one()
    assert expert_states[-1][0] < expert_states[0][0]
    assert expert_states[-1][1] > expert_states[0][1]
    assert EXPERT_TARGETS[-1][0] < applied["shoulder.pos"] == -robot.target_limit
    assert client.stop_correction()
    return expert_states


def _read_recording(repo_id, root, expert_states):
    dataset = LeRobotDataset(repo_id, root=root)
    assert dataset.num_episodes == 1
    assert tuple(dataset.features[ACTION]["names"]) == JOINT_KEYS
    frames = [dataset[i] for i in range(len(dataset))]
    expert = [frame for frame in frames if frame["intervention"].item()]
    np.testing.assert_allclose(torch.stack([frame[ACTION] for frame in expert]), EXPERT_TARGETS, atol=1e-6)
    np.testing.assert_allclose(torch.stack([frame[OBS_STATE] for frame in expert]), expert_states, atol=1e-6)
    return frames


def test_dagger_saves_only_the_scripted_correction(client_options, tmp_path):
    root, repo_id = tmp_path / "dagger", "local/reacher_dagger"
    operator = ScriptedOperator()
    config = RobotClientDaggerConfig(
        **client_options,
        dagger_dataset_repo_id=repo_id,
        dagger_dataset_root=root,
        dagger_dataset_video=False,
        dagger_num_episodes=1,
    )
    client = RobotClientDagger(config, dagger_controller=operator, status_indicator=NullStatusIndicator())
    try:
        states = _exercise_takeover(client, operator, client.correction_recorder)
    finally:
        client.stop()
    frames = _read_recording(repo_id, root, states)
    assert len(frames) == len(EXPERT_TARGETS)


def _scripted_identity(config):
    # Fixture identity when driving collector ticks without a policy server.
    return {
        "schema_version": 1,
        "identity_source": "server_checkpoint_files",
        "model_version": "sha256:" + "a" * 64,
        "server_load_id": config.pretrained_name_or_path,
        "policy_type": config.policy_type,
    }


def test_recap_keeps_autonomy_pause_and_correction_in_one_episode(client_options, tmp_path):
    root, repo_id = tmp_path / "recap", "local/reacher_recap"
    operator = ScriptedOperator()
    config = RobotClientRecapConfig(
        **client_options,
        recap_dataset_repo_id=repo_id,
        recap_dataset_root=root,
        recap_dataset_video=False,
        recap_num_episodes=1,
    )
    client = RobotClientRecap(config, dagger_controller=operator, status_indicator=NullStatusIndicator())
    client.policy_identity = _scripted_identity(config)
    try:
        states = _exercise_takeover(client, operator, client.rollout_recorder)
        assert client.finish_rollout("failure", reason="scripted_outcome")
    finally:
        client.stop()
    frames = _read_recording(repo_id, root, states)
    phases = [f["recap.phase"].item() for f in frames]
    assert phases == [RecapPhase.AUTONOMOUS] * 2 + [RecapPhase.PAUSED] + [RecapPhase.INTERVENTION] * 3
    assert [f["recap.action_valid"].item() for f in frames] == [True, True, False, True, True, True]
    (sidecar,) = (root / "meta/recap").glob("*.json")
    outcome = json.loads(sidecar.read_text())
    assert outcome["frame_count"] == len(frames)
    assert outcome["status"] == "committed" and outcome["outcome"] == "failure"


def test_panda_recap_records_positions_and_validity_with_the_configured_operator(panda_model_path, tmp_path):
    root, repo_id = tmp_path / "recap", "local/panda_recap"
    operator = ScriptedPandaTeleopConfig(calibration_dir=tmp_path)
    config = RobotClientRecapConfig(
        robot=PandaMujocoConfig(model_path=panda_model_path, calibration_dir=tmp_path),
        intervention=TeleoperatorInterventionConfig(
            teleop=operator, alignment_tolerance=dict.fromkeys(PANDA_KEYS, 0.19) | {"gripper.pos": 0.045}
        ),
        policy_type="smolvla",
        pretrained_name_or_path="scripted-panda",
        actions_per_chunk=4,
        fps=30,
        interpolation_multiplier=2,
        task="Move the Panda arm and close its fingers",
        recap_dataset_repo_id=repo_id,
        recap_dataset_root=root,
        recap_dataset_video=False,
        recap_num_episodes=1,
    )
    client = RobotClientRecap(config, status_indicator=NullStatusIndicator())
    client.policy_identity = _scripted_identity(config)
    sample = client.rollout_recorder._record_one
    try:
        assert client.start_rollout()
        target = (0.045, -0.06, 0.035, -1.53, -0.045, 1.61, -0.825, 0.075)
        assert client._handle_action_chunk(_policy_chunk(client.rollout_generation, 0, target))
        for _ in range(config.interpolation_multiplier):
            assert client.control_loop_action() is not None
        sample()
        assert client.pause_autonomy()
        sample()
        assert client.start_correction()
        for _ in range(5):
            for _ in range(config.interpolation_multiplier):
                client.control_loop_action()
            sample()
        assert client.stop_correction()
        assert client.finish_rollout("success", reason="scripted_outcome")
    finally:
        client.stop()
    dataset = LeRobotDataset(repo_id, root=root)
    assert dataset.meta.robot_type == "mujoco_panda" and dataset.num_episodes == 1
    assert tuple(dataset.features[ACTION]["names"]) == PANDA_KEYS
    frames = list(dataset)
    assert [f["recap.phase"].item() for f in frames] == [
        RecapPhase.AUTONOMOUS,
        RecapPhase.PAUSED,
        *([RecapPhase.INTERVENTION] * 5),
    ]
    assert [f["recap.action_valid"].item() for f in frames] == [True, False, *([True] * 5)]
    torch.testing.assert_close(
        torch.stack([f[ACTION] for f in frames[2:]]), torch.tensor(operator.target).repeat(5, 1)
    )
    assert frames[-1][OBS_STATE][7] < frames[2][OBS_STATE][7]
    (sidecar,) = (root / "meta/recap").glob("*.json")
    outcome = json.loads(sidecar.read_text())
    assert outcome["outcome"] == "success" and outcome["frame_count"] == len(frames)
    saved_config = outcome["client_config"]
    assert saved_config["robot"]["type"] == "mujoco_panda"
    assert saved_config["intervention"]["teleop"]["type"] == "scripted_panda"
    assert RobotClientRecapConfig.from_dict(saved_config).to_dict() == saved_config
