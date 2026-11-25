"""Check RLT execution receipts using loopback gRPC and the MuJoCo joint servo."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import grpc
import pytest
import torch
from lerobot_robot_mujoco.panda.config_panda import PandaMujocoConfig

from examples.mujoco_sim.tests.reacher import JOINT_KEYS, ReacherConfig
from lerobot.async_inference.client.robot_client_deployment import (
    RobotClientDeployment,
    RobotClientDeploymentConfig,
)
from lerobot.async_inference.server.policy_server_deployment import (
    PolicyServerDeployment,
    PolicyServerDeploymentConfig,
)
from lerobot.async_inference.shared.rlt_config import RLTClientConfig, RLTServerConfig
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.rlt_actor.configuration_rlt_actor import OBS_REFERENCE
from lerobot.rl.rlt.features import FrozenRLTFeatures
from lerobot.rl.rlt.rollout import RewardSignal
from lerobot.transport import services_pb2_grpc
from lerobot.utils.constants import ACTION, OBS_STATE
from tests.rl.test_rlt_rtc import Features


@pytest.fixture
def rlt_arm(request, tmp_path, sim_profile):
    # Exercise clipping on the Reacher joints and on the Panda hand.
    if sim_profile.parent.name == "reacher":
        return ReacherConfig(calibration_dir=tmp_path), JOINT_KEYS, torch.tensor([0.45, -0.37])
    options = json.loads(sim_profile.read_text())["robot"]
    options.pop("type")
    config = PandaMujocoConfig(
        model_path=request.getfixturevalue("panda_model_path"), calibration_dir=tmp_path, **options
    )
    return (
        config,
        config.action_keys,
        torch.tensor([0.18, 0.19, -0.12, -1.70, 0.14, 1.46, -0.55, -0.025]),
    )


class ScriptedJointFeatures(Features):
    def __init__(self, config, goal):
        super().__init__(config)
        self.goal = goal

    def encode(self, raw, *, committed_prefix=None):
        state = super().encode({"value": 0}, committed_prefix=committed_prefix)
        measured = raw[OBS_STATE].reshape_as(self.goal)
        target = measured + 0.8 * (self.goal - measured)
        state[OBS_STATE] = measured
        state[OBS_REFERENCE] = self.coordinates.normalize(target).repeat(self.config.reference_horizon, 1)
        return state


@pytest.fixture
def rlt_server(tmp_path, monkeypatch, rlt_arm):
    robot, keys, goal = rlt_arm

    def load_scripted_features(checkpoint, *, config_factory, **kwargs):
        source = SimpleNamespace(
            type="pi05",
            backend="rlinf",
            use_rlt=True,
            use_peft=False,
            chunk_size=14,
            rlt_embed_dim=4,
            action_feature_names=keys,
            input_features={OBS_STATE: PolicyFeature(FeatureType.STATE, (len(keys),))},
            output_features={ACTION: PolicyFeature(FeatureType.ACTION, (len(keys),))},
        )
        return ScriptedJointFeatures(config_factory(source, f"scripted-{robot.type}"), goal)

    monkeypatch.setattr(FrozenRLTFeatures, "from_pretrained", load_scripted_features)
    config = RLTServerConfig(enabled=True, replay_dir=str(tmp_path / "replay"), io_contract="vla_normalized")
    server = PolicyServerDeployment(PolicyServerDeploymentConfig(rlt=config))
    with ThreadPoolExecutor(max_workers=4) as pool:
        transport = grpc.server(pool)
        services_pb2_grpc.add_AsyncInferenceServicer_to_server(server, transport)
        try:
            port = transport.add_insecure_port("127.0.0.1:0")
            transport.start()
            yield server, f"127.0.0.1:{port}"
        finally:
            transport.stop(0).wait(timeout=3)
            server.stop()


@pytest.mark.parametrize(
    "sim_profile", ["reacher/mujoco", "panda/mujoco", "panda/mujoco_encoders"], indirect=True
)
def test_remote_rlt_replays_each_clipped_target(rlt_server, rlt_arm):
    server, address = rlt_server
    robot, keys, goal = rlt_arm
    config = RobotClientDeploymentConfig(
        robot=robot,
        policy_type="pi05",
        pretrained_name_or_path=f"scripted-{robot.type}",
        policy_device="cpu",
        server_address=address,
        fps=30,
        interpolation_multiplier=2,
        actions_per_chunk=14,
        resize_images_on_client=False,
        startup_calibration_runs=1,
        startup_calibration_timeout_s=5,
        request_timeout_s=5,
        rlt=RLTClientConfig(enabled=True, reward_provider="manual"),
    )
    client = RobotClientDeployment(config)
    executed, rewards = [], []

    def reward(raw, actual):
        measured = torch.tensor([raw[key] for key in client.robot.observation_features])
        rewards.append(-torch.linalg.vector_norm(goal - measured).item())
        executed.append(actual.clone())
        return RewardSignal(rewards[-1], truncated=len(rewards) == 22)

    runtime = client._rlt_runtime
    runtime.reward = reward
    worker = threading.Thread(target=runtime.run, daemon=True)
    try:
        assert client.start(), client.worker_error
        assert client.robot.data.time == 0
        initial = torch.tensor(list(client.robot.get_observation().values()))
        worker.start()
        assert client.start_rollout()
        replay = server._rlt_runtime.replay
        deadline = time.monotonic() + 10
        while len(replay) < 3 and not client.worker_error and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client.worker_error is None
        rows = list(replay._data)
        assert [row.valid_steps for row in rows] == [10, 10, 2]
        assert rows[-1].truncated and not rows[-1].terminated
        assert len(rewards) == 22
        assert client.robot.data.time == pytest.approx(44 / 60)
        measured = torch.tensor(list(client.robot.get_observation().values()))
        assert ((measured - initial).abs() > 0.05).all()

        # The scripted feature fixture uses the same zero anchor for every window.
        coordinates = server._rlt_runtime.features.snapshot_coordinates()
        planned = coordinates.decode(torch.cat([row.planned_action[: row.valid_steps] for row in rows]))
        actual = coordinates.decode(torch.cat([row.action[: row.valid_steps] for row in rows]))
        if isinstance(robot, ReacherConfig):
            expected = planned.clamp(-client.robot.target_limit, client.robot.target_limit)
        else:
            expected = planned.clone()
            expected[:, -1].clamp_(0, 0.08)
        assert (expected != planned).any()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual, torch.stack(executed))
        stored_rewards = torch.cat([row.rewards[: row.valid_steps].flatten() for row in rows])
        torch.testing.assert_close(stored_rewards, torch.tensor(rewards))
    finally:
        client.stop()
        if worker.ident is not None:
            worker.join(timeout=3)
    assert not worker.is_alive()
