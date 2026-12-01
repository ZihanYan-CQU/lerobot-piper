import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import draccus
import pytest
from test_dagger_runtime import Engine, Robot, config
from test_runtime import wait_for

from lerobot.async_inference_local.control.intervention import PositionIntervention
from lerobot.async_inference_local.runtime.dagger import LocalDagger
from lerobot.async_inference_local.shared.dagger_configs import LocalDaggerConfig
from lerobot.light import NullStatusIndicator
from lerobot.robots.intervention import teleoperator
from lerobot.robots.xtrainer import XTrainerConfig
from lerobot.teleoperators.xtrainer_leader import XTrainerLeaderConfig


def test_registered_teleoperation_controls_and_records_the_expert(tmp_path, monkeypatch):
    robot = Robot()
    robot.name = "test_follower"
    feedback = {key: f"encoder_{i}" for i, key in enumerate(robot.action_features)}
    robot.observation_features = dict.fromkeys(feedback.values(), float)
    robot.get_observation = lambda: {name: robot.pose[key] for key, name in feedback.items()}
    expert_ticks, policy_targets = [], []
    limit_policy = False

    def send(values):
        if limit_policy:
            policy_targets.append(values["joint_1.pos"])
            values = dict.fromkeys(values, 0.25)
        robot.pose = dict(values)
        if values["joint_1.pos"] == 0.75:
            expert_ticks.append(time.monotonic())
        return dict(values)

    robot.send_action = send
    teleop = SimpleNamespace(action_features=robot.action_features, is_connected=False, value=0.0)
    teleop.get_action = lambda: dict.fromkeys(robot.action_features, teleop.value)
    teleop.connect = lambda: setattr(teleop, "is_connected", True)
    teleop.disconnect = lambda: setattr(teleop, "is_connected", False)
    monkeypatch.setattr(teleoperator, "make_teleoperator_from_config", lambda config: teleop)
    base = config()
    cfg = replace(
        base,
        robot=XTrainerConfig(),
        fps=5,
        interpolation_multiplier=2,
        intervention=PositionIntervention(XTrainerLeaderConfig(), alignment_tolerance=1.0),
        reset_gripper_open_position=None,
        dataset=replace(base.dataset, root=tmp_path / "corrections"),
    )
    runtime = LocalDagger(
        cfg, robot, engine_factory=lambda *a: Engine(), status_indicator=NullStatusIndicator()
    )
    try:
        runtime.start()
        limit_policy = True
        runtime.resume()
        wait_for(lambda: len(policy_targets) >= 3)
        assert policy_targets[:3] == pytest.approx([0.25, 0.5, 0.5])
        limit_policy = False
        runtime.pause()
        runtime.start_correction()
        teleop.value = 0.75
        wait_for(lambda: robot.pose["joint_1.pos"] == 0.75)
        wait_for(lambda: len(expert_ticks) >= 3)
        motor_period = 1 / (cfg.fps * cfg.interpolation_multiplier)
        assert expert_ticks[2] - expert_ticks[0] >= 1.7 * motor_period
        wait_for(lambda: runtime.recorder.frames_in_window > 1)
        runtime.finish_correction()
        assert runtime.recorder.saved_episodes == 1
    finally:
        runtime.stop()
    assert not teleop.is_connected
    info = json.loads((cfg.dataset.root / "meta/info.json").read_text())
    assert info["features"]["observation.state"]["names"] == list(feedback.values())


def test_local_dagger_decodes_existing_robot_intervention_preset(tmp_path):
    root = Path(__file__).resolve().parents[2]
    recipe = json.loads(
        (root / "src/lerobot/async_inference/client/interventions/xtrainer/manual.json").read_text()
    )
    recipe.update(task="place", pretrained_name_or_path="checkpoint")
    local = tmp_path / "dagger.json"
    local.write_text(json.dumps(recipe))
    cfg = draccus.parse(LocalDaggerConfig, args=["--config_path", str(local)])
    assert isinstance(cfg.intervention, PositionIntervention)
    assert cfg.intervention.alignment_tolerance["left_gripper.pos"] == pytest.approx(0.03)
