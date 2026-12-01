import json
import math
from dataclasses import fields, replace
from importlib.resources import files
from unittest.mock import Mock

import draccus
import pytest
from draccus.utils import ParsingError

from lerobot.async_inference.client.configs.intervention import parse_intervention_client
from lerobot.async_inference.client.interventions.piper.config import (
    PiperHardwareConfig,
    PiperInterventionConfig,
)
from lerobot.async_inference.client.interventions.teleoperator import TeleoperatorInterventionConfig
from lerobot.async_inference.client.robot_client_dagger import (
    DAggerPhase,
    RobotClientDagger,
    RobotClientDaggerConfig,
)
from lerobot.async_inference.client.robot_client_deployment import RobotClientDeployment
from lerobot.async_inference.client.robot_client_recap import RobotClientRecap, RobotClientRecapConfig
from lerobot.light import NullStatusIndicator
from tests.async_inference.test_robot_client_dagger import _FakeController, _make_client
from tests.mocks.mock_robot import MockRobotConfig
from tests.mocks.mock_teleop import MockTeleopConfig


def _config(tmp_path, teleop=None, tolerance=0.05, **kwargs):
    robot = MockRobotConfig(calibration_dir=tmp_path, random_values=False, static_values=[0.0] * 3)
    teleop = teleop or MockTeleopConfig(
        calibration_dir=tmp_path, random_values=False, static_values=[0.0] * 3
    )
    return RobotClientDaggerConfig(
        robot=robot,
        intervention=TeleoperatorInterventionConfig(teleop, tolerance),
        actions_per_chunk=4,
        policy_type="smolvla",
        pretrained_name_or_path="test",
        **kwargs,
    )


@pytest.fixture(params=[RobotClientDaggerConfig, RobotClientRecapConfig])
def client_cli(request, tmp_path):
    args = ["--policy_type=smolvla", "--pretrained_name_or_path=test", "--actions_per_chunk=4"]
    if request.param is RobotClientRecapConfig:
        args += ["--recap_dataset_repo_id=test/recap", f"--recap_dataset_root={tmp_path}"]
    return request.param, args


def test_piper_cli_keeps_legacy_settings_and_validation(client_cli):
    cls, args = client_cli
    args = [*args, "--robot.type=piper_follower", "--intervention.type=piper"]
    config = parse_intervention_client(cls, [*args, "--dagger_master_can_name", "teaching"])
    explicit = draccus.parse(cls, args=[*args, "--intervention.hardware.master_can_name=teaching"])
    assert config == explicit
    assert config.intervention.hardware == PiperHardwareConfig(master_can_name="teaching")
    assert config.intervention.hardware.handover_gripper_tolerance == 0.001
    assert config.reset_gripper_open_position == 0.07
    assert config.to_dict()["intervention"]["hardware"]["master_can_name"] == "teaching"
    assert "dagger_master_can_name" not in {f.name for f in fields(cls)} | config.to_dict().keys()
    # Legacy Python keywords override fields on the explicitly selected backend.
    backup = replace(config, dagger_master_can_name="backup")
    assert backup.dagger_master_can_name == "backup"
    backup.dagger_master_can_name = "changed"
    assert backup.to_dict()["intervention"]["hardware"]["master_can_name"] == "changed"
    with pytest.raises(ParsingError) as rejected:
        parse_intervention_client(cls, [*args, "--dagger_follower_can_name=can_master"])
    assert "different CAN interfaces" in str(rejected.value.__cause__.__cause__)


@pytest.mark.parametrize("file_uses_legacy", [True, False])
def test_cli_overrides_piper_config_files_in_either_spelling(client_cli, tmp_path, file_uses_legacy):
    cls, args = client_cli
    hardware = {"master_can_name": "file", "follower_can_name": "slave", "follower_first": False}
    if file_uses_legacy:
        config_file = {
            "intervention": {"type": "piper"},
            **{f"dagger_{name}": value for name, value in hardware.items()},
        }
        override = "--intervention.hardware.master_can_name=cli"
    else:
        config_file = {"intervention": {"type": "piper", "hardware": hardware}}
        override = "--dagger_master_can_name=cli"
    path = tmp_path / "piper.json"
    path.write_text(json.dumps({"robot": {"type": "piper_follower"}, **config_file}))
    config = parse_intervention_client(cls, [*args, f"--config_path={path}", override])
    assert config.intervention.hardware == PiperHardwareConfig(
        master_can_name="cli", follower_can_name="slave", follower_first=False
    )
    encoded = config.to_dict()
    assert encoded["robot"]["type"] == "piper_follower"
    assert cls.from_dict(encoded).to_dict() == encoded


def test_piper_runtime_receives_selected_settings_and_rtc_diagnostics(monkeypatch):
    args = [
        "--robot.type=piper_follower",
        "--intervention.type=piper",
        "--policy_type=smolvla",
        "--pretrained_name_or_path=test",
        "--actions_per_chunk=4",
        "--debug_rtc_diagnostics=true",
        "--dagger_master_can_name=legacy",
        "--intervention.hardware.master_can_name=teaching",
        "--dagger_handover_gripper_tolerance=0.002",
    ]
    cfg = parse_intervention_client(RobotClientDaggerConfig, args)
    controller = Mock()
    monkeypatch.setattr(
        "lerobot.async_inference.client.interventions.piper.controller.PiperInterventionController",
        controller,
    )
    follower = object()
    cfg.intervention.make_controller(follower, cfg)
    controller.assert_called_once_with(
        follower,
        PiperHardwareConfig(
            master_can_name="teaching", handover_gripper_tolerance=0.002, debug_command_timing=True
        ),
    )


@pytest.mark.parametrize("robot_type", ["mock_robot", "piper_follower"])
def test_teleop_selects_backend_and_ignores_inactive_fields_in_old_files(client_cli, robot_type):
    cls, args = client_cli
    args = [
        *args,
        f"--robot.type={robot_type}",
        *(["--robot.cameras={}"] if robot_type == "piper_follower" else []),
        "--intervention.teleop.type=mock_teleop",
        "--intervention.alignment_tolerance=0.2",
    ]
    config = parse_intervention_client(cls, args)
    assert config == draccus.parse(cls, args=[*args, "--intervention.type=teleoperator"])
    assert config.to_dict()["intervention"] == {
        "type": "teleoperator",
        "teleop": {"type": "mock_teleop", **draccus.encode(config.intervention.teleop)},
        "alignment_tolerance": 0.2,
        "follow_during_autonomy": False,
    }
    assert config.reset_gripper_open_position is None
    legacy = {**draccus.encode(config), "dagger_master_can_name": "same", "dagger_follower_can_name": "same"}
    assert draccus.decode(cls, legacy) == config
    assert (
        parse_intervention_client(
            cls, [*args, "--dagger_master_can_name=same", "--dagger_follower_can_name=same"]
        )
        == config
    )
    with pytest.raises(ParsingError):
        parse_intervention_client(cls, [*args, "--intervention.type=piper"])


@pytest.mark.parametrize("robot_type", ["piper_follower", "mock_robot"])
@pytest.mark.parametrize("legacy_options", [False, True])
def test_unconfigured_robot_is_rejected_before_connecting(
    client_cli, robot_type, legacy_options, monkeypatch
):
    cls, args = client_cli
    args = [*args, f"--robot.type={robot_type}"]
    if legacy_options:
        args.append("--dagger_master_can_name=teaching")
    cfg = parse_intervention_client(cls, args)
    assert cfg.intervention is None
    assert replace(cfg, dagger_master_can_name="teaching").intervention is None
    assert cls.from_dict(cfg.to_dict()).intervention is None
    assert cfg.reset_gripper_open_position is None
    monkeypatch.setattr(
        RobotClientDeployment, "__init__", lambda *_: pytest.fail("connected before validation")
    )
    client_class = RobotClientRecap if cls is RobotClientRecapConfig else RobotClientDagger
    with pytest.raises(ValueError, match=f"No intervention configured.*{robot_type}"):
        client_class(cfg)


def test_piper_profile_explicitly_selects_the_dual_can_backend(client_cli):
    cls, args = client_cli
    profile = files("lerobot.async_inference.client.interventions").joinpath("piper", "dual_can.json")
    cfg = parse_intervention_client(cls, [*args, f"--config_path={profile}"])
    assert cfg.robot.type == "piper_follower"
    assert cfg.intervention == PiperInterventionConfig()
    assert cfg.reset_gripper_open_position == 0.07


def test_backend_options_alone_do_not_select_a_backend(client_cli):
    cls, args = client_cli
    with pytest.raises(ParsingError, match="Set --intervention.type"):
        parse_intervention_client(
            cls, [*args, "--robot.type=piper_follower", "--intervention.hardware.master_can_name=arm"]
        )


@pytest.mark.parametrize("intervention", [None, PiperInterventionConfig()], ids=["unconfigured", "piper"])
def test_injected_controller_requires_send_policy_action_before_connect(tmp_path, monkeypatch, intervention):
    cfg = replace(_config(tmp_path), intervention=intervention)
    legacy = Mock(spec=["send_same_action"])
    monkeypatch.setattr(
        RobotClientDeployment, "__init__", lambda *_: pytest.fail("connected before validation")
    )
    with pytest.raises(TypeError, match="send_policy_action"):
        RobotClientDagger(cfg, dagger_controller=legacy)


def test_piper_config_uses_an_injected_intervention_controller_directly(tmp_path):
    cfg = replace(_config(tmp_path), intervention=PiperInterventionConfig())
    controller = _FakeController()
    client = RobotClientDagger(cfg, dagger_controller=controller, status_indicator=NullStatusIndicator())
    try:
        assert client.intervention_controller is client.dagger_controller is controller
        assert client.start_rollout() and client.pause_autonomy()
    finally:
        client.stop()


def test_single_arm_dispatches_even_without_recording_and_labels_the_original_target(tmp_path, monkeypatch):
    # A single-arm configuration need not satisfy the Piper-specific CAN constraints.
    cfg = _config(tmp_path, dagger_master_can_name="unused", dagger_follower_can_name="unused")
    assert cfg.to_dict()["intervention"]["teleop"]["type"] == "mock_teleop"
    client = RobotClientDagger(cfg, status_indicator=NullStatusIndicator())
    control = client.dagger_controller
    sent = []

    def send_clipped(action):
        sent.append(dict(action))
        return dict.fromkeys(action, 0.01)

    monkeypatch.setattr(client._follower_robot, "send_action", send_clipped)
    # Exercise the standard Robot API with an additional observation-only channel.
    observe = client._follower_robot.get_observation
    monkeypatch.setattr(client._follower_robot, "read_joint_positions", None)
    monkeypatch.setattr(client._follower_robot, "get_observation", lambda: {**observe(), "temperature": 25})
    try:
        assert client.start_rollout() and client.pause_autonomy()
        assert not client.correction_recorder.enabled
        control.teleop.config.static_values = [1.0] * 3
        before = len(sent)
        assert not client.start_correction()
        assert client.dagger_phase is DAggerPhase.PAUSED and len(sent) == before

        control.teleop.config.static_values = [0.02] * 3
        assert client.start_correction()
        with pytest.raises(RuntimeError, match="expected policy"):
            control.send_policy_action(sent[-1])
        control.teleop.config.static_values = [0.3, -0.4, 0.5]
        client.control_loop_action()
        assert list(sent[-1].values()) == control.teleop.config.static_values
        cached = control.read_expert_action()
        assert cached == sent[-1]
        control.teleop.config.static_values = [float("nan")] * 3
        assert control.read_expert_action() == cached
        client.control_loop_action()
        assert client.dagger_phase is DAggerPhase.FAULT
        assert list(sent[-1].values()) == [0.0] * 3  # Hold measured positions on an expert read failure.
        assert all(math.isfinite(value) for command in sent for value in command.values())
    finally:
        client.stop()
    assert not control.teleop.is_connected and not client._follower_robot.is_connected


def test_controller_rejects_an_incompatible_teleoperator_before_connect(tmp_path):
    config = _config(tmp_path, teleop=MockTeleopConfig(calibration_dir=tmp_path, n_motors=2))
    with pytest.raises(ValueError, match="same absolute action keys"):
        RobotClientDagger(config, status_indicator=NullStatusIndicator())


def test_follow_uses_measured_position_and_releases_on_feedback_failure(tmp_path, monkeypatch):
    robot, teleop = Mock(), Mock()
    robot.action_features = teleop.action_features = teleop.feedback_features = {"elbow": float}
    teleop.get_action.return_value = robot.read_joint_positions.return_value = {"elbow": 0.0}
    monkeypatch.setattr(
        "lerobot.async_inference.client.interventions.teleoperator.make_teleoperator_from_config",
        lambda _: teleop,
    )
    config = replace(_config(tmp_path).intervention, follow_during_autonomy=True)
    control = config.make_controller(robot, None)
    try:
        control.prepare_autonomy()
        teleop.enable_torque.assert_called_once_with()
        robot.send_action.return_value = {"elbow": 0.25}
        robot.read_joint_positions.return_value = {"elbow": 0.12}
        assert control.send_policy_action({"elbow": 0.9}) == {"elbow": 0.25}
        teleop.send_feedback.assert_called_with({"elbow": 0.12})

        teleop.send_feedback.side_effect = ConnectionError("lost feedback")
        with pytest.raises(ConnectionError, match="lost feedback"):
            control.send_policy_action({"elbow": 0.3})
        teleop.disable_torque.assert_called_once_with()
        robot.send_action.assert_called_with({"elbow": 0.12})
        with pytest.raises(RuntimeError, match="paused"):
            control.send_policy_action({"elbow": 0.4})
    finally:
        control.close()


def test_teleoperator_without_torque_control_rejects_active_follow_before_connect(tmp_path):
    config = replace(_config(tmp_path).intervention, follow_during_autonomy=True)
    robot = Mock(action_features={f"motor_{i}.pos": float for i in (1, 2, 3)})
    with pytest.raises(ValueError, match="actuated teleoperator"):
        config.make_controller(robot, None)


def test_piper_reset_does_not_accept_single_arm_feedback(tmp_path, monkeypatch):
    client, controller, _ = _make_client(tmp_path)
    assert client.dagger_controller is controller
    monkeypatch.setattr(controller, "read_reset_feedback", lambda _: {"follower": controller.pose})
    try:
        assert not client.reset_rollout()
        assert not client.start_rollout()
        assert "master" in client.reset_error
    finally:
        client.stop()
