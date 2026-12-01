import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lerobot.robots.xtrainer import XTrainerConfig, hardware, xtrainer
from lerobot.robots.xtrainer.config_xtrainer import ACTION_KEYS, GRIPPERS, pose_dict
from lerobot.teleoperators.xtrainer_leader import hardware as leader_hardware, xtrainer_leader


def test_checked_dashboard_and_live_gripper_readback():
    channel = hardware.DobotChannel.__new__(hardware.DobotChannel)
    channel.socket = Mock()
    arm = hardware.FollowerArm.__new__(hardware.FollowerArm)
    arm.dashboard = arm.motion = channel
    arm.gripper = Mock()
    arm.closed_tick, arm.open_tick = 3000, 2000
    arm.servo_time = 0.03
    arm.gripper.read.return_value = 2750
    channel.socket.recv.side_effect = [b"0,{90,-90,0,", b"45,10,0},GetAngle();"]
    measured = arm.read()
    assert measured == pytest.approx([math.pi / 2, -math.pi / 2, 0, math.pi / 4, math.radians(10), 0, 0.25])
    channel.socket.recv.side_effect = [b"0,{},ServoJ();"]
    target = [*measured[:6], 0.6004]
    assert arm.send(target) == pytest.approx([*target[:6], 0.6])
    assert b"ServoJ(90.00000000,-90.00000000" in channel.socket.sendall.call_args.args[0]
    arm.gripper.write.assert_called_once_with("Goal_Position", "jaw", 2400, normalize=False)
    channel.socket.recv.side_effect = [b"0,{90,-90,0,45,10,0},GetAngle();"]
    assert arm.read()[-1] == 0.25
    for reply, error in [
        ([b"-1,{},GetAngle();"], RuntimeError),
        ([b"0,{0,0", b""], ConnectionError),
        ([b"0,{1,2},GetAngle();"], ValueError),
        ([b"0,{nan,0,0,0,0,0},GetAngle();"], ValueError),
    ]:
        channel.socket.recv.side_effect = reply
        with pytest.raises(error):
            arm.read()


def test_bimanual_partial_write_closes_both_connections(tmp_path, monkeypatch):
    settings = tmp_path / "dobot.ini"
    settings.write_text("[ROBOT_LEFT]\nip=left\n[ROBOT_RIGHT]\nip=right\n")
    left, right = Mock(), Mock()
    for arm in (left, right):
        arm.read.return_value = [0.0] * 6 + [0.6]
        arm.send.side_effect = lambda target: target
    monkeypatch.setattr(xtrainer, "FollowerArm", Mock(side_effect=[left, right]))
    robot = xtrainer.XTrainer(
        XTrainerConfig(settings_path=settings, calibration_dir=tmp_path, max_joint_step_rad=0.1)
    )
    with robot:
        requested = pose_dict([1.0] * 14)
        issued = robot.send_action(requested)
        assert tuple(issued) == ACTION_KEYS
        assert issued == {k: 1.0 if k in GRIPPERS else 0.1 for k in ACTION_KEYS}
        assert robot.get_observation()["right_joint1.pos"] == 0.0
        with pytest.raises(ValueError):
            robot.send_action(requested | {ACTION_KEYS[-1]: float("nan")})
        assert left.send.call_count == right.send.call_count == 1
        right.send.side_effect = ConnectionError("right follower disconnected")
        with pytest.raises(ConnectionError):
            robot.send_action(requested)
        assert not robot.is_connected
    left.close.assert_called_once()
    right.close.assert_called_once()


def test_signed_leader_counts_unwrap_offsets_and_failed_reads(monkeypatch):
    monkeypatch.setattr(leader_hardware, "dxl", SimpleNamespace(COMM_SUCCESS=0), raising=False)
    hand = leader_hardware.LeaderHand.__new__(leader_hardware.LeaderHand)
    hand.name = "HAND_LEFT"
    hand.reader = Mock()
    hand.reader.txRxPacket.return_value = 0
    hand.reader.isAvailable.return_value = True
    raw = [2**32 - 1024, 0, 0, 0, 0, 0, 2048]
    hand.ids = list(range(1, 8))
    hand.address = 140
    hand.reader.getData.side_effect = lambda motor, *_: raw[motor - 1]
    hand.offset = [0.0, 0.25, 0.0, 0.0, 0.0, 0.0]
    hand.sign = [1, -1, 1, 1, 1, 1]
    hand.reference = [-math.pi / 2] + [0.0] * 5
    hand.gripper_range = math.radians(195), math.radians(165)
    assert hand.read() == pytest.approx([-math.pi / 2, 0.25, 0, 0, 0, 0, 0.5])
    raw[0] = 3072
    assert hand.read()[0] == pytest.approx(-math.pi / 2)
    hand.reader.isAvailable.return_value = False
    with pytest.raises(ConnectionError, match="Missing"):
        hand.read()


def test_sim_leader_keeps_feedback_exclusive_and_retries_release(tmp_path, monkeypatch):
    pose = pose_dict([0.0] * 14)
    rpc = Mock(side_effect=[list(pose.values()), True, None, ConnectionError("lost reply"), False])
    monkeypatch.setattr(xtrainer_leader, "sim_request", rpc)
    config = xtrainer_leader.XTrainerLeaderConfig(sim_socket=tmp_path / "sim", calibration_dir=tmp_path)
    with xtrainer_leader.XTrainerLeader(config) as leader:
        leader.calibrate()
        assert leader.is_calibrated
        with pytest.raises(RuntimeError, match="Enable"):
            leader.send_feedback(pose)
        leader.enable_torque()
        leader.send_feedback(pose)
        with pytest.raises(ConnectionError, match="lost reply"):
            leader.disable_torque()
        with pytest.raises(RuntimeError, match="Enable"):
            leader.send_feedback(pose)
    assert [c.args[1] for c in rpc.call_args_list] == [
        "leader",
        "hand_control",
        "hand_feedback",
        "hand_control",
        "hand_control",
    ]
    assert rpc.call_args_list[-1].kwargs == {"active": False}
