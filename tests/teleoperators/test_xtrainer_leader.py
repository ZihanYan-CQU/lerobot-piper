"""Exercise the physical X-Trainer backend through two PTYs and the real Dynamixel SDK."""

import math
import subprocess
import sys
from codecs import BOM_UTF8
from contextlib import ExitStack
from functools import partial
from importlib.resources import files

import pytest

from lerobot.robots.xtrainer.config_xtrainer import ACTION_KEYS, pose_dict, read_settings
from lerobot.teleoperators.xtrainer_leader.calibrate import main as calibrate_dobot
from lerobot.teleoperators.xtrainer_leader.config_xtrainer_leader import XTrainerLeaderConfig
from lerobot.teleoperators.xtrainer_leader.xtrainer_leader import XTrainerLeader

try:
    import dynamixel_sdk as dxl

    from tests.mocks.mock_dynamixel import (
        MockInstructionPacket,
        MockMotors,
        MockPortHandler,
        MockStatusPacket,
    )
except ImportError:
    pytest.skip("Requires the Dynamixel SDK and POSIX mock serial ports", allow_module_level=True)


class HandBus:
    """Respond on the wire only to expected packets. Keep goal, encoder, and torque registers separate."""

    def __init__(self, first_id, signs, events):
        self.serial = MockMotors()
        self.ids = [first_id + n for n in (0, 1, 3, 4, 5, 6, 7)]
        self.aux = first_id + 2
        self.signs = signs
        self.events = events
        self.mode = dict.fromkeys(self.ids, 3)
        self.homing = dict.fromkeys(self.ids, 0)
        self.zero_ticks = (
            [1024, 1536, 1280, 768, 1664, 900] if first_id == 1 else [1024, 2171, 801, 1536, 1984, 3096]
        )
        self.raw = dict(zip(self.ids, [*self.zero_ticks, 2048], strict=True))
        self.goals = dict.fromkeys(self.ids, 3000)  # Old set-points must be replaced before enabling.
        self.torque = dict.fromkeys([*self.ids, self.aux], True)
        self.refuse_enable = self.refuse_release = self.drop_goal = None
        for motor in self.torque:
            for active in (False, True):
                self.serial.stub(
                    receive_bytes=MockInstructionPacket.write(motor, int(active), 64, 1),
                    send_fn=partial(self.set_torque, motor, active),
                )
            self.serial.stub(
                receive_bytes=MockInstructionPacket.read(motor, 64, 1),
                send_fn=lambda _, m=motor: MockStatusPacket.read(m, int(self.torque[m]), 1),
            )
        for motor in self.ids:
            self.serial.stub(
                receive_bytes=MockInstructionPacket.read(motor, 11, 1),
                send_fn=lambda _, m=motor: MockStatusPacket.read(m, self.mode[m], 1),
            )
            self.serial.stub(
                receive_bytes=MockInstructionPacket.read(motor, 20, 4),
                send_fn=lambda _, m=motor: MockStatusPacket.read(m, self.homing[m], 4),
            )
            self.serial.build_read_stub(48, 4, motor, 4095)
            self.serial.build_read_stub(52, 4, motor, 0)
        for address, registers in ((116, self.goals), (132, self.raw), (140, self.raw)):
            self.serial.stub(
                receive_bytes=MockInstructionPacket.sync_read(self.ids, address, 4),
                send_fn=lambda _, regs=registers: b"".join(
                    MockStatusPacket.read(m, regs[m], 4) for m in self.ids
                ),
            )

    def set_torque(self, motor, active, _calls):
        self.events.append(("torque", motor, active))
        # Model a lost enable acknowledgement AFTER applying it, or an acknowledged but stuck release.
        if active or motor != self.refuse_release:
            self.torque[motor] = active
        if active and self.mode.get(motor) == 3:
            offset = self.homing[motor]
            self.raw[motor] = (self.raw[motor] - offset) % 4096 + offset
        if active and motor == self.refuse_enable:
            return b""
        return MockStatusPacket.build(motor, params=[], length=4)

    def expect_goals(self, ticks):
        goals = dict(zip(self.ids, ticks, strict=True))

        def store(_calls):
            self.events.append(("goals", self.ids[0], ticks.copy()))
            for motor, tick in goals.items():
                if motor != self.drop_goal:
                    self.goals[motor] = tick
                    if self.torque[motor]:
                        self.raw[motor] = tick
            return b""

        self.serial.stub(receive_bytes=MockInstructionPacket.sync_write(goals, 116, 4), send_fn=store)

    def ini(self, name, jaw_open_deg):
        return (
            f"[{name}]\nport={self.serial.port}\nbaud_rate=1000000\n"
            f"joint_ids={','.join(map(str, self.ids[:6]))}\nappend_id={self.aux}\n"
            f"joint_offsets={','.join(str(tick * math.tau / 4096) for tick in self.zero_ticks)}\n"
            f"joint_signs={','.join(map(str, self.signs))}\nstart_joints=0,0,0,0,0,0\n"
            f"gripper_config={self.ids[-1]},180,{jaw_open_deg}\n"
        )


@pytest.fixture
def pair(tmp_path, monkeypatch):
    if sys.platform == "darwin":
        monkeypatch.setattr(dxl, "PortHandler", MockPortHandler)
    events = []
    left = HandBus(1, [1, -1, 1, -1, 1, -1], events)
    right = HandBus(11, [-1, 1, -1, 1, -1, 1], events)
    left.mode[1] = 4
    left.raw[1] = -3072  # Same encoder orientation, different signed multi-turn count.
    right.raw[11] = 5120  # Single-turn register resets to 1024 when torque is enabled.
    with ExitStack() as cleanup:
        for bus in (left, right):
            bus.serial.open()
            cleanup.callback(bus.serial.close)
            bus.expect_goals([tick % 4096 if bus.mode[m] == 3 else tick for m, tick in bus.raw.items()])
        settings = tmp_path / "dobot.ini"
        settings.write_text(left.ini("HAND_LEFT", 135) + right.ini("HAND_RIGHT", 225))
        yield left, right, XTrainerLeaderConfig(settings_path=settings, calibration_dir=tmp_path)


def test_generic_calibrator_and_leader_driver_are_independent_of_dobot_setup():
    # Choice registration is process-global. Use the same clean start as the real CLI.
    script = """
import sys
from lerobot.scripts import lerobot_calibrate
from lerobot.teleoperators.config import TeleoperatorConfig
assert "xtrainer_leader" not in TeleoperatorConfig.get_known_choices()
from lerobot.teleoperators.xtrainer_leader.xtrainer_leader import XTrainerLeader
assert "lerobot.teleoperators.xtrainer_leader.calibrate" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=45)


def test_calibrate_cli_and_reload_dual_hand_offsets(pair, monkeypatch):
    left, right, config = pair
    path = config.settings_path
    reference = [0.25, -0.5, 0.75, -1, 0.5, -0.25]
    source = path.read_text().replace("start_joints=0,0,0,0,0,0", "start_joints=.25,-.5,.75,-1,.5,-.25")
    source = "\n".join(line for line in source.split("\n") if not line.startswith("joint_offsets="))
    source = source.replace("gripper_config=8,180,135", "gripper_config=8")
    source = source.replace(
        "gripper_config=18,180,225", "joint_offsets=unmeasured\nGripper_Config : 18,\n  180, 225"
    )
    extra = "; operator notes\r\n[ROBOT_LEFT]\r\nIP = example.local\r\n"
    path.write_bytes(BOM_UTF8 + (source.replace("\n", "\r\n") + extra).encode())
    path.chmod(0o640)
    initial = [list(bus.raw.values())[:6] for bus in (left, right)]
    prompts = []

    def position_hands(prompt):
        prompts.append(prompt)
        assert not any(left.torque.values()) and not any(right.torque.values())
        bus, closed, opened = (left, 2304, 1792) if "HAND_LEFT" in prompt else (right, 4000, 192)
        if "CLOSE" in prompt:
            bus.raw[bus.ids[-1]] = closed
        elif "OPEN" in prompt:
            bus.raw[bus.ids[-1]] = opened
        else:
            assert "14.3, -28.6" in prompt  # the configured reference, displayed in degrees
        return ""

    monkeypatch.setattr("builtins.input", position_hands)
    calibrate_dobot(["--settings-path", str(path), "--position-address", "132"])
    assert len(prompts) == 6 and not any(event[0] == "goals" for event in left.events)
    assert path.read_bytes().startswith(BOM_UTF8) and path.read_bytes().endswith(extra.encode())
    assert path.stat().st_mode & 0o777 == 0o640
    saved = read_settings(path)
    for bus, section, raw in zip((left, right), ("HAND_LEFT", "HAND_RIGHT"), initial, strict=True):
        offsets = [float(v) for v in saved[section]["joint_offsets"].split(",")]
        assert offsets == pytest.approx(
            [t * math.tau / 4096 - s * q for t, s, q in zip(raw, bus.signs, reference, strict=True)]
        )
        assert bus.serial.stubs[MockInstructionPacket.sync_read(bus.ids, 132, 4)].called
        assert not bus.serial.stubs[MockInstructionPacket.sync_read(bus.ids, 140, 4)].called
    assert saved["HAND_LEFT"]["gripper_config"] == "8, 202, 158"
    assert saved["HAND_RIGHT"]["gripper_config"] == "18, 352, 376"

    config.position_address = 132
    config.max_feedback_step_rad = math.pi / 2
    with XTrainerLeader(config) as leader:
        assert leader.is_calibrated
        assert leader.get_action() == pytest.approx(pose_dict((reference + [1]) * 2))
        target = reference.copy()
        target[2] += 16 * math.tau / 4096
        for bus, grip in ((left, 2048), (right, 46)):
            hold = [value % 4096 if bus.mode[m] == 3 else value for m, value in bus.raw.items()]
            bus.expect_goals(hold)
            goals = hold.copy()
            goals[2] += bus.signs[2] * 16
            goals[-1] = grip
            bus.expect_goals(goals)
        leader.enable_torque()
        leader.send_feedback(pose_dict((target + [0.5]) * 2))
        assert leader.get_action() == pytest.approx(pose_dict((target + [0.5]) * 2), abs=0.002)
    assert len(prompts) == 6


@pytest.mark.parametrize("calibrate_on_connect", [True, False])
def test_incomplete_ini_fails_before_opening_either_hand(pair, monkeypatch, calibrate_on_connect):
    left, right, config = pair
    path = config.settings_path
    source = path.read_bytes().replace(b"gripper_config=18,180,225", b"gripper_config=18")
    path.write_bytes(source)
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("Device connection prompted for calibration"))
    leader = XTrainerLeader(config)
    with pytest.raises(ValueError, match=r"HAND_RIGHT.*xtrainer_leader\.calibrate"):
        leader.connect(calibrate=calibrate_on_connect)
    assert not leader.is_connected and not leader.is_calibrated
    assert not left.events and path.read_bytes() == source
    assert all(left.torque.values()) and all(right.torque.values())


@pytest.mark.parametrize("failure", ["cancel", "same_endpoints", "settings_changed"])
def test_interrupted_recalibration_preserves_both_hands(pair, monkeypatch, failure):
    left, right, config = pair
    path = config.settings_path
    source = path.read_bytes()
    edited = source.replace(b"start_joints=0", b"start_joints=1", 1)

    def position_hands(prompt):
        assert not any(left.torque.values()) and not any(right.torque.values())
        if "OPEN" in prompt:
            if "HAND_LEFT" in prompt:
                left.raw[8] -= 128
            elif failure == "cancel":
                raise KeyboardInterrupt
            elif failure == "settings_changed":
                right.raw[18] += 128
                path.write_bytes(edited)
        return ""

    monkeypatch.setattr("builtins.input", position_hands)
    error = {"cancel": KeyboardInterrupt, "same_endpoints": ValueError, "settings_changed": RuntimeError}
    with pytest.raises(error[failure]):
        calibrate_dobot(["--settings-path", str(path)])
    assert path.read_bytes() == (edited if failure == "settings_changed" else source)
    assert not any(e[0] == "goals" or e[2] for e in left.events)
    with XTrainerLeader(config) as leader:
        assert leader.is_calibrated and leader.get_action()["left_gripper.pos"] == pytest.approx(0.25)


def test_calibrated_positions_and_torque_on_serial_buses(pair):
    left, right, config = pair
    with XTrainerLeader(config) as leader:
        assert not any(left.torque.values()) and not any(right.torque.values())
        with pytest.raises(NotImplementedError, match="standalone Dobot"):
            leader.calibrate()
        assert leader.get_action() == pytest.approx(pose_dict([0.0] * 14))
        assert not any(e[0] == "goals" for e in left.events)
        leader.enable_torque()
        assert all(bus.torque[m] for bus in (left, right) for m in bus.ids)
        assert not left.torque[left.aux] and not right.torque[right.aux]
        first_on = next(i for i, e in enumerate(left.events) if e[0] == "torque" and e[2])
        assert {e[1] for e in left.events[:first_on] if e[0] == "goals"} == {1, 11}

        increments = [24, -36, 12, 56, -48, 30]
        arm = [v * math.tau / 4096 for v in increments] + [0.125]
        measured = pose_dict(arm * 2)
        for bus, grip in ((left, 1984), (right, 2112)):
            bus.expect_goals(
                [
                    *(
                        bus.raw[m] + sign * step
                        for m, sign, step in zip(bus.ids[:6], bus.signs, increments, strict=True)
                    ),
                    grip,
                ]
            )
        leader.send_feedback(measured)
        assert leader.get_action() == pytest.approx(measured)
        leader.disable_torque()
        assert not any(left.torque.values()) and not any(right.torque.values())
        with pytest.raises(RuntimeError, match="Enable"):
            leader.send_feedback(measured)


@pytest.mark.parametrize("workflow", ["dagger", "recap"])
def test_remote_policy_drives_serial_leaders_then_hands_over(workflow, pair, tmp_path, monkeypatch):
    pytest.importorskip("grpc")
    import torch

    from lerobot.async_inference.client.configs.intervention import parse_intervention_client
    from lerobot.async_inference.client.robot_client_dagger import RobotClientDagger, RobotClientDaggerConfig
    from lerobot.async_inference.client.robot_client_recap import RobotClientRecap, RobotClientRecapConfig
    from lerobot.async_inference.server.policy_server_dagger import (
        PolicyServerDagger,
        PolicyServerDaggerConfig,
    )
    from lerobot.async_inference.server.policy_server_recap import PolicyServerRecap, PolicyServerRecapConfig
    from lerobot.datasets import LeRobotDataset
    from lerobot.light import NullStatusIndicator
    from tests.async_inference.scripted_joint_policy import serve_joint_policy, start_workers, wait_for

    left, right, device = pair
    pose = [0.0] * 14
    tick = math.tau / 4096

    def follower_io(_socket, method, *, target=None, **kwargs):
        if method == "observe":
            return pose.copy()
        assert method == "send"
        pose[:] = target
        # Both followers stop at half the requested base rotation, but return the issued command.
        for index in (0, 7):
            pose[index] = min(16 * tick, pose[index])
        return list(target)

    monkeypatch.setattr("lerobot.robots.xtrainer.xtrainer.sim_request", follower_io)
    for bus, jaw in ((left, 1984), (right, 2112)):
        targets = list(bus.raw.values())
        targets[0] = (-3072 if bus is left else 1024) + bus.signs[0] * 16
        targets[-1] = jaw
        bus.expect_goals(targets)
    if workflow == "dagger":
        server = PolicyServerDagger(PolicyServerDaggerConfig(fps=30))
        config_type, client_type = RobotClientDaggerConfig, RobotClientDagger
    else:
        server = PolicyServerRecap(PolicyServerRecapConfig(fps=30))
        config_type, client_type = RobotClientRecapConfig, RobotClientRecap
    policy = torch.tensor(([32 * tick] + [0.0] * 5 + [0.125]) * 2)
    profile = files("lerobot.async_inference.client.interventions").joinpath("xtrainer/manual.json")
    repo, root = f"local/{workflow}", tmp_path / "episodes"
    with serve_joint_policy(server, ACTION_KEYS, policy, tmp_path, monkeypatch) as (address, checkpoint):
        cfg = parse_intervention_client(
            config_type,
            [
                f"--config_path={profile}",
                "--robot.sim_socket=/in-process-follower",
                f"--robot.calibration_dir={tmp_path}",
                f"--intervention.teleop.calibration_dir={tmp_path}",
                f"--intervention.teleop.settings_path={device.settings_path}",
                "--intervention.follow_during_autonomy=true",
                f"--server_address={address}",
                "--policy_type=smolvla",
                f"--pretrained_name_or_path={checkpoint}",
                "--policy_device=cpu",
                "--actions_per_chunk=12",
                "--interpolation_multiplier=1",
                "--startup_calibration_runs=0",
                "--resize_images_on_client=false",
                "--dagger_input_device=prompt",
                "--reset_open_gripper=false",
                "--reset_duration_s=0.1",
                f"--{workflow}_dataset_repo_id={repo}",
                f"--{workflow}_dataset_root={root}",
                f"--{workflow}_dataset_video=false",
            ],
        )
        client = client_type(cfg, status_indicator=NullStatusIndicator())
        workers = []
        try:
            assert client.start()
            workers = start_workers(client)
            assert client.start_rollout("follow, pause, and take over")
            wait_for(client, lambda: left.goals[1] == -3056 and right.goals[11] == 1008)
            assert client.pause_autonomy()
            assert not any(left.torque.values()) and not any(right.torque.values())
            # The operator moves the right trigger on the passive hand, then manually realigns it.
            right.raw[18] += 128
            assert not client.start_correction() and client.dagger_fault is None
            right.raw[18] -= 128
            assert client.start_correction()
            left.raw[8] -= 64
            recorder = client.correction_recorder if workflow == "dagger" else client.rollout_recorder
            wait_for(client, lambda: abs(pose[6] - 0.25) < 1e-6)
            initial_frames = recorder.frames_in_window
            wait_for(client, lambda: recorder.frames_in_window >= initial_frames + 3)
            assert client.stop_correction()
            if workflow == "recap":
                assert client.finish_rollout("success")
        finally:
            client.stop()
            for worker in workers:
                worker.join(timeout=3)
    dataset = LeRobotDataset(repo, root=root)
    assert dataset.num_episodes == 1
    assert any(f["intervention"].item() and abs(f["action"][6].item() - 0.25) < 1e-6 for f in dataset)


def test_partial_enable_and_partial_write_release_both_arms(pair):
    left, right, config = pair
    with XTrainerLeader(config) as leader:
        right.refuse_enable = right.ids[3]
        with pytest.raises(ConnectionError, match="torque write"):
            leader.enable_torque()
        assert not any(left.torque.values()) and not any(right.torque.values())
        right.refuse_enable = None
        leader.enable_torque()
        for bus in (left, right):
            goal = list(bus.raw.values())
            goal[0] += bus.signs[0] * 32
            bus.expect_goals(goal)
        right.drop_goal = 11
        delta = [32 * math.tau / 4096] + [0.0] * 6
        with pytest.raises(ConnectionError, match="goal position readback"):
            leader.send_feedback(pose_dict(delta * 2))
        assert not any(left.torque.values()) and not any(right.torque.values())
        assert left.goals[1] == -3040 and right.goals[11] == 1024
        with pytest.raises(RuntimeError, match="Enable"):
            leader.send_feedback(pose_dict(delta * 2))


def test_present_position_override_and_reversed_gripper_endpoints(pair):
    left, right, config = pair
    config.position_address = 132
    config.max_feedback_step_rad = math.pi / 2
    with XTrainerLeader(config) as leader:
        leader.enable_torque()
        for opening in (1, 0):
            for bus, endpoint in ((left, 1536), (right, 2560)):
                goals = list(bus.raw.values())
                goals[-1] = endpoint if opening else 2048
                bus.expect_goals(goals)
            pose = pose_dict(([0.0] * 6 + [opening]) * 2)
            leader.send_feedback(pose)
            assert leader.get_action() == pytest.approx(pose)
        for bus in (left, right):
            assert bus.serial.stubs[MockInstructionPacket.sync_read(bus.ids, 132, 4)].called
            assert not bus.serial.stubs[MockInstructionPacket.sync_read(bus.ids, 140, 4)].called


def test_stuck_release_is_retried_and_blocks_feedback(pair):
    left, right, config = pair
    with XTrainerLeader(config) as leader:
        leader.enable_torque()
        right.refuse_release = 14
        with pytest.raises(ConnectionError, match="torque readback"):
            leader.disable_torque()
        assert not any(left.torque.values()) and [m for m in right.ids if right.torque[m]] == [14]
        with pytest.raises(RuntimeError, match="Enable"):
            leader.send_feedback(pose_dict([0.0] * 14))
        with pytest.raises(ConnectionError, match="torque readback"):
            leader.enable_torque()
        assert not any(left.torque.values())
        right.refuse_release = None
        leader.disable_torque()
        assert not any(right.torque.values())


def test_single_turn_homing_offset_never_preloads_a_full_revolution_away(pair):
    left, right, config = pair
    right.raw[11] = 4046
    right.homing[11] = -200  # Torque-on reading will be -50, outside this servo's [0, 4095] stops.
    with XTrainerLeader(config) as leader:
        with pytest.raises(ValueError, match=r"motor 11 goal -50 outside"):
            leader.enable_torque()
        assert not any(left.torque.values()) and not any(right.torque.values())
        assert right.goals[11] == 3000


def test_absolute_targets_preserve_the_calibrated_turn_and_single_turn_route(pair):
    left, right, config = pair
    with XTrainerLeader(config) as leader:
        leader.enable_torque()
        for bus in (left, right):
            goal = list(bus.raw.values())
            goal[0] += 110
            bus.expect_goals(goal)
        target = [0.0] * 14
        target[0] = math.tau + 20 * math.tau / 4096  # Explicit full turn on the extended-mode servo.
        target[7] = -3.5  # Reversed single-turn axis. Its legal route goes from 1024 toward 3306.
        leader.send_feedback(pose_dict(target))
        assert left.goals[1] == -2962 and right.goals[11] == 1134


def test_step_limits_and_restricted_servo_modes(pair):
    left, right, config = pair
    with XTrainerLeader(config) as leader:
        right.mode[12] = 1
        with pytest.raises(ValueError, match="operating mode 1"):
            leader.enable_torque()
        assert not any(left.torque.values()) and not any(right.torque.values())
        right.mode[12] = 3
        leader.enable_torque()
        # An obstructed or slow master can only be asked to move one step from its measured angle.
        for bus in (left, right):
            goal = list(bus.raw.values())
            goal[0] += bus.signs[0] * 110
            bus.expect_goals(goal)
        leader.send_feedback(pose_dict(([1.0] + [0.0] * 6) * 2))
        assert left.goals[1] == -2962 and right.goals[11] == 914
        n_writes = sum(e[0] == "goals" for e in left.events)
        bad = [0.0] * 14
        bad[7] = 2.0  # The right base would cross the single-turn stop.
        with pytest.raises(ValueError, match="outside"):
            leader.send_feedback(pose_dict(bad))
        assert sum(e[0] == "goals" for e in left.events) == n_writes
        assert not any(left.torque.values()) and not any(right.torque.values())
