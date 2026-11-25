"""Run the real Menagerie Panda servos through the same LeRobot devices the remote CLI uses."""

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from lerobot_robot_mujoco.assets import prepare_assets
from lerobot_robot_mujoco.panda.config_panda import (
    ACTION_KEYS,
    PandaMujocoConfig,
    ScriptedPandaTeleopConfig,
    default_panda_model_path,
)

from lerobot.datasets import LeRobotDataset
from lerobot.robots import make_robot_from_config
from lerobot.teleoperators import make_teleoperator_from_config
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError


def test_panda_model_copy_and_conflicting_mesh(tmp_path, monkeypatch):
    source = tmp_path / "menagerie"
    (source / "assets").mkdir(parents=True)
    model = b'<mujoco><asset><mesh file="link.obj"/></asset></mujoco>'
    scene = b'<mujoco><include file="panda.xml"/></mujoco>'
    files = {
        "panda.xml": model,
        "scene.xml": scene,
        "assets/link.obj": b"mesh",
        "LICENSE": b"licence",
        "README.md": b"readme",
    }
    for name, content in files.items():
        (source / name).write_bytes(content)
    assets = tmp_path / "prepared"
    monkeypatch.setenv("PANDA_SIM_ASSETS", str(assets))
    for _ in range(2):
        assert (
            prepare_assets(source=source, robot="panda") == default_panda_model_path() == assets / "scene.xml"
        )
    recorded = json.loads((assets / "provenance.json").read_text())
    assert recorded["directory"] == "franka_emika_panda"
    assert {item["path"]: item["sha256"] for item in recorded["files"]} == {
        name: hashlib.sha256(content).hexdigest() for name, content in files.items()
    }
    (source / "assets/link.obj").write_bytes(b"new mesh")
    with pytest.raises(FileExistsError, match="link.obj"):
        prepare_assets(source=source, robot="panda")
    assert (assets / "assets/link.obj").read_bytes() == b"mesh"


def test_panda_targets_drive_seven_joints_and_a_coupled_gripper(panda_model_path, tmp_path):
    robot = make_robot_from_config(PandaMujocoConfig(model_path=panda_model_path, calibration_dir=tmp_path))
    operator = make_teleoperator_from_config(ScriptedPandaTeleopConfig(calibration_dir=tmp_path))
    with robot, operator:
        with pytest.raises(DeviceAlreadyConnectedError):
            robot.connect()
        assert (
            tuple(robot.observation_features)
            == tuple(robot.action_features)
            == tuple(operator.action_features)
            == ACTION_KEYS
        )
        assert robot.model.nq == 9 and robot.model.nu == 8
        home = robot.get_observation()
        assert home["joint4.pos"] == pytest.approx(-1.57079)
        assert home["gripper.pos"] == pytest.approx(0.08)
        assert robot.data.time == 0
        target = operator.get_action()
        for _ in range(60):
            assert robot.send_action(target) == target
        measured = robot.get_observation()
        assert robot.data.time == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(list(measured.values()), list(target.values()), atol=0.01)
        assert all(abs(measured[key] - home[key]) > 0.02 for key in ACTION_KEYS)
        fingers = [robot.data.joint(f"finger_joint{i}").qpos.item() for i in (1, 2)]
        assert sum(fingers) == pytest.approx(measured["gripper.pos"])
        np.testing.assert_allclose(fingers, [0.023, 0.023], atol=1e-5)
    robot.disconnect()
    with pytest.raises(DeviceNotConnectedError):
        robot.get_observation()


def test_panda_reports_clipped_targets_in_physical_units(panda_model_path, tmp_path):
    config = PandaMujocoConfig(model_path=panda_model_path, calibration_dir=tmp_path)
    with pytest.raises(ValueError, match="0.08"):
        config.validate_reset_gripper_open_position(0.081)
    with make_robot_from_config(config) as robot:
        home = robot.get_observation()
        for invalid in ({"joint1.pos": 0.0}, home | {"joint7.pos": float("nan")}):
            with pytest.raises(ValueError):
                robot.send_action(invalid)
        assert robot.get_observation() == home and robot.data.time == 0
        target = home | {"joint4.pos": 2.0, "gripper.pos": 0.04}
        issued = robot.send_action(target)
        assert target["joint4.pos"] == 2.0
        assert issued["joint4.pos"] == pytest.approx(-0.0698)
        assert robot.data.actuator("actuator4").ctrl.item() == pytest.approx(issued["joint4.pos"])
        assert issued["gripper.pos"] == 0.04
        assert robot.data.actuator("actuator8").ctrl.item() == pytest.approx(127.5)
        assert robot.get_observation()["gripper.pos"] > issued["gripper.pos"]
        for width, expected, ctrl in ((-0.01, 0.0, 0), (0.10, 0.08, 255)):
            assert robot.send_action(home | {"gripper.pos": width})["gripper.pos"] == expected
            assert robot.data.actuator("actuator8").ctrl.item() == pytest.approx(ctrl)


def test_panda_viewer_reports_unavailable_display_before_launch(panda_model_path, tmp_path, monkeypatch):
    import glfw

    monkeypatch.setattr(glfw, "init", lambda: False)
    config = PandaMujocoConfig(model_path=panda_model_path, calibration_dir=tmp_path, viewer=True)
    robot = make_robot_from_config(config)
    with pytest.raises(RuntimeError, match="graphical display"):
        robot.connect()
    assert not robot.is_connected


@pytest.mark.parametrize("sim_profile", ["panda/mujoco", "panda/mujoco_encoders"], indirect=True)
def test_standard_record_creates_a_joint_only_panda_dataset(panda_model_path, tmp_path, sim_profile):
    root, repo_id = tmp_path / "record", "local/panda_test"
    profile = json.loads(sim_profile.read_text())
    robot = profile["robot"]
    device_args = [
        f"--{group}.{key}={json.dumps(value)}"
        for group, config in (("robot", robot), ("teleop", profile["intervention"]["teleop"]))
        for key, value in config.items()
        if key != "type"
    ]
    env = os.environ.copy()
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "lerobot.scripts.lerobot_record",
            "--robot.type=mujoco_panda",
            f"--robot.model_path={panda_model_path}",
            f"--robot.calibration_dir={tmp_path}",
            "--teleop.type=scripted_panda",
            *device_args,
            f"--teleop.calibration_dir={tmp_path}",
            f"--dataset.repo_id={repo_id}",
            f"--dataset.root={root}",
            "--dataset.no_stamp=true",
            "--dataset.single_task=move the Panda arm",
            "--dataset.num_episodes=1",
            "--dataset.episode_time_s=0.3",
            "--dataset.fps=60",
            "--dataset.video=false",
            "--dataset.num_image_writer_processes=1",
            "--dataset.push_to_hub=false",
            "--temperature_monitor=false",
            "--status_indicator.backend=none",
            "--play_sounds=false",
        ],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert proc.returncode == 0, proc.stderr
    dataset = LeRobotDataset(repo_id, root=root)
    assert dataset.num_episodes == 1 and len(dataset) > 1
    assert dataset.meta.robot_type == "mujoco_panda" and not dataset.meta.camera_keys
    assert tuple(dataset.features[ACTION]["names"]) == tuple(robot.get("action_keys", ACTION_KEYS))
    assert tuple(dataset.features[OBS_STATE]["names"]) == tuple(robot.get("observation_keys", ACTION_KEYS))
    np.testing.assert_allclose(dataset[0][ACTION], ScriptedPandaTeleopConfig().target, atol=1e-6)
    assert dataset[len(dataset) - 1][OBS_STATE][7] < dataset[0][OBS_STATE][7]
