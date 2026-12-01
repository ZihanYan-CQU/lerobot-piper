"""Acceptance tests against a running Dobot USD/Isaac Sim process, through the public device configs."""

import json
import os
import subprocess
import sys
import time
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest
import torch

from examples.xtrainer.record_motion import MotionRecorder
from lerobot.async_inference.client.configs.intervention import parse_intervention_client
from lerobot.async_inference.client.recording.rollout_recap import RecapPhase
from lerobot.async_inference.client.robot_client_dagger import (
    DAggerPhase,
    RobotClientDagger,
    RobotClientDaggerConfig,
)
from lerobot.async_inference.client.robot_client_recap import RobotClientRecap, RobotClientRecapConfig
from lerobot.async_inference.client.runtime.deployment import RolloutState
from lerobot.async_inference.server.policy_server_dagger import PolicyServerDagger, PolicyServerDaggerConfig
from lerobot.async_inference.server.policy_server_recap import PolicyServerRecap, PolicyServerRecapConfig
from lerobot.datasets import LeRobotDataset
from lerobot.light.status_indicator import NullStatusIndicator
from lerobot.robots.xtrainer.config_xtrainer import ACTION_KEYS
from lerobot.robots.xtrainer.sim_client import sim_request
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.rotation import Rotation
from tests.async_inference.scripted_joint_policy import serve_joint_policy, start_workers, wait_for

HOME_POSE = ([0.0] * 6 + [1.0]) * 2
POLICY = [0.14, 0.03, -0.04, 0.02, 0.03, -0.04, 0.72, -0.12, -0.03, 0.04, -0.02, -0.03, 0.04, 0.82]
EXPERT = [-0.10, -0.06, 0.03, -0.05, 0.02, 0.07, 0.46, 0.11, 0.06, -0.03, 0.05, -0.02, -0.07, 0.57]


def set_hands(sim, pose):
    sim_request(sim, "set_hand", side="left", pose=pose[:7])
    sim_request(sim, "set_hand", side="right", pose=pose[7:])


def wait_for_hands(sim, target, axes=slice(None)):
    deadline = time.monotonic() + 5
    while True:
        measured = sim_request(sim, "leader")
        if np.allclose(measured[axes], target[axes], rtol=0, atol=0.004):
            return measured
        assert time.monotonic() < deadline, f"Virtual masters failed to reach {target}: {measured}"
        time.sleep(0.025)


@pytest.fixture
def sim():
    socket = os.getenv("XTRAINER_SIM_SOCKET")
    if not socket:
        pytest.skip("Set XTRAINER_SIM_SOCKET to a running examples/xtrainer/isaac_sim.py socket")
    path = Path(socket)
    sim_request(path, "send", target=HOME_POSE)
    set_hands(path, HOME_POSE)
    wait_for_hands(path, HOME_POSE)
    deadline = time.monotonic() + 5
    while not np.allclose(np.asarray(sim_request(path, "observe"))[[0, 6, 7, 13]], [0, 1, 0, 1], atol=0.03):
        assert time.monotonic() < deadline, "Dobot failed to reach its starting pose"
        time.sleep(0.04)
    return path


def joint_turn_in_world(before, after, names, arm, joint):
    # Remove upstream motion, then express the measured child rotation in the initial world frame.
    parent = names.index("base_link" if joint == 1 else f"J{arm}_{joint - 1}")
    child = names.index(f"J{arm}_{joint}")

    def orientation(frame, idx):
        return Rotation.from_quat(frame["links"][idx][3:]).as_matrix()

    delta = (
        orientation(before, parent)
        @ orientation(after, parent).T
        @ orientation(after, child)
        @ orientation(before, child).T
    )
    return Rotation.from_matrix(delta).as_rotvec()


def compare_joint_turns(before, after, names, follower, master, joint):
    turns = np.array([joint_turn_in_world(before, after, names, arm, joint) for arm in (follower, master)])
    magnitudes = np.linalg.norm(turns, axis=1)
    assert np.all(magnitudes > 0.05), f"Insufficient physical motion at joint {joint} to compare axes"
    dot = np.dot(*turns) / np.prod(magnitudes)
    return magnitudes, float(np.degrees(np.arccos(np.clip(dot, -1, 1))))


def test_individual_joint_directions_in_world(sim, tmp_path):
    names = sim_request(sim, "info")["links"]

    def move(target):
        sim_request(sim, "send", target=target)
        set_hands(sim, target)
        wait_for_hands(sim, target)
        deadline = time.monotonic() + 5
        while True:
            frame = sim_request(sim, "frame")
            if np.allclose(frame["follower"], target, rtol=0, atol=0.015):
                return frame
            assert time.monotonic() < deadline, f"Unsettled follower at {target}"
            time.sleep(0.02)

    report = {}
    for joint in range(1, 7):
        before = move(HOME_POSE)
        target = HOME_POSE.copy()
        target[joint - 1] = target[joint + 6] = 0.20
        after = move(target)
        for side, follower, master in [("left", 1, 3), ("right", 2, 4)]:
            magnitudes, angle = compare_joint_turns(before, after, names, follower, master, joint)
            np.testing.assert_allclose(magnitudes, 0.20, atol=0.024)
            report[f"{side}_joint{joint}"] = angle
            assert angle < 3, f"{side} joint {joint}: physical rotation axes differ by {angle:.2f} degrees"
    (tmp_path / "world_axes.json").write_text(json.dumps(report, indent=2))


def test_standard_record(sim, tmp_path):
    repo_id, root = "local/xtrainer_record", tmp_path / "episodes"
    set_hands(sim, EXPERT)
    wait_for_hands(sim, EXPERT)
    env = os.environ.copy()
    for key in ("DISPLAY", "WAYLAND_DISPLAY"):
        env.pop(key, None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "lerobot.scripts.lerobot_record",
            "--robot.type=xtrainer",
            f"--robot.sim_socket={sim}",
            f"--robot.calibration_dir={tmp_path}",
            "--teleop.type=xtrainer_leader",
            f"--teleop.sim_socket={sim}",
            f"--teleop.calibration_dir={tmp_path}",
            f"--dataset.repo_id={repo_id}",
            f"--dataset.root={root}",
            "--dataset.no_stamp=true",
            "--dataset.single_task=move both Dobot arms",
            "--dataset.num_episodes=1",
            "--dataset.fps=30",
            "--dataset.episode_time_s=1",
            "--dataset.video=false",
            "--dataset.num_image_writer_processes=1",
            "--dataset.push_to_hub=false",
            "--temperature_monitor=false",
            "--status_indicator.backend=none",
            "--play_sounds=false",
        ],
        stdin=subprocess.DEVNULL,
        env=env,
        text=True,
        capture_output=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    dataset = LeRobotDataset(repo_id, root=root)
    assert dataset.num_episodes == 1 and len(dataset) >= 3 and dataset.meta.robot_type == "xtrainer"
    assert (
        tuple(dataset.features[ACTION]["names"]) == tuple(dataset.features[OBS_STATE]["names"]) == ACTION_KEYS
    )
    for frame in dataset:
        np.testing.assert_allclose(frame[ACTION], EXPERT, atol=0.004)
    np.testing.assert_allclose(dataset[len(dataset) - 1][ACTION], sim_request(sim, "leader"), atol=0.0003)
    initial, final = dataset[0][OBS_STATE], dataset[len(dataset) - 1][OBS_STATE]
    for i in (0, 6, 7, 13):
        assert abs(final[i] - EXPERT[i]) < abs(initial[i] - EXPERT[i]) * 0.5
    (tmp_path / "record.json").write_text(
        json.dumps(
            {
                "frames": len(dataset),
                "physics": sim_request(sim, "info"),
                "expert_target": EXPERT,
                "first_observation": initial.tolist(),
                "last_observation": final.tolist(),
            },
            indent=2,
        )
    )


@pytest.mark.parametrize("workflow", ["dagger", "recap"])
def test_remote_handover(workflow, sim, tmp_path, monkeypatch):
    profile = files("lerobot.async_inference.client.interventions").joinpath("xtrainer/manual.json")
    if workflow == "dagger":
        server = PolicyServerDagger(PolicyServerDaggerConfig(fps=30))
        client_type, config_type = RobotClientDagger, RobotClientDaggerConfig
    else:
        server = PolicyServerRecap(PolicyServerRecapConfig(fps=30))
        client_type, config_type = RobotClientRecap, RobotClientRecapConfig
    repo_id, root = f"local/xtrainer_{workflow}", tmp_path / "episodes"
    trace = {}

    def snapshot(stage):
        trace[stage] = {"follower": sim_request(sim, "observe"), "hands": sim_request(sim, "leader")}
        return trace[stage]

    with serve_joint_policy(server, ACTION_KEYS, torch.tensor(POLICY), tmp_path, monkeypatch) as (
        addr,
        checkpoint,
    ):
        config = parse_intervention_client(
            config_type,
            [
                f"--config_path={profile}",
                f"--robot.sim_socket={sim}",
                f"--intervention.teleop.sim_socket={sim}",
                f"--robot.calibration_dir={tmp_path}",
                f"--intervention.teleop.calibration_dir={tmp_path}",
                f"--server_address={addr}",
                "--policy_type=smolvla",
                f"--pretrained_name_or_path={checkpoint}",
                "--policy_device=cpu",
                "--actions_per_chunk=12",
                "--resize_images_on_client=false",
                "--interpolation_multiplier=2",
                "--startup_calibration_runs=1",
                "--dagger_input_device=prompt",
                "--reset_open_gripper=false",
                "--reset_duration_s=0.35",
                "--reset_verify_timeout_s=5",
                "--reset_joint_tolerance=0.035",
                "--reset_gripper_tolerance=0.03",
                f"--{workflow}_dataset_root={root}",
                f"--{workflow}_dataset_repo_id={repo_id}",
                f"--{workflow}_dataset_video=false",
            ],
        )
        client = client_type(config, status_indicator=NullStatusIndicator())
        robot = client.intervention_controller.robot
        send = robot.send_action
        dispatches = []

        def observe_send(action):
            issued = send(action)
            dispatches.append(tuple(np.float32(action[key]).item() for key in ACTION_KEYS))
            return issued

        monkeypatch.setattr(robot, "send_action", observe_send)
        recorder = client.correction_recorder if workflow == "dagger" else client.rollout_recorder
        workers = []
        try:
            assert client.start()
            workers = start_workers(client)
            assert client.start_rollout("hand over both X-Trainer arms")
            wait_for(
                client,
                lambda: sim_request(sim, "observe")[0] > 0.11 and sim_request(sim, "observe")[7] < -0.09,
            )
            np.testing.assert_allclose(snapshot("autonomous")["hands"], HOME_POSE, atol=0.004)
            if workflow == "recap":
                wait_for(client, lambda: recorder.frames_in_window >= 4)
            assert client.pause_autonomy()
            snapshot("paused")
            paused_count = len(dispatches)
            assert not client.start_correction()
            assert client.dagger_phase is DAggerPhase.PAUSED and client.dagger_fault is None
            snapshot("both_hands_rejected")
            if workflow == "recap":
                before = recorder.frames_in_window
                wait_for(client, lambda: recorder.frames_in_window >= before + 3)
            # The operator explicitly enters the displayed readings, independently for each hand.
            operator_input = np.round(sim_request(sim, "observe"), 3).tolist()
            sim_request(sim, "set_hand", side="left", pose=operator_input[:7])
            wait_for_hands(sim, operator_input, slice(7))
            assert not client.start_correction()
            assert client.dagger_phase is DAggerPhase.PAUSED and client.dagger_fault is None
            one = snapshot("right_hand_still_rejected")
            assert abs(one["hands"][7] - one["follower"][7]) > 0.07
            if workflow == "dagger":
                assert not recorder.active and recorder.frames_in_window == 0
            operator_input[7:] = np.round(sim_request(sim, "observe")[7:], 3).tolist()
            # All twelve angles are now close. An independently wrong right jaw must still block takeover.
            sim_request(sim, "set_hand", side="right", pose=[*operator_input[7:13], 0.1])
            wait_for_hands(sim, operator_input, slice(7, 13))
            assert not client.start_correction() and client.dagger_phase is DAggerPhase.PAUSED
            snapshot("right_gripper_rejected")
            assert len(dispatches) == paused_count
            sim_request(sim, "set_hand", side="right", pose=operator_input[7:])
            wait_for_hands(sim, operator_input, slice(7, None))
            aligned = snapshot("aligned")
            for i, key in enumerate(ACTION_KEYS):
                assert (
                    abs(aligned["hands"][i] - aligned["follower"][i])
                    <= config.intervention.alignment_tolerance[key]
                )
            assert client.start_correction() and client.dagger_phase is DAggerPhase.CORRECTING
            set_hands(sim, EXPERT)
            wait_for_hands(sim, EXPERT)
            wait_for(
                client,
                lambda: sim_request(sim, "observe")[0] < -0.075 and sim_request(sim, "observe")[7] > 0.08,
            )
            before = recorder.frames_in_window
            wait_for(client, lambda: recorder.frames_in_window >= before + 4)
            snapshot("expert")
            assert client.stop_correction()
            if workflow == "recap":
                assert client.finish_rollout("success")
            assert client.rollout_state is RolloutState.READY
            snapshot("reset")
            assert client.start_rollout()
            wait_for(
                client,
                lambda: sim_request(sim, "observe")[0] > 0.11 and sim_request(sim, "observe")[7] < -0.09,
            )
            np.testing.assert_allclose(snapshot("restarted")["hands"], EXPERT, atol=0.004)
        finally:
            client.stop()
            for worker in workers:
                worker.join(timeout=3)
        assert all(not worker.is_alive() for worker in workers)

    dataset = LeRobotDataset(repo_id, root=root)
    assert dataset.num_episodes == 1 and tuple(dataset.features[ACTION]["names"]) == ACTION_KEYS
    frames = list(dataset)
    expert = [f for f in frames if f["intervention"].item()]
    dispatched = set(dispatches)
    assert all(tuple(f[ACTION].tolist()) in dispatched for f in expert)
    assert sum(np.allclose(f[ACTION], trace["expert"]["hands"], atol=0.004) for f in expert) >= 4
    paused = []
    if workflow == "dagger":
        assert len(frames) == len(expert)
    else:
        paused = [f for f in frames if f["recap.phase"].item() == RecapPhase.PAUSED]
        assert len(paused) >= 3 and all(not f["recap.action_valid"].item() for f in paused)
        for frame in paused:
            np.testing.assert_array_equal(frame[ACTION], frame[OBS_STATE])
        assert any(
            f["recap.phase"].item() == RecapPhase.AUTONOMOUS and f["recap.action_valid"].item()
            for f in frames
        )
        assert all(
            f["recap.action_valid"].item() and f["recap.phase"].item() == RecapPhase.INTERVENTION
            for f in expert
        )
        (sidecar,) = (root / "meta/recap").glob("*.json")
        assert json.loads(sidecar.read_text())["outcome"] == "success"
    (tmp_path / "handover.json").write_text(
        json.dumps(
            {
                "workflow": workflow,
                "frames": len(frames),
                "expert_frames": len(expert),
                "paused_frames": len(paused),
                "physics": sim_request(sim, "info"),
                "poses": trace,
            },
            indent=2,
        )
    )


def interpolate_pose(start, end, count):
    u = (1 - np.cos(np.linspace(0, np.pi, count)))[:, None] / 2
    return np.asarray(start) * (1 - u) + np.asarray(end) * u


@pytest.mark.parametrize("workflow", ["dagger", "recap"])
def test_follow_during_inference(workflow, sim, tmp_path, monkeypatch):
    profile = files("lerobot.async_inference.client.interventions").joinpath("xtrainer/manual.json")
    if workflow == "recap":
        server = PolicyServerRecap(PolicyServerRecapConfig(fps=30))
        client_type, config_type = RobotClientRecap, RobotClientRecapConfig
    else:
        server = PolicyServerDagger(PolicyServerDaggerConfig(fps=30))
        client_type, config_type = RobotClientDagger, RobotClientDaggerConfig
    sweep = [-0.33, 0.14, -0.18, 0.24, -0.16, 0.24, 0.80, 0.30, -0.14, 0.18, -0.24, 0.16, -0.24, 0.35]
    final = [0.35, 0.25, -0.20, 0.26, -0.28, 0.21, 0.32, -0.35, -0.25, 0.20, -0.26, 0.28, -0.21, 0.73]
    trajectory = np.concatenate((interpolate_pose(HOME_POSE, sweep, 49), interpolate_pose(sweep, final, 65)))
    root = tmp_path / "episodes"
    repo_id = f"local/xtrainer_follow_{workflow}"

    def settled():
        frame = sim_request(sim, "frame")
        return all(np.allclose(frame[arm], final, rtol=0, atol=0.03) for arm in ("hands", "follower"))

    with serve_joint_policy(server, ACTION_KEYS, torch.tensor(trajectory).float(), tmp_path, monkeypatch) as (
        addr,
        checkpoint,
    ):
        cfg = parse_intervention_client(
            config_type,
            [
                f"--config_path={profile}",
                f"--robot.sim_socket={sim}",
                f"--intervention.teleop.sim_socket={sim}",
                f"--robot.calibration_dir={tmp_path}",
                f"--intervention.teleop.calibration_dir={tmp_path}",
                "--intervention.follow_during_autonomy=true",
                f"--server_address={addr}",
                "--policy_type=smolvla",
                f"--pretrained_name_or_path={checkpoint}",
                "--actions_per_chunk=12",
                "--policy_device=cpu",
                "--resize_images_on_client=false",
                "--startup_calibration_runs=0",
                "--dagger_input_device=prompt",
                "--reset_open_gripper=false",
                "--reset_duration_s=0.5",
                "--reset_joint_tolerance=0.035",
                "--reset_gripper_tolerance=0.03",
                f"--{workflow}_dataset_repo_id={repo_id}",
                f"--{workflow}_dataset_root={root}",
                f"--{workflow}_dataset_video=false",
            ],
        )
        client = client_type(cfg, status_indicator=NullStatusIndicator())
        workers = []
        try:
            assert client.start()
            workers = start_workers(client)
            with MotionRecorder(sim) as motion:
                assert client.start_rollout("mirror both Dobot arms then hand over")
                motion.label = "autonomous"
                with pytest.raises(RuntimeError, match="Pause"):
                    sim_request(sim, "set_hand", side="left", pose=sweep[:7])
                wait_for(client, settled)
                time.sleep(0.45)
                assert client.pause_autonomy()
                motion.label = "paused"
                paused = np.asarray(sim_request(sim, "observe"))
                assert not sim_request(sim, "frame")["following"]
                # Deliberately displace the independent masters while holding both followers.
                displaced = paused.copy()
                displaced[[0, 7]] += [-0.31, 0.29]
                displaced[13] = 0.25
                set_hands(sim, displaced.tolist())
                wait_for_hands(sim, displaced)
                assert not client.start_correction() and client.dagger_phase is DAggerPhase.PAUSED
                motion.label = "rejected"
                time.sleep(0.85)
                np.testing.assert_allclose(sim_request(sim, "observe"), paused, atol=0.035)
                motion.label = "aligning"
                goal = sim_request(sim, "observe")
                set_hands(sim, goal)
                wait_for_hands(sim, goal)
                time.sleep(0.32)
                assert client.start_correction()
                motion.label = "expert"
                # Move the master drives only. The remote client relays the independent encoder samples.
                for pose in interpolate_pose(goal, sweep, 45):
                    set_hands(sim, pose.tolist())
                    time.sleep(1 / 24)
                wait_for(client, lambda: np.allclose(sim_request(sim, "observe"), sweep, atol=0.035))
                time.sleep(0.40)
                motion.label = "reset"
                assert client.stop_correction()
                if workflow == "recap":
                    assert client.finish_rollout("success")
                motion.label = "preparing"
                assert client.start_rollout()
                motion.label = "resumed"
                wait_for(client, settled)
                time.sleep(0.65)
            motion.save(tmp_path / "motion.npz")
        finally:
            client.stop()
            for worker in workers:
                worker.join(timeout=3)
        assert not sim_request(sim, "frame")["following"]
    dataset = LeRobotDataset(repo_id, root=root)
    assert dataset.num_episodes == 1
    expert = [f for f in dataset if f["intervention"].item()]
    assert len(expert) > 10
    np.testing.assert_allclose(expert[-1][ACTION], sweep, atol=0.01)
    tracking = [f for f in motion.frames if f["label"] == "autonomous" and f["following"]]
    assert len(tracking) > 30
    # Check that both measured masters actually swept with the followers, beyond the final settled pose.
    for joint in (0, 7):
        q = np.array([[f["follower"][joint], f["hands"][joint]] for f in tracking])
        assert np.all(np.ptp(q, axis=0) > 0.45)
        assert np.corrcoef(q.T)[0, 1] > 0.9
    for follower, master in ((1, 3), (2, 4)):
        for joint in range(1, 7):
            _, angle = compare_joint_turns(
                tracking[0], tracking[-1], motion.link_names, follower, master, joint
            )
            assert angle < 3, (
                f"{workflow} joint {joint}: physical rotation axes differ by {angle:.2f} degrees"
            )
