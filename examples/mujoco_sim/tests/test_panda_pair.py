"""Exercise a mirrored policy and a measured master-to-follower handover with two MuJoCo models."""

import json
from contextlib import contextmanager

import numpy as np
import pytest
import torch

from lerobot.async_inference.client.configs.intervention import parse_intervention_client
from lerobot.async_inference.client.interventions import HandoverRejectedError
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
from lerobot.utils.constants import ACTION, OBS_STATE
from tests.async_inference.scripted_joint_policy import serve_joint_policy, start_workers, wait_for

pytestmark = pytest.mark.parametrize("sim_profile", ["panda/mujoco_pair"], indirect=True)

POLICY = torch.tensor([0.14, -0.08, 0.04, -1.53, -0.05, 1.61, -0.825, 0.065])
OPERATOR = (-0.15, 0.12, -0.10, -1.67, 0.11, 1.48, -0.68, 0.035)


def snapshot(pair):
    # Read both models between dispatches, even with the normal control worker running.
    with pair._lock:
        return {
            "master": pair.master.read_joint_positions(),
            "follower": pair.follower.read_joint_positions(),
        }


def assert_aligned(poses, pair):
    for key, follower in poses["follower"].items():
        tolerance = (
            pair.config.gripper_tolerance_m
            if key in pair.follower.gripper_action_keys
            else pair.config.joint_tolerance_rad
        )
        assert abs(poses["master"][key] - follower) <= tolerance, key


@pytest.fixture
def pair_client(sim_profile, panda_model_path, tmp_path):
    config = parse_intervention_client(
        RobotClientDaggerConfig,
        [
            f"--config_path={sim_profile}",
            f"--robot.model_path={panda_model_path}",
            f"--robot.calibration_dir={tmp_path}",
            "--policy_type=smolvla",
            "--pretrained_name_or_path=scripted",
            "--actions_per_chunk=12",
        ],
    )
    client = RobotClientDagger(config, status_indicator=NullStatusIndicator())
    try:
        yield client
    finally:
        client.stop()


@contextmanager
def limit_master_actuator(pair, name, limits):
    actuator = pair.master.model.actuator(name)
    original_limits = actuator.ctrlrange.copy()
    actuator.ctrlrange[:] = limits
    try:
        yield
    finally:
        actuator.ctrlrange[:] = original_limits


def test_pause_aligns_a_displaced_master_to_the_follower(pair_client, tmp_path):
    pair = pair_client.intervention_controller
    keys = tuple(pair.follower.action_features)
    policy = dict(zip(keys, POLICY.tolist(), strict=True))
    axis, jaw = keys[0], pair.follower.gripper_action_keys[0]
    pair.prepare_autonomy()
    for _ in range(40):
        pair.send_policy_action(policy)
    mirrored = snapshot(pair)
    assert_aligned(mirrored, pair)
    assert mirrored["follower"][axis] > 0.12
    # Move only the independent master, as if it was disturbed before an operator pause.
    for _ in range(35):
        pair.master.send_action({**policy, axis: 0.43, jaw: 0.041})
    displaced = snapshot(pair)
    assert displaced["master"][axis] - displaced["follower"][axis] > 0.25
    assert displaced["follower"][jaw] - displaced["master"][jaw] > 0.02
    pair.pause_computer_output()
    paused = snapshot(pair)
    assert_aligned(paused, pair)
    for key in keys:
        tolerance = pair.config.gripper_tolerance_m if key == jaw else pair.config.joint_tolerance_rad
        assert abs(paused["follower"][key] - displaced["follower"][key]) <= tolerance
    (tmp_path / "alignment.json").write_text(
        json.dumps({"mirrored": mirrored, "displaced": displaced, "paused": paused}, indent=2)
    )


def test_blocked_gripper_keeps_the_pair_paused_until_released(pair_client):
    pair = pair_client.intervention_controller
    assert pair_client.start_rollout()
    # The seven arm joints can align while the master fingers stay physically closed.
    (jaw,) = pair.follower.gripper_action_keys
    policy = dict(zip(pair.follower.action_features, POLICY.tolist(), strict=True))
    with limit_master_actuator(pair, "actuator8", (20, 21)):
        for _ in range(40):
            pair.send_policy_action(policy)
        assert pair_client.pause_autonomy()
        assert pair_client.dagger_phase is DAggerPhase.PAUSED and pair_client.dagger_fault is None
        assert not pair_client.start_correction()
        assert pair_client.dagger_phase is DAggerPhase.PAUSED and pair_client.dagger_fault is None
        assert not pair_client.correction_recorder.active
        blocked = snapshot(pair)
        assert blocked["follower"][jaw] - blocked["master"][jaw] > 0.05
        with pytest.raises(HandoverRejectedError):
            pair.enter_correction()
    assert pair_client.start_correction()
    assert_aligned(snapshot(pair), pair)


@pytest.mark.parametrize("workflow", ["dagger", "recap"])
def test_remote_panda_pair_handover(workflow, sim_profile, panda_model_path, tmp_path, monkeypatch):
    profile = json.loads(sim_profile.read_text())
    profile["robot"].update(model_path=str(panda_model_path), calibration_dir=str(tmp_path))
    keys = profile["robot"]["action_keys"]
    axis, jaw = keys[0], keys[-1]
    root, repo_id = tmp_path / "episodes", f"local/panda_pair_{workflow}"
    if workflow == "dagger":
        server = PolicyServerDagger(PolicyServerDaggerConfig(fps=30))
        client_type, config_type = RobotClientDagger, RobotClientDaggerConfig
    else:
        server = PolicyServerRecap(PolicyServerRecapConfig(fps=30))
        client_type, config_type = RobotClientRecap, RobotClientRecapConfig
    trace, relayed_master_samples = {}, set()
    with serve_joint_policy(server, keys, POLICY, tmp_path, monkeypatch) as (address, checkpoint):
        config = config_type.from_dict(
            {
                **profile,
                "server_address": address,
                "policy_type": "smolvla",
                "pretrained_name_or_path": str(checkpoint),
                "policy_device": "cpu",
                "actions_per_chunk": 12,
                "resize_images_on_client": False,
                "interpolation_multiplier": 2,
                "startup_calibration_runs": 1,
                "reset_duration_s": 0.1,
                "reset_settle_s": 0.05,
                "reset_joint_tolerance": 0.02,
                "reset_gripper_tolerance": 0.0015,
                f"{workflow}_dataset_root": str(root),
                f"{workflow}_dataset_repo_id": repo_id,
                f"{workflow}_dataset_video": False,
            }
        )
        client = client_type(config, status_indicator=NullStatusIndicator())
        pair = client.intervention_controller
        recorder = client.correction_recorder if workflow == "dagger" else client.rollout_recorder
        actual_send = pair.follower.send_action
        motion, clocks, segment_ends = [], [], {}

        def capture_tick():
            motion.append((pair.master.data.qpos.copy(), pair.follower.data.qpos.copy()))
            clocks.append((pair.master.data.time, pair.follower.data.time))

        def mark(stage):
            with client._robot_command_lock:
                trace[stage] = snapshot(pair)
                capture_tick()
                segment_ends[stage] = len(motion)

        def observe_dispatch(action):
            measured = pair.master.read_joint_positions()
            issued = actual_send(action)
            capture_tick()
            if action == measured:
                relayed_master_samples.add(tuple(np.float32(measured[key]).item() for key in keys))
            return issued

        monkeypatch.setattr(pair.follower, "send_action", observe_dispatch)
        workers = []
        try:
            assert pair.master.model is not pair.follower.model and pair.master.data is not pair.follower.data
            assert client.start()
            workers = start_workers(client)
            assert client.start_rollout("hand over the Panda")
            wait_for(client, lambda: pair.follower.read_joint_positions()[axis] > 0.12)
            mark("autonomous")
            assert_aligned(trace["autonomous"], pair)

            assert client.pause_autonomy()
            mark("paused")
            assert_aligned(trace["paused"], pair)
            # Restrict the native MuJoCo servo on the master after the pause alignment.
            # The sender still requests the correct pose, but the encoder cannot reach it.
            with limit_master_actuator(pair, "actuator1", (0.43, 0.431)):
                for _ in range(40):
                    pair.master.advance_with_current_controls()
                    capture_tick()
                assert not client.start_correction()
                assert client.dagger_phase is DAggerPhase.PAUSED and client.dagger_fault is None
                mark("rejected")
                rejected = trace["rejected"]
                assert rejected["master"][axis] - rejected["follower"][axis] > 0.2
                assert abs(rejected["follower"][axis] - trace["paused"]["follower"][axis]) < 0.02
                with pytest.raises(RuntimeError, match="paused"):
                    pair.send_policy_action(dict(zip(keys, POLICY.tolist(), strict=True)))
                with pytest.raises(RuntimeError, match="paused"):
                    pair.step_correction()
                with pytest.raises(RuntimeError, match="paused"):
                    pair.read_expert_action()
                if workflow == "dagger":
                    assert (
                        not recorder.active
                        and recorder.frames_in_window == 0
                        and recorder.saved_episodes == 0
                    )
                else:
                    before = recorder.frames_in_window
                    wait_for(client, lambda: recorder.frames_in_window >= before + 2)
                assert snapshot(pair) == rejected

            assert client.start_correction() and client.dagger_phase is DAggerPhase.CORRECTING
            mark("takeover")
            assert_aligned(trace["takeover"], pair)
            with pytest.raises(RuntimeError, match="expert"):
                pair.send_policy_action(dict(zip(keys, POLICY.tolist(), strict=True)))
            # Script the operator's actuator input on the master alone. Its measured motion
            # must pass through the active controller to reach both the follower and the labels.
            pair.master.set_operator_target(dict(zip(keys, OPERATOR, strict=True)))
            wait_for(client, lambda: pair.follower.read_joint_positions()[axis] < -0.12)
            before = recorder.frames_in_window
            wait_for(client, lambda: recorder.frames_in_window >= before + 3)
            mark("expert")
            for arm in trace["expert"].values():
                assert arm[axis] < -0.12 and arm[jaw] < 0.043
            assert client.stop_correction()
            if workflow == "recap":
                assert client.dagger_phase is DAggerPhase.PAUSED
                assert client.finish_rollout("success")
            assert client.rollout_state is RolloutState.READY
            with pytest.raises(RuntimeError, match="paused"):
                pair.step_correction()
            mark("reset")
            assert pair.read_reset_feedback(0.5) == trace["reset"]
            for arm in trace["reset"].values():
                assert abs(arm[axis]) <= config.reset_joint_tolerance
                assert abs(arm[jaw] - config.reset_gripper_open_position) <= config.reset_gripper_tolerance
            assert client.start_rollout() and client.dagger_phase is DAggerPhase.AUTONOMOUS
            wait_for(client, lambda: pair.follower.read_joint_positions()[axis] > 0.12)
            mark("restarted")
            assert_aligned(trace["restarted"], pair)
        finally:
            client.stop()
            for worker in workers:
                worker.join(timeout=3)
        assert not any(worker.is_alive() for worker in workers)
        assert not pair.master.is_connected and not pair.follower.is_connected

    dataset = LeRobotDataset(repo_id, root=root)
    assert dataset.num_episodes == 1 and dataset.features[ACTION]["names"] == keys
    frames = list(dataset)
    expert = [f for f in frames if f["intervention"].item()]
    assert len(expert) >= 3
    assert all(tuple(f[ACTION].tolist()) in relayed_master_samples for f in expert)
    assert any(abs(f[ACTION][0] - f[OBS_STATE][0]).item() > 0.002 for f in expert)
    if workflow == "dagger":
        assert len(expert) == len(frames)
    else:
        paused = [f for f in frames if f["recap.phase"].item() == RecapPhase.PAUSED]
        assert len(paused) >= 2 and all(not f["recap.action_valid"].item() for f in paused)
        assert all(f["recap.action_valid"].item() for f in expert)
    end = segment_ends["restarted"]
    np.savez_compressed(
        tmp_path / "motion.npz", qpos=np.asarray(motion[:end]), time_s=np.asarray(clocks[:end])
    )
    (tmp_path / "handover.json").write_text(
        json.dumps(
            {
                "workflow": workflow,
                "expert_frames": len(expert),
                "total_frames": len(frames),
                "poses": trace,
                "segment_ends": segment_ends,
            },
            indent=2,
        )
    )
