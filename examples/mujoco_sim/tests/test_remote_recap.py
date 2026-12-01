"""Exercise remote RECAP sampling and replay its persisted Panda frames."""

import json

import pytest
import torch

from lerobot.async_inference.client.recording.rollout_recap import RecapPhase
from lerobot.async_inference.client.robot_client_recap import RobotClientRecap, RobotClientRecapConfig
from lerobot.async_inference.server.policy_server_recap import PolicyServerRecap, PolicyServerRecapConfig
from lerobot.datasets import LeRobotDataset
from lerobot.light.status_indicator import NullStatusIndicator
from lerobot.utils.constants import ACTION, OBS_STATE
from tests.async_inference.scripted_joint_policy import serve_joint_policy, start_workers, wait_for


@pytest.mark.parametrize("sim_profile", ["panda/mujoco_encoders"], indirect=True)
def test_remote_recap_with_encoder_feedback(sim_profile, panda_model_path, tmp_path, monkeypatch):
    profile = json.loads(sim_profile.read_text())
    profile["robot"].update(model_path=str(panda_model_path), calibration_dir=str(tmp_path))
    profile["intervention"]["teleop"]["calibration_dir"] = str(tmp_path)
    target = torch.tensor([0.045, -0.06, 0.035, -1.53, -0.045, 1.61, -0.825, 0.075])
    server = PolicyServerRecap(PolicyServerRecapConfig(fps=30))
    root, repo_id = tmp_path / "episodes", "local/panda_encoders_recap"
    with serve_joint_policy(server, profile["robot"]["action_keys"], target, tmp_path, monkeypatch) as (
        address,
        checkpoint,
    ):
        config = RobotClientRecapConfig.from_dict(
            {
                **profile,
                "server_address": address,
                "policy_type": "smolvla",
                "pretrained_name_or_path": str(checkpoint),
                "policy_device": "cpu",
                "actions_per_chunk": 12,
                "resize_images_on_client": False,
                "interpolation_multiplier": 2,
                "recap_dataset_root": str(root),
                "recap_dataset_repo_id": repo_id,
                "recap_dataset_video": False,
                "reset_duration_s": 0.1,
                "reset_settle_s": 0.05,
            }
        )
        client = RobotClientRecap(config, status_indicator=NullStatusIndicator())
        threads = []
        try:
            assert client.start() and client.start_rollout("move and release")
            recorder = client.rollout_recorder
            # Keep the first capture ahead of any dispatched command.
            wait_for(client, lambda: recorder.frames_in_window >= 1)
            threads = start_workers(client)
            wait_for(client, lambda: client.latest_action >= 3)
            autonomous = recorder.frames_in_window
            wait_for(client, lambda: recorder.frames_in_window >= autonomous + 2)
            assert client.pause_autonomy()
            paused = recorder.frames_in_window
            wait_for(client, lambda: recorder.frames_in_window >= paused + 2)
            assert client.start_correction()
            correcting = recorder.frames_in_window
            wait_for(client, lambda: recorder.frames_in_window >= correcting + 5)
            assert client.stop_correction() and client.finish_rollout("success")
        finally:
            client.stop()
            for thread in threads:
                thread.join(timeout=3)

    episode = LeRobotDataset(repo_id, root=root)
    assert episode.num_episodes == 1
    assert episode.features[ACTION]["names"] == profile["robot"]["action_keys"]
    assert episode.features[OBS_STATE]["names"] == profile["robot"]["observation_keys"]
    assert set(episode.features[ACTION]["names"]).isdisjoint(episode.features[OBS_STATE]["names"])
    frames = list(episode)
    assert (
        frames[0]["recap.phase"].item() == RecapPhase.AUTONOMOUS
        and not frames[0]["recap.action_valid"].item()
    )
    autonomous = [
        f
        for f in frames
        if f["recap.phase"].item() == RecapPhase.AUTONOMOUS and f["recap.action_valid"].item()
    ]
    assert autonomous
    torch.testing.assert_close(autonomous[-1][ACTION], target)
    assert any(f["recap.phase"].item() == RecapPhase.PAUSED for f in frames)
    for frame in frames:
        if frame["recap.phase"].item() == RecapPhase.PAUSED:
            assert not frame["recap.action_valid"].item()
        if not frame["recap.action_valid"].item():
            torch.testing.assert_close(frame[ACTION], frame[OBS_STATE])
    expert = [f for f in frames if f["recap.phase"].item() == RecapPhase.INTERVENTION]
    assert len(expert) >= 5 and all(f["recap.action_valid"].item() for f in expert)
    torch.testing.assert_close(expert[-1][ACTION], torch.tensor(config.intervention.teleop.target))
    assert expert[-1][OBS_STATE][-1] < frames[0][OBS_STATE][-1]
    (sidecar,) = (root / "meta/recap").glob("*.json")
    outcome = json.loads(sidecar.read_text())
    assert outcome["outcome"] == "success" and outcome["frame_count"] == len(frames)
