"""Drive the production remote DAgger CLI and read its correction episode back from disk."""

import json
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue

import grpc
import pytest
import torch
from lerobot_robot_mujoco.panda.config_panda import ACTION_KEYS as PANDA_KEYS
from lerobot_robot_mujoco.reacher.config_reacher import JOINT_KEYS

from lerobot.async_inference.server import policy_server_deployment
from lerobot.async_inference.server.policy_server_dagger import PolicyServerDagger, PolicyServerDaggerConfig
from lerobot.datasets import LeRobotDataset
from lerobot.transport import services_pb2_grpc
from lerobot.utils.constants import ACTION, OBS_STATE
from tests.async_inference.test_policy_server_deployment import _FakePipeline, _FakePolicy


@pytest.mark.parametrize(
    "sim_profile", ["reacher/mujoco", "panda/mujoco", "panda/mujoco_encoders"], indirect=True
)
def test_dagger_cli_takeover_save_reset_and_restart(tmp_path, monkeypatch, request, sim_profile):
    profile = json.loads(sim_profile.read_text())
    body = sim_profile.parent.name
    model_args = []
    if body == "panda":
        model_args = [f"--robot.model_path={request.getfixturevalue('panda_model_path')}"]
        keys = tuple(profile["robot"].get("action_keys", PANDA_KEYS))
        home = (0, 0, 0, -1.57079, 0, 1.57079, -0.7853, profile.get("reset_gripper_open_position", 0.08))
        policy_target = (0.045, -0.06, 0.035, -1.53, -0.045, 1.61, -0.825, 0.075)
        expert_target = (-0.12, 0.12, -0.10, -1.67, 0.11, 1.48, -0.68, 0.046)
        reset_tolerance = torch.tensor([0.01] * 7 + [0.002])
    else:
        keys, home = JOINT_KEYS, (0.0, 0.0)
        policy_target, expert_target = (0.045, -0.03), (-0.12, 0.10)
        reset_tolerance = torch.full((2,), 0.01)
    pending, release = threading.Event(), threading.Event()
    expect_reset, observed_reset = threading.Event(), threading.Event()

    class JointPolicy(_FakePolicy):
        def __init__(self, checkpoint):
            super().__init__(checkpoint)
            self.config.action_feature_names = list(keys)

        def predict_action_chunk(self, observation, *, inference_delay, prev_chunk_left_over):
            measured = observation[OBS_STATE].reshape(len(keys))
            if measured[0] > 0.005 and not pending.is_set():
                pending.set()  # An executable inference is in flight when the operator pauses.
                if not release.wait(timeout=15):
                    raise TimeoutError("Timed out waiting for takeover")
            if expect_reset.is_set() and ((measured - torch.tensor(home)).abs() <= reset_tolerance).all():
                observed_reset.set()
            return torch.tensor(policy_target).repeat(1, 12, 1)

    monkeypatch.setattr(policy_server_deployment, "get_policy_class", lambda _: JointPolicy)
    monkeypatch.setattr(
        policy_server_deployment,
        "make_pre_post_processors",
        lambda *args, **kwargs: (_FakePipeline(), _FakePipeline()),
    )
    server = PolicyServerDagger(PolicyServerDaggerConfig(fps=30))
    root = tmp_path / "corrections"
    repo_id = f"local/{body}_remote"
    log = tmp_path / "client.log"
    with ThreadPoolExecutor(max_workers=4) as pool, log.open("w") as stderr:
        transport = grpc.server(pool)
        services_pb2_grpc.add_AsyncInferenceServicer_to_server(server, transport)
        port = transport.add_insecure_port("127.0.0.1:0")
        transport.start()
        args = [
            sys.executable,
            "-u",
            "-m",
            "lerobot.async_inference.client.robot_client_dagger",
            f"--server_address=127.0.0.1:{port}",
            f"--config_path={sim_profile}",
            *model_args,
            f"--robot.calibration_dir={tmp_path}",
            f"--intervention.teleop.calibration_dir={tmp_path}",
            "--policy_type=smolvla",
            "--pretrained_name_or_path=scripted",
            "--policy_device=cpu",
            "--actions_per_chunk=12",
            "--fps=30",
            "--interpolation_multiplier=2",
            "--startup_calibration_runs=1",
            "--resize_images_on_client=false",
            "--dagger_input_device=prompt",
            "--status_indicator.backend=none",
            "--task=move the simulated arm",
            f"--dagger_dataset_root={root}",
            f"--dagger_dataset_repo_id={repo_id}",
            "--dagger_dataset_video=false",
            "--reset_duration_s=0.1",
            "--reset_joint_tolerance=0.01",
            "--reset_gripper_tolerance=0.002",
            "--reset_settle_s=0.05",
            "--reset_verify_timeout_s=5",
        ]
        try:
            with subprocess.Popen(
                args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True
            ) as client:
                lines = Queue()

                def read_stdout():
                    for line in client.stdout:
                        lines.put(line)
                    lines.put(None)

                reader = threading.Thread(target=read_stdout, daemon=True)
                reader.start()

                def response(expected, command=None):
                    if command:
                        print(command, file=client.stdin, flush=True)
                    deadline = time.monotonic() + 30
                    while time.monotonic() < deadline:
                        try:
                            line = lines.get(timeout=max(0.001, deadline - time.monotonic()))
                        except Empty:
                            break
                        if line is None or "rejected:" in line:
                            break
                        if expected in line:
                            return line
                    raise AssertionError(
                        f"Expected {expected!r} after {command!r}\n{log.read_text()[-5000:]}"
                    )

                try:
                    response("DAgger ready")
                    response("phase=autonomous", "/start")
                    assert pending.wait(timeout=10), log.read_text()[-5000:]
                    response("phase=paused", "/pause")
                    response("phase=correcting", "/correct")
                    release.set()
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline:
                        line = response("phase=correcting", "/status")
                        if int(re.search(r"correction_frames=(\d+)", line)[1]) >= 8:
                            break
                        time.sleep(0.03)
                    else:
                        raise AssertionError("Expert targets did not reach the dataset writer")
                    status = response("rollout=ready", "/correct")
                    assert "episode=1/" in status
                    expect_reset.set()
                    response("phase=autonomous", "/start")
                    assert observed_reset.wait(timeout=8), "Server did not observe the verified reset pose"
                    print("/stop", file=client.stdin, flush=True)
                    assert client.wait(timeout=15) == 0, log.read_text()[-5000:]
                finally:
                    release.set()
                    if client.poll() is None:
                        client.kill()
                    client.wait(timeout=5)
                    reader.join(timeout=2)
        finally:
            release.set()
            transport.stop(0).wait(timeout=5)
            server.stop()

    dataset = LeRobotDataset(repo_id, root=root)
    assert dataset.num_episodes == 1 and len(dataset) >= 8
    assert dataset.meta.robot_type == f"mujoco_{body}"
    assert tuple(dataset.features[ACTION]["names"]) == keys
    assert tuple(dataset.features[OBS_STATE]["names"]) == tuple(
        profile["robot"].get("observation_keys", keys)
    )
    frames = list(dataset)
    assert all(frame["intervention"].item() for frame in frames)
    expert = torch.tensor(expert_target)
    torch.testing.assert_close(torch.stack([f[ACTION] for f in frames]), expert.repeat(len(frames), 1))
    first, last = frames[0][OBS_STATE], frames[-1][OBS_STATE]
    moved = [0, 1] if body == "reacher" else [0, 6, 7]
    assert ((last - expert).abs()[moved] < (first - expert).abs()[moved]).all()
