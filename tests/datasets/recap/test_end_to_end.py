# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Real small-model offline chain and asynchronous serving, without robot hardware.

Only network sizes and the deployment test-profile guard are overridden. Values,
labels, optimization, checkpoints, processors, workers and wire payloads are real.
"""

import json
import pickle
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from safetensors.torch import load_file

from lerobot.datasets.recap.artifacts import Artifact, inventory
from lerobot.datasets.recap.policy import RecapPolicyDataset
from lerobot.policies.pi05.rlinf.recap.checkpoint import load_value_checkpoint
from lerobot.policies.pi05.rlinf.recap.policy_checkpoint import load_policy_checkpoint
from lerobot.rl.recap.advantages import label_advantages
from lerobot.rl.recap.policy_training import train_policy
from lerobot.rl.recap.returns import ReturnTargets
from lerobot.rl.recap.training import ValueTrainConfig, train_value
from lerobot.rl.recap.value_data import ValueFrames
from tests.datasets.recap.test_offline_stages import collection as collection, tiny_value as tiny_value  # noqa: F401
from tests.datasets.recap.test_policy import tiny_network as tiny_network  # noqa: F401
from tests.datasets.recap.test_policy_training import initialization as initialization  # noqa: F401


@pytest.fixture
def offline_run(collection, initialization, tiny_value, tmp_path):
    config, _ = initialization
    initial_files = inventory(tmp_path / "initial")
    targets = ReturnTargets(collection)
    returns = targets.export(tmp_path / "returns")
    value, processor = tiny_value
    before_value = value.value_head.weight.detach().clone()
    value_run = train_value(
        collection,
        returns.root,
        tmp_path / "value",
        ValueTrainConfig(
            "unused",
            "unused",
            "unused",
            steps=2,
            warmup_steps=1,
            batch_size=2,
            gradient_accumulation=2,
            device="cpu",
            precision="float32",
            checkpoint_interval=2,
            eval_interval=2,
            log_interval=1,
        ),
        model=value,
        processor=processor,
        allow_test_model=True,
    )
    assert not torch.equal(before_value, value.value_head.weight)
    value_checkpoint = Artifact.open(
        value_run.root / value_run.manifest["metadata"]["latest_checkpoint"], "value_checkpoint"
    )
    advantages = label_advantages(
        collection,
        returns.root,
        value_checkpoint.root,
        tmp_path / "advantages",
        device="cpu",
        batch_size=4,
        allow_test_model=True,
    )
    policy_run = train_policy(
        collection,
        returns.root,
        advantages.root,
        tmp_path / "policy",
        replace(config, image_augmentation=True, checkpoint_interval=2),
        allow_test_model=True,
    )
    checkpoint = Artifact.open(
        policy_run.root / policy_run.manifest["metadata"]["latest_checkpoint"], "policy_checkpoint"
    )
    yield SimpleNamespace(
        returns=returns,
        value=value_run,
        value_checkpoint=value_checkpoint,
        advantages=advantages,
        policy=policy_run,
        checkpoint=checkpoint,
        targets=targets,
    )
    collection.assert_unchanged()
    assert inventory(tmp_path / "initial") == initial_files
    for artifact in (returns, value_run, value_checkpoint, advantages, policy_run, checkpoint):
        artifact.assert_unchanged()


def test_real_value_labels_reach_policy_checkpoint_with_home_and_masks(offline_run, collection):
    run = offline_run
    for artifact in (
        run.returns,
        run.value,
        run.value_checkpoint,
        run.advantages,
        run.policy,
        run.checkpoint,
    ):
        for key, expected in collection.metadata().items():
            assert artifact.manifest["metadata"][key] == expected
    for artifact in (run.value, run.advantages, run.policy, run.checkpoint):
        assert artifact.manifest["metadata"]["returns_artifact_id"] == run.returns.identity
    for artifact in (run.advantages, run.policy, run.checkpoint):
        assert artifact.manifest["metadata"]["value_checkpoint_id"] == run.value_checkpoint.identity
    assert run.checkpoint.manifest["metadata"]["advantages_artifact_id"] == run.advantages.identity
    assert run.policy.manifest["metadata"]["latest_checkpoint_id"] == run.checkpoint.identity

    value, processor, _ = load_value_checkpoint(run.value_checkpoint.root, allow_test_model=True)
    frames = ValueFrames(collection, run.targets)
    samples = [frames[i] for i in range(len(frames))]
    with torch.no_grad():
        predicted = value(**processor([sample["model_inputs"] for sample in samples]))["values"]
    saved = pq.read_table(run.advantages.root / "values.parquet").to_pylist()
    torch.testing.assert_close(predicted, torch.tensor([row["value"] for row in saved]), atol=1e-7, rtol=1e-6)
    assert [sample["identity"]["frame_index"] for sample in samples[:14]] == list(range(1, 15))

    labels = pq.read_table(run.advantages.root / "advantages.parquet").to_pylist()
    assert labels[4]["frame_index"] == 5 and labels[4]["positive"] is None  # Pause stays in value.
    # Independently compute the four eligible training anchors through the actual home terminal.
    expected = [-remaining / 13 - saved[10 + i]["value"] for i, remaining in enumerate((3, 2, 1, 0))]
    assert [row["advantage"] for row in labels[10:14]] == pytest.approx(expected)
    threshold = np.percentile(expected, 70, method="linear")
    assert run.advantages.manifest["metadata"]["threshold"] == pytest.approx(threshold)
    assert labels[13]["frame_index"] == 14 and labels[13]["n_step_terminal"]
    dataset = RecapPolicyDataset(
        collection, run.returns.root, run.advantages.root, split="train", allow_test_model=True
    )
    assert [dataset[i]["metadata"]["frame_index"] for i in range(len(dataset))] == [11, 12, 13, 14]
    assert [dataset[i]["action_loss_mask"].sum().item() for i in range(len(dataset))] == [4, 3, 2, 1]
    assert [dataset[i]["positive"] for i in range(len(dataset))] == [a >= threshold for a in expected]
    metrics = [json.loads(line) for line in (run.policy.root / "metrics.jsonl").read_text().splitlines()]
    assert all(np.isfinite(row["train_loss"]) and row["valid_action_elements"] > 0 for row in metrics)
    policy, proc, _ = load_policy_checkpoint(run.checkpoint.root, allow_test_model=True)
    initial = Path(run.policy.manifest["metadata"]["training_config"]["initial_checkpoint"])
    original_weights = load_file(initial / "model.safetensors")
    assert any(
        not torch.equal(weight, policy.base_policy.state_dict()[name])
        for name, weight in original_weights.items()
    )
    actions = proc.postprocess(
        policy.predict_action_chunk(proc.prepare_observations([dataset[-1]["model_inputs"]]))
    )
    assert actions.shape == (1, 4, 2) and torch.isfinite(actions).all()


class SimulatedRobot:
    name = "recap_test_robot"
    observation_features = {"x.pos": float, "y.pos": float, "camera": (8, 16, 3)}
    action_features = {"x.pos": float, "y.pos": float}

    def __init__(self):
        self.pose = {"x.pos": 0.2, "y.pos": -0.3}
        self.sent = []
        self.is_connected = False
        self.closed = 0

    def connect(self):
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False
        self.closed += 1

    def get_observation(self):
        return {**self.pose, "camera": np.arange(8 * 16 * 3, dtype=np.uint8).reshape(8, 16, 3)}

    def send_action(self, action):
        self.pose = dict(action)
        self.sent.append(dict(action))
        return action


def wait_until(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "Asynchronous acceptance condition timed out"
        time.sleep(0.005)


def _load_test_profile(path, **kwargs):
    return load_policy_checkpoint(path, allow_test_model=True, **kwargs)


@pytest.mark.parametrize("boundary", ["pause", "reset"])
def test_local_worker_discards_real_inflight_result_and_restarts(offline_run, monkeypatch, boundary):
    from lerobot.async_inference_local.inference import engine_recap
    from lerobot.async_inference_local.runtime.deployment import LocalDeployment, State
    from lerobot.async_inference_local.shared.configs_recap import LocalRecapConfig, RecapInferenceConfig
    from lerobot.policies.rtc import RTCConfig
    from tests.mocks.mock_robot import MockRobotConfig

    monkeypatch.setattr(engine_recap, "load_policy_checkpoint", _load_test_profile)
    entered, release = threading.Event(), threading.Event()

    class GatedEngine(engine_recap.LocalRecapEngine):
        armed = False

        def __init__(self, *args):
            super().__init__(*args)
            self.calls, self.reset_threads = [], []

        def reset(self):
            super().reset()
            assert self.relative.get_cached_state() is None
            self.reset_threads.append(threading.current_thread().name)

        def predict(self, request, latency_s):
            result = super().predict(request, latency_s)
            self.calls.append(request)
            if self.armed:
                self.armed = False
                entered.set()
                assert release.wait(5), "Test did not release the completed inference"
            return result

    config = LocalRecapConfig(
        robot=MockRobotConfig(),
        pretrained_name_or_path=str(offline_run.checkpoint.root),
        task="pick the cube and return home",
        inference=RecapInferenceConfig(device="cpu", warmup_runs=1),
        rtc=RTCConfig(execution_horizon=2),
        actions_per_chunk=4,
        fps=10,
        rename_map={"observation.images.camera": "observation.images.front"},
        observation_max_age_s=5,
        action_max_age_s=5,
        inference_timeout_s=5,
        startup_timeout_s=10,
        latency_margin_steps=0,
        reset_duration_s=0,
        reset_settle_s=0,
    )
    robot = SimulatedRobot()
    runtime = LocalDeployment(config, robot, engine_factory=GatedEngine)
    try:
        runtime.start()
        assert runtime.state == State.READY and not robot.sent
        assert len(runtime.engine.calls) == 2  # Ordinary and RTC warmup both ran.
        runtime.engine.armed = True
        runtime.resume()
        assert entered.wait(5), runtime.failure
        stale_request = runtime.engine.calls[-1]
        getattr(runtime, boundary)()
        count = len(robot.sent)  # Reset's intentional pose-restoration command is allowed.
        release.set()
        wait_until(lambda: not runtime.status()["inference_pending"])
        assert len(robot.sent) == count and runtime.schedule.remaining == 0
        assert runtime.status()["accepted_chunks"] == 0
        assert runtime.state == (State.PAUSED if boundary == "pause" else State.READY)
        runtime.resume()
        wait_until(lambda: len(robot.sent) > count)
        runtime.pause()
        fresh_request = runtime.engine.calls[3]
        assert fresh_request.generation > stale_request.generation and len(fresh_request.prefix) == 0
        assert runtime.status()["accepted_chunks"] >= 1 and runtime.failure is None
        assert set(runtime.engine.reset_threads) == {"LocalInference"}
        assert all(np.isfinite(list(action.values())).all() for action in robot.sent)
    finally:
        release.set()
        runtime.stop()
    assert robot.closed == 1 and not robot.is_connected
    assert all(not thread.is_alive() for thread in runtime._threads)


def test_remote_wire_setup_calibration_generations_and_reconnect(offline_run, monkeypatch):
    from lerobot.async_inference.server import policy_server_conditioned_recap as remote
    from lerobot.async_inference.shared.helpers import RemotePolicyConfig, TimedObservation
    from lerobot.async_inference.shared.metadata_recap import IDENTITY_METADATA_KEY, validate_policy_identity
    from lerobot.async_inference.shared.rtc_remote import (
        DEPLOYMENT_RTC_PROTOCOL_VERSION,
        RemoteRTCActionChunk,
        RemoteRTCCalibrationRequest,
        RemoteRTCCalibrationResult,
        RemoteRTCObservation,
        RemoteRTCPolicySetup,
        RTCActionRef,
        encode_rollout_observation_id,
    )
    from lerobot.policies.rtc import RTCConfig
    from lerobot.transport import services_pb2
    from lerobot.transport.utils import send_bytes_in_chunks

    monkeypatch.setattr(remote, "load_policy_checkpoint", _load_test_profile)
    config = remote.PolicyServerConditionedRecapConfig(
        host="localhost",
        port=9999,
        fps=10,
        rtc=RTCConfig(execution_horizon=2),
        action_wait_timeout=5,
    )
    config.pi05_inference.warmup_runs = 1
    config.pi05_inference.warmup_timeout_s = 10
    server = remote.PolicyServerConditionedRecap(config)
    metadata = {}
    context = SimpleNamespace(peer=lambda: "in-process-test", set_trailing_metadata=metadata.update)
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": ["x.pos", "y.pos"]},
        "observation.images.camera": {"dtype": "image", "shape": (8, 16, 3)},
    }
    setup = RemoteRTCPolicySetup(
        RemotePolicyConfig(
            "pi05",
            str(offline_run.checkpoint.root),
            features,
            4,
            "cpu",
            {"observation.images.camera": "observation.images.front"},
        ),
        control_frequency_hz=10,
        action_feature_names=("x.pos", "y.pos"),
        protocol_version=DEPLOYMENT_RTC_PROTOCOL_VERSION,
        calibration_token="test-calibration",
    )

    def exchange(envelope):
        server.SendObservations(send_bytes_in_chunks(pickle.dumps(envelope), services_pb2.Observation), None)
        response = server.GetActions(services_pb2.Empty(), None)
        assert response.data, server.failure_traceback
        return pickle.loads(response.data)  # nosec B301 - locally constructed test payload

    robot = SimulatedRobot()
    observation = TimedObservation(
        time.time(), 0, {**robot.get_observation(), "task": "pick the cube and return home"}
    )
    try:
        server.Ready(services_pb2.Empty(), context)
        with pytest.raises(ValueError, match="client_image_resize=false"):
            server.SendPolicyInstructions(
                services_pb2.PolicySetup(data=pickle.dumps(replace(setup, client_image_resize=True))),
                context,
            )
        assert server.policy is None and server._inference_thread is None
        server.SendPolicyInstructions(services_pb2.PolicySetup(data=pickle.dumps(setup)), context)
        identity = validate_policy_identity(json.loads(metadata[IDENTITY_METADATA_KEY]))
        assert identity["model_version"] == offline_run.checkpoint.identity
        assert server._worker_ready.is_set() and server._action_mailbox.empty()
        calibration = exchange(
            RemoteRTCCalibrationRequest("test-calibration", 0, observation, warmup=True, use_prefix=False)
        )
        assert isinstance(calibration, RemoteRTCCalibrationResult) and len(calibration.chunk.actions) == 4
        measured = exchange(RemoteRTCCalibrationRequest("test-calibration", 1, observation))
        assert isinstance(measured, RemoteRTCCalibrationResult) and measured.chunk.prefix_length == 2
        closed = exchange(
            RemoteRTCCalibrationRequest("test-calibration", 2, feedback_source=1, feedback_seconds=0.1)
        )
        assert closed.chunk is None and server._relative_step.get_cached_state() is None

        first_id = encode_rollout_observation_id(1, 0)
        first = exchange(RemoteRTCObservation(observation, first_id, 0))
        assert isinstance(first, RemoteRTCActionChunk) and first.prefix_length == 0
        second_id = encode_rollout_observation_id(1, 1)
        second = exchange(
            RemoteRTCObservation(
                observation,
                second_id,
                0,
                action_refs=(RTCActionRef(first_id, 0), RTCActionRef(first_id, 1)),
            )
        )
        assert isinstance(second, RemoteRTCActionChunk) and second.prefix_length == 2
        next_id = encode_rollout_observation_id(2, 0)
        fresh = exchange(RemoteRTCObservation(observation, next_id, 0))
        assert isinstance(fresh, RemoteRTCActionChunk) and fresh.source_observation_id == next_id
        assert fresh.prefix_length == 0 and server._chunk_cache.get(first_id) is None
        for chunk in (first, second, fresh):
            assert len(chunk.actions) == 4 and all(torch.isfinite(a.action).all() for a in chunk.actions)
        # A previous generation is rejected without re-entering inference.
        server.SendObservations(
            send_bytes_in_chunks(
                pickle.dumps(RemoteRTCObservation(observation, first_id, 0)), services_pb2.Observation
            ),
            None,
        )
        assert server._observation_mailbox.empty() and server._action_mailbox.empty()
        assert server._latest_received_observation_id == next_id and not server.failed

        old_worker = server._inference_thread
        server.Ready(services_pb2.Empty(), context)
        assert not old_worker.is_alive()
        server.SendPolicyInstructions(
            services_pb2.PolicySetup(data=pickle.dumps(replace(setup, calibration_token=None))), context
        )
        reloaded = validate_policy_identity(json.loads(metadata[IDENTITY_METADATA_KEY]))
        assert reloaded["model_version"] == identity["model_version"]
        assert reloaded["server_load_id"] != identity["server_load_id"] and server.model_loads == 2
        assert isinstance(exchange(RemoteRTCObservation(observation, first_id, 0)), RemoteRTCActionChunk)
        final_worker = server._inference_thread
    finally:
        server.stop()
    assert server._inference_thread is None and not final_worker.is_alive()
