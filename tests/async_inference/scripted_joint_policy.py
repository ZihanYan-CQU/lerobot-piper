"""Loopback joint-target policy and workers for remote embodiment tests."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import grpc
from safetensors import safe_open
from safetensors.torch import save_file

from lerobot.async_inference.server import policy_server_deployment
from lerobot.transport import services_pb2_grpc
from tests.async_inference.test_policy_server_deployment import _FakePipeline, _FakePolicy


class ScriptedJointPolicy(_FakePolicy):
    def __init__(self, checkpoint):
        super().__init__(checkpoint)
        with safe_open(Path(checkpoint) / "model.safetensors", framework="pt") as weights:
            self.target = weights.get_tensor("target")
            self.config.action_feature_names = json.loads(weights.metadata()["action_feature_names"])
            self.fps = float(weights.metadata().get("fps", 30))
        self._start = None

    def predict_action_chunk(self, observation, *, inference_delay, prev_chunk_left_over):
        if self.target.ndim == 1:
            return self.target.repeat(1, 12, 1)
        # A trajectory checkpoint advances on the inference clock, including overlapping chunk requests.
        now = time.monotonic()
        if self._start is None:
            self._start = now
        first = min(int((now - self._start) * self.fps), len(self.target) - 1)
        return self.target[[min(i, len(self.target) - 1) for i in range(first, first + 12)]].unsqueeze(0)


@contextmanager
def serve_joint_policy(server, keys, target, tmp_path, monkeypatch):
    checkpoint = tmp_path / "policy"
    checkpoint.mkdir()
    save_file(
        {"target": target},
        checkpoint / "model.safetensors",
        metadata={"action_feature_names": json.dumps(keys), "fps": str(server.config.fps)},
    )
    monkeypatch.setattr(policy_server_deployment, "get_policy_class", lambda _: ScriptedJointPolicy)
    monkeypatch.setattr(
        policy_server_deployment,
        "make_pre_post_processors",
        lambda *a, **kw: (_FakePipeline(), _FakePipeline()),
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        transport = grpc.server(pool)
        services_pb2_grpc.add_AsyncInferenceServicer_to_server(server, transport)
        port = transport.add_insecure_port("127.0.0.1:0")
        transport.start()
        try:
            yield f"127.0.0.1:{port}", checkpoint
        finally:
            transport.stop(0).wait(timeout=3)
            server.stop()


def start_workers(client):
    workers = []
    for run in (client.receive_actions, client.observation_sender, client.control_loop):
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        workers.append(thread)
    return workers


def wait_for(client, predicate):
    deadline = time.monotonic() + 8
    while not predicate():
        assert client.worker_error is None and client.dagger_fault is None
        assert time.monotonic() < deadline, "Timed out waiting for remote actions or frames"
        time.sleep(0.01)
