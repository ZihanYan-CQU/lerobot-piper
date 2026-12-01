import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace
from pathlib import Path
from threading import Event

import pyarrow.parquet as pq
import pytest
from test_dagger_runtime import Controller, Engine, Robot, config
from test_runtime import wait_for

from lerobot.async_inference_local.control.dagger_io import DaggerRobotIO
from lerobot.async_inference_local.recording.correction import DaggerDatasetConfig
from lerobot.async_inference_local.runtime.collection_recap import LocalRecapCollection
from lerobot.async_inference_local.runtime.dagger import DaggerPhase
from lerobot.async_inference_local.runtime.deployment import State
from lerobot.async_inference_local.shared.collection_recap import LocalCollectionRecapConfig
from lerobot.datasets.recap.reader import RecapSource
from lerobot.light import NullStatusIndicator


def collection_config(root, *, resume=False):
    base = config(
        dataset=DaggerDatasetConfig(repo_id="test/local", root=root, fps=60, use_videos=False, resume=resume)
    )
    return LocalCollectionRecapConfig(**{f.name: getattr(base, f.name) for f in fields(base)})


def collection(cfg):
    robot, engine = Robot(), Engine()
    engine.policy_identity = {
        "schema_version": 1,
        "model_version": "sha256:" + "2" * 64,
        "policy_type": "pi05",
        "identity_source": "local_checkpoint_files",
        "local_load_id": "local-test",
    }
    predict = engine.predict

    def predict_identified(request, latency):
        result = predict(request, latency)
        return replace(result, chunk=replace(result.chunk, source_sequence=request.observation.sequence))

    engine.predict = predict_identified
    return LocalRecapCollection(
        cfg,
        robot,
        robot_io=DaggerRobotIO(robot, cfg.hardware, controller_factory=Controller),
        engine_factory=lambda *args: engine,
        status_indicator=NullStatusIndicator(),
    )


def test_rollout_dispatch_requires_active_capture(tmp_path, monkeypatch):
    runtime = collection(collection_config(tmp_path / "rollouts"))
    starting, release, sent = Event(), Event(), Event()
    runtime.start()
    controller = runtime.io.controller
    send = controller.send_same_action
    resume_capture = runtime.recorder.resume_capture

    def observe_send(pose):
        sent.set()
        return send(pose)

    def delayed_capture():
        starting.set()
        assert release.wait(3)
        resume_capture()

    monkeypatch.setattr(controller, "send_same_action", observe_send)
    monkeypatch.setattr(runtime.recorder, "resume_capture", delayed_capture)
    try:
        with ThreadPoolExecutor(1) as worker:
            start = worker.submit(runtime.resume)
            try:
                assert starting.wait(2)
                assert not sent.wait(0.12), "Policy issued a command before rollout capture was active"
            finally:
                release.set()
            start.result(timeout=2)
        assert sent.wait(1)
        with runtime._command_lock:
            runtime.recorder.request_pause()
            sent.clear()
        assert not sent.wait(0.12), "Policy kept moving after capture stopped"
    finally:
        runtime.stop()


def test_recap_handover_closes_expert_control_when_capture_cannot_resume(tmp_path, monkeypatch):
    runtime = collection(collection_config(tmp_path / "rollouts"))
    try:
        runtime.start()
        runtime.resume()
        runtime.pause()

        def fail_capture():
            raise OSError("recorder unavailable")

        monkeypatch.setattr(runtime.recorder, "resume_capture", fail_capture)
        with pytest.raises(OSError, match="recorder unavailable"):
            runtime.start_correction()
        assert runtime.phase == DaggerPhase.FAULT
        assert not runtime.io.controller.enabled and not runtime.recorder.active
        runtime.reset()
        assert runtime.state == State.READY and not runtime.recorder.has_rollout
    finally:
        runtime.stop()


def test_recap_interpolates_policy_endpoints_and_samples_the_clipped_driver_command(tmp_path, monkeypatch):
    cfg = replace(collection_config(tmp_path / "rollouts"), interpolation_multiplier=2)
    runtime = collection(cfg)
    requested = []
    try:
        runtime.start()
        send = runtime.io.controller.send_same_action

        def limited(command):
            requested.append(command.copy())
            return send(dict.fromkeys(command, 0.25))

        monkeypatch.setattr(runtime.io.controller, "send_same_action", limited)
        runtime.resume()
        wait_for(lambda: len(requested) >= 3)
        joint = runtime.io.action_keys[0]
        # Both policy endpoints are 0.5. Clipping the first must not bend the next interpolation.
        assert requested[2][joint] == pytest.approx(0.5)
        assert runtime._sample().action[joint] == pytest.approx(0.25)
    finally:
        runtime.stop()


@pytest.mark.parametrize("outcome", ["success", "failure"])
def test_whole_rollout_preserves_command_provenance_handover_and_manual_outcome(tmp_path, outcome):
    root = tmp_path / "rollouts"
    runtime = collection(collection_config(root))
    try:
        runtime.start()
        runtime.resume()
        wait_for(lambda: runtime._sample().action is not None)
        wait_for(lambda: runtime.recorder.frames_in_window >= 3)
        runtime.pause()
        previous = runtime.recorder.frames_in_window
        wait_for(lambda: runtime.recorder.frames_in_window > previous)
        runtime.start_correction()
        previous = runtime.recorder.frames_in_window
        wait_for(lambda: runtime.recorder.frames_in_window > previous)
        runtime.finish_correction()
        assert runtime.recorder.saved_episodes == 0
        runtime.finish_rollout(outcome)
        assert runtime.state == State.READY
    finally:
        runtime.stop()
    (path,) = (root / "meta/recap").glob("*.json")
    meta = json.loads(path.read_text())
    RecapSource._check_sidecar(meta, str(path))
    assert meta["outcome"] == outcome and meta["success"] == (outcome == "success")
    assert meta["model"]["identity_source"] == "local_checkpoint_files"
    rows = pq.read_table(next((root / "data").rglob("*.parquet"))).to_pylist()

    def scalar(v):
        return v[0] if isinstance(v, list) else v

    assert {scalar(row["recap.phase"]) for row in rows} == {0, 1, 2}
    for row in rows:
        phase = scalar(row["recap.phase"])
        if phase == 1:
            assert scalar(row["intervention"]) and scalar(row["recap.action_valid"])
            assert row["action"][0] == pytest.approx(0.8)
        elif phase == 2:
            assert not scalar(row["recap.action_valid"])
        elif scalar(row["recap.action_valid"]):
            assert scalar(row["recap.source_observation_id"]) > 0
            assert scalar(row["recap.command_age_s"]) >= 0
    resumed = collection(collection_config(root, resume=True))
    try:
        resumed.start()
        resumed.resume()
        wait_for(lambda: resumed.recorder.frames_in_window > 0)
    finally:
        resumed.stop()
    assert list((root / "meta/recap").glob("*.json")) == [path]
    assert json.loads(Path(root, "meta/info.json").read_text())["total_episodes"] == 1
