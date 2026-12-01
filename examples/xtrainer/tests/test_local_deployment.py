"""Exercise local deployment against a running Isaac Sim X-Trainer with live RGB observations."""

import base64
import json
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event

import numpy as np
import pytest

if not os.environ.get("XTRAINER_SIM_SOCKET"):
    pytest.skip("Set XTRAINER_SIM_SOCKET to a running Isaac Sim X-Trainer", allow_module_level=True)

pytest.importorskip("pxr.Usd")
pytest.importorskip("vtkmodules.vtkRenderingOpenGL2")
pytest.importorskip("zmq")
pytest.importorskip("transformers")

import cv2
import torch
import zmq
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from examples.xtrainer.render_video import ModelView
from lerobot.async_inference_local.control.intervention import PositionIntervention
from lerobot.async_inference_local.recording.correction import DaggerDatasetConfig
from lerobot.async_inference_local.runtime.collection_recap import LocalRecapCollection
from lerobot.async_inference_local.runtime.dagger import LocalDagger
from lerobot.async_inference_local.runtime.deployment import LocalDeployment, State
from lerobot.async_inference_local.runtime.rlt import LocalRLT
from lerobot.async_inference_local.shared.collection_recap import LocalCollectionRecapConfig
from lerobot.async_inference_local.shared.configs import InferenceConfig, LocalDeploymentConfig
from lerobot.async_inference_local.shared.dagger_configs import LocalDaggerConfig
from lerobot.async_inference_local.shared.rlt import LocalRLTConfig, RLTConfig, RLTInferenceConfig
from lerobot.cameras.zmq.configuration_zmq import ZMQCameraConfig
from lerobot.configs import NormalizationMode
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.recap.recording import RecapPhase
from lerobot.light.status_indicator import NullStatusIndicator
from lerobot.policies.pi05 import PI05Config, PI05Policy
from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors
from lerobot.policies.pi05.rlinf import utils as rlinf_utils
from lerobot.policies.rtc import RTCConfig
from lerobot.rl.rlt.online import RLTOnlineConfig
from lerobot.rl.rlt.replay import FixedWindowReplayBuffer
from lerobot.robots import make_robot_from_config
from lerobot.robots.intervention.base import HandoverRejectedError
from lerobot.robots.xtrainer.config_xtrainer import ACTION_KEYS, XTrainerConfig
from lerobot.robots.xtrainer.sim_client import sim_request
from lerobot.teleoperators.xtrainer_leader import XTrainerLeaderConfig
from lerobot.utils.constants import ACTION, OBS_STATE
from tests.policies.pi0_pi05.test_pi05_rlinf import tiny_networks  # noqa: F401

SIZE = (320, 200)
HOME = [*([0.0] * 6), 1.0] * 2
EXPERT = [-0.17, 0.08, -0.06, 0.05, 0.04, -0.05, 0.46, 0.16, -0.07, 0.06, -0.05, -0.04, 0.05, 0.57]
DEVICE = os.environ.get("XTRAINER_POLICY_DEVICE", "cpu")
SOCKET = Path(os.environ["XTRAINER_SIM_SOCKET"])


def wait_for(predicate, *, runtime=None, timeout=15):
    deadline = time.monotonic() + timeout
    while not predicate():
        status = runtime.status() if runtime else {}
        assert not status.get("failure") and not status.get("dagger_error"), status
        assert time.monotonic() < deadline, status
        time.sleep(0.02)


def set_hands(pose):
    for side, values in (("left", pose[:7]), ("right", pose[7:])):
        sim_request(SOCKET, "set_hand", side=side, pose=list(values))
    wait_for(lambda: np.allclose(sim_request(SOCKET, "leader"), pose, atol=0.008))


def observe_dispatches(robot, monkeypatch):
    send_action = robot.send_action
    dispatches = []

    def record(command):
        applied = send_action(command)
        # The dataset and RLT replay store float32 positions in the declared action order.
        dispatches.append(
            tuple(tuple(np.float32(values[k]) for k in ACTION_KEYS) for values in (command, applied))
        )
        return applied

    monkeypatch.setattr(robot, "send_action", record)
    return dispatches


@pytest.fixture(scope="module")
def camera_port():
    ready, stop = Future(), Event()
    asset = Path(os.environ.get("XTRAINER_SIM_ASSET", "outputs/xtrainer/assets/x_trainer.usd"))

    def publish():
        # The physics-only Isaac experience exposes measured link transforms for the original USD meshes.
        view = ModelView(asset, sim_request(SOCKET, "info")["links"], size=SIZE)
        try:
            with zmq.Context() as context, context.socket(zmq.PUB) as pub:
                pub.setsockopt(zmq.LINGER, 0)
                port = pub.bind_to_random_port("tcp://127.0.0.1")
                while not stop.is_set():
                    started = time.monotonic()
                    rgb = np.asarray(view.draw(sim_request(SOCKET, "frame")["links"]))
                    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    assert ok
                    pub.send_json({"images": {"front": base64.b64encode(jpeg).decode("ascii")}})
                    if not ready.done():
                        ready.set_result(port)
                    stop.wait(max(0, started + 1 / 30 - time.monotonic()))
        finally:
            view.window.Finalize()

    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(publish)
        try:
            wait_for(lambda: ready.done() or worker.done(), timeout=90)
            if worker.done():
                worker.result()
            yield ready.result()
        finally:
            stop.set()
            worker.result(timeout=10)


@pytest.fixture
def robot_config(tmp_path, camera_port):
    sim_request(SOCKET, "send", target=HOME)
    set_hands(HOME)
    wait_for(lambda: np.allclose(sim_request(SOCKET, "observe"), HOME, atol=0.035))
    camera = ZMQCameraConfig(
        server_address="127.0.0.1",
        port=camera_port,
        camera_name="front",
        width=SIZE[0],
        height=SIZE[1],
        fps=30,
        warmup_s=1,
    )
    return XTrainerConfig(sim_socket=SOCKET, calibration_dir=tmp_path, cameras={"front": camera})


@pytest.fixture
def checkpoint(tmp_path, tiny_networks, monkeypatch):  # noqa: F811 (pytest fixture)
    monkeypatch.setattr(rlinf_utils, "_torch_compile_enabled", False)
    torch.manual_seed(17)

    def save(*, rlt=False):
        root = tmp_path / "checkpoint"
        tokenizer = root / "tokenizer"
        PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1}, unk_token="[UNK]")),
            unk_token="[UNK]",
            pad_token="[PAD]",
        ).save_pretrained(tokenizer)
        cfg = PI05Config(
            device="cpu",
            backend="rlinf",
            dtype="float32",
            chunk_size=12,
            n_action_steps=12,
            num_inference_steps=2,
            max_action_dim=16,
            max_state_dim=16,
            input_features={
                OBS_STATE: PolicyFeature(FeatureType.STATE, (14,)),
                "observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 224, 224)),
            },
            output_features={ACTION: PolicyFeature(FeatureType.ACTION, (14,))},
            action_feature_names=list(ACTION_KEYS),
            tokenizer_max_length=24,
            text_tokenizer_name=str(tokenizer),
            rtc_training_max_delay=0 if rlt else 2,
            use_rlt=rlt,
            rlt_embed_dim=16,
            rlt_num_heads=4,
            rlt_num_layers=1,
            rlt_mlp_ratio=2,
            rlt_training_mode="frozen_vla",
            rlt_prefix_seq_len=512,
            normalization_mapping={
                "STATE": NormalizationMode.IDENTITY,
                "VISUAL": NormalizationMode.IDENTITY,
                "ACTION": NormalizationMode.QUANTILES,
            },
        )
        # Use a small, reproducible workspace for the untrained policy's postprocessed targets.
        center = torch.tensor(
            [0.17, 0.04, -0.05, 0.03, 0.02, -0.03, 0.76, -0.16, -0.03, 0.05, -0.02, -0.03, 0.03, 0.80]
        )
        PI05Policy(cfg).save_pretrained(root)
        pre, post = make_pi05_pre_post_processors(
            cfg, dataset_stats={ACTION: {"q01": center - 0.009, "q99": center + 0.009}}
        )
        pre.save_pretrained(root, config_filename="policy_preprocessor.json")
        post.save_pretrained(root, config_filename="policy_postprocessor.json")
        return str(root)

    return save


def settings(robot, path):
    return {
        "robot": robot,
        "pretrained_name_or_path": path,
        "task": "move both arms",
        "fps": 10,
        "interpolation_multiplier": 2,
        "observation_capture_fps": 20,
        "observation_max_age_s": 0.75,
        "startup_timeout_s": 60,
        "reset_pose": dict(zip(ACTION_KEYS, HOME, strict=True)),
        "reset_open_gripper": False,
        "reset_duration_s": 0.5,
        "reset_tolerance": 0.035,
        "reset_gripper_tolerance": 0.03,
    }


def rtc_settings(mode):
    return {
        "rtc": RTCConfig(mode=mode, execution_horizon=4),
        "actions_per_chunk": 12,
        "refill_threshold_steps": 6,
        "inference": InferenceConfig(
            device=DEVICE, precision_profile="checkpoint", compile_model=False, warmup_runs=2
        ),
    }


def run_policy(runtime):
    runtime.start()
    assert runtime.state == State.READY
    runtime.resume()
    # Two chunk lengths force live replanning. Check both arms against independent PhysX feedback.
    wait_for(lambda: runtime.status()["completed_step"] >= 24, runtime=runtime)
    pose = sim_request(SOCKET, "observe")
    assert pose[0] > 0.09 and pose[7] < -0.09, pose
    return {"pose": pose, "control": runtime.status()}


@pytest.mark.parametrize("mode", ["guided", "trained"])
def test_local_autonomy(robot_config, checkpoint, tmp_path, mode):
    cfg = LocalDeploymentConfig(**settings(robot_config, checkpoint()), **rtc_settings(mode))
    runtime = LocalDeployment(cfg, make_robot_from_config(cfg.robot))
    try:
        result = run_policy(runtime)
        runtime.pause()
        paused = runtime.status()
        time.sleep(0.3)
        assert runtime.status()["completed_step"] == paused["completed_step"]
        runtime.reset()
        assert runtime.state == State.READY
        result["reset_pose"] = sim_request(SOCKET, "observe")
        np.testing.assert_allclose(result["reset_pose"], HOME, atol=0.035)
        runtime.resume()
        wait_for(lambda: runtime.status()["completed_step"] >= 4, runtime=runtime)
    finally:
        runtime.stop()
    (tmp_path / "measurements.json").write_text(json.dumps(result, indent=2))


@pytest.mark.parametrize("workflow", ["dagger", "recap"])
def test_local_handover(robot_config, checkpoint, tmp_path, workflow, monkeypatch):
    root = tmp_path / "episodes"
    recap = workflow == "recap"
    cfg_cls, runtime_cls = (
        (LocalCollectionRecapConfig, LocalRecapCollection) if recap else (LocalDaggerConfig, LocalDagger)
    )
    cfg = cfg_cls(
        **settings(robot_config, checkpoint()),
        **rtc_settings("guided"),
        intervention=PositionIntervention(
            teleop=XTrainerLeaderConfig(sim_socket=SOCKET, calibration_dir=tmp_path),
            alignment_tolerance=0.045,
        ),
        input_device="prompt",
        dataset=DaggerDatasetConfig(repo_id=f"local/xtrainer_{workflow}", root=root, use_videos=False),
    )
    robot = make_robot_from_config(cfg.robot)
    dispatches = observe_dispatches(robot, monkeypatch)
    runtime = runtime_cls(cfg, robot, status_indicator=NullStatusIndicator())
    try:
        result = run_policy(runtime)
        runtime.pause()
        with pytest.raises(HandoverRejectedError):
            runtime.start_correction()
        if recap:
            before = runtime.recorder.frames_in_window
            wait_for(lambda: runtime.recorder.frames_in_window >= before + 3, runtime=runtime)
        set_hands(sim_request(SOCKET, "observe"))
        runtime.start_correction()
        set_hands(EXPERT)
        wait_for(lambda: np.allclose(sim_request(SOCKET, "observe"), EXPERT, atol=0.035), runtime=runtime)
        before = runtime.recorder.frames_in_window
        wait_for(lambda: runtime.recorder.frames_in_window >= before + 4, runtime=runtime)
        result["expert_pose"] = sim_request(SOCKET, "observe")
        runtime.finish_correction()
        if recap:
            runtime.finish_rollout("success")
        assert runtime.state == State.READY
        result["reset_pose"] = sim_request(SOCKET, "observe")
        np.testing.assert_allclose(result["reset_pose"], HOME, atol=0.035)
    finally:
        runtime.stop()
    dataset = LeRobotDataset(cfg.dataset.repo_id, root=root)
    assert dataset.num_episodes == 1 and tuple(dataset.features[ACTION]["names"]) == ACTION_KEYS
    frames = list(dataset)
    expert = [frame for frame in frames if frame["intervention"].item()]
    requested = {command for command, _ in dispatches}
    assert all(tuple(f[ACTION].tolist()) in requested for f in expert)
    assert sum(np.allclose(f[ACTION], EXPERT, atol=0.01) for f in expert) >= 4
    rgb = torch.stack([f["observation.images.front"] for f in frames])
    assert rgb.shape[1:] == (3, SIZE[1], SIZE[0]) and rgb.std() > 0.02
    result.update(frames=len(frames), expert_frames=len(expert))
    if recap:
        assert (rgb - rgb[0]).abs().max() > 0.1
        counts = {p.name: sum(f["recap.phase"].item() == p for f in frames) for p in RecapPhase}
        assert min(counts.values()) >= 3
        applied = {receipt for _, receipt in dispatches}
        valid_autonomous = 0
        for f in frames:
            phase = RecapPhase(f["recap.phase"].item())
            valid = f["recap.action_valid"].item()
            assert f["intervention"].item() == (phase == RecapPhase.INTERVENTION)
            if phase == RecapPhase.AUTONOMOUS:
                assert valid == (f["recap.policy_step"].item() >= 0)
                assert valid == (f["recap.source_observation_id"].item() >= 0)
                assert valid == (f["recap.command_age_s"].item() >= 0)
                if valid:
                    assert tuple(f[ACTION].tolist()) in applied
                    valid_autonomous += 1
                else:
                    assert valid_autonomous == 0, "Missing command after autonomous dispatch began"
            else:
                assert valid == (phase == RecapPhase.INTERVENTION)
            if not valid:
                torch.testing.assert_close(f[ACTION], f[OBS_STATE], rtol=0, atol=0)
        assert valid_autonomous >= 3
        (metadata,) = (root / "meta/recap").glob("*.json")
        assert json.loads(metadata.read_text())["outcome"] == "success"
        result["phases"] = counts
        result["valid_autonomous_frames"] = valid_autonomous
    else:
        assert len(frames) == len(expert)
    (tmp_path / "measurements.json").write_text(json.dumps(result, indent=2))


def test_local_rlt(robot_config, checkpoint, tmp_path, monkeypatch):
    cfg = LocalRLTConfig(
        **settings(robot_config, checkpoint(rlt=True)),
        inference=RLTInferenceConfig(device=DEVICE, warmup_runs=2),
        rlt=RLTConfig(
            execution_horizon=4,
            prefix_steps=2,
            replay_dir=str(tmp_path / "replay"),
            replay_capacity=16,
            online=RLTOnlineConfig(
                enabled=True,
                learner_device=DEVICE,
                batch_size=4,
                update_epochs=8,
                min_episodes=1,
                train_actor_episodes=1,
                max_cycles=1,
                checkpoint_dir=str(tmp_path / "learner"),
            ),
        ),
    )
    robot = make_robot_from_config(cfg.robot)
    dispatches = observe_dispatches(robot, monkeypatch)
    runtime = LocalRLT(cfg, robot)
    try:
        runtime.start()
        runtime.resume()
        wait_for(lambda: runtime.status()["executed_steps"] >= 9, runtime=runtime)
        pose = sim_request(SOCKET, "observe")
        assert pose[0] > 0.09 and pose[7] < -0.09, pose
        runtime.mark_outcome("success")
        wait_for(lambda: runtime.state == State.READY, runtime=runtime)
        wait_for(
            lambda: (
                runtime.session.learner.completed_cycles == 1 and runtime.session.planner.actor is not None
            ),
            runtime=runtime,
            timeout=40,
        )
        status = runtime.status()
        shards = sorted((tmp_path / "replay" / runtime.session_id).glob("*.pt"))
        rows = [
            FixedWindowReplayBuffer.load(p, runtime.session.features.config).state_dict()["data"][0]
            for p in shards
        ]
        assert len(rows) == status["replay_windows"] >= 3
        assert sum(row["valid_steps"] for row in rows) == status["executed_steps"]
        actions = torch.cat([row["action"][: row["valid_steps"]] for row in rows]).numpy()
        receipts = [applied for _, applied in dispatches]
        assert len(receipts) == cfg.interpolation_multiplier * status["executed_steps"]
        np.testing.assert_allclose(
            actions, receipts[cfg.interpolation_multiplier - 1 :: cfg.interpolation_multiplier]
        )
        assert rows[-1]["terminated"] and rows[-1]["rewards"][rows[-1]["valid_steps"] - 1].item() == 1.0
        result = {
            "pose": pose,
            "control": status,
            "valid_steps": [r["valid_steps"] for r in rows],
            "actor_version": runtime.session.planner.policy_version,
            "learner_cycles": runtime.session.learner.completed_cycles,
        }
    finally:
        runtime.stop()
    assert (tmp_path / "learner" / runtime.session_id / "final").is_dir()
    (tmp_path / "measurements.json").write_text(json.dumps(result, indent=2))
