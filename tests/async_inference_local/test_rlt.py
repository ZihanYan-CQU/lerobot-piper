import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from lerobot.async_inference_local.runtime.deployment import State
from lerobot.async_inference_local.runtime.rlt import LocalRLT
from lerobot.async_inference_local.shared.rlt import LocalRLTConfig, RLTConfig, RLTInferenceConfig
from lerobot.configs import NormalizationMode
from lerobot.policies.pi05 import PI05Policy
from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors
from lerobot.policies.pi05.rlinf import utils as rlinf_utils
from lerobot.rl.rlt.online import RLTOnlineConfig
from lerobot.rl.rlt.replay import FixedWindowReplayBuffer
from lerobot.rl.rlt.rollout import RewardSignal
from tests.mocks.mock_robot import MockRobotConfig
from tests.policies.pi0_pi05.test_pi05_rlinf import (
    config as small_policy_config,
    tiny_networks,  # noqa: F401
)


class Robot:
    action_features = dict.fromkeys(("x.pos", "y.pos", "gripper.pos"), float)
    observation_features = {**action_features, "front": (12, 20, 3)}
    gripper_action_keys = ("gripper.pos",)

    def __init__(self):
        self.pose = dict.fromkeys(self.action_features, 0.0)
        self.sent = []
        self.closed = False

    def connect(self):
        self.closed = False

    def get_observation(self):
        assert not self.closed
        return {**self.pose, "front": np.zeros((12, 20, 3), dtype=np.uint8)}

    def send_action(self, action):
        assert not self.closed
        self.pose = dict.fromkeys(action, 0.25)
        self.sent.append(self.pose)
        return self.pose.copy()

    def disconnect(self):
        self.closed = True


def save_policy(root, *, rlt):
    tokenizer = root / "tokenizer"
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1}, unk_token="[UNK]")),
        unk_token="[UNK]",
        pad_token="[PAD]",
    ).save_pretrained(tokenizer)
    cfg = small_policy_config(
        rlt_embed_dim=16,
        rlt_num_heads=4,
        rlt_num_layers=1,
        rlt_mlp_ratio=2,
        rlt_training_mode="frozen_vla",
        rlt_prefix_seq_len=512,
        use_rlt=rlt,
        text_tokenizer_name=str(tokenizer),
        action_feature_names=list(Robot.action_features),
        tokenizer_max_length=16,
        normalization_mapping=dict.fromkeys(("STATE", "ACTION", "VISUAL"), NormalizationMode.IDENTITY),
    )
    PI05Policy(cfg).save_pretrained(root)
    pre, post = make_pi05_pre_post_processors(cfg)
    pre.save_pretrained(root, config_filename="policy_preprocessor.json")
    post.save_pretrained(root, config_filename="policy_postprocessor.json")


def until(runtime, ready, *, timeout=15):
    limit = time.monotonic() + timeout
    while not ready():
        assert not runtime.failure, runtime.failure
        assert time.monotonic() < limit, runtime.status()
        time.sleep(0.01)


@pytest.mark.parametrize("warmups", [0, 1])
def test_rlt_startup_rejects_slow_continuation_before_motion(monkeypatch, warmups):
    cfg = LocalRLTConfig(
        robot=MockRobotConfig(),
        pretrained_name_or_path="test",
        task="place",
        fps=40,
        rlt=RLTConfig(execution_horizon=2, prefix_steps=1),
        inference=RLTInferenceConfig(device="cpu", warmup_runs=warmups),
    )
    runtime = LocalRLT(cfg, Robot())
    monkeypatch.setattr(runtime, "_load", lambda: None)

    def slow_plan(request):
        assert request.dry_run
        if request.committed_prefix is not None:
            time.sleep(0.04)
        return SimpleNamespace(actions=torch.zeros(3, 3))

    monkeypatch.setattr(runtime, "_process", slow_plan)
    try:
        with pytest.raises(RuntimeError, match="prefix budget"):
            runtime.start()
        assert not runtime.io.robot.sent
    finally:
        runtime.stop()


def test_rlt_interpolates_policy_targets_and_records_driver_feedback(monkeypatch):
    cfg = LocalRLTConfig(
        robot=MockRobotConfig(),
        pretrained_name_or_path="test",
        task="place",
        fps=12,
        rlt=RLTConfig(execution_horizon=2, prefix_steps=1),
        inference=RLTInferenceConfig(device="cpu", warmup_runs=0),
        interpolation_multiplier=2,
        observation_max_age_s=1,
    )
    robot = Robot()
    requested, rewards = [], []
    send = robot.send_action

    def clip(pose):
        requested.append(pose["x.pos"])
        return send(pose)

    def reward(raw, actual):
        rewards.append(actual.tolist())
        return RewardSignal(0, terminated=len(rewards) == 2)

    runtime = LocalRLT(cfg, robot, reward=reward)
    monkeypatch.setattr(robot, "send_action", clip)
    monkeypatch.setattr(runtime, "_load", lambda: None)
    targets = torch.tensor([1.0, 1e-8, 0.0]).unsqueeze(1).expand(-1, 3)
    runtime._executor.exchange = lambda request: SimpleNamespace(
        actions=targets, window=request.window, start_step=request.start_step, policy_version=0
    )
    monkeypatch.setattr(runtime, "_process", runtime._executor.exchange)
    try:
        runtime.start()
        runtime.resume()
        until(runtime, lambda: runtime.state == State.READY)
        assert requested == [0.5, 1.0, 0.5, targets[1, 0].item()]
        assert rewards == [[0.25] * 3, [0.25] * 3]
    finally:
        runtime.stop()


def test_rlt_pause_can_revoke_a_blocked_initial_feedback_read(monkeypatch):
    cfg = LocalRLTConfig(
        robot=MockRobotConfig(),
        pretrained_name_or_path="test",
        task="place",
        inference=RLTInferenceConfig(device="cpu", warmup_runs=0),
    )
    runtime = LocalRLT(cfg, Robot())
    reading, release = Event(), Event()
    read = runtime.io.read_pose

    def blocked_feedback(observation=None):
        reading.set()
        assert release.wait(3)
        raise OSError("Read ended after cancellation")

    monkeypatch.setattr(runtime, "_load", lambda: None)
    monkeypatch.setattr(runtime, "_process", lambda request: SimpleNamespace(actions=torch.zeros(15, 3)))
    try:
        runtime.start()
        monkeypatch.setattr(runtime.io, "read_pose", blocked_feedback)
        with ThreadPoolExecutor(1) as worker:
            try:
                worker.submit(runtime.resume).result(timeout=0.5)
                assert reading.wait(2)
                worker.submit(runtime.pause).result(timeout=0.5)
            finally:
                release.set()
        monkeypatch.setattr(runtime.io, "read_pose", read)
        dispatched = Event()
        monkeypatch.setattr(runtime._executor, "run", lambda *a, **kw: dispatched.set())
        runtime.resume()
        assert dispatched.wait(2)
        assert runtime.failure is None and not runtime.io.robot.sent
    finally:
        release.set()
        runtime.stop()


def test_rlt_pause_revokes_a_motor_command_waiting_for_sensor_io(monkeypatch):
    cfg = LocalRLTConfig(
        robot=MockRobotConfig(),
        pretrained_name_or_path="test",
        task="place",
        inference=RLTInferenceConfig(device="cpu", warmup_runs=0),
        observation_max_age_s=2.0,
    )
    robot = Robot()
    runtime = LocalRLT(cfg, robot)
    entered, allow_send, finished = Event(), Event(), Event()
    send = runtime.io.send

    def send_behind_sensor(*args, **kwargs):
        entered.set()
        assert allow_send.wait(2)
        try:
            return send(*args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(runtime, "_load", lambda: None)

    def exchange(request):
        return SimpleNamespace(
            actions=torch.zeros(cfg.rlt.execution_horizon + cfg.rlt.prefix_steps, 3),
            window=request.window,
            start_step=request.start_step,
            policy_version=0,
        )

    monkeypatch.setattr(runtime, "_process", exchange)
    runtime._executor.exchange = exchange
    monkeypatch.setattr(runtime.io, "send", send_behind_sensor)
    try:
        with ThreadPoolExecutor(1) as worker:
            runtime.start()
            runtime.resume()
            assert entered.wait(2)
            with runtime.io._motor_lock:
                allow_send.set()
                worker.submit(runtime.pause).result(timeout=0.5)
        assert finished.wait(2) and runtime.state == State.PAUSED
        assert not robot.sent and runtime.failure is None
    finally:
        allow_send.set()
        runtime.stop()


def test_stopped_rollout_finishes_pending_checkpoint_once(monkeypatch):
    config = LocalRLTConfig(
        robot=MockRobotConfig(), pretrained_name_or_path="unused", task="place", startup_timeout_s=0.05
    )
    runtime = LocalRLT(config, Robot())
    release = Event()
    saved = []
    runtime._executor.pool.submit(release.wait, 5)
    monkeypatch.setattr(runtime, "_close_learner", lambda: saved.append(True))
    try:
        with pytest.raises(TimeoutError):
            runtime.stop()
    finally:
        release.set()
    runtime.stop()
    runtime.stop()
    assert saved == [True]


@pytest.mark.usefixtures("tiny_networks")
@pytest.mark.parametrize(
    ("continuous", "device"),
    [
        (False, "cpu"),
        (True, "cpu"),
        pytest.param(
            False,
            "cuda:0",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_real_stage1_applied_replay_online_checkpoint_and_resume(tmp_path, monkeypatch, continuous, device):
    monkeypatch.setattr(rlinf_utils, "_torch_compile_enabled", False)
    path = tmp_path / "stage1"
    save_policy(path, rlt=True)
    online = RLTOnlineConfig(
        enabled=True,
        learner_device=device,
        batch_size=4,
        update_epochs=8,
        min_episodes=1,
        train_actor_episodes=1,
        max_cycles=1,
        checkpoint_dir=str(tmp_path / "learner"),
    )
    cfg = LocalRLTConfig(
        robot=MockRobotConfig(),
        pretrained_name_or_path=str(path),
        task="place",
        fps=6,
        interpolation_multiplier=2,
        observation_max_age_s=1.5,
        continuous_observation=continuous,
        observation_capture_fps=60,
        inference=RLTInferenceConfig(device=device, warmup_runs=1),
        startup_timeout_s=25,
        rlt=RLTConfig(
            execution_horizon=2,
            prefix_steps=1,
            replay_dir=str(tmp_path / "replay"),
            replay_capacity=8,
            online=online,
        ),
    )
    actual = []

    def task(obs, action):
        actual.append(action.clone())
        return RewardSignal(float(len(actual) == 3), terminated=len(actual) == 3)

    robot = Robot()
    runtime = LocalRLT(cfg, robot, reward=task)
    try:
        runtime.start()
        assert not robot.sent and not len(runtime.session.replay)
        runtime.resume()
        until(runtime, lambda: runtime.state == State.READY)
        until(
            runtime,
            lambda: (
                runtime.session.learner.completed_cycles == 1 and runtime.session.planner.actor is not None
            ),
        )
        assert len(robot.sent) == 6 and len(actual) == 3
        assert all(torch.allclose(x, torch.full((3,), 0.25)) for x in actual)
        assert len(runtime.session.replay) == 2
        shards = sorted((tmp_path / "replay" / runtime.session_id).glob("*.pt"))
        assert len(shards) == 2
        for shard in shards:
            replay = FixedWindowReplayBuffer.load(shard, runtime.session.features.config)
            (row,) = replay.state_dict()["data"]
            assert torch.all(row["action"][: row["valid_steps"]] == 0.25)
    finally:
        runtime.stop()
    assert robot.closed
    saved = tmp_path / "learner" / runtime.session_id / "final"
    assert saved.is_dir()
    resumed_config = replace(cfg, rlt=replace(cfg.rlt, online=replace(online, resume_checkpoint=str(saved))))
    resumed = LocalRLT(resumed_config, Robot())
    try:
        resumed.start()
        assert len(resumed.session.replay) == 2
        assert resumed.session.learner.completed_cycles == 1
        entered, release = Event(), Event()
        encode = resumed.session.features.encode

        def block_prediction(*args, **kwargs):
            entered.set()
            assert release.wait(5)
            return encode(*args, **kwargs)

        monkeypatch.setattr(resumed.session.features, "encode", block_prediction)
        resumed.resume()
        try:
            assert entered.wait(5)
            resumed.pause()
        finally:
            release.set()
        resumed._executor.pool.submit(lambda: None).result(timeout=5)
        assert not resumed.io.robot.sent and len(resumed.session.replay) == 2
        monkeypatch.setattr(resumed.session.features, "encode", encode)
        resumed.resume()
        resumed.mark_outcome("success")
        until(resumed, lambda: resumed.state == State.READY)
        assert len(resumed.io.robot.sent) == 2
        (shard,) = (tmp_path / "replay" / resumed.session_id).glob("*.pt")
        replay = FixedWindowReplayBuffer.load(shard, resumed.session.features.config)
        (row,) = replay.state_dict()["data"]
        assert row["terminated"] and row["valid_steps"] == 1
        assert row["policy_version"] == resumed.session.planner.policy_version > 0
        assert len(resumed.session.replay) == 3
    finally:
        resumed.stop()


@pytest.mark.usefixtures("tiny_networks")
def test_collection_identity_matches_loaded_checkpoint_and_external_tokenizer(tmp_path):
    from lerobot.async_inference_local.control.intervention import PositionIntervention
    from lerobot.async_inference_local.recording.correction import DaggerDatasetConfig
    from lerobot.async_inference_local.runtime.collection_recap import load_collection_policy
    from lerobot.async_inference_local.shared.collection_recap import LocalCollectionRecapConfig
    from lerobot.common.metadata_recap import checkpoint_digest, checkpoint_files, validate_policy_identity
    from lerobot.teleoperators.xtrainer_leader import XTrainerLeaderConfig

    model = tmp_path / "ordinary"
    save_policy(model, rlt=False)
    config = LocalCollectionRecapConfig(
        robot=MockRobotConfig(),
        intervention=PositionIntervention(XTrainerLeaderConfig(), 1.0),
        task="place",
        pretrained_name_or_path=str(model),
        inference=RLTInferenceConfig(device="cpu", warmup_runs=0),
        actions_per_chunk=4,
        dataset=DaggerDatasetConfig(repo_id="test/local", root=tmp_path / "new"),
    )
    engine = load_collection_policy(config, Robot.observation_features, list(Robot.action_features))
    identity = validate_policy_identity(engine.policy_identity)
    assert identity["model_version"] == "sha256:" + checkpoint_digest(model, checkpoint_files(model))
    override = replace(config, inference=replace(config.inference, tokenizer_path=str(model / "tokenizer")))
    other = load_collection_policy(override, Robot.observation_features, list(Robot.action_features))
    assert other.policy_identity["tokenizer_override_digest"]
    assert identity["model_version"] != other.policy_identity["model_version"]
