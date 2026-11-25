"""Continuous online updates, rollout synchronization, warmup and restart."""

import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace

import pytest
import torch

from lerobot.policies.rlt_actor import RLTActorPolicy
from lerobot.rl.algorithms.rlt_ac import RLTACAlgorithm, RLTACConfig
from lerobot.rl.rlt.checkpoint import load_checkpoint, save_checkpoint
from lerobot.rl.rlt.online import RLTOnlineConfig, RLTOnlineLearner
from lerobot.rl.rlt.replay import FixedWindowReplayBuffer
from tests.rl.test_rlt_replay import config, transition


def episode(cfg, number):
    return replace(transition(cfg, terminated=True, value=number / 10), episode_id=number, start_step=0)


def test_warmup_counts_complete_episodes_then_publishes_eight_update_cycle(tmp_path):
    cfg = config()
    replay = FixedWindowReplayBuffer(cfg, capacity=20, seed=1234)
    learner = RLTOnlineLearner(replay, RLTOnlineConfig(batch_size=2))
    replay.add(episode(cfg, 0))
    assert learner.train_cycle() == [] and learner.snapshot() is None
    replay.add(episode(cfg, 1))
    metrics = learner.train_cycle()
    assert len(metrics) == 8
    assert [i for i, metric in enumerate(metrics) if "actor_loss" in metric] == [0, 4]
    snapshot = learner.snapshot()
    assert snapshot["version"] == 8
    assert learner.snapshot(after_version=8) is None
    # Snapshots never alias a concurrently updated training model.
    snapshot["policy"][next(iter(snapshot["policy"]))].zero_()
    assert not torch.equal(
        snapshot["policy"]["actor.0.weight"], learner.snapshot()["policy"]["actor.0.weight"]
    )
    saved = learner.close(checkpoint=tmp_path / "saved")
    restored, restored_replay = load_checkpoint(saved)
    assert restored.optimization_step == 8 and restored_replay.completed_episode_ids == (0, 1)


def test_recent_trajectory_replay_excludes_unfinished_and_evicted_prefixes():
    cfg = config()
    replay = FixedWindowReplayBuffer(cfg, capacity=4)
    replay.add(replace(transition(cfg), episode_id=0, start_step=0))
    replay.add(replace(transition(cfg, steps=2, terminated=True), episode_id=0, start_step=10))
    replay.add(episode(cfg, 1))
    replay.add(episode(cfg, 2))
    replay.add(replace(transition(cfg), episode_id=3, start_step=0))  # Evicts episode 0's first window.
    assert replay.completed_episode_ids == (1, 2)
    sampled = replay.sample(100, recent_complete_episodes=1)
    assert sampled["complementary_info"]["episode_id"].unique().tolist() == [2]


def test_background_learning_notifies_once_per_episode_and_restores_actor(tmp_path):
    cfg = config()
    replay = FixedWindowReplayBuffer(cfg, capacity=8)
    learner = RLTOnlineLearner(replay, RLTOnlineConfig(batch_size=2, schedule="episode"))
    learner.start()
    try:
        replay.add(episode(cfg, 0))
        learner.notify_episode()
        assert learner.snapshot() is None
        replay.add(episode(cfg, 1))
        learner.notify_episode()
        learner.notify_episode()
        with learner._condition:
            assert learner._condition.wait_for(lambda: learner._snapshot is not None, timeout=10)
        assert learner.snapshot()["version"] == 8
    finally:
        saved = learner.close(checkpoint=tmp_path / "saved")
    resumed = RLTOnlineLearner(
        FixedWindowReplayBuffer(cfg, capacity=8),
        RLTOnlineConfig(batch_size=2, resume_checkpoint=str(saved)),
    )
    assert resumed.snapshot()["version"] == 8
    assert resumed.config.schedule == "episode" and resumed.completed_cycles == 1
    assert resumed.replay.next_episode_id == 2
    actor = RLTActorPolicy(cfg)
    actor.load_rollout_weights(resumed.snapshot())
    assert actor.rollout_version == 8
    resumed.close()


def test_background_failure_is_reported_and_never_published(monkeypatch):
    cfg = config()
    replay = FixedWindowReplayBuffer(cfg, capacity=8)
    wake_rollout = threading.Event()
    learner = RLTOnlineLearner(replay, RLTOnlineConfig(batch_size=2), on_snapshot=wake_rollout.set)

    def fail(*args, **kwargs):
        raise FloatingPointError("injected invalid training loss")

    monkeypatch.setattr(learner.algorithm, "update", fail)
    learner.start()
    replay.add(episode(cfg, 0))
    replay.add(episode(cfg, 1))
    learner.notify_episode()
    with learner._condition:
        assert learner._condition.wait_for(lambda: learner._failure is not None, timeout=10)
    assert wake_rollout.wait(timeout=10)
    with pytest.raises(RuntimeError, match="learner failed"):
        learner.snapshot()
    with pytest.raises(RuntimeError, match="checkpoint not written"):
        learner.close()
    assert not learner._thread.is_alive()


def test_online_rng_is_independent_of_rollout_and_checkpoint_restores_schedule(tmp_path):
    cfg = config(exploration_std=0.02)
    replay = FixedWindowReplayBuffer(cfg, capacity=8)
    replay.add(episode(cfg, 0))
    replay.add(episode(cfg, 1))
    schedule = RLTOnlineConfig(batch_size=3, update_epochs=4)
    original = RLTOnlineLearner(replay, schedule)
    original.train_cycle()
    saved = save_checkpoint(
        tmp_path / "saved",
        original.algorithm,
        replay,
        online_config=asdict(schedule),
        online_state={"completed_cycles": original.completed_cycles},
    )
    expected = original.train_cycle()
    resumed = RLTOnlineLearner(
        FixedWindowReplayBuffer(cfg, capacity=8), RLTOnlineConfig(resume_checkpoint=str(saved))
    )
    torch.randn(1000)  # Concurrent rollout draws must not perturb the learner RNG.
    assert resumed.config.batch_size == 3 and resumed.config.update_epochs == 4
    actual = resumed.train_cycle()
    assert actual == expected
    assert resumed.completed_cycles == original.completed_cycles == 2
    for name, value in original.algorithm.policy.state_dict().items():
        torch.testing.assert_close(value, resumed.algorithm.policy.state_dict()[name], rtol=0, atol=0)
    original.close()
    resumed.close()


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("phase", ["warmup", "critic_only", "pretrained", "trained"])
def test_resume_preserves_actor_readiness_and_can_finish_warmup(tmp_path, legacy, phase):
    cfg = config()
    replay = ready_replay(cfg) if phase in {"critic_only", "trained"} else FixedWindowReplayBuffer(cfg, 8)
    original = RLTOnlineLearner(
        replay,
        RLTOnlineConfig(batch_size=2, train_actor_episodes=3 if phase == "critic_only" else 2),
        actor=RLTActorPolicy(cfg) if phase == "pretrained" else None,
    )
    if phase in {"critic_only", "trained"}:
        original.train_cycle()
    saved = original.close(checkpoint=tmp_path / "saved")
    if legacy:
        manifest_path = saved / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["online_state"].pop("actor_available")
        manifest_path.write_text(json.dumps(manifest))
    resumed = RLTOnlineLearner(FixedWindowReplayBuffer(cfg, 8), RLTOnlineConfig(resume_checkpoint=str(saved)))
    try:
        # A legacy checkpoint cannot prove a supplied actor was pretrained if
        # no actor optimizer step has happened. It resumes frozen-VLA warmup.
        available = phase == "trained" or (phase == "pretrained" and not legacy)
        assert (resumed.snapshot() is not None) == available
        assert resumed.algorithm.optimization_step == (8 if phase in {"critic_only", "trained"} else 0)
        if available:
            for key, value in original.snapshot()["policy"].items():
                torch.testing.assert_close(resumed.snapshot()["policy"][key], value, rtol=0, atol=0)
        else:
            assert resumed.train_cycle() == [] or phase == "critic_only"
            assert resumed.snapshot() is None
            for number in range(
                len(resumed.replay.completed_episode_ids), resumed.config.train_actor_episodes
            ):
                resumed.replay.add(episode(cfg, number))
            metrics = resumed.train_cycle()
            assert any("actor_loss" in row for row in metrics)
            assert resumed.snapshot() is not None
    finally:
        resumed.close()


@pytest.mark.parametrize(
    "learner_device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
        ),
    ],
)
def test_offline_resume_isolates_rng_and_preserves_next_update(tmp_path, learner_device):
    cfg = config(device=learner_device, exploration_std=0.002)
    replay = ready_replay(cfg)
    algorithm = RLTACAlgorithm(RLTActorPolicy(cfg), RLTACConfig(policy_config=cfg))
    for _ in range(4):
        algorithm.update(iter([replay.sample(2)]))
    saved = save_checkpoint(tmp_path / "offline", algorithm, replay)
    expected = algorithm.update(iter([replay.sample(2)])).to_log_dict()
    for draws in (0, 1000):
        torch.randn(draws, device=learner_device)
        torch_rng, python_rng = torch.get_rng_state(), random.getstate()
        cuda_rng = torch.cuda.get_rng_state() if learner_device == "cuda" else None
        resumed = RLTOnlineLearner(
            ready_replay(cfg),
            RLTOnlineConfig(
                resume_checkpoint=str(saved), learner_device=learner_device, batch_size=2, update_epochs=1
            ),
        )
        try:
            assert resumed.algorithm.generator is not None
            # Loading an online learner must not reset the rollout's RNG either.
            assert torch.equal(torch.get_rng_state(), torch_rng)
            assert random.getstate() == python_rng
            if cuda_rng is not None:
                assert torch.equal(torch.cuda.get_rng_state(), cuda_rng)
            torch.randn(draws, device=learner_device)
            assert resumed.train_cycle() == [expected]
            for actual, reference in (
                (resumed.algorithm.policy.state_dict(), algorithm.policy.state_dict()),
                (resumed.algorithm.state_dict(), algorithm.state_dict()),
            ):
                for key, value in reference.items():
                    torch.testing.assert_close(actual[key], value, rtol=0, atol=0)
        finally:
            migrated = resumed.close(checkpoint=tmp_path / f"online-{draws}")
        restored, _ = load_checkpoint(migrated, device=learner_device, restore_rng=False)
        assert torch.equal(restored.generator.get_state(), resumed.algorithm.generator.get_state())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_offline_resume_without_saved_cuda_rng_uses_seed_independently_of_rollout(tmp_path):
    cfg = config(exploration_std=0.002)
    algorithm = RLTACAlgorithm(RLTActorPolicy(cfg), RLTACConfig(policy_config=cfg))
    saved = save_checkpoint(tmp_path / "offline", algorithm, ready_replay(cfg))
    training_path = saved / "training_state.pt"
    training = torch.load(training_path, weights_only=True)
    training["cuda_rng"] = []  # Checkpoint from a process that never initialized CUDA.
    torch.save(training, training_path)
    traces = []
    for draws in (0, 1000):
        torch.randn(draws, device="cuda")
        resumed = RLTOnlineLearner(
            ready_replay(cfg),
            RLTOnlineConfig(
                resume_checkpoint=str(saved), learner_device="cuda", seed=91, batch_size=2, update_epochs=1
            ),
        )
        try:
            torch.randn(draws, device="cuda")
            traces.append(resumed.train_cycle())
        finally:
            resumed.close()
    assert traces[0] == traces[1]


def ready_replay(cfg=None):
    cfg = config() if cfg is None else cfg
    replay = FixedWindowReplayBuffer(cfg, capacity=8)
    replay.add(episode(cfg, 0))
    replay.add(episode(cfg, 1))
    return replay


def wait_for_snapshot(learner, version):
    with learner._condition:
        assert learner._condition.wait_for(
            lambda: learner._snapshot is not None and learner._snapshot["version"] >= version, timeout=10
        )
    return learner.snapshot()


def test_default_scheduler_reuses_ready_replay_without_new_episode_notifications():
    published = []
    learner = RLTOnlineLearner(
        ready_replay(),
        RLTOnlineConfig(batch_size=2, max_cycles=3),
        on_snapshot=lambda: published.append(learner.snapshot()["version"]),
    )
    try:
        learner.start()
        learner._thread.join(timeout=10)
        assert not learner._thread.is_alive()
        assert published == [8, 16, 24]
        assert learner.completed_cycles == 3 and learner.algorithm.optimization_step == 24
        assert learner.replay.completed_episode_ids == (0, 1)
    finally:
        learner.close()


def test_training_waits_for_initial_and_scheduled_rollout_weight_installation(monkeypatch):
    cfg = config()
    learner = RLTOnlineLearner(
        ready_replay(cfg),
        RLTOnlineConfig(batch_size=2, max_cycles=4, weight_sync_interval=2),
        actor=RLTActorPolicy(cfg),
        require_rollout_ack=True,
    )
    started = threading.Event()
    original = learner.algorithm.update

    def update(*args, **kwargs):
        started.set()
        return original(*args, **kwargs)

    monkeypatch.setattr(learner.algorithm, "update", update)
    learner.start()
    try:
        assert not started.wait(timeout=0.05)
        learner.acknowledge_snapshot(0)
        wait_for_snapshot(learner, 16)
        started.clear()
        learner.notify_replay()  # New-data notifications cannot bypass weight sync.
        assert not started.wait(timeout=0.05)
        assert learner.algorithm.optimization_step == 16
        with pytest.raises(ValueError, match="unpublished"):
            learner.acknowledge_snapshot(17)
        learner.acknowledge_snapshot(16)
        wait_for_snapshot(learner, 32)
        learner.acknowledge_snapshot(32)
        learner._thread.join(timeout=10)
        assert not learner._thread.is_alive() and learner.completed_cycles == 4
    finally:
        learner.close()


def test_resume_continues_cycle_limit_and_weight_sync_phase_without_new_episodes(tmp_path):
    schedule = RLTOnlineConfig(batch_size=2, max_cycles=3, weight_sync_interval=2)
    original = RLTOnlineLearner(ready_replay(), schedule)
    original.train_cycle()
    assert original.snapshot() is None  # First scheduled publication is after cycle 2.
    saved = original.close(checkpoint=tmp_path / "saved")
    published = []
    resumed = RLTOnlineLearner(
        ready_replay(),
        RLTOnlineConfig(resume_checkpoint=str(saved)),
        on_snapshot=lambda: published.append(resumed.snapshot()["version"]),
    )
    try:
        assert resumed.completed_cycles == 1 and resumed.snapshot()["version"] == 8
        resumed.start()
        resumed._thread.join(timeout=10)
        assert not resumed._thread.is_alive()
        assert resumed.completed_cycles == 3 and resumed.algorithm.optimization_step == 24
        assert published == [16]
    finally:
        resumed.close()


@pytest.mark.parametrize("ready", [False, True])
def test_close_releases_warmup_or_rollout_ack_wait_and_saves_checkpoint(tmp_path, ready):
    replay = ready_replay() if ready else FixedWindowReplayBuffer(config(), capacity=8)
    learner = RLTOnlineLearner(replay, RLTOnlineConfig(batch_size=2), require_rollout_ack=True)
    learner.start()
    if ready:
        wait_for_snapshot(learner, 8)
    saved = learner.close(checkpoint=tmp_path / "saved")
    assert not learner._thread.is_alive()
    restored, _ = load_checkpoint(saved)
    assert restored.optimization_step == (8 if ready else 0)
    with pytest.raises(RuntimeError, match="closed"):
        learner.start()


def test_close_finishes_current_cycle_without_starting_another(tmp_path, monkeypatch):
    learner = RLTOnlineLearner(ready_replay(), RLTOnlineConfig(batch_size=2))
    entered, release = threading.Event(), threading.Event()
    original = learner.algorithm.update

    def update(*args, **kwargs):
        if learner.algorithm.optimization_step == 0:
            entered.set()
            assert release.wait(timeout=10)
        return original(*args, **kwargs)

    monkeypatch.setattr(learner.algorithm, "update", update)
    learner.start()
    try:
        assert entered.wait(timeout=10)
        with ThreadPoolExecutor(max_workers=1) as pool:
            closing = pool.submit(learner.close, checkpoint=tmp_path / "saved")
            try:
                with learner._condition:
                    assert learner._condition.wait_for(lambda: learner._stopping, timeout=10)
            finally:
                release.set()
            saved = closing.result(timeout=10)
        restored, _ = load_checkpoint(saved)
        assert restored.optimization_step == 8 and learner.completed_cycles == 1
        assert not learner._thread.is_alive()
    finally:
        release.set()
        learner.close()


def test_continuous_training_rechecks_readiness_after_ring_eviction(monkeypatch):
    cfg = config()
    replay = FixedWindowReplayBuffer(cfg, capacity=2)
    replay.add(episode(cfg, 0))
    replay.add(episode(cfg, 1))
    learner = RLTOnlineLearner(replay, RLTOnlineConfig(batch_size=2, max_cycles=2), require_rollout_ack=True)
    learner.start()
    try:
        wait_for_snapshot(learner, 8)
        replay.add(replace(transition(cfg), episode_id=2, start_step=0))
        started = threading.Event()
        original = learner.algorithm.update

        def update(*args, **kwargs):
            started.set()
            return original(*args, **kwargs)

        monkeypatch.setattr(learner.algorithm, "update", update)
        learner.notify_replay()
        learner.acknowledge_snapshot(8)
        assert not started.wait(timeout=0.05)
        replay.add(episode(cfg, 3))
        replay.add(episode(cfg, 4))
        learner.notify_replay()
        wait_for_snapshot(learner, 16)
        assert learner.completed_cycles == 2
    finally:
        learner.close()


def test_legacy_online_checkpoint_adopts_continuous_schedule(tmp_path):
    original = RLTOnlineLearner(ready_replay(), RLTOnlineConfig(batch_size=2))
    original.train_cycle()
    saved = original.close(checkpoint=tmp_path / "saved")
    manifest_path = saved / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("online_state")
    for key in ("schedule", "max_cycles", "weight_sync_interval"):
        manifest["online_config"].pop(key)
    manifest_path.write_text(json.dumps(manifest))
    resumed = RLTOnlineLearner(
        ready_replay(), RLTOnlineConfig(resume_checkpoint=str(saved)), require_rollout_ack=True
    )
    try:
        assert resumed.config.schedule == "rlinf_async" and resumed.completed_cycles == 1
        resumed.start()
        resumed.acknowledge_snapshot(8)
        wait_for_snapshot(resumed, 16)
        assert resumed.completed_cycles == 2
    finally:
        resumed.close()


def test_cycle_keeps_its_training_data_when_live_ring_evicts_mid_update(monkeypatch):
    cfg = config()
    replay = FixedWindowReplayBuffer(cfg, capacity=2)
    replay.add(episode(cfg, 0))
    replay.add(episode(cfg, 1))
    learner = RLTOnlineLearner(replay, RLTOnlineConfig(batch_size=2))
    original = learner.algorithm.update

    def update(iterator, **kwargs):
        batch = next(iterator)
        assert set(batch["complementary_info"]["episode_id"].tolist()) <= {0, 1}
        if learner.algorithm.optimization_step == 0:
            # New, unfinished episodes displace every eligible live trajectory.
            for number in (2, 3):
                replay.add(replace(transition(cfg), episode_id=number, start_step=0))
        return original(iter([batch]), **kwargs)

    monkeypatch.setattr(learner.algorithm, "update", update)
    try:
        assert len(learner.train_cycle()) == 8
        assert learner.snapshot()["version"] == 8
        assert replay.completed_episode_ids == () and learner.train_cycle() == []
    finally:
        learner.close()


def test_resume_can_change_schedule_and_extend_total_cycle_budget(tmp_path):
    original = RLTOnlineLearner(
        ready_replay(), RLTOnlineConfig(batch_size=2, schedule="episode", max_cycles=1)
    )
    original.train_cycle()
    saved = original.close(checkpoint=tmp_path / "saved")
    resumed = RLTOnlineLearner(
        ready_replay(),
        RLTOnlineConfig(
            resume_checkpoint=str(saved), schedule="rlinf_async", max_cycles=2, weight_sync_interval=2
        ),
    )
    try:
        resumed.start()
        resumed._thread.join(timeout=10)
        assert not resumed._thread.is_alive()
        assert resumed.completed_cycles == 2 and resumed.snapshot()["version"] == 16
        assert resumed.config.batch_size == 2
    finally:
        resumed.close()


@pytest.mark.parametrize(
    "kwargs",
    [{"schedule": "continuous"}, {"max_cycles": 0}, {"max_cycles": True}, {"weight_sync_interval": 0}],
)
def test_reject_invalid_online_schedule(kwargs):
    with pytest.raises(ValueError):
        RLTOnlineConfig(**kwargs)
