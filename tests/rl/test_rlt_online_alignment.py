"""Compare update/sync traces with the pinned RLinf async runner and worker."""

import ast
import asyncio
import hashlib
import json
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from lerobot.policies.rlt_actor import RLTActorPolicy
from lerobot.rl.rlt.online import RLTOnlineConfig, RLTOnlineLearner
from tests.rl.test_rlt_online import ready_replay
from tests.rl.test_rlt_replay import config

SOURCES = Path(__file__).parents[1] / "fixtures" / "rlt_rlinf"


class Config(dict):
    __getattr__ = dict.__getitem__


def noop(*args, **kwargs):
    return None


class Handle:
    def __init__(self, result=None):
        self.result = result

    def wait(self):
        return self.result

    def consume_durations(self, **kwargs):
        return {}, []


class Timer:
    def __call__(self, label):
        return nullcontext()

    def consume_durations(self):
        return {}


def upstream_method(file, class_name, method_name, namespace):
    metadata = json.loads((SOURCES / "manifest.json").read_text())["files"][file]
    source = (SOURCES / file).read_bytes()
    assert hashlib.sha256(source).hexdigest() == metadata["sha256"]
    tree = ast.parse(source)
    klass = next(node for node in tree.body if getattr(node, "name", "") == class_name)
    method = next(node for node in klass.body if getattr(node, "name", "") == method_name)
    selected = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            method,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(selected), file, "exec"), namespace)  # nosec B102
    return namespace[method_name]


def upstream_trace(schedule):
    trace = []
    namespace = {
        "asyncio": asyncio,
        "time": time,
        "Worker": SimpleNamespace(
            timer=lambda label: lambda method: method,
            torch_platform=SimpleNamespace(synchronize=noop, empty_cache=noop),
        ),
        "torch": SimpleNamespace(distributed=SimpleNamespace(barrier=noop)),
        "append_to_dict": lambda target, values: [
            target.setdefault(key, []).append(value) for key, value in values.items()
        ],
        "check_progress": lambda *args, **kwargs: (False, False, False),
    }
    training = upstream_method(
        "async_sac_worker.py.txt", "AsyncEmbodiedSACFSDPPolicy", "run_training", namespace
    )
    run = upstream_method("async_runner.py.txt", "AsyncEmbodiedRunner", "run", namespace)
    cfg = Config(
        algorithm=Config(
            update_epoch=schedule.update_epochs,
            replay_buffer=Config(min_buffer_size=schedule.min_episodes),
        ),
        actor=Config(global_batch_size=schedule.batch_size, micro_batch_size=schedule.batch_size),
        runner=Config(val_check_interval=-1, save_interval=-1),
    )

    async def ready(minimum):
        # Two trajectories already exist. No new trajectory arrives during this run.
        assert minimum == 2

    worker = SimpleNamespace(
        cfg=cfg,
        _world_size=1,
        _wait_for_replay_buffer_ready=ready,
        model=SimpleNamespace(train=noop),
        update_step=0,
        process_train_metrics=lambda metrics: {"loss": 0.0},
    )

    def update():
        trace.append(("update", worker.update_step))
        return {"loss": 0.0}

    worker.update_one_epoch = update
    actor = SimpleNamespace(
        run_training=lambda: Handle([asyncio.run(training(worker))]),
        recv_rollout_trajectories=lambda **kwargs: Handle(),
        stop=lambda: Handle(),
        worker_group_name="actor",
    )
    env = SimpleNamespace(
        set_global_step=lambda step: Handle(),
        interact=lambda **kwargs: Handle(),
        stop=lambda: Handle(),
        worker_group_name="env",
    )
    rollout = SimpleNamespace(
        generate=lambda **kwargs: Handle(), stop=lambda: Handle(), worker_group_name="rollout"
    )

    def sync(no_wait=False):
        assert no_wait is False  # RLinf's selected config uses blocking synchronization.
        trace.append(("sync", worker.update_step))

    runner = SimpleNamespace(
        cfg=cfg,
        actor=actor,
        env=env,
        rollout=rollout,
        reward=None,
        global_step=0,
        max_steps=schedule.max_cycles,
        weight_sync_interval=schedule.weight_sync_interval,
        sync_weight_no_wait=False,
        update_rollout_weights=sync,
        env_channel=None,
        rollout_channel=None,
        reward_channel=None,
        env_metric_channel=None,
        rollout_metric_channel=None,
        actor_channel=None,
        _should_profile_step=lambda step: False,
        timer=Timer(),
        _aggregate_numeric_metrics=lambda results: results[0],
        get_env_metrics=lambda: ({}, [], []),
        get_rollout_metrics=lambda: ({}, []),
        metric_logger=SimpleNamespace(log=noop),
        _log_ranked_metrics=noop,
        print_metrics_table_async=noop,
        drain_pending_rollout_weight_sync=noop,
    )
    run(runner)
    assert runner.global_step == schedule.max_cycles
    return trace


@pytest.mark.parametrize("update_epochs,weight_sync_interval", [(8, 1), (3, 2)])
def test_continuous_update_and_blocking_sync_trace_matches_rlinf(
    monkeypatch, update_epochs, weight_sync_interval
):
    schedule = RLTOnlineConfig(
        batch_size=2, update_epochs=update_epochs, weight_sync_interval=weight_sync_interval, max_cycles=5
    )
    expected = upstream_trace(schedule)
    actual = []

    def sync():
        snapshot = learner.snapshot()
        actual.append(("sync", snapshot["version"]))
        learner.acknowledge_snapshot(snapshot["version"])

    cfg = config()
    learner = RLTOnlineLearner(
        ready_replay(cfg), schedule, actor=RLTActorPolicy(cfg), require_rollout_ack=True, on_snapshot=sync
    )
    original = learner.algorithm.update

    def update(*args, **kwargs):
        actual.append(("update", learner.algorithm.optimization_step))
        return original(*args, **kwargs)

    monkeypatch.setattr(learner.algorithm, "update", update)
    try:
        sync()  # Initial weights are installed before starting rollout/learning.
        learner.start()
        learner._thread.join(timeout=10)
        assert not learner._thread.is_alive()
        assert actual == expected
    finally:
        learner.close()
