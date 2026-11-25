"""Local RLinf real-world training cycles and boundary-only actor publication.

The replay owns completed trajectories; learning owns a separate FP32 actor.
No robot connections or motor commands are made by this module.
"""

from __future__ import annotations

import copy
import json
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from lerobot.policies.rlt_actor import RLTActorPolicy
from lerobot.rl.algorithms.rlt_ac import RLTACAlgorithm, RLTACConfig

from .checkpoint import load_checkpoint, save_checkpoint
from .replay import replay_spec


@dataclass
class RLTOnlineConfig:
    enabled: bool = False
    learner_device: str = "cpu"
    batch_size: int = 256
    update_epochs: int = 8
    # None preserves saved scheduling on resume; new runs resolve to the
    # real-world RLinf defaults: rlinf_async, one sync per cycle, 8000 cycles.
    schedule: str | None = None
    weight_sync_interval: int | None = None
    max_cycles: int | None = None
    min_episodes: int = 2
    train_actor_episodes: int = 2
    sample_window_episodes: int = 200
    seed: int = 1234
    checkpoint_dir: str = "outputs/rlt_online"
    resume_checkpoint: str | None = None

    def __post_init__(self):
        for key in (
            "batch_size",
            "update_epochs",
            "min_episodes",
            "train_actor_episodes",
            "sample_window_episodes",
        ):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"RLT online {key} must be a positive integer")
        for key in ("weight_sync_interval", "max_cycles"):
            value = getattr(self, key)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"RLT online {key} must be a positive integer")
        if self.schedule is not None and self.schedule not in {"rlinf_async", "episode"}:
            raise ValueError("RLT online schedule must be 'rlinf_async' or 'episode'")
        if self.min_episodes > self.sample_window_episodes:
            raise ValueError("Online replay window must cover the warmup episodes")
        if type(self.seed) is not int or self.seed < 0 or not self.checkpoint_dir:
            raise ValueError("RLT online requires a nonnegative seed and checkpoint directory")


class RLTOnlineLearner:
    """One learner owner; rollout reads immutable snapshots through a mailbox.

    `train_cycle` is also usable synchronously between FixedWindowRollout
    windows. The default background loop repeats update_epoch cycles whenever
    replay is ready, without requiring another episode. An attached rollout
    owner acknowledges each published snapshot before the next cycle starts,
    matching RLinf's default blocking weight sync. Episode quotas are opt-in.
    """

    def __init__(
        self,
        replay,
        config: RLTOnlineConfig,
        *,
        actor=None,
        require_rollout_ack: bool = False,
        on_snapshot: Callable[[], None] | None = None,
    ):
        self.config = copy.deepcopy(config)
        saved_state = None
        if config.resume_checkpoint:
            # Loading constructs CPU modules before copying their saved weights.
            # Keep that initialization and checkpoint RNG out of the rollout RNG.
            with torch.random.fork_rng(devices=[]):
                self.algorithm, self.replay = load_checkpoint(
                    config.resume_checkpoint,
                    device=config.learner_device,
                    restore_rng=False,
                    learner_seed=config.seed,
                )
            if replay_spec(self.replay.config) != replay_spec(replay.config):
                raise ValueError("Online checkpoint and rollout feature/window contracts differ")
            if actor is not None:
                raise ValueError("Online resume restores its actor; do not also supply actor_checkpoint")
            manifest = json.loads((Path(config.resume_checkpoint) / "manifest.json").read_text())
            saved = manifest.get("online_config")
            saved_state = manifest.get("online_state")
            if saved is not None:
                schedule_overrides = {
                    key: getattr(config, key)
                    for key in ("schedule", "weight_sync_interval", "max_cycles")
                    if getattr(config, key) is not None
                }
                self.config = replace(
                    RLTOnlineConfig(**saved),
                    enabled=config.enabled,
                    learner_device=config.learner_device,
                    resume_checkpoint=config.resume_checkpoint,
                    checkpoint_dir=config.checkpoint_dir,
                    **schedule_overrides,
                )
        else:
            actor_cfg = copy.deepcopy(actor.config if actor is not None else replay.config)
            actor_cfg.device = config.learner_device
            # Initialization occurs before the background worker starts. Avoid
            # changing the rollout's RNG just by enabling the learner.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(config.seed)
                policy = RLTActorPolicy(actor_cfg)
                if actor is not None:
                    policy.load_state_dict(actor.state_dict(), strict=True)
                self.algorithm = RLTACAlgorithm(policy, RLTACConfig(policy_config=actor_cfg))
            self.replay = replay
            # Background learner randomness must not race with VLA/rollout
            # sampling in the other thread (RLinf uses separate workers).
            self.algorithm.generator = torch.Generator(device=self.algorithm.device).manual_seed(config.seed)
        self.config = replace(
            self.config,
            schedule=self.config.schedule or "rlinf_async",
            weight_sync_interval=self.config.weight_sync_interval or 1,
            max_cycles=self.config.max_cycles or 8000,
        )
        self.algorithm.make_optimizers_and_scheduler()
        actor_available = actor is not None
        if config.resume_checkpoint:
            # Legacy/offline checkpoints have no availability flag. Critic-only
            # updates are not evidence that the actor is ready to control rollout.
            actor_available = any(
                state.get("step", 0) > 0 for state in self.algorithm.get_optimizers()["actor"].state.values()
            )
            if saved_state is not None:
                actor_available = saved_state.get("actor_available", actor_available)
            if type(actor_available) is not bool:
                raise ValueError("Invalid saved RLT actor availability")
        self.completed_cycles = (
            self.algorithm.optimization_step // self.config.update_epochs
            if saved_state is None
            else saved_state["completed_cycles"]
        )
        if type(self.completed_cycles) is not int or self.completed_cycles < 0:
            raise ValueError("Invalid saved RLT online cycle count")
        self._condition = threading.Condition()
        self._pending = 0
        self._stopping = False
        self._failure = None
        self._actor_available = actor_available
        self._snapshot = self.algorithm.get_weights() if actor_available else None
        self._require_rollout_ack = require_rollout_ack
        self._applied_version = -1
        self._on_snapshot = on_snapshot
        self._seen_episodes = set(self.replay.completed_episode_ids)
        self._thread = None
        self.last_metrics = []

    def train_cycle(self):
        if self._thread is not None and threading.current_thread() is not self._thread:
            raise RuntimeError("Only the background learner owner may run training after start")
        if self._stopping and self._thread is None:
            raise RuntimeError("RLT learner is closed")
        if self.completed_cycles >= self.config.max_cycles:
            return []
        cycle_replay = self.replay.training_snapshot()
        count = len(cycle_replay.completed_episode_ids)
        if count < self.config.min_episodes:
            return []
        metrics = []
        for _ in range(self.config.update_epochs):
            data = cycle_replay.sample(
                self.config.batch_size, recent_complete_episodes=self.config.sample_window_episodes
            )
            stats = self.algorithm.update(
                iter([data]),
                train_actor=count >= max(self.config.min_episodes, self.config.train_actor_episodes),
            )
            metrics.append(stats.to_log_dict())
        self._actor_available |= any("actor_loss" in row for row in metrics)
        completed_cycles = self.completed_cycles + 1
        publish = self._actor_available and completed_cycles % self.config.weight_sync_interval == 0
        snapshot = self.algorithm.get_weights() if publish else None
        with self._condition:
            self.completed_cycles = completed_cycles
            if snapshot is not None:
                self._snapshot = snapshot
            self.last_metrics = metrics
            self._condition.notify_all()
        if snapshot is not None and self._on_snapshot is not None:
            self._on_snapshot()
        return metrics

    def snapshot(self, *, after_version: int = -1):
        with self._condition:
            if self._failure is not None:
                raise RuntimeError("RLT online learner failed") from self._failure
            if self._snapshot is None or self._snapshot["version"] <= after_version:
                return None
            return copy.deepcopy(self._snapshot)

    def start(self):
        with self._condition:
            if self._stopping:
                raise RuntimeError("RLT learner is closed")
            if self._thread is not None:
                raise RuntimeError("RLT learner is already started")
            self._thread = threading.Thread(target=self._run, name="RLTOnlineLearner", daemon=True)
            self._thread.start()

    def acknowledge_snapshot(self, version: int):
        """Called by the rollout owner only after the snapshot has been installed."""
        with self._condition:
            if (
                type(version) is not int
                or version < 0
                or self._snapshot is None
                or version > self._snapshot["version"]
            ):
                raise ValueError("Cannot acknowledge an unpublished RLT snapshot")
            self._applied_version = max(self._applied_version, version)
            self._condition.notify_all()

    def notify_replay(self):
        """Wake readiness checks; only the optional episode mode adds update quotas."""
        episodes = set(self.replay.completed_episode_ids)
        with self._condition:
            if self._stopping:
                raise RuntimeError("RLT learner is stopping")
            if self._failure is not None:
                raise RuntimeError("RLT online learner failed") from self._failure
            new = episodes - self._seen_episodes
            if self.config.schedule == "episode" and len(episodes) >= self.config.min_episodes:
                self._pending += len(new)
            self._seen_episodes.update(new)
            self._condition.notify_all()

    def notify_episode(self):
        """Compatibility alias for callers that notify only at episode boundaries."""
        self.notify_replay()

    def _ready(self):
        if self.config.schedule == "episode" and not self._pending:
            return False
        return len(self.replay.completed_episode_ids) >= self.config.min_episodes

    def _snapshot_applied(self):
        return (
            not self._require_rollout_ack
            or self._snapshot is None
            or self._applied_version >= self._snapshot["version"]
        )

    def _run(self):
        try:
            while True:
                with self._condition:
                    # Initial/resumed weights and each scheduled sync must land
                    # before training continues. Closing also releases this wait.
                    self._condition.wait_for(lambda: self._stopping or self._snapshot_applied())
                    if self._stopping or self.completed_cycles >= self.config.max_cycles:
                        return
                    ready = self._condition.wait_for(lambda: self._stopping or self._ready(), timeout=1.0)
                    if self._stopping:
                        return
                    if not ready:
                        continue
                    if self.config.schedule == "episode":
                        self._pending -= 1
                self.train_cycle()
        except Exception as exc:
            with self._condition:
                self._failure = exc
                self._condition.notify_all()
            if self._on_snapshot is not None:
                self._on_snapshot()

    def close(self, *, checkpoint: str | Path | None = None):
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=30)
            if self._thread.is_alive():
                raise RuntimeError("RLT learner did not stop; checkpoint not written")
        if self._failure is not None:
            raise RuntimeError("RLT online learner failed; checkpoint not written") from self._failure
        if checkpoint is not None:
            return save_checkpoint(
                checkpoint,
                self.algorithm,
                self.replay,
                online_config=asdict(self.config),
                online_state={
                    "completed_cycles": self.completed_cycles,
                    "actor_available": self._actor_available,
                },
            )
