"""Run RLT windows locally while the planner computes behind a committed prefix."""

import logging
import math
import time
from dataclasses import replace
from threading import Event, Lock
from uuid import uuid4

import torch

from lerobot.configs import FeatureType, NormalizationMode
from lerobot.processor import NormalizerProcessorStep
from lerobot.rl.rlt.execution import ManualReward, RLTOverlapExecutor, load_reward_provider
from lerobot.rl.rlt.rollout import ExecutedStep, RewardSignal
from lerobot.rl.rlt.session import RLTRolloutSession
from lerobot.rl.rlt.types import RLTRequest
from lerobot.utils.action_interpolator import ActionInterpolator

from ..control.robot_io import RobotIO
from ..inference.observation import ObservationPreparer
from .deployment import LocalRobotSession, State

logger = logging.getLogger(__name__)


class LocalRLT(LocalRobotSession):
    """Execute local fixed windows and record the applied commands, rewards and terminal observation."""

    def __init__(self, config, robot, *, session_factory=RLTRolloutSession, reward=None):
        """Prepare one planner worker and resolve task rewards before hardware connection."""
        self.reward = reward if reward is not None else load_reward_provider(config.rlt.reward_provider)
        self._dispatch_lock = Lock()
        io = RobotIO(robot, config.action_keys, require_applied=True, dispatch_lock=self._dispatch_lock)
        super().__init__(config, robot, robot_io=io)
        self.session_id = uuid4().hex
        self._session_factory = session_factory
        self.session = None
        self._cancelled = Event()
        self._close_future = None
        self._close_lock = Lock()
        self._executed = 0
        self._executor = RLTOverlapExecutor(
            self._process,
            session=self.session_id,
            window=config.rlt.execution_horizon,
            prefix=config.rlt.prefix_steps,
            fps=config.fps,
            margin=config.rlt.budget_margin_s,
            timeout=config.inference_timeout_s,
            max_observation_age_s=config.observation_max_age_s,
        )

    def _workers(self):
        workers = [("LocalRLTControl", self._run_windows)]
        if self.config.continuous_observation:
            workers.append(("LocalObservation", self._capture_loop))
        return workers

    def _clear_motion_locked(self, seed):
        # Drain an admitted motor write. Sensor reads do not own the dispatch lock.
        with self._dispatch_lock:
            self._cancelled.set()
        self._cancelled = Event()
        self._executed = 0
        if isinstance(self.reward, ManualReward):
            self.reward.reset()

    def _notify_snapshot(self):
        # Applying an update on the inference owner also acknowledges snapshots while idle.
        if not self.stop_event.is_set():
            self._executor.pool.submit(self._apply_snapshot)

    def _apply_snapshot(self):
        try:
            self.session.sync_online_actor()
        except Exception as exc:
            if not self.stop_event.is_set():
                self._fault("RLT online learner", exc)

    def _load(self):
        config = self.config
        if self.stop_event.is_set():
            return
        if torch.device(config.inference.device).type == "cuda":
            torch.cuda.set_device(torch.device(config.inference.device).index or 0)
        self.session = self._session_factory(
            config.rlt,
            checkpoint=config.pretrained_name_or_path,
            action_names=self.io.action_keys,
            device=config.inference.device,
            session=self.session_id,
            compile_model=config.inference.compile_model,
            compile_mode=config.inference.compile_mode,
            on_snapshot=self._notify_snapshot,
        )
        features = self.session.features
        if config.inference.image_mode == "openpi_uint8" and any(
            isinstance(step, NormalizerProcessorStep)
            and step.norm_map.get(FeatureType.VISUAL, NormalizationMode.IDENTITY)
            != NormalizationMode.IDENTITY
            for step in features.preprocessor.steps
        ):
            raise ValueError("openpi_uint8 requires identity visual normalization")
        self._prepare = ObservationPreparer(
            config, features.policy.config, self.io.robot.observation_features
        )
        if self.session.learner is not None:
            self.session.learner.start()
            self.session.sync_online_actor()

    def _process(self, request):
        with self._condition:
            if self.stop_event.is_set() or (not request.dry_run and request.generation != self._generation):
                raise InterruptedError("Local RLT window cancelled")
        session = self.session
        session.sync_online_actor()
        raw = request.observation
        prepared = self._prepare(raw, raw["task"])
        prepared = {self.config.rename_map.get(k, k): v for k, v in prepared.items()}
        result = session.planner.process(
            replace(request, observation=prepared),
            admit=lambda: (
                not self.stop_event.is_set() and (request.dry_run or request.generation == self._generation)
            ),
            commit_guard=self._condition,
        )
        if session.learner is not None and not request.dry_run:
            session.learner.notify_replay()
        return result

    def _fresh(self, generation, cancelled, *, after=0.0):
        deadline = time.monotonic() + self.config.observation_max_age_s
        while not self.stop_event.is_set() and not cancelled.is_set():
            if self.config.continuous_observation:
                with self._condition:
                    self._condition.wait_for(
                        lambda: (
                            cancelled.is_set()
                            or self.stop_event.is_set()
                            or (self._fresh_locked() and self._latest.source_at >= after)
                        ),
                        timeout=max(0, deadline - time.monotonic()),
                    )
                    snapshot = self._latest
                    if (
                        self._fresh_locked()
                        and snapshot.source_at >= after
                        and generation == self._generation
                        and not cancelled.is_set()
                        and not self.stop_event.is_set()
                    ):
                        return {**snapshot.values, "task": self._task}, snapshot.source_at
            else:
                if self._capture_once(generation):
                    with self._condition:
                        snapshot = self._latest
                        if (
                            snapshot is not None
                            and generation == self._generation
                            and snapshot.source_at >= after
                            and self._fresh_locked()
                        ):
                            return {**snapshot.values, "task": self._task}, snapshot.source_at
            if time.monotonic() >= deadline:
                if cancelled.is_set() or self.stop_event.is_set():
                    break
                raise TimeoutError("No fresh RLT observation after the last motor command")
            cancelled.wait(min(0.005, max(0, deadline - time.monotonic())))
        raise InterruptedError("RLT sensor read cancelled")

    def _wait_startup(self, future):
        while not future.done():
            if self.stop_event.wait(0.01):
                raise InterruptedError("RLT startup cancelled")
        return future.result()

    def _calibrate(self, raw):
        """Warm both graphs, then time steady continuation calls on the planner thread."""
        prefix = None
        budget = self.config.rlt.prefix_steps / self.config.fps - self.config.rlt.budget_margin_s
        for index in range(2 + max(1, self.config.inference.warmup_runs)):
            request = RLTRequest(self.session_id, 0, index, 0, raw, committed_prefix=prefix, dry_run=True)
            started = time.monotonic()
            plan = self._process(request)
            elapsed = time.monotonic() - started
            if index >= 2 and elapsed >= budget:
                raise TimeoutError(
                    f"RLT continuation took {elapsed:.3f}s for a prefix budget of {budget:.3f}s"
                )
            start = self.config.rlt.execution_horizon
            prefix = plan.actions[start : start + self.config.rlt.prefix_steps]

    def _run_windows(self):
        try:
            self._wait_startup(self._executor.pool.submit(self._load))
            raw, _ = self._fresh(self._generation, self._cancelled)
            self._wait_startup(self._executor.pool.submit(self._calibrate, raw))
            with self._condition:
                if self.stop_event.is_set():
                    return
                self._state = State.READY
                self._condition.notify_all()
            while not self.stop_event.is_set():
                with self._condition:
                    self._condition.wait_for(lambda: self.stop_event.is_set() or self._state == State.RUNNING)
                    if self.stop_event.is_set():
                        return
                    generation, cancelled = self._generation, self._cancelled
                try:
                    raw, source = self._fresh(generation, cancelled)
                    try:
                        pose = self.io.read_pose(raw)
                    except Exception:
                        if cancelled.is_set() or self.stop_event.is_set():
                            continue
                        raise
                    if cancelled.is_set() or self.stop_event.is_set():
                        continue
                    interpolator = ActionInterpolator(self.config.interpolation_multiplier)
                    interpolator.add(
                        torch.tensor([pose[k] for k in self.io.action_keys], dtype=torch.float32)
                    )
                    interpolator.get()  # Consume the measured seed without sending it.
                    cold_deadline = source + self.config.observation_max_age_s

                    def step(command, generation=generation, cancelled=cancelled, interpolator=interpolator):
                        nonlocal cold_deadline
                        result = self._step(command, interpolator, cold_deadline, generation, cancelled)
                        cold_deadline = math.inf
                        return result

                    self._executor.run(
                        raw, step, generation=generation, cancelled=cancelled, observation_started_at=source
                    )
                except InterruptedError:
                    if cancelled.is_set() or self.stop_event.is_set():
                        continue
                    raise
                with self._condition:
                    if self._generation == generation:
                        self._state = State.READY
                        self._condition.notify_all()
        except Exception as exc:
            if not self.stop_event.is_set():
                self._fault("RLT rollout", exc)

    def _step(self, command, interpolator, cold_deadline, generation, cancelled):
        started = time.monotonic()
        interpolator.add(command.detach().float().cpu())
        ticks = interpolator.multiplier
        for tick in range(1, ticks + 1):
            if cancelled.is_set() or self.stop_event.is_set():
                raise InterruptedError("RLT motor command cancelled")
            deadline = started + self.config.observation_max_age_s
            if tick == 1:
                deadline = min(deadline, cold_deadline)
            applied = self.io.send(interpolator.get().numpy(), deadline=deadline, stop_event=cancelled)
            sent_at = time.monotonic()
            if cancelled.wait(max(0, started + tick / (self.config.fps * ticks) - time.monotonic())):
                raise InterruptedError("RLT policy interval cancelled")
        raw, _ = self._fresh(generation, cancelled, after=sent_at)
        if cancelled.is_set() or self.stop_event.is_set():
            raise InterruptedError("RLT observation invalidated before reward")
        actual = torch.from_numpy(applied.copy())
        signal = self.reward(raw, actual.clone())
        if not isinstance(signal, RewardSignal):
            raise TypeError("RLT reward callback must return RewardSignal")
        with self._condition:
            if cancelled.is_set() or self.stop_event.is_set():
                raise InterruptedError("RLT reward cancelled")
            self._executed += 1
        return ExecutedStep(
            raw, actual, signal.reward, signal.terminated, signal.truncated, signal.intervention
        )

    def mark_outcome(self, outcome):
        """Apply manual feedback at the next completed policy interval."""
        if outcome not in {"success", "failure", "truncate"}:
            raise ValueError("RLT outcome must be success, failure or truncate")
        with self._condition:
            if self._state != State.RUNNING or not isinstance(self.reward, ManualReward):
                raise ValueError("Manual outcomes require a running rollout with the manual reward provider")
            self.reward.mark(outcome)

    def status(self):
        """Report execution progress and the number of committed replay windows."""
        with self._condition:
            return {
                "state": str(self._state),
                "task": self._task,
                "session": self.session_id,
                "generation": self._generation,
                "executed_steps": self._executed,
                "failure": self._failure,
                "replay_windows": len(self.session.replay) if self.session is not None else 0,
            }

    def stop(self):
        """Fence motor output, disconnect hardware, then finalize the learner and its checkpoint."""
        # Cancel a motor write queued behind sensor I/O before taking the command lock.
        self.stop_event.set()
        with self._condition:
            self._cancelled.set()
            self._condition.notify_all()
        super().stop()
        with self._close_lock:
            if self._close_future is None:
                self._close_future = self._executor.pool.submit(self._close_learner)
                self._close_future.add_done_callback(lambda _: self._executor.close())
        # A timeout leaves the single pending checkpoint on the planner queue.
        self._close_future.result(timeout=self.config.startup_timeout_s)

    def _close_learner(self):
        if self.session is not None:
            destination = self.session.close_learner()
            if destination:
                logger.info("Saved local RLT learner checkpoint at %s", destination)
