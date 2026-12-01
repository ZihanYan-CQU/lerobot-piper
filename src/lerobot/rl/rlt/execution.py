"""Fixed-window execution with a single asynchronous planner and task-owned rewards."""

import importlib
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from .deployment_config import validate_window
from .rollout import ExecutedStep, RewardSignal
from .types import RLTReceipt, RLTRequest, RLTStepReceipt


class ManualReward:
    """Sparse task feedback entered through /success, /failure or /truncate."""

    def __init__(self):
        self.lock = threading.Lock()
        self.signal = None

    def reset(self):
        with self.lock:
            self.signal = None

    def mark(self, outcome):
        with self.lock:
            self.signal = RewardSignal(
                1.0 if outcome == "success" else 0.0,
                terminated=outcome in {"success", "failure"},
                truncated=outcome == "truncate",
            )

    def __call__(self, observation, action):
        del observation, action
        with self.lock:
            return self.signal if self.signal is not None else RewardSignal(0.0)


def load_reward_provider(name):
    """Resolve before robot construction/connection so missing callbacks cannot actuate hardware."""
    if name == "manual":
        return ManualReward()
    if not isinstance(name, str) or ":" not in name:
        raise ValueError("RLT reward_provider must be 'manual' or 'module:function'")
    module, symbol = name.rsplit(":", 1)
    provider = getattr(importlib.import_module(module), symbol)
    if not callable(provider):
        raise TypeError("RLT reward provider is not callable")
    return provider


class RLTOverlapExecutor:
    """Transport-independent scheduler; one receipt row per model action, not motor tick."""

    request_type = RLTRequest
    receipt_type = RLTReceipt
    step_type = RLTStepReceipt

    def __init__(
        self,
        exchange,
        *,
        session,
        window=10,
        prefix=3,
        fps=30,
        margin=0.005,
        timeout=30,
        max_observation_age_s=0.2,
    ):
        validate_window(window, prefix)
        if not math.isfinite(fps) or fps <= 0 or not 0 <= margin < prefix / fps:
            raise ValueError("RLT prefix duration must exceed its positive timing margin")
        if not math.isfinite(max_observation_age_s) or max_observation_age_s <= 0:
            raise ValueError("RLT max_observation_age_s must be finite and positive")
        self.exchange, self.session = exchange, session
        self.window, self.prefix, self.fps = window, prefix, fps
        self.margin, self.timeout = margin, timeout
        self.max_observation_age_s = max_observation_age_s
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="RLTPlanner")
        self.spec = None

    def _exchange(self, request):
        plan = self.exchange(request)
        return plan, time.monotonic()

    def _check_prefix_arrival(self, arrived, submitted_at):
        if arrived > submitted_at + self.prefix / self.fps - self.margin:
            raise TimeoutError("RLT result arrived outside the committed prefix timing budget")

    def run(self, initial_observation, step, *, generation, cancelled=None, observation_started_at=None):
        """Execute until a real boundary/cancellation; never extend a late plan's prefix."""
        cancelled = cancelled if cancelled is not None else threading.Event()
        request = self.request_type(self.session, generation, 0, 0, initial_observation)
        submitted_at = time.monotonic()
        source_at = submitted_at if observation_started_at is None else observation_started_at
        if not math.isfinite(source_at) or source_at > submitted_at:
            raise ValueError("RLT source observation must have a finite, nonfuture monotonic timestamp")
        cold_deadline = source_at + self.max_observation_age_s
        if submitted_at >= cold_deadline:
            raise TimeoutError("RLT cold observation expired before inference")
        future = self.pool.submit(self._exchange, request)
        pending = None
        while True:
            if cancelled.is_set():
                raise InterruptedError("RLT execution generation cancelled")
            started = time.monotonic()
            receipts = []
            # The previous plan's reference tail is the only legal in-flight prefix.
            if pending is not None:
                for action in pending:
                    if cancelled.is_set():
                        raise InterruptedError("RLT execution generation cancelled")
                    if future.done():
                        # Completed failures and late responses invalidate unsent commands too.
                        _, arrived = future.result()
                        self._check_prefix_arrival(arrived, submitted_at)
                    result = step(action.clone())
                    receipts.append(self._step_receipt(result, action.shape))
                    last_observation = result.observation
                    if result.terminated or result.truncated:
                        break
                ended = receipts[-1].terminated or receipts[-1].truncated
                if not ended and not future.done():
                    raise TimeoutError("RLT inference exceeded the committed RTC prefix; window aborted")
            # Cold/final waits are motion-free; cancellation must remain responsive.
            deadline = started + self.timeout
            if pending is None:
                deadline = min(deadline, cold_deadline)
            while not future.done():
                if cancelled.wait(0.01):
                    raise InterruptedError("RLT execution generation cancelled")
                if time.monotonic() >= deadline:
                    raise TimeoutError("RLT cold observation expired or inference timed out")
            plan, arrived = future.result()
            if cancelled.is_set():
                raise InterruptedError("RLT execution generation cancelled")
            if pending is None and time.monotonic() >= cold_deadline:
                raise TimeoutError("RLT cold observation expired during inference")
            if pending is not None and not (receipts[-1].terminated or receipts[-1].truncated):
                self._check_prefix_arrival(arrived, submitted_at)
            for action in plan.actions[len(receipts) : self.window]:
                if receipts and (receipts[-1].terminated or receipts[-1].truncated):
                    break
                if cancelled.is_set():
                    raise InterruptedError("RLT execution generation cancelled")
                result = step(action.clone())
                receipts.append(self._step_receipt(result, action.shape))
                last_observation = result.observation
            if cancelled.is_set():
                raise InterruptedError("RLT execution generation cancelled")
            n = len(receipts)
            ended = receipts[-1].terminated or receipts[-1].truncated
            receipt = self.receipt_type(plan.window, plan.start_step, plan.policy_version, tuple(receipts))
            pending = plan.actions[n : n + self.prefix].clone()
            request = self.request_type(
                self.session,
                generation,
                plan.window + 1,
                plan.start_step + n,
                last_observation,
                pending,
                receipt,
                final=ended,
            )
            submitted_at = time.monotonic()
            future = self.pool.submit(self._exchange, request)
            if ended:
                while not future.done():
                    if cancelled.wait(0.01):
                        raise InterruptedError("RLT final receipt cancelled")
                    if time.monotonic() - submitted_at >= self.timeout:
                        raise TimeoutError("RLT final receipt timed out")
                response, _ = future.result()
                return response

    @classmethod
    def _step_receipt(cls, result, expected_shape):
        if not isinstance(result, ExecutedStep):
            raise TypeError("RLT policy step must return ExecutedStep")
        if (
            not isinstance(result.executed_action, torch.Tensor)
            or result.executed_action.shape != expected_shape
            or not torch.isfinite(result.executed_action).all()
            or not math.isfinite(result.reward)
            or any(
                type(getattr(result, key)) is not bool for key in ("terminated", "truncated", "intervention")
            )
        ):
            raise ValueError("Invalid RLT actual command, reward or outcome")
        return cls.step_type(
            result.executed_action.detach().float().cpu().clone(),
            float(result.reward),
            result.terminated,
            result.truncated,
            result.intervention,
        )

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
