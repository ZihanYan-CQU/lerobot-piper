# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Correction-only dataset capture shared by remote intervention backends."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from lerobot.utils.constants import ACTION, DEFAULT_FEATURES, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features
from lerobot.utils.robot_utils import precise_sleep

from ..configs.dagger import DaggerDatasetConfig

logger = logging.getLogger(__name__)


class DaggerCorrectionRecorder:
    """Sample correction frames away from the control loop.

    Each ``begin``/``end(save=True)`` window becomes one LeRobot episode.  The
    label is the expert command, while the observation is captured from the
    follower, matching the official corrections-only DAgger strategy.
    """

    def __init__(
        self,
        follower_robot: Any,
        expert_action_reader: Callable[[], dict[str, float]],
        config: DaggerDatasetConfig,
        *,
        observation_lock: threading.Lock | threading.RLock | None = None,
        dataset: Any | None = None,
    ) -> None:
        self.robot = follower_robot
        self.expert_action_reader = expert_action_reader
        self.config = config
        self._observation_lock = observation_lock or threading.Lock()
        self._sample_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._active = threading.Event()
        self._shutdown = threading.Event()
        self._thread: threading.Thread | None = None
        self._task = ""
        self._frames_in_window = 0
        self._saved_episodes = 0
        self._last_error: BaseException | None = None
        self.features: dict[str, dict] = {}
        self.dataset = dataset

        if config.repo_id is not None and self.dataset is None:
            self.dataset = self._create_dataset()
        if self.dataset is not None:
            self.features = dict(self.dataset.meta.features)

    @property
    def enabled(self) -> bool:
        return self.dataset is not None

    @property
    def active(self) -> bool:
        return self._active.is_set()

    @property
    def frames_in_window(self) -> int:
        with self._state_lock:
            return self._frames_in_window

    @property
    def saved_episodes(self) -> int:
        with self._state_lock:
            return self._saved_episodes

    @property
    def last_error(self) -> BaseException | None:
        with self._state_lock:
            return self._last_error

    def _dataset_features(self) -> dict[str, dict]:
        observation_features = hw_to_dataset_features(
            self.robot.observation_features,
            OBS_STR,
            use_video=self.config.use_videos,
        )
        action_features = hw_to_dataset_features(
            self.robot.action_features,
            ACTION,
            use_video=self.config.use_videos,
        )
        return {
            **observation_features,
            **action_features,
            "intervention": {"dtype": "bool", "shape": (1,), "names": None},
        }

    def _create_dataset(self) -> Any:
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except ImportError as exc:  # pragma: no cover - optional dataset stack
            raise RuntimeError("LeRobot dataset dependencies are required for DAgger recording") from exc

        camera_count = len(getattr(self.robot, "cameras", {}))
        writer_threads = self.config.image_writer_threads_per_camera * camera_count
        if self.config.resume:
            from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

            # Reject incompatible capture settings before opening the writer or its workers.
            meta = LeRobotDatasetMetadata(self.config.repo_id, root=self.config.root)
            self._validate_resume(meta)
            return LeRobotDataset.resume(
                self.config.repo_id,
                root=self.config.root,
                image_writer_processes=self.config.image_writer_processes,
                image_writer_threads=writer_threads,
            )

        return LeRobotDataset.create(
            self.config.repo_id,
            self.config.fps,
            root=self.config.root,
            robot_type=getattr(self.robot, "name", None),
            features=self._dataset_features(),
            use_videos=self.config.use_videos,
            image_writer_processes=self.config.image_writer_processes,
            image_writer_threads=writer_threads,
        )

    def _validate_resume(self, meta: Any) -> None:
        """Check the existing time base and feature schema before enabling writes."""
        if meta.fps != self.config.fps:
            raise ValueError(f"Dataset fps {meta.fps} does not match recording fps {self.config.fps}")
        expected = self._dataset_features()
        actual_features = set(meta.features) - set(DEFAULT_FEATURES)
        if actual_features != set(expected):
            missing = sorted(set(expected) - actual_features)
            extra = sorted(actual_features - set(expected))
            raise ValueError(
                f"Resumed DAgger dataset features do not match correction capture: {missing=}, {extra=}"
            )
        for key, feature in expected.items():
            actual = meta.features[key]
            if (
                actual["dtype"] != feature["dtype"]
                or tuple(actual["shape"]) != tuple(feature["shape"])
                or actual.get("names") != feature.get("names")
            ):
                raise ValueError(f"Resumed DAgger dataset feature does not match correction capture: {key}")

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._shutdown.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="DaggerCorrectionRecorder")
        self._thread.start()

    def begin(self, task: str) -> None:
        if not self.enabled:
            return
        with self._sample_lock, self._state_lock:
            if self.dataset.has_pending_frames():
                self.dataset.clear_episode_buffer()
            self._task = task
            self._frames_in_window = 0
            self._last_error = None
            self._active.set()

    def end(self, *, save: bool) -> int:
        if not self.enabled:
            return 0
        self.pause_capture()
        return self.finish_window(save=save)

    def pause_capture(self) -> None:
        """Stop sampling and wait until a possibly active sample has completed."""

        if not self.enabled:
            return
        self._active.clear()
        with self._sample_lock:
            pass

    def finish_window(self, *, save: bool) -> int:
        """Persist or discard an already-paused correction window."""

        if not self.enabled:
            return 0
        with self._sample_lock:
            with self._state_lock:
                frames = self._frames_in_window
            if self.dataset.has_pending_frames():
                if save and frames > 0 and self.last_error is None:
                    # Forking a live robot process can invalidate its SDK and
                    # device-reader threads. Encode each camera with ffmpeg
                    # without forking the process that owns the robot.
                    try:
                        self.dataset.save_episode(parallel_encoding=False)
                    except BaseException as exc:
                        self._active.clear()
                        with self._state_lock:
                            self._last_error = exc
                            self._frames_in_window = 0
                        # Do not retry a failed save as a partial episode during
                        # shutdown. The writer retains a marker if commit began.
                        try:
                            self.dataset.clear_episode_buffer()
                        except Exception:
                            logger.exception("Failed to discard DAgger frames after a save error")
                        raise
                    with self._state_lock:
                        self._saved_episodes += 1
                else:
                    self.dataset.clear_episode_buffer()
            with self._state_lock:
                self._frames_in_window = 0
        return frames

    def _run(self) -> None:
        period = 1.0 / self.config.fps
        while not self._shutdown.is_set():
            if not self._active.wait(timeout=0.05):
                continue
            if self._shutdown.is_set():
                break
            # Pace from the actual capture start: never repay a stall by burst-sampling.
            deadline = time.monotonic() + period
            try:
                self._record_one()
            except Exception:
                logger.exception("DAgger correction recording stopped after an error")
            precise_sleep(max(0.0, deadline - time.monotonic()))

    def _record_one(self) -> None:
        with self._sample_lock:
            if not self._active.is_set():
                return
            try:
                self._capture_frame()
            except Exception as exc:
                # Publish the failure before releasing the capture barrier, so
                # save/discard/begin cannot race a delayed error from this window.
                with self._state_lock:
                    self._last_error = exc
                self._active.clear()
                raise

    def _capture_frame(self) -> None:
        """Capture one frame while the caller holds the sample lock."""
        with self._observation_lock:
            observation = self.robot.get_observation()
            # Own camera buffers before another SDK read or the async image writer can reuse them.
            observation = {
                key: value.copy() if isinstance(value, np.ndarray) else value
                for key, value in observation.items()
            }
        expert_action = self.expert_action_reader()
        observation_frame = build_dataset_frame(self.features, observation, prefix=OBS_STR)
        action_frame = build_dataset_frame(self.features, expert_action, prefix=ACTION)
        with self._state_lock:
            task = self._task
        self.dataset.add_frame(
            {
                **observation_frame,
                **action_frame,
                "task": task,
                "intervention": np.array([True], dtype=bool),
            }
        )
        with self._state_lock:
            self._frames_in_window += 1

    def close(self, *, save_partial: bool = False) -> None:
        if not self.enabled:
            return
        try:
            self.end(save=save_partial)
        finally:
            self._shutdown.set()
            self._active.set()
            thread = self._thread
            if thread is not None:
                thread.join(timeout=3.0)
            self._thread = None
            self._active.clear()
            self.dataset.finalize()
        if self.config.push_to_hub and self.last_error is None:
            self.dataset.push_to_hub(private=self.config.private)
