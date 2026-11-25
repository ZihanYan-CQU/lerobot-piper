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

"""DAgger control ownership, operator events and correction collection progress."""

import contextlib
import logging
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from queue import Empty, Full, Queue
from typing import Any

import torch
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from lerobot.light import (
    StatusCue,
    StatusIndicator,
    make_status_indicator,
)
from lerobot.utils.utils import log_say

from ...shared.helpers import get_logger
from ...shared.rtc_remote import RemoteRTCActionChunk, RemoteRTCObservation
from ..configs.dagger import DaggerDatasetConfig, RobotClientDaggerConfig
from ..interventions import HandoverRejectedError, InterventionController, InterventionRobot
from ..recording.corrections import DaggerCorrectionRecorder
from .deployment import RobotClientDeployment, RolloutState

_OPERATOR_SHUTDOWN_EVENT = "__shutdown__"
_ANSI_RESET = "\033[0m"
_ANSI_BOLD_BRIGHT_RED = "\033[1;91m"
_ANSI_BOLD_BRIGHT_GREEN = "\033[1;92m"
_ANSI_BOLD_BRIGHT_YELLOW = "\033[1;93m"
_ANSI_BOLD_BRIGHT_MAGENTA = "\033[1;95m"
_ANSI_BOLD_BRIGHT_CYAN = "\033[1;96m"


class DAggerPhase(StrEnum):
    """Observable remote-DAgger phase."""

    AUTONOMOUS = "autonomous"
    PAUSED = "paused"
    CORRECTING = "correcting"
    FAULT = "fault"


def _terminal_emphasis(text: str, color: str, *, enabled: bool | None = None) -> str:
    """Apply terminal-only bold color without polluting non-interactive output."""

    if enabled is None:
        enabled = sys.stderr.isatty()
    return f"{color}{text}{_ANSI_RESET}" if enabled else text


@dataclass(frozen=True)
class _OperatorEvent:
    name: str
    generation: int
    rollout: RolloutState
    phase: DAggerPhase


class RobotClientDagger(RobotClientDeployment):
    """Remote DAgger client with deployment RTC generation fences."""

    prefix = "robot_client_dagger"
    logger = get_logger(prefix)

    def __init__(
        self,
        config: RobotClientDaggerConfig,
        *,
        dagger_controller: InterventionController | None = None,
        correction_recorder: Any | None = None,
        status_indicator: StatusIndicator | None = None,
    ) -> None:
        if dagger_controller is not None:
            if not callable(getattr(dagger_controller, "send_policy_action", None)):
                raise TypeError("An injected InterventionController must implement send_policy_action")
        elif config.intervention is None:
            raise ValueError(
                f"No intervention configured for robot {config.robot.type!r}. Set --intervention.type "
                "or supply --intervention.teleop.type and --intervention.alignment_tolerance."
            )
        super().__init__(config)
        self.config = config

        # The parent uses a plain Lock.  This subclass adds a phase check around
        # the parent's already-locked dispatch method, so re-entrancy is needed
        # without changing the parent implementation.
        self._robot_command_lock = threading.RLock()
        self._dagger_transition_lock = threading.RLock()
        self._dagger_phase = DAggerPhase.PAUSED
        self._dagger_fault: str | None = None
        self._operator_queue: Queue[_OperatorEvent | str] = Queue(maxsize=8)
        self._operator_busy = threading.Event()
        self._operator_worker_shutdown = threading.Event()
        self.operator_stop_event = threading.Event()
        self._save_in_progress = threading.Event()
        self._operator_worker: threading.Thread | None = None
        self._input_listener: Any | None = None
        self._status_indicator = (
            status_indicator
            if status_indicator is not None
            else make_status_indicator(config.status_indicator, log=self.logger)
        )

        self._follower_robot = self.robot
        try:
            self.intervention_controller: InterventionController = (
                dagger_controller
                if dagger_controller is not None
                else config.intervention.make_controller(self._follower_robot, config)
            )
            self.dagger_controller = self.intervention_controller
            self.robot = InterventionRobot(self._follower_robot, self.intervention_controller)

            dataset_config = DaggerDatasetConfig(
                repo_id=config.dagger_dataset_repo_id,
                root=config.dagger_dataset_root,
                fps=config.dagger_dataset_fps or config.fps,
                use_videos=config.dagger_dataset_video,
                resume=config.dagger_dataset_resume,
                push_to_hub=config.dagger_dataset_push_to_hub,
                private=config.dagger_dataset_private,
                image_writer_processes=config.dagger_dataset_image_writer_processes,
                image_writer_threads_per_camera=config.dagger_dataset_image_writer_threads_per_camera,
            )
            self.correction_recorder = correction_recorder or DaggerCorrectionRecorder(
                self._follower_robot,
                self.intervention_controller.read_expert_action,
                dataset_config,
                observation_lock=self._observation_capture_lock,
            )
        except Exception:
            self.channel.close()
            controller = getattr(self, "intervention_controller", None)
            if controller is not None:
                try:
                    controller.close()
                except Exception:
                    self.logger.exception("Intervention controller cleanup failed after initialization error")
            try:
                self._follower_robot.disconnect()
            except Exception:
                self.logger.exception("Follower cleanup failed after DAgger initialization error")
            raise

        if not self.correction_recorder.enabled:
            self.logger.warning(
                "DAgger takeover is enabled but dataset recording is disabled; set "
                "--dagger_dataset_repo_id to collect corrections"
            )

    @property
    def dagger_phase(self) -> DAggerPhase:
        with self._lifecycle_lock:
            return self._dagger_phase

    @property
    def dagger_fault(self) -> str | None:
        with self._lifecycle_lock:
            return self._dagger_fault

    @property
    def dagger_episode_target(self) -> int | None:
        """Return the per-process target, or ``None`` for unlimited collection."""

        target = self.config.dagger_num_episodes
        return None if target in (None, 0) else target

    @property
    def dagger_collection_complete(self) -> bool:
        target = self.dagger_episode_target
        return target is not None and self.correction_recorder.saved_episodes >= target

    @property
    def dagger_save_in_progress(self) -> bool:
        return self._save_in_progress.is_set()

    def _start_status_indicator(self) -> None:
        try:
            self._status_indicator.start()
        except Exception:
            if self.config.status_indicator.required:
                raise
            self.logger.exception("Could not initialize the status indicator")

    def _show_status(self, cue: StatusCue) -> None:
        try:
            self._status_indicator.show(cue)
        except Exception:
            self.logger.exception("Could not show status cue %s", cue.value)

    def _close_status_indicator(self) -> None:
        try:
            self._status_indicator.close()
        except Exception:
            self.logger.exception("Could not close the status indicator")

    def _announce_environment_reset(self, *, discarded_correction: bool) -> None:
        prefix = "当前未保存 correction 已丢弃；" if discarded_correction else ""
        message = f"DAgger 已复位：{prefix}请手动恢复实验环境，完成后按右方向键开始下一轮自主推理。"
        color = _ANSI_BOLD_BRIGHT_MAGENTA if discarded_correction else _ANSI_BOLD_BRIGHT_YELLOW
        self.logger.warning(
            _terminal_emphasis(
                f"********** [DAgger] {message} **********",
                color,
            )
        )

    def _episode_progress(self) -> str:
        target = self.dagger_episode_target
        target_text = "∞" if target is None else str(target)
        return f"{self.correction_recorder.saved_episodes}/{target_text}"

    def _request_exit_if_target_reached(self) -> bool:
        """Wake the main thread for orderly shutdown once the target is reached."""

        if not self.dagger_collection_complete:
            return False
        with self._lifecycle_changed:
            self._clear_episode_state_locked()
            self._lifecycle_changed.notify_all()
        if not self.operator_stop_event.is_set():
            message = f"DAgger 已完成 episode {self._episode_progress()}，程序正在安全退出。"
            self.logger.info(message)
            self._show_status(StatusCue.EXIT)
            self.operator_stop_event.set()
        return True

    def _set_fault(self, operation: str, exc: BaseException) -> None:
        with self._lifecycle_changed:
            self._dagger_phase = DAggerPhase.FAULT
            self._dagger_fault = f"{operation}: {exc}"
            self._lifecycle_changed.notify_all()
        self._show_status(StatusCue.FAULT)
        self.logger.exception("DAgger entered FAULT during %s", operation, exc_info=exc)

    def _seed_interpolator_locked(self, pose: dict[str, float]) -> None:
        """Use corrected follower pose as the first interpolation origin."""

        origin = torch.tensor(
            [float(pose[key]) for key in self.robot.action_features],
            dtype=torch.float32,
        )
        self.action_interpolator.reset()
        self.action_interpolator.add(origin)
        # Exhaust the synthetic hold endpoint.  The first real policy endpoint
        # will now be interpolated from this pose rather than sent as a jump.
        self.action_interpolator.get()
        self._has_interpolation_origin = True

    # ------------------------------------------------------------------
    # Rollout + DAgger state machine
    # ------------------------------------------------------------------

    def start(self) -> bool:
        try:
            self._start_status_indicator()
        except Exception:
            self.logger.exception("Required status indicator is unavailable")
            self.stop()
            return False
        started = super().start()
        if started:
            self.correction_recorder.start()
            self._show_status(StatusCue.RESET_REQUIRED)
            self._request_exit_if_target_reached()
        return started

    def start_rollout(self, task: str | None = None) -> bool:
        # A start requested during reset must be rejected, never wait behind it
        # and then turn into a start once READY is published.
        if not self._dagger_transition_lock.acquire(blocking=False):
            return False
        try:
            with self._lifecycle_lock:
                if (
                    self._rollout_state is not RolloutState.READY
                    or not self.running
                    or self.operator_stop_event.is_set()
                    or self._dagger_phase is DAggerPhase.FAULT
                ):
                    return False
            if self._request_exit_if_target_reached():
                return False
            try:
                with self._observation_capture_lock, self._robot_command_lock:
                    if self.operator_stop_event.is_set() or not self.running:
                        return False
                    pose = self.intervention_controller.prepare_autonomy()
                if self.operator_stop_event.is_set() or not self.running:
                    return False
                if not super().start_rollout(task):
                    return False
                with self._lifecycle_changed:
                    if self.operator_stop_event.is_set() or not self.running:
                        return False
                    self._seed_interpolator_locked(pose)
                    self._dagger_phase = DAggerPhase.AUTONOMOUS
                    self._dagger_fault = None
                    self._lifecycle_changed.notify_all()
                self._show_status(StatusCue.AUTONOMOUS)
                return True
            except Exception as exc:
                self._set_fault("start rollout", exc)
                return False
        finally:
            self._dagger_transition_lock.release()

    def pause_autonomy(self) -> bool:
        """Invalidate RTC first, then wait out the final computer command."""

        with self._dagger_transition_lock:
            with self._lifecycle_changed:
                if (
                    self._rollout_state is not RolloutState.RUNNING
                    or self._dagger_phase is not DAggerPhase.AUTONOMOUS
                ):
                    return False
                self._dagger_phase = DAggerPhase.PAUSED
                self._advance_generation_locked()
                self._clear_episode_state_locked()
                generation = self._rollout_generation
                self._lifecycle_changed.notify_all()
            try:
                with self._observation_capture_lock, self._robot_command_lock:
                    self.intervention_controller.pause_computer_output()
            except Exception as exc:
                self._set_fault("pause autonomy", exc)
                return False
            self._show_status(StatusCue.PAUSED)
            self.logger.info("Autonomy paused; RTC generation advanced to %d", generation)
            return True

    def start_correction(self) -> bool:
        with self._dagger_transition_lock:
            with self._lifecycle_lock:
                if (
                    self._rollout_state is not RolloutState.RUNNING
                    or self._dagger_phase is not DAggerPhase.PAUSED
                    or self.operator_stop_event.is_set()
                ):
                    return False
                task = self._task
            if self._request_exit_if_target_reached():
                return False
            try:
                with self._observation_capture_lock, self._robot_command_lock:
                    if self.operator_stop_event.is_set() or not self.running:
                        return False
                    self.intervention_controller.enter_correction()
                # Esc can arrive during physical alignment or while begin() waits
                # for a previous sample. Do not publish a new correction afterward.
                cancelled = self.operator_stop_event.is_set() or not self.running
                if not cancelled:
                    self.correction_recorder.begin(task)
                    with self._lifecycle_changed:
                        cancelled = self.operator_stop_event.is_set() or not self.running
                        if not cancelled:
                            self._dagger_phase = DAggerPhase.CORRECTING
                            self._lifecycle_changed.notify_all()
                if cancelled:
                    self.correction_recorder.pause_capture()
                    with self._observation_capture_lock, self._robot_command_lock:
                        self.intervention_controller.abort_to_paused()
                    self.correction_recorder.finish_window(save=False)
                    return False
                self._show_status(StatusCue.CORRECTING)
                self.logger.info("Human correction started (task=%r)", task)
                return True
            except HandoverRejectedError as exc:
                self._show_status(StatusCue.PAUSED)
                self.logger.warning(_terminal_emphasis(exc.operator_message, _ANSI_BOLD_BRIGHT_YELLOW))
                self.logger.warning("Handover rejected: %s", exc)
                return False
            except Exception as exc:
                try:
                    self.correction_recorder.pause_capture()
                    self.correction_recorder.finish_window(save=False)
                except Exception:
                    self.logger.exception("Could not discard a failed correction window")
                try:
                    with self._observation_capture_lock, self._robot_command_lock:
                        self.intervention_controller.abort_to_paused()
                except Exception:
                    self.logger.exception("Could not roll back a failed correction start")
                self._set_fault("start correction", exc)
                return False

    def _finish_correction(self, *, save: bool) -> bool:
        saved_before = 0
        with self._dagger_transition_lock:
            with self._lifecycle_changed:
                if self._dagger_phase is not DAggerPhase.CORRECTING:
                    return False
                # Stop new recorder samples and policy work before handing back control.
                self._dagger_phase = DAggerPhase.PAUSED
                self._lifecycle_changed.notify_all()
            self.correction_recorder.pause_capture()
            self._show_status(StatusCue.PAUSED)
            try:
                with self._observation_capture_lock, self._robot_command_lock:
                    self.intervention_controller.leave_correction()
            except Exception as exc:
                self.correction_recorder.finish_window(save=False)
                self._set_fault("stop correction", exc)
                return False

            saved_before = self.correction_recorder.saved_episodes
            if save:
                self._save_in_progress.set()
                dropped_events = 0
                while True:
                    try:
                        self._operator_queue.get_nowait()
                    except Empty:
                        break
                    dropped_events += 1
                if dropped_events:
                    self.logger.info(
                        "Discarded %d repeated operator event(s) before episode saving",
                        dropped_events,
                    )
                self.logger.info(
                    "Correction capture stopped; saving episode in the background transition stage. "
                    "Esc remains available for safe hardware shutdown."
                )

        # Video encoding can take tens of seconds.  Do not hold the DAgger
        # transition lock here: the main thread must remain able to process an
        # out-of-band Esc and safely disconnect the hardware.
        try:
            frames = self.correction_recorder.finish_window(save=save)
        except Exception as exc:
            operation = "save correction" if save else "discard correction"
            if self.operator_stop_event.is_set():
                self.logger.exception("DAgger %s failed during requested shutdown", operation, exc_info=exc)
            else:
                self._set_fault(operation, exc)
            return False
        finally:
            self._save_in_progress.clear()

        if not save:
            self.logger.info(
                "Discarded current correction (%d frames); episode remains %s",
                frames,
                self._episode_progress(),
            )
            return True

        recording_error = self.correction_recorder.last_error
        if recording_error is not None:
            if self.operator_stop_event.is_set():
                self.logger.error(
                    "DAgger recording failed during requested shutdown: %s",
                    recording_error,
                    exc_info=recording_error,
                )
            else:
                self._set_fault("record correction", recording_error)
            return False

        saved_after = self.correction_recorder.saved_episodes
        if saved_after == saved_before:
            self.logger.warning(
                "Correction ended with %d frames but no episode was saved; episode remains %s",
                frames,
                self._episode_progress(),
            )
            return True

        target_reached = self.dagger_collection_complete
        self.logger.info(
            "Human correction stopped; saved %d frames as episode %s%s",
            frames,
            self._episode_progress(),
            "; target reached, requesting automatic safe shutdown" if target_reached else "",
        )
        return True

    def stop_correction(self) -> bool:
        """Save one correction, then either reset for another rollout or exit."""

        if not self._finish_correction(save=True):
            return False
        if self.operator_stop_event.is_set():
            return True
        if self._request_exit_if_target_reached():
            return True
        return self.reset_rollout()

    def reset_rollout(self) -> bool:
        if not self._dagger_transition_lock.acquire(blocking=False):
            return False
        try:
            with self._lifecycle_changed:
                if self._rollout_state is RolloutState.STOPPED or not self.running:
                    return False
                discarded_correction = self._dagger_phase is DAggerPhase.CORRECTING
            self._show_status(StatusCue.RESET_REQUIRED)
            reset_ok = super().reset_rollout()
            if reset_ok:
                with self._lifecycle_changed:
                    self._dagger_fault = None
                    self._dagger_phase = DAggerPhase.PAUSED
                    self._lifecycle_changed.notify_all()
                self._show_status(StatusCue.RESET_REQUIRED)
                self._announce_environment_reset(discarded_correction=discarded_correction)
            else:
                self._set_fault(
                    "reset robot pose",
                    RuntimeError(self.reset_error or "robot did not reach the configured reset pose"),
                )
            return reset_ok
        finally:
            self._dagger_transition_lock.release()

    def _prepare_reset(self) -> None:
        with self._lifecycle_changed:
            self._dagger_phase = DAggerPhase.PAUSED
            self._lifecycle_changed.notify_all()
        self.correction_recorder.pause_capture()
        try:
            with self._observation_capture_lock, self._robot_command_lock:
                self.intervention_controller.abort_to_paused()
        finally:
            self.correction_recorder.finish_window(save=False)

    def _reset_cancelled(self) -> bool:
        return super()._reset_cancelled() or self.operator_stop_event.is_set()

    def _read_reset_poses_unlocked(self, timeout_s: float) -> dict[str, dict[str, float]]:
        poses = self.intervention_controller.read_reset_feedback(timeout_s)
        expected = self.intervention_controller.reset_feedback_sources
        if poses.keys() != set(expected):
            raise RuntimeError(f"Reset requires fresh feedback from {expected}, received {tuple(poses)}")
        return poses

    def _handle_recording_failure(self, error: Exception) -> None:
        # Do not wait behind a reset/save transition. It already checks recorder
        # errors, and an old error must not poison a later correction window.
        if not self._dagger_transition_lock.acquire(blocking=False):
            return
        try:
            with self._lifecycle_lock:
                if (
                    self._dagger_phase is not DAggerPhase.CORRECTING
                    or self.correction_recorder.last_error is not error
                ):
                    return
            self._set_fault("record correction", error)
            try:
                self.correction_recorder.pause_capture()
                with self._observation_capture_lock, self._robot_command_lock:
                    self.intervention_controller.abort_to_paused()
            except Exception:
                self.logger.exception("Could not complete handover after recorder failure")
            finally:
                try:
                    self.correction_recorder.finish_window(save=False)
                except Exception:
                    self.logger.exception("Could not discard correction after recorder failure")
        finally:
            self._dagger_transition_lock.release()

    # ------------------------------------------------------------------
    # Defense-in-depth phase gates around the deployment RTC client
    # ------------------------------------------------------------------

    def control_loop_action(self, verbose: bool = False) -> dict[str, Any] | None:
        if self.operator_stop_event.is_set() or not self.running:
            return None
        with self._lifecycle_lock:
            phase = self._dagger_phase
        if phase is DAggerPhase.CORRECTING:
            # Serialize a software expert tick with ending/discarding its correction window.
            with self._dagger_transition_lock:
                if self.dagger_phase is not phase or self.operator_stop_event.is_set() or not self.running:
                    return None
                recording_error = self.correction_recorder.last_error
                if recording_error is not None:
                    self._handle_recording_failure(recording_error)
                    return None
                try:
                    with self._robot_command_lock:
                        self.intervention_controller.step_correction()
                except Exception as exc:
                    self._set_fault("expert control", exc)
                    try:
                        self.correction_recorder.pause_capture()
                        self.correction_recorder.finish_window(save=False)
                    except Exception:
                        self.logger.exception("Could not discard correction after expert control failed")
            return None
        try:
            with self._defer_rtc_logs(), self._robot_command_lock, self._lifecycle_lock:
                if (
                    self._dagger_phase is not DAggerPhase.AUTONOMOUS
                    or self.operator_stop_event.is_set()
                    or not self.running
                ):
                    return None
                return super().control_loop_action(verbose=verbose)
        except Exception as exc:
            try:
                with self._observation_capture_lock, self._robot_command_lock:
                    self.intervention_controller.pause_computer_output()
            except Exception:
                self.logger.exception("Could not pause policy output after command failure")
            self._set_fault("dispatch policy command", exc)
            return None

    def _observation_collection_active_locked(self) -> bool:
        return (
            super()._observation_collection_active_locked()
            and self._dagger_phase is DAggerPhase.AUTONOMOUS
            and not self.operator_stop_event.is_set()
        )

    def _request_observation_if_ready(self, task: str | None = None) -> bool:
        with self._defer_rtc_logs(), self._lifecycle_lock:
            if (
                self._dagger_phase is not DAggerPhase.AUTONOMOUS
                or self.operator_stop_event.is_set()
                or not self.running
            ):
                return False
            return super()._request_observation_if_ready(task)

    def send_observation(self, envelope: RemoteRTCObservation) -> bool:
        with self._lifecycle_lock:
            if (
                self._dagger_phase is not DAggerPhase.AUTONOMOUS
                or self.operator_stop_event.is_set()
                or not self.running
            ):
                return False
        # The upload RPC can be slow.  Do not retain the lifecycle lock across
        # it: a concurrent pause advances the generation, and the parent then
        # rejects this upload/result without delaying physical takeover.
        return super().send_observation(envelope)

    def _handle_action_chunk(self, chunk: RemoteRTCActionChunk) -> bool:
        with self._lifecycle_lock:
            if (
                self._dagger_phase is not DAggerPhase.AUTONOMOUS
                or self.operator_stop_event.is_set()
                or not self.running
            ):
                return False
        return super()._handle_action_chunk(chunk)

    # ------------------------------------------------------------------
    # Operator input
    # ------------------------------------------------------------------

    def _operator_input_label(self, event: str) -> str:
        if self.config.dagger_input_device == "keyboard":
            key = {
                "advance": self.config.dagger_advance_key,
                "reset": self.config.dagger_reset_key,
                "stop": self.config.dagger_stop_key,
            }.get(event, event)
            return {
                "right": "右方向键",
                "left": "左方向键",
                "esc": "Esc 键",
            }.get(key, f"{key!r} 键")
        if self.config.dagger_input_device == "pedal":
            code = {
                "advance": self.config.dagger_pedal_advance,
                "reset": self.config.dagger_pedal_reset,
            }.get(event, event)
            return f"脚踏开关 {code}"
        return f"/{event}"

    def _log_operator_event(
        self,
        event: str,
        phase: DAggerPhase,
        rollout: RolloutState,
    ) -> None:
        input_label = self._operator_input_label(event)
        if event == "stop":
            message = f"检测到{input_label} -> 安全退出程序"
            color = "bright_red"
        elif event == "reset":
            if phase is DAggerPhase.CORRECTING:
                action = "丢弃当前 correction 数据并复位"
                color = "bright_magenta"
            elif phase in (DAggerPhase.PAUSED, DAggerPhase.FAULT):
                action = "丢弃当前未保存窗口并复位"
                color = "bright_magenta"
            else:
                action = f"当前 {rollout.value}/{phase.value} 阶段不接受复位"
                color = "bright_yellow"
            message = f"检测到{input_label} -> {action}"
        elif event == "advance":
            if rollout is RolloutState.READY and phase is DAggerPhase.PAUSED:
                action, color = "开始自主推理", "bright_green"
            elif rollout is RolloutState.RUNNING and phase is DAggerPhase.AUTONOMOUS:
                action, color = "暂停自主推理并对齐主从臂", "bright_yellow"
            elif rollout is RolloutState.RUNNING and phase is DAggerPhase.PAUSED:
                action, color = "进入人工接管并开始 correction", "bright_cyan"
            elif rollout is RolloutState.RUNNING and phase is DAggerPhase.CORRECTING:
                action, color = "结束 correction、保存 episode 并复位", "bright_blue"
            elif phase is DAggerPhase.FAULT:
                action, color = "FAULT 状态不可前进，请按左方向键复位", "bright_red"
            else:
                action = f"当前 {rollout.value}/{phase.value} 阶段不接受前进"
                color = "bright_yellow"
            message = f"检测到{input_label} -> {action}"
        else:
            message = f"检测到未知操作员输入 {event!r}"
            color = "bright_yellow"

        log_say(f"********** [DAgger] {message} **********", play_sounds=False, color=color)

    def submit_operator_event(self, event: str) -> bool:
        # Esc is a safety command, not an ordinary queued transition.  It must
        # remain responsive even while video encoding blocks the operator worker
        # or the ordinary transition queue is full.
        if event == "stop":
            if not self.operator_stop_event.is_set():
                # Publish the safety signal before optional UI work.  A slow
                # terminal handler or status-light bus must never delay Esc.
                self.operator_stop_event.set()
                self._log_operator_event(event, self.dagger_phase, self.rollout_state)
                self._show_status(StatusCue.EXIT)
            return True

        with self._lifecycle_lock:
            busy = (
                self._save_in_progress.is_set()
                or self._reset_in_progress.is_set()
                or self._operator_busy.is_set()
            )
            if not busy:
                if not self.running or self.operator_stop_event.is_set():
                    return False
                queued = _OperatorEvent(
                    event, self._rollout_generation, self._rollout_state, self._dagger_phase
                )
                try:
                    self._operator_queue.put_nowait(queued)
                    return True
                except Full:
                    pass
        if busy:
            self.logger.warning("Ignoring operator event %s while a transition is in progress", event)
            log_say(
                "********** [DAgger] 复位／保存／状态切换尚未完成，本次按键已忽略；"
                "完成后请重新按键，Esc 仍可退出 **********",
                play_sounds=False,
                color="bright_yellow",
            )
            return False

        self.logger.warning("Dropping operator event %s: transition queue is full", event)
        return False

    def _handle_operator_event(self, event: str, *, expected: _OperatorEvent | None = None) -> bool:
        if event == "stop":
            return self.submit_operator_event(event)
        with self._lifecycle_lock:
            if (
                self._operator_busy.is_set()
                or self._reset_in_progress.is_set()
                or self._save_in_progress.is_set()
                or not self.running
            ):
                return False
            if expected is not None and (
                expected.generation != self._rollout_generation
                or expected.rollout is not self._rollout_state
                or expected.phase is not self._dagger_phase
            ):
                return False
            self._operator_busy.set()
        try:
            return self._apply_operator_event(event)
        finally:
            self._operator_busy.clear()

    def _apply_operator_event(self, event: str) -> bool:
        """Apply one logical key/pedal event to the phase machine."""

        phase = self.dagger_phase
        rollout = self.rollout_state
        self._log_operator_event(event, phase, rollout)

        if self.operator_stop_event.is_set():
            return False

        if event == "advance":
            if phase is DAggerPhase.FAULT:
                self.logger.warning("DAgger is in FAULT; press Left Arrow to reset")
                return False
            if rollout is RolloutState.READY and phase is DAggerPhase.PAUSED:
                return self.start_rollout()
            if rollout is RolloutState.RUNNING:
                if phase is DAggerPhase.AUTONOMOUS:
                    return self.pause_autonomy()
                if phase is DAggerPhase.PAUSED:
                    return self.start_correction()
                if phase is DAggerPhase.CORRECTING:
                    return self.stop_correction()
            return False

        if event == "reset":
            if phase is DAggerPhase.FAULT:
                return self.reset_rollout()
            if rollout is RolloutState.RUNNING and phase in (
                DAggerPhase.PAUSED,
                DAggerPhase.CORRECTING,
            ):
                return self.reset_rollout()
            return False
        return False

    def _operator_loop(self) -> None:
        while not self._operator_worker_shutdown.is_set() and self.running:
            try:
                event = self._operator_queue.get(timeout=0.1)
            except Empty:
                continue
            if event == _OPERATOR_SHUTDOWN_EVENT:
                return
            assert isinstance(event, _OperatorEvent)
            self._handle_operator_event(event.name, expected=event)

    def start_operator_input(self) -> None:
        if self.config.dagger_input_device == "prompt":
            return
        if self._operator_worker is not None:
            return
        self._operator_worker_shutdown.clear()
        self._operator_worker = threading.Thread(
            target=self._operator_loop,
            daemon=True,
            name="DAggerOperator",
        )
        self._operator_worker.start()

        if self.config.dagger_input_device == "keyboard":
            from lerobot.utils.keyboard_input import create_key_listener

            def on_key(name: str) -> None:
                if name == self.config.dagger_advance_key:
                    self.submit_operator_event("advance")
                elif name == self.config.dagger_reset_key:
                    self.submit_operator_event("reset")
                elif name == self.config.dagger_stop_key:
                    self.submit_operator_event("stop")

            self._input_listener = create_key_listener(
                on_key,
                controls_help=(
                    f"advance={self.config.dagger_advance_key}, "
                    f"abort/reset={self.config.dagger_reset_key}, "
                    f"stop={self.config.dagger_stop_key}"
                ),
            )
        else:
            from lerobot.utils.pedal import start_pedal_listener

            def on_press(code: str) -> None:
                if code == self.config.dagger_pedal_advance:
                    self.submit_operator_event("advance")
                elif code == self.config.dagger_pedal_reset:
                    self.submit_operator_event("reset")

            self._input_listener = start_pedal_listener(
                on_press,
                device_path=self.config.dagger_pedal_device_path,
            )

    def stop_operator_input(self) -> None:
        listener = self._input_listener
        stop_listener = getattr(listener, "stop", None)
        if callable(stop_listener):
            stop_listener()
        self._input_listener = None
        self._operator_worker_shutdown.set()
        with contextlib.suppress(Full):
            self._operator_queue.put_nowait(_OPERATOR_SHUTDOWN_EVENT)
        worker = self._operator_worker
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=1.0)
        self._operator_worker = None

    def stop(self) -> None:
        self.shutdown_event.set()
        self._show_status(StatusCue.EXIT)
        self.stop_operator_input()
        try:
            with self._dagger_transition_lock:
                with self._lifecycle_changed:
                    if self._rollout_state is RolloutState.STOPPED:
                        return
                    self._dagger_phase = DAggerPhase.PAUSED
                    self._lifecycle_changed.notify_all()
                if self._save_in_progress.is_set():
                    self.logger.info(
                        "Esc accepted while an episode is saving; stopping hardware before waiting for dataset finalization"
                    )
                else:
                    self.correction_recorder.pause_capture()
                try:
                    # Disconnect the controller and follower before any potentially slow
                    # video finalization or Hub upload.
                    super().stop()
                finally:
                    try:
                        self.correction_recorder.close(
                            save_partial=self.config.dagger_save_partial_correction_on_stop
                        )
                    except Exception:
                        # Dataset failure must not mask a completed hardware stop
                        # (or replace a hardware-stop exception already in flight).
                        self.logger.exception("DAgger dataset finalization failed during shutdown")
        finally:
            self._show_status(StatusCue.EXIT)
            self._close_status_indicator()


def _render_status(client: RobotClientDagger) -> str:
    with client.latest_action_lock:
        latest = client.latest_action
        queued = client.action_schedule.qsize(latest)
    recorder = client.correction_recorder
    fault = client.dagger_fault
    fault_text = "" if fault is None else f", fault={fault!r}"
    saving_text = ", saving_episode=True" if client.dagger_save_in_progress else ""
    return (
        f"rollout={client.rollout_state.value}, phase={client.dagger_phase.value}, "
        f"generation={client.rollout_generation}, task={client.task!r}, "
        f"executed_action_step={latest}, scheduled={queued}, "
        f"correction_frames={recorder.frames_in_window}, "
        f"episode={client._episode_progress()}{saving_text}{fault_text}"
    )


def _collection_progress_postfix(client: RobotClientDagger, *, color: bool | None = None) -> str:
    if client.dagger_save_in_progress:
        phase_text, phase_color = "episode 保存中", _ANSI_BOLD_BRIGHT_MAGENTA
    else:
        phase_text, phase_color = {
            DAggerPhase.AUTONOMOUS: ("自主推理", _ANSI_BOLD_BRIGHT_GREEN),
            DAggerPhase.PAUSED: ("已暂停", _ANSI_BOLD_BRIGHT_YELLOW),
            DAggerPhase.CORRECTING: ("人工接管", _ANSI_BOLD_BRIGHT_CYAN),
            DAggerPhase.FAULT: ("FAULT", _ANSI_BOLD_BRIGHT_RED),
        }[client.dagger_phase]
    phase_status = _terminal_emphasis(f"阶段={phase_text}", phase_color, enabled=color)
    return (
        f"{phase_status} | 当前 correction={client.correction_recorder.frames_in_window} 帧 | "
        f"episode={client._episode_progress()}"
    )


def _make_collection_progress(client: RobotClientDagger) -> Any:
    target = client.dagger_episode_target
    saved = client.correction_recorder.saved_episodes
    return tqdm(
        total=target,
        initial=saved,
        desc="\033[1;96m◆ DAgger 采集进度 ◆\033[0m",
        unit="episode",
        dynamic_ncols=True,
        colour="#00ff66",
        disable=None,
    )


@contextlib.contextmanager
def _progress_safe_logging() -> Iterator[None]:
    """Redirect console records through tqdm without widening its log level.

    ``tqdm.contrib.logging.logging_redirect_tqdm`` copies the console
    formatter and filters but not the handler level.  LeRobot deliberately
    keeps the root logger at ``NOTSET`` so its DEBUG file handler can retain
    diagnostics; an unlevelled replacement console handler would therefore
    print every DEBUG record.  Preserve the original console threshold while
    leaving the DEBUG file handler untouched.
    """

    root_logger = logging.getLogger()
    original_handlers = tuple(root_logger.handlers)
    original_handler_ids = {id(handler) for handler in original_handlers}
    console_levels = [
        handler.level
        for handler in original_handlers
        if isinstance(handler, logging.StreamHandler)
        and getattr(handler, "stream", None) in (sys.stdout, sys.stderr)
    ]
    console_level = min(console_levels, default=logging.INFO)

    with logging_redirect_tqdm(tqdm_class=tqdm):
        for handler in root_logger.handlers:
            if id(handler) not in original_handler_ids:
                handler.setLevel(console_level)
        yield


def _refresh_collection_progress(progress: Any, client: RobotClientDagger) -> None:
    saved = client.correction_recorder.saved_episodes
    progress.n = min(saved, progress.total) if progress.total is not None else saved
    progress.set_postfix_str(_collection_progress_postfix(client), refresh=False)
    progress.refresh()


def _monitor_collection_progress(
    progress: Any,
    client: RobotClientDagger,
    shutdown: threading.Event,
) -> None:
    while not shutdown.wait(timeout=0.2):
        _refresh_collection_progress(progress, client)


def _interactive_prompt(client: RobotClientDagger) -> None:
    print(
        "Remote RTC DAgger ready. Commands: /start [task], /pause, "
        "/correct, /task <task>, /reset, /status, /help, /stop",
        flush=True,
    )
    while client.running and not client.operator_stop_event.is_set():
        try:
            line = input("dagger> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not client.running:
            break
        if not line:
            continue
        command, _, arguments = line.partition(" ")
        command = command.lower()
        arguments = arguments.strip()

        if command == "/start":
            ok = client.start_rollout(arguments or None)
        elif command == "/pause":
            ok = client.pause_autonomy()
        elif command == "/correct":
            ok = (
                client.stop_correction()
                if client.dagger_phase is DAggerPhase.CORRECTING
                else client.start_correction()
            )
        elif command == "/reset":
            ok = client._handle_operator_event("reset")
        elif command == "/task":
            if not arguments:
                print(f"task={client.task!r}", flush=True)
                continue
            ok = client.set_task(arguments)
        elif command == "/status":
            print(_render_status(client), flush=True)
            continue
        elif command == "/help":
            print(
                "/start [task]  prepare policy control and start a clean autonomous rollout\n"
                "/pause         invalidate in-flight RTC work and stop computer commands\n"
                "/correct       start correction, or save it and reset the task\n"
                "/task <task>   change the language instruction\n"
                "/reset         discard unsaved correction, reset robot, then restore environment\n"
                "/status        show lifecycle, DAgger, schedule, and episode i/N progress\n"
                "/stop          finalize the dataset and disconnect",
                flush=True,
            )
            continue
        elif command == "/stop":
            break
        else:
            print("unknown command; type /help", flush=True)
            continue

        print(("ok" if ok else "rejected") + f": {_render_status(client)}", flush=True)
