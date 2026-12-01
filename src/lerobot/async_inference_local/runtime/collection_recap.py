"""Whole-rollout RECAP collection with direct local control samples."""

import hashlib
import json
import uuid
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import snapshot_download

from lerobot.common.metadata_recap import _RUNTIME_SUFFIXES, checkpoint_digest, checkpoint_files
from lerobot.datasets.recap.recording import (
    RecapControlSample,
    RecapOutcome,
    RecapPhase,
    RolloutRecordingMixin,
)
from lerobot.light import StatusCue

from ..inference.engine import LocalPolicyEngine
from ..inference.engine_recap import LocalRecapEngine
from ..recording.correction import DaggerCorrectionRecorder
from .dagger import DaggerPhase, LocalDagger
from .deployment import LocalDeployment, State


def load_collection_policy(config, features, action_keys):
    """Identify the exact weights and processors loaded for this collection session."""
    requested = config.pretrained_name_or_path
    root = Path(requested).expanduser()
    revision = None
    if not root.is_dir():
        root = Path(
            snapshot_download(
                requested,
                revision=config.model_revision,
                allow_patterns=None
                if config.policy_kind == "conditioned"
                else [f"*{ext}" for ext in _RUNTIME_SUFFIXES],
            )
        )
        revision = root.name
    root = root.resolve()
    files = checkpoint_files(root)
    inference = config.inference
    external = inference.tokenizer_path
    tokenizer_dir = None
    tokenizer_files = None
    tokenizer_digest = None
    version = None
    if config.policy_kind == "conditioned":
        engine_class = LocalRecapEngine
    else:
        engine_class = LocalPolicyEngine
        digest = checkpoint_digest(root, files)
        if external:
            tokenizer_dir = Path(external).expanduser()
            if not tokenizer_dir.is_dir():
                tokenizer_dir = Path(snapshot_download(external))
            tokenizer_dir = tokenizer_dir.resolve()
            tokenizer_files = checkpoint_files(tokenizer_dir, tokenizer=True)
            tokenizer_digest = checkpoint_digest(tokenizer_dir, tokenizer_files)
            digest = hashlib.sha256(f"{digest}:tokenizer:{tokenizer_digest}".encode()).hexdigest()
            inference = replace(inference, tokenizer_path=str(tokenizer_dir))
        version = f"sha256:{digest}"
    engine = engine_class(
        replace(config, pretrained_name_or_path=str(root), inference=inference), features, action_keys
    )
    if files != checkpoint_files(root) or (
        tokenizer_dir and tokenizer_files != checkpoint_files(tokenizer_dir, tokenizer=True)
    ):
        raise RuntimeError("Checkpoint or tokenizer changed while loading the local collection policy")
    engine.policy_identity = {
        "schema_version": 1,
        "identity_source": "local_checkpoint_files",
        "model_version": version or engine.artifact.identity,
        "policy_type": "pi05",
        "policy_kind": config.policy_kind,
        "tokenizer_override_digest": tokenizer_digest,
        "local_load_id": str(uuid.uuid4()),
        "requested_path": requested,
        "resolved_path": str(root),
        "loaded_at_utc": datetime.now(UTC).isoformat(),
        "hub_commit": revision,
        "label": config.policy_version,
        "rtc_mode": config.rtc.mode,
        "fps": config.fps,
    }
    return engine


class LocalRolloutRecorder(RolloutRecordingMixin, DaggerCorrectionRecorder):
    """Write whole rollouts using the local dataset writer and shared RECAP v2 schema."""

    def finish_window(self, *, save):
        """Discard an unlabelled rollout when the handover runtime resets or faults."""
        if save:
            raise ValueError("A RECAP rollout needs an explicit outcome")
        return self.discard_rollout()

    def close(self, *, save_partial=False):
        """Commit a sealed result or discard the current unlabelled rollout."""
        super().close()


class LocalRecapCollection(LocalDagger):
    """Sample autonomous, paused and expert phases into one labelled episode."""

    def __init__(
        self,
        config,
        robot,
        *,
        engine_factory=load_collection_policy,
        recorder_factory=LocalRolloutRecorder,
        **kwargs,
    ):
        """Prepare the collector and defer model and hardware access until startup."""
        super().__init__(
            config, robot, engine_factory=engine_factory, recorder_factory=recorder_factory, **kwargs
        )
        self._latest_command = None

    def _make_recorder(self):
        return self._recorder_factory(
            self.io.robot,
            self._sample,
            self.dagger_config.dataset,
            observation_lock=self.io.capture_lock,
            observation_reader=lambda: self.io.correction_observation(self.config.observation_max_age_s),
            pose_reader=self.io.read_pose,
        )

    def _interpolation_origin(self, command, applied):
        # Collection interpolates between policy endpoints even when the driver clips them.
        return command.values

    def _record_dispatch_locked(self, command, applied, dispatched_at, now, deadline):
        super()._record_dispatch_locked(command, applied, dispatched_at, now, deadline)
        self._latest_command = RecapControlSample(
            RecapPhase.AUTONOMOUS,
            dict(zip(self.io.action_keys, map(float, applied), strict=True)),
            self._generation,
            command.step,
            command.source_sequence,
            dispatched_at,
        )

    def _sample(self):
        with self._condition:
            generation, phase = self._generation, self._phase
            if phase == DaggerPhase.AUTONOMOUS:
                if self._latest_command is not None and self._latest_command.generation == generation:
                    return self._latest_command
                return RecapControlSample(RecapPhase.AUTONOMOUS, generation=generation)
        if phase == DaggerPhase.CORRECTING:
            return RecapControlSample(
                RecapPhase.INTERVENTION, self.io.controller.read_expert_action(), generation
            )
        return RecapControlSample(RecapPhase.PAUSED, generation=generation)

    def _monitor_capture(self):
        return (
            self.recorder.has_rollout
            and (self.recorder.active or self.recorder.last_error is not None)
            and self.phase != DaggerPhase.FAULT
        )

    def _policy_control_active(self):
        return (
            super()._policy_control_active()
            and self.recorder is not None
            and self.recorder.active
            and self.recorder.last_error is None
        )

    def _resume_capture(self):
        try:
            self.recorder.resume_capture()
        except Exception as exc:
            self._recoverable_fault("resume RECAP capture", exc)
            raise
        with self._condition:
            self._condition.notify_all()

    def resume(self):
        """Open a new rollout and start capturing after autonomous control is established."""
        with self._transition():
            if self.state != State.READY or self.recorder.has_rollout:
                raise RuntimeError("Finish or discard the current rollout before starting another")
            config = json.loads(json.dumps(asdict(self.dagger_config), default=str))
            self.recorder.begin_rollout(self._task, self.engine.policy_identity, config)
            try:
                super().resume()
                self._resume_capture()
            except Exception:
                self.recorder.discard_rollout()
                raise

    def _recorded_transition(self, change):
        with self._transition():
            self.recorder.pause_capture()
            try:
                change()
            finally:
                if (
                    self.recorder.has_rollout
                    and self.phase != DaggerPhase.FAULT
                    and not self.stop_event.is_set()
                ):
                    self._resume_capture()

    def pause(self):
        """Pause autonomy across a recording segment boundary."""
        self._recorded_transition(super().pause)

    def _begin_correction_capture(self):
        # The entire rollout shares one buffer across every handover.
        pass

    def start_correction(self):
        """Resume sampling after an exclusive handover to the expert."""
        self._recorded_transition(super().start_correction)

    def finish_correction(self):
        """Pause expert control while retaining the rollout for its final label."""

        def leave():
            if self.phase != DaggerPhase.CORRECTING:
                raise RuntimeError("No active intervention")
            with self._command_lock, self.io.capture_lock:
                self.io.controller.leave_correction()
                with self._condition:
                    self._phase = DaggerPhase.PAUSED
                    self._invalidate_locked()
            self._show(StatusCue.PAUSED)

        try:
            self._recorded_transition(leave)
        except Exception as exc:
            if self.phase == DaggerPhase.CORRECTING:
                self._recoverable_fault("end intervention", exc)
            raise

    def finish_rollout(self, outcome):
        """Seal an operator outcome, commit the episode, then restore the robot."""
        outcome = RecapOutcome(outcome)
        with self._transition():
            if not self.recorder.has_rollout or self.phase == DaggerPhase.FAULT or self.recorder.last_error:
                raise RuntimeError("An intact active rollout is required to label an outcome")
            self.recorder.pause_capture()
            LocalDeployment.pause(self)
            try:
                with self._command_lock, self.io.capture_lock:
                    self._ensure_live()
                    self.io.controller.abort_to_paused()
                    with self._condition:
                        self._phase = DaggerPhase.PAUSED
                self.recorder.seal_rollout(outcome)
                with self._condition:
                    self._saving = True
                self.recorder.finish_rollout(outcome)
            except Exception as exc:
                self._fault("save RECAP rollout", exc)
                raise
            finally:
                with self._condition:
                    self._saving = False
            if self._target_reached():
                self.request_stop()
            elif not self.stop_event.is_set():
                self.reset()

    def reset(self):
        """Discard the unlabelled attempt and return to the measured reset pose."""
        with self._transition():
            if self.state == State.RUNNING:
                self.pause()
            super().reset()

    def _operator_action(self, name, value):
        if name in {RecapOutcome.SUCCESS, RecapOutcome.FAILURE}:
            self.finish_rollout(name)
        else:
            super()._operator_action(name, value)
