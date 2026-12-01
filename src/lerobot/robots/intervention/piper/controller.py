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

"""Piper dual-CAN control handover for DAgger and RECAP.

During autonomy both arms follow the same ``move_js`` targets. On takeover,
the master switches to leader mode and the CAN bridge forwards its physical
control frames to the follower. On release, the controller stops forwarding,
restores follower mode on the master and verifies feedback before resuming.
"""

from __future__ import annotations

import logging
import threading
import time
from enum import StrEnum
from typing import Any

from ..base import InterventionController
from .bridge import PIPER_ACTION_KEYS, PiperCANBridge, PiperHandoverAlignmentError, PiperHardwareError
from .config import PiperHardwareConfig, _parse_firmware_version

logger = logging.getLogger(__name__)


class PiperControlMode(StrEnum):
    """Internal ownership of the two Piper arms."""

    SHADOW = "shadow"
    PAUSED = "paused"
    CORRECTING = "correcting"
    CLOSED = "closed"


class PiperInterventionController(InterventionController):
    """Own dual-arm command mirroring and safe dynamic handover sequencing."""

    reset_feedback_sources = ("master", "follower")

    def __init__(
        self,
        follower_robot: Any,
        config: PiperHardwareConfig,
        *,
        master_bus: Any | None = None,
        bridge: PiperCANBridge | Any | None = None,
    ) -> None:
        self.follower_robot = follower_robot
        self.follower_bus = getattr(follower_robot, "bus", None)
        if self.follower_bus is None:
            raise TypeError("Piper dual-CAN intervention requires a follower robot exposing .bus")
        if tuple(follower_robot.action_features) != PIPER_ACTION_KEYS:
            raise ValueError(
                "Piper dual-CAN intervention requires the standard seven Piper action keys in order; "
                f"got {tuple(follower_robot.action_features)!r}"
            )
        self.config = config
        self._lock = threading.RLock()
        self._mode = PiperControlMode.PAUSED
        self._ema_command: list[float] | None = None
        self._closed = False

        self.master_bus = master_bus if master_bus is not None else self._create_master_bus(config)
        self.bridge = bridge or PiperCANBridge(
            config.master_can_name,
            config.follower_can_name,
            receive_timeout_s=config.bridge_receive_timeout_s,
        )

        try:
            self.bridge.start()
            self.bridge.disable()
            self._set_master_follower_mode()
            self._validate_firmware()
            pose = self.read_follower_pose()
            self.seed_command(pose)
            self._write_same_unfiltered(pose)
            self._mode = PiperControlMode.SHADOW
        except Exception:
            # Initialization may fail before firmware/mode safety has been
            # established.  Disconnect that partial setup without commanding
            # a new motion; normal program shutdown still returns the master
            # home via close()'s default.
            self._close_failed_initialization()
            raise

    def _close_failed_initialization(self):
        self.close(return_master_home=False)

    @staticmethod
    def _create_master_bus(config: PiperHardwareConfig) -> Any:
        try:
            from lerobot.motors.piper.piper_PyAgxArm import PiperMotorsBus, PiperMotorsBusConfig

            return PiperMotorsBus(
                PiperMotorsBusConfig(
                    can_name=config.master_can_name,
                    motors={
                        "joint_1": (1, "agilex_piper"),
                        "joint_2": (2, "agilex_piper"),
                        "joint_3": (3, "agilex_piper"),
                        "joint_4": (4, "agilex_piper"),
                        "joint_5": (5, "agilex_piper"),
                        "joint_6": (6, "agilex_piper"),
                        "gripper": (7, "agilex_piper"),
                    },
                )
            )
        except ImportError as exc:  # pragma: no cover - hardware dependency
            raise PiperHardwareError("pyAgxArm/Piper motor support is unavailable") from exc

    @property
    def mode(self) -> PiperControlMode:
        with self._lock:
            return self._mode

    def _set_master_leader_mode(self) -> None:
        """Switch mode without the legacy wrapper's fixed one-second sleep."""

        direct = getattr(getattr(self.master_bus, "piper", None), "set_leader_mode", None)
        if callable(direct):
            direct()
            logger.info("Piper master switched to leader mode")
            return
        self.master_bus.change_to_leader_mode()

    def _set_master_follower_mode(self) -> None:
        """Switch mode without the legacy wrapper's fixed one-second sleep."""

        direct = getattr(getattr(self.master_bus, "piper", None), "set_follower_mode", None)
        if callable(direct):
            direct()
            logger.info("Piper master switched to follower mode")
        else:
            self.master_bus.change_to_follower_mode()
        self._ensure_master_enabled()

    def _ensure_master_enabled(self) -> None:
        """Verify the shadow arm can actually execute the mirrored MIT stream."""

        piper = getattr(self.master_bus, "piper", None)
        get_status = getattr(piper, "get_joint_enable_status", None)
        enable = getattr(piper, "enable", None)
        if not callable(get_status) or not callable(enable):
            if self.config.require_master_enabled:
                raise PiperHardwareError("Piper SDK cannot verify/enable the master follower arm")
            logger.warning("Piper master enable state could not be verified")
            return

        deadline = time.monotonic() + self.config.master_enable_timeout_s
        while time.monotonic() < deadline:
            try:
                if bool(get_status(255)):
                    return
                if bool(enable()) or bool(get_status(255)):
                    return
            except Exception:
                logger.debug("Piper master enable attempt failed", exc_info=True)
            time.sleep(0.05)
        raise PiperHardwareError(
            f"Piper master did not enable within {self.config.master_enable_timeout_s:.1f}s"
        )

    def _firmware_version(self, bus: Any) -> str | None:
        piper = getattr(bus, "piper", None)
        get_firmware = getattr(piper, "get_firmware", None)
        if not callable(get_firmware):
            return None
        for _ in range(10):
            try:
                info = get_firmware()
                if isinstance(info, dict) and info.get("software_version"):
                    return str(info["software_version"])
            except Exception:
                pass
            time.sleep(0.2)
        return None

    def _validate_firmware(self) -> None:
        minimum = _parse_firmware_version(self.config.minimum_firmware)
        versions = {
            "master": self._firmware_version(self.master_bus),
            "follower": self._firmware_version(self.follower_bus),
        }
        parsed_versions: dict[str, tuple[int, ...]] = {}
        for arm, version in versions.items():
            if version is None:
                message = f"could not read {arm} Piper firmware"
                if self.config.require_safe_firmware:
                    raise PiperHardwareError(message)
                logger.warning("%s; dynamic handover firmware was not verified", message)
                continue
            try:
                parsed = _parse_firmware_version(version)
            except ValueError as exc:
                if self.config.require_safe_firmware:
                    raise PiperHardwareError(str(exc)) from exc
                logger.warning("%s", exc)
                continue
            if parsed < minimum:
                raise PiperHardwareError(
                    f"{arm} firmware {version!r} is older than required {self.config.minimum_firmware!r}"
                )
            parsed_versions[arm] = parsed
            logger.info("Verified Piper %s firmware %s", arm, version)
        if (
            self.config.require_matching_firmware
            and len(parsed_versions) == 2
            and parsed_versions["master"] != parsed_versions["follower"]
        ):
            raise PiperHardwareError(
                "Piper master/follower firmware must match for dynamic takeover; "
                f"master={versions['master']!r}, follower={versions['follower']!r}"
            )

    def _action_values(self, action: dict[str, float]) -> list[float]:
        missing = [key for key in PIPER_ACTION_KEYS if key not in action]
        if missing:
            raise KeyError(f"Piper action is missing {missing}")
        return [float(action[key]) for key in PIPER_ACTION_KEYS]

    @staticmethod
    def _action_dict(values: list[float]) -> dict[str, float]:
        return dict(zip(PIPER_ACTION_KEYS, values, strict=True))

    def read_follower_pose(self) -> dict[str, float]:
        return self.follower_bus.read_action_positions(self.follower_bus.read_follower())

    def read_master_pose(self) -> dict[str, float]:
        """Read the master's physical feedback while it is in follower mode."""

        return self.master_bus.read_action_positions(self.master_bus.read_follower())

    def read_reset_feedback(self, timeout_s: float) -> dict[str, dict[str, float]]:
        """Read complete fresh physical feedback from both arms after reset commands."""

        with self._lock:
            if self._closed or self._mode is PiperControlMode.CORRECTING:
                raise PiperHardwareError("reset feedback requires both arms in follower mode")
            deadline = time.monotonic() + timeout_s
            poses = {}
            for arm, read in (
                ("follower", self.bridge.read_follower_feedback_pose),
                ("master", self.bridge.read_master_feedback_pose),
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("reset feedback deadline expired")
                poses[arm] = read(min(self.config.feedback_timeout_s, remaining))
            return poses

    def _read_raw_expert_action(self) -> dict[str, float]:
        """Read one complete, unmodified master control sample."""

        try_reader = getattr(self.master_bus, "try_read_leader", None)
        if not callable(try_reader):
            return self.master_bus.read_action_positions(self.master_bus.read_leader())

        deadline = time.monotonic() + self.config.feedback_timeout_s
        while time.monotonic() < deadline:
            raw_action = try_reader()
            if raw_action is not None:
                return self.master_bus.read_action_positions(raw_action)
            time.sleep(min(0.005, max(0.0, deadline - time.monotonic())))
        raise PiperHardwareError(
            "Piper master leader-control cache did not become complete within "
            f"{self.config.feedback_timeout_s:.3f}s"
        )

    def read_expert_action(self) -> dict[str, float]:
        """Read the unmodified absolute leader command used by the CAN bridge."""

        return self._read_raw_expert_action()

    def _alignment_errors(
        self,
        reference: dict[str, float],
        candidate: dict[str, float],
    ) -> tuple[float, float]:
        joint_error = max(abs(float(candidate[key]) - float(reference[key])) for key in PIPER_ACTION_KEYS[:6])
        gripper_error = abs(float(candidate[PIPER_ACTION_KEYS[6]]) - float(reference[PIPER_ACTION_KEYS[6]]))
        return joint_error, gripper_error

    def _is_handover_aligned(
        self,
        reference: dict[str, float],
        candidate: dict[str, float],
    ) -> tuple[bool, float, float]:
        joint_error, gripper_error = self._alignment_errors(reference, candidate)
        aligned = (
            joint_error <= self.config.handover_joint_tolerance
            and gripper_error <= self.config.handover_gripper_tolerance
        )
        return aligned, joint_error, gripper_error

    def _align_master_to_follower(self) -> dict[str, float]:
        """Align the actuated master to actual follower feedback before takeover.

        Equal policy commands do not imply equal physical gripper openings: the
        follower may be blocked by a grasped object while the unloaded master
        closes fully.  Sending the follower's measured pose to both arms holds
        the follower where it is and moves the master to the true takeover
        origin, preventing the first leader command from tightening the grasp.
        """

        target = self.bridge.read_follower_feedback_pose(self.config.feedback_timeout_s)
        self.seed_command(target)
        self._write_same_unfiltered(target)

        deadline = time.monotonic() + self.config.handover_alignment_timeout_s
        joint_error = float("inf")
        gripper_error = float("inf")
        stable_since: float | None = None
        while time.monotonic() < deadline:
            master_pose = self.bridge.read_master_feedback_pose(
                min(self.config.feedback_timeout_s, max(0.0, deadline - time.monotonic()))
            )
            aligned, joint_error, gripper_error = self._is_handover_aligned(target, master_pose)
            if aligned:
                if stable_since is None:
                    stable_since = time.monotonic()
                if time.monotonic() - stable_since >= self.config.handover_gripper_settle_s:
                    logger.info(
                        "Piper physical alignment in follower mode "
                        "(follower_gripper=%.4f m, master_gripper=%.4f m, "
                        "joint_error=%.4f rad, gripper_error=%.4f m)",
                        target["gripper.pos"],
                        master_pose["gripper.pos"],
                        joint_error,
                        gripper_error,
                    )
                    return target
            else:
                stable_since = None
            # Reassert only the master's target.  The follower already holds its
            # measured pose, so repeated alignment commands cannot tighten it.
            self.master_bus.write_js(self._action_values(target))
            time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))

        raise PiperHardwareError(
            "Piper master did not align to follower before correction within "
            f"{self.config.handover_alignment_timeout_s:.3f}s "
            f"(joint_error={joint_error:.4f} rad, gripper_error={gripper_error:.4f} m)"
        )

    def _wait_for_expert_cache(self, reference: dict[str, float]) -> None:
        """Wait for the recorder's independent SDK receiver to catch up.

        This is not the handover safety check: that check must first observe
        complete, aligned physical control frames on a fresh CAN socket.
        """

        deadline = time.monotonic() + self.config.feedback_timeout_s
        while time.monotonic() < deadline:
            if self._is_handover_aligned(reference, self._read_raw_expert_action())[0]:
                return
            time.sleep(min(0.005, max(0.0, deadline - time.monotonic())))
        raise PiperHardwareError(
            "Piper SDK leader cache did not match the verified absolute handover pose; bridge remains closed"
        )

    def seed_command(self, pose: dict[str, float]) -> None:
        with self._lock:
            self._ema_command = self._action_values(pose)
            # Keep the legacy follower object's private filter from carrying a
            # pre-intervention command if another caller later uses it directly.
            if hasattr(self.follower_robot, "_ema_cmd"):
                self.follower_robot._ema_cmd = list(self._ema_command)

    def _smooth(self, target: list[float]) -> list[float]:
        joint_alpha = min(
            1.0, max(0.0, float(getattr(self.follower_robot.config, "teleop_joint_alpha", 1.0)))
        )
        gripper_alpha = min(
            1.0,
            max(0.0, float(getattr(self.follower_robot.config, "teleop_gripper_alpha", 1.0))),
        )
        if joint_alpha <= 0:
            joint_alpha = 1.0
        if gripper_alpha <= 0:
            gripper_alpha = 1.0
        if self._ema_command is None:
            self._ema_command = self._action_values(self.read_follower_pose())
        for index in range(6):
            self._ema_command[index] = (
                joint_alpha * target[index] + (1.0 - joint_alpha) * self._ema_command[index]
            )
        self._ema_command[6] = gripper_alpha * target[6] + (1.0 - gripper_alpha) * self._ema_command[6]
        return list(self._ema_command)

    def _write_same_values(self, values: list[float]) -> None:
        if self.config.debug_command_timing:
            started = time.monotonic()
        if self.config.follower_first:
            self.follower_bus.write_js(values)
            self.master_bus.write_js(values)
        else:
            self.master_bus.write_js(values)
            self.follower_bus.write_js(values)
        if self.config.debug_command_timing:
            skew_ms = (time.monotonic() - started) * 1000
            logger.debug("Piper dual-arm JS command dispatched (sequential span %.3f ms)", skew_ms)

    def _write_same_unfiltered(self, action: dict[str, float]) -> dict[str, float]:
        values = self._action_values(action)
        self._write_same_values(values)
        return self._action_dict(values)

    def send_policy_action(self, action: dict[str, float]) -> dict[str, float]:
        return self.send_same_action(action)

    def step_correction(self) -> None:
        self.assert_correction_healthy()

    def send_same_action(self, action: dict[str, float]) -> dict[str, float]:
        """Apply one shared EMA result and send the same JS targets to both arms."""

        with self._lock:
            if self._closed or self._mode in (PiperControlMode.CORRECTING, PiperControlMode.CLOSED):
                raise PiperHardwareError(f"computer command rejected in mode {self._mode.value}")
            values = self._smooth(self._action_values(action))
            self._write_same_values(values)
            return self._action_dict(values)

    def send_planned_action(self, action: dict[str, float]) -> dict[str, float]:
        """Send reset waypoints through J mode on both arms, without shared EMA."""
        with self._lock:
            if self._closed or self._mode in (PiperControlMode.CORRECTING, PiperControlMode.CLOSED):
                raise PiperHardwareError(f"planned command rejected in mode {self._mode.value}")
            values = self._action_values(action)

            def write_follower():
                planned = getattr(self.follower_robot, "send_action_planned", None)
                if callable(planned):
                    planned(self._action_dict(values))
                else:
                    self.follower_bus.write(values)

            if self.config.follower_first:
                write_follower()
                self.master_bus.write(values)
            else:
                self.master_bus.write(values)
                write_follower()
            self.seed_command(self._action_dict(values))
            return self._action_dict(values)

    def pause_computer_output(self) -> None:
        with self._lock:
            if self._mode is PiperControlMode.CORRECTING:
                raise PiperHardwareError("cannot pause computer output during correction")
            self.bridge.disable()
            self._set_master_follower_mode()
            self._align_master_to_follower()
            self._mode = PiperControlMode.PAUSED

    def enter_correction(self) -> None:
        """Physically align, switch, then require unmodified absolute alignment.

        A transient failed switch gets one automatic realignment and retry.
        Persistent closure is rejected; no coordinate offset or manual precision
        adjustment is used to make a mismatched teaching pendant appear aligned.
        """

        with self._lock:
            if self._mode is not PiperControlMode.PAUSED:
                raise PiperHardwareError(f"cannot enter correction from {self._mode.value}")
            self.bridge.disable()
            self.bridge.drain()
            try:
                for attempt in range(2):
                    # Recheck at the actual takeover keypress, not just when
                    # autonomy was paused (possibly many seconds earlier).
                    self._set_master_follower_mode()
                    handover_pose = self._align_master_to_follower()
                    try:
                        self.bridge.wait_for_master_alignment(
                            handover_pose, self.config, trigger=self._set_master_leader_mode
                        )
                        break
                    except PiperHandoverAlignmentError as exc:
                        if attempt == 1:
                            raise
                        logger.warning(
                            "Piper takeover rejected: %s. Automatically realigning the master "
                            "in follower mode and retrying once; bridge remains closed.",
                            exc,
                        )
                self._wait_for_expert_cache(handover_pose)
                # Drop any local mode-switch traffic and only then open the
                # physical master -> follower control-frame gate.
                self.bridge.drain()
                self.bridge.enable()
                self._mode = PiperControlMode.CORRECTING
                logger.info(
                    "Piper correction ready with strict absolute alignment; "
                    "CAN commands and expert labels are unchanged"
                )
            except Exception as exc:
                self.bridge.disable()
                try:
                    self._set_master_follower_mode()
                    self._align_master_to_follower()
                except Exception as restore_exc:
                    # Do not report a recoverable rejection when physical
                    # rollback itself failed; the client must enter FAULT.
                    raise PiperHardwareError(
                        f"takeover failed ({exc}); could not restore master alignment: {restore_exc}"
                    ) from restore_exc
                self._mode = PiperControlMode.PAUSED
                raise

    def assert_correction_healthy(self) -> None:
        """Raise when the active physical-control path has stopped."""

        with self._lock:
            if self._mode is PiperControlMode.CORRECTING:
                self.bridge.raise_if_unhealthy()

    def leave_correction(self) -> dict[str, float]:
        """Close the bridge, restore follower mode, and establish a fresh hold."""

        with self._lock:
            if self._mode is not PiperControlMode.CORRECTING:
                raise PiperHardwareError(f"cannot leave correction from {self._mode.value}")
            self.bridge.disable()
            self.bridge.drain()
            self._set_master_follower_mode()
            master_feedback_id = self.bridge.wait_for_master_feedback(self.config.feedback_timeout_s)
            follower_feedback_id = self.bridge.wait_for_follower_feedback(self.config.feedback_timeout_s)
            pose = self.read_follower_pose()
            self.seed_command(pose)
            self._write_same_unfiltered(pose)
            self._mode = PiperControlMode.PAUSED
            logger.info(
                "Piper correction ended after fresh master/follower feedback 0x%03X/0x%03X",
                master_feedback_id,
                follower_feedback_id,
            )
            return pose

    def prepare_autonomy(self) -> dict[str, float]:
        """Establish follower/follower shadow mode and a common command origin."""

        with self._lock:
            if self._mode is PiperControlMode.CORRECTING:
                raise PiperHardwareError("correction must end before autonomy can resume")
            self.bridge.disable()
            # Reassert the physical master's role for every rollout.  Piper may
            # return to leader mode while READY has no computer command stream,
            # so a previous successful transition is not sufficient evidence.
            self._set_master_follower_mode()
            self.bridge.wait_for_master_feedback(self.config.feedback_timeout_s)
            self.bridge.wait_for_follower_feedback(self.config.feedback_timeout_s)
            pose = self.read_follower_pose()
            self.seed_command(pose)
            self._write_same_unfiltered(pose)
            self._mode = PiperControlMode.SHADOW
            return pose

    def abort_to_paused(self) -> dict[str, float]:
        """Best-effort correction abort used by reset and shutdown."""

        with self._lock:
            self.bridge.disable()
            self.bridge.drain()
            if self._mode is PiperControlMode.CORRECTING:
                self._set_master_follower_mode()
                self.bridge.wait_for_master_feedback(self.config.feedback_timeout_s)
                self.bridge.wait_for_follower_feedback(self.config.feedback_timeout_s)
            pose = self.read_follower_pose()
            self.seed_command(pose)
            self._write_same_unfiltered(pose)
            self._mode = PiperControlMode.PAUSED
            return pose

    def _return_master_home(self) -> None:
        """Home the master through follower control, then restore leader drag mode."""

        follower_home = getattr(self.master_bus, "apply_calibration_follower", None)
        if not callable(follower_home):
            raise PiperHardwareError(
                "Piper master bus does not expose apply_calibration_follower(); "
                "cannot return it home from follower mode"
            )
        target_values = getattr(self.master_bus, "init_joint_position", None)
        if target_values is None or len(target_values) != len(PIPER_ACTION_KEYS):
            raise PiperHardwareError("Piper master bus has no valid seven-axis home position")

        logger.info("Switching Piper master to follower mode for controlled home return")
        try:
            self._set_master_follower_mode()
            self.bridge.wait_for_master_feedback(self.config.feedback_timeout_s)
            reached = follower_home(log=False, arm_name="主臂（从臂模式）")
            actual = self.read_master_pose()
            target = self._action_dict([float(value) for value in target_values])
            joint_error, gripper_error = self._alignment_errors(target, actual)
            if reached is False or not self._is_handover_aligned(target, actual)[0]:
                raise PiperHardwareError(
                    "Piper master did not reach home in follower mode "
                    f"(joint_error={joint_error:.4f} rad, gripper_error={gripper_error:.4f} m)"
                )
            logger.info(
                "Piper master reached home in follower mode (joint_error=%.4f rad, gripper_error=%.4f m)",
                joint_error,
                gripper_error,
            )
        finally:
            self._set_master_leader_mode()
            logger.info("Piper master restored to leader zero-force drag mode")

    def stop_on_fault(self) -> None:
        """Stop forwarding and latch the master stop in its current mode."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._mode = PiperControlMode.CLOSED
            try:
                self.bridge.close()  # Disables forwarding before closing the CAN sockets.
            finally:
                self.master_bus.stop_on_fault()

    def close(self, *, return_master_home: bool = True) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self.bridge.disable()
                self.bridge.close()
            finally:
                try:
                    if return_master_home:
                        self._return_master_home()
                    elif self._mode is PiperControlMode.CORRECTING:
                        self._set_master_follower_mode()
                finally:
                    disconnect = getattr(getattr(self.master_bus, "piper", None), "disconnect", None)
                    if callable(disconnect):
                        disconnect()
                    self._mode = PiperControlMode.CLOSED
