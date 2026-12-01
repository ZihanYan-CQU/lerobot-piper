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

"""SocketCAN frame forwarding and fresh feedback for the Piper dual-arm handover."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from typing import Any

from ..base import HandoverRejectedError
from .config import PiperHardwareConfig

logger = logging.getLogger(__name__)

PIPER_ACTION_KEYS = tuple([f"joint_{index}.pos" for index in range(1, 7)] + ["gripper.pos"])
PIPER_CONTROL_IDS = tuple(range(0x151, 0x15A))
PIPER_EXPERT_CONTROL_IDS = (0x155, 0x156, 0x157, 0x159)
PIPER_FEEDBACK_IDS = tuple(range(0x2A1, 0x2A9))
PIPER_POSE_FEEDBACK_IDS = (0x2A5, 0x2A6, 0x2A7, 0x2A8)


class PiperHardwareError(RuntimeError):
    """Raised when a handover cannot be completed with a known-safe state."""


class PiperHandoverAlignmentError(PiperHardwareError, HandoverRejectedError):
    """The closed takeover gate rejected a physically misaligned leader."""

    operator_message = (
        "接管未开启：切换后主从绝对开度不一致，自动重试仍未通过。"
        "已将主臂切回从臂模式并自动恢复对齐；未采集数据，仍处于暂停。"
        "无需手调夹爪；可按左键复位，或在排查后按右键重试。"
    )


def _clone_can_message(
    can_module: Any,
    message: Any,
    *,
    data: bytearray | None = None,
) -> Any:
    """Copy only portable python-can message fields for transmission."""

    kwargs: dict[str, Any] = {
        "arbitration_id": int(message.arbitration_id),
        "is_extended_id": bool(getattr(message, "is_extended_id", False)),
        "data": bytearray(message.data) if data is None else data,
        "is_remote_frame": bool(getattr(message, "is_remote_frame", False)),
        "is_error_frame": False,
    }
    is_fd = bool(getattr(message, "is_fd", False))
    if is_fd:
        kwargs.update(
            is_fd=True,
            bitrate_switch=bool(getattr(message, "bitrate_switch", False)),
            error_state_indicator=bool(getattr(message, "error_state_indicator", False)),
        )
    return can_module.Message(**kwargs)


class PiperCANBridge:
    """One-way, phase-gated SocketCAN bridge for physical Piper control frames."""

    def __init__(
        self,
        master_channel: str,
        follower_channel: str,
        *,
        receive_timeout_s: float = 0.01,
        can_module: Any | None = None,
        bus_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.master_channel = master_channel
        self.follower_channel = follower_channel
        self.receive_timeout_s = receive_timeout_s
        self._can = can_module
        self._bus_factory = bus_factory
        self._master_bus: Any | None = None
        self._follower_bus: Any | None = None
        self._enabled = threading.Event()
        self._forward_lock = threading.Lock()
        self._receive_lock = threading.Lock()
        self._forward_generation = 0
        self._shutdown = threading.Event()
        self._started = threading.Event()
        self._error_lock = threading.Lock()
        self._last_error: Exception | None = None
        self._thread: threading.Thread | None = None
        self.forwarded_frames = 0
        self.dropped_local_frames = 0

    @staticmethod
    def should_forward(message: Any) -> bool:
        """Accept only physical standard Piper control frames.

        SocketCAN reports frames produced by another local socket with
        ``is_rx=False``.  Requiring an explicit physical receive indication is
        intentional; an unknown backend must fail closed instead of forwarding a
        possible local command echo.
        """

        return (
            getattr(message, "is_rx", None) is True
            and not bool(getattr(message, "is_error_frame", False))
            and not bool(getattr(message, "is_extended_id", False))
            and not bool(getattr(message, "is_remote_frame", False))
            and not bool(getattr(message, "is_fd", False))
            and int(getattr(message, "arbitration_id", -1)) in PIPER_CONTROL_IDS
        )

    def _load_can(self) -> Any:
        if self._can is None:
            try:
                import can
            except ImportError as exc:  # pragma: no cover - hardware dependency
                raise PiperHardwareError("python-can is required for Piper DAgger CAN forwarding") from exc
            self._can = can
        return self._can

    def _make_bus(self, channel: str, *, receive: bool) -> Any:
        can_module = self._load_can()
        factory = self._bus_factory or can_module.Bus
        kwargs: dict[str, Any] = {
            "interface": "socketcan",
            "channel": channel,
            "receive_own_messages": False,
        }
        if receive:
            kwargs["can_filters"] = [
                {"can_id": arbitration_id, "can_mask": 0x7FF, "extended": False}
                for arbitration_id in PIPER_CONTROL_IDS
            ]
        return factory(**kwargs)

    def start(self) -> None:
        if self._thread is not None:
            return
        with self._error_lock:
            self._last_error = None
        self._master_bus = self._make_bus(self.master_channel, receive=True)
        try:
            self._follower_bus = self._make_bus(self.follower_channel, receive=False)
        except Exception:
            self._shutdown_bus(self._master_bus)
            self._master_bus = None
            raise
        self._shutdown.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="PiperDaggerCANBridge")
        self._thread.start()
        if not self._started.wait(timeout=1.0):
            self.close()
            raise PiperHardwareError("Piper CAN bridge thread did not start")

    def enable(self) -> None:
        # Use forward -> receive lock order. The worker releases receive before
        # taking forward, so an old frame may be waiting outside the queue here.
        # Advance its generation and drain/open atomically against new receives.
        with self._forward_lock, self._receive_lock:
            self._enabled.clear()
            self.raise_if_unhealthy()
            self._forward_generation += 1
            self._drain_locked()
            self._enabled.set()

    def disable(self) -> None:
        # Return only after a send already in progress has completed.  Once this
        # method returns, no further frame can cross the bridge until enable().
        with self._forward_lock:
            self._enabled.clear()

    def drain(self) -> int:
        """Drop queued master frames so a correction never starts with stale input."""

        with self._receive_lock:
            return self._drain_locked()

    def _drain_locked(self) -> int:
        """Drain while the caller owns the receive lock."""

        bus = self._master_bus
        if bus is None:
            return 0
        drained = 0
        while True:
            message = bus.recv(timeout=0.0)
            if message is None:
                return drained
            drained += 1

    @property
    def last_error(self) -> Exception | None:
        with self._error_lock:
            return self._last_error

    def _record_error(self, exc: Exception) -> None:
        with self._error_lock:
            if self._last_error is None:
                self._last_error = exc
        self._enabled.clear()

    def raise_if_unhealthy(self) -> None:
        error = self.last_error
        thread = self._thread
        if error is not None:
            raise PiperHardwareError(f"Piper CAN bridge failed: {error}") from error
        if thread is None or not thread.is_alive():
            raise PiperHardwareError("Piper CAN bridge is not running")

    def _run(self) -> None:
        self._started.set()
        while not self._shutdown.is_set():
            bus = self._master_bus
            if bus is None:
                return
            try:
                with self._receive_lock:
                    generation = self._forward_generation
                    message = bus.recv(timeout=self.receive_timeout_s)
            except Exception as exc:
                if not self._shutdown.is_set():
                    self._record_error(exc)
                    logger.exception("Piper DAgger CAN receive failed; bridge stopped")
                return
            if message is None:
                continue
            with self._forward_lock:
                if not self._enabled.is_set() or generation != self._forward_generation:
                    continue
                if not self.should_forward(message):
                    if getattr(message, "is_rx", None) is False:
                        self.dropped_local_frames += 1
                    continue
                try:
                    outgoing = _clone_can_message(self._load_can(), message)
                    self._follower_bus.send(outgoing, timeout=self.receive_timeout_s)
                    self.forwarded_frames += 1
                except Exception as exc:
                    self._record_error(exc)
                    logger.exception("Piper DAgger CAN forwarding failed; disabling bridge")
                    return

    @staticmethod
    def _shutdown_bus(bus: Any | None) -> None:
        if bus is None:
            return
        shutdown = getattr(bus, "shutdown", None)
        if callable(shutdown):
            shutdown()

    def close(self) -> None:
        self.disable()
        self._shutdown.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=1.0)
        self._thread = None
        self._started.clear()
        master_bus, follower_bus = self._master_bus, self._follower_bus
        self._master_bus = None
        self._follower_bus = None
        try:
            self._shutdown_bus(master_bus)
        finally:
            self._shutdown_bus(follower_bus)

    def _wait_for_feedback(self, channel: str, arm_name: str, timeout_s: float) -> int:
        """Wait for a fresh physical feedback frame on one Piper CAN channel."""

        can_module = self._load_can()
        factory = self._bus_factory or can_module.Bus
        monitor = factory(
            interface="socketcan",
            channel=channel,
            receive_own_messages=False,
            can_filters=[
                {"can_id": arbitration_id, "can_mask": 0x7FF, "extended": False}
                for arbitration_id in PIPER_FEEDBACK_IDS
            ],
        )
        try:
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                remaining = max(0.0, deadline - time.monotonic())
                message = monitor.recv(timeout=min(self.receive_timeout_s, remaining))
                if (
                    message is not None
                    and getattr(message, "is_rx", None) is True
                    and not bool(getattr(message, "is_error_frame", False))
                    and int(getattr(message, "arbitration_id", -1)) in PIPER_FEEDBACK_IDS
                ):
                    return int(message.arbitration_id)
        finally:
            self._shutdown_bus(monitor)
        raise PiperHardwareError(f"no fresh Piper {arm_name} feedback on {channel!r} within {timeout_s:.3f}s")

    def wait_for_master_feedback(self, timeout_s: float) -> int:
        """Confirm that the physical master is emitting follower-mode feedback."""

        return self._wait_for_feedback(self.master_channel, "master", timeout_s)

    def wait_for_follower_feedback(self, timeout_s: float) -> int:
        """Confirm that the physical follower is emitting fresh feedback."""

        return self._wait_for_feedback(self.follower_channel, "follower", timeout_s)

    def _read_pose(
        self,
        channel: str,
        frame_ids: tuple[int, ...],
        timeout_s: float,
        *,
        trigger: Callable[[], None] | None = None,
        reference: dict[str, float] | None = None,
        joint_tolerance: float = 0.035,
        gripper_tolerance: float = 0.001,
        settle_s: float = 0.0,
    ) -> dict[str, float]:
        """Read physical CAN samples, never a pre-switch SDK cache.

        With a reference, require all seven absolute values to stay aligned
        throughout the settling interval. A leader may only publish on change;
        silence is allowed after its first complete fresh sample, while any
        subsequent out-of-tolerance frame restarts the alignment interval.
        """

        can_module = self._load_can()
        factory = self._bus_factory or can_module.Bus
        monitor = factory(
            interface="socketcan",
            channel=channel,
            receive_own_messages=False,
            can_filters=[
                {"can_id": arbitration_id, "can_mask": 0x7FF, "extended": False}
                for arbitration_id in frame_ids
            ],
        )
        seen: set[int] = set()
        pose: dict[str, float] = {}
        stable_since: float | None = None
        first_gripper: float | None = None
        joint_error = gripper_error = float("inf")
        try:
            if trigger is not None:
                trigger()
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                remaining = max(0.0, deadline - time.monotonic())
                message = monitor.recv(timeout=min(self.receive_timeout_s, remaining))
                arbitration_id = int(getattr(message, "arbitration_id", -1))
                if (
                    message is not None
                    and getattr(message, "is_rx", None) is True
                    and not bool(getattr(message, "is_error_frame", False))
                    and not bool(getattr(message, "is_extended_id", False))
                    and not bool(getattr(message, "is_remote_frame", False))
                    and not bool(getattr(message, "is_fd", False))
                    and arbitration_id in frame_ids
                ):
                    data = bytes(message.data)
                    if len(data) != 8:
                        raise PiperHardwareError(f"invalid Piper pose frame 0x{arbitration_id:03X}")
                    if arbitration_id == frame_ids[-1]:
                        if (arbitration_id == 0x2A8 and data[7] != 0) or (
                            arbitration_id == 0x159 and (data[6] & 0x04 or data[7] != 0)
                        ):
                            raise PiperHardwareError(
                                "takeover requires width-mode gripper frames without zeroing"
                            )
                        pose["gripper.pos"] = int.from_bytes(data[:4], "big", signed=True) * 1e-6
                        if first_gripper is None:
                            first_gripper = pose["gripper.pos"]
                    else:
                        joint_index = frame_ids.index(arbitration_id) * 2
                        for index in range(2):
                            raw = int.from_bytes(data[index * 4 : index * 4 + 4], "big", signed=True)
                            pose[PIPER_ACTION_KEYS[joint_index + index]] = math.radians(raw * 0.001)
                    seen.add(arbitration_id)
                    if len(seen) == len(frame_ids):
                        if reference is None:
                            return pose
                        joint_error = max(abs(pose[key] - reference[key]) for key in PIPER_ACTION_KEYS[:6])
                        gripper_error = abs(pose["gripper.pos"] - reference["gripper.pos"])
                        if joint_error <= joint_tolerance and gripper_error <= gripper_tolerance:
                            if stable_since is None:
                                stable_since = time.monotonic()
                        else:
                            stable_since = None
                if stable_since is not None and time.monotonic() - stable_since >= settle_s:
                    logger.info(
                        "Piper absolute handover aligned: follower_gripper=%.4f m, "
                        "first_leader_gripper=%.4f m, last_leader_gripper=%.4f m, "
                        "joint_error=%.4f rad, gripper_error=%.4f m",
                        reference["gripper.pos"],
                        first_gripper,
                        pose["gripper.pos"],
                        joint_error,
                        gripper_error,
                    )
                    return pose
        finally:
            self._shutdown_bus(monitor)

        if reference is not None and len(seen) == len(frame_ids):
            raise PiperHandoverAlignmentError(
                "leader moved away from the absolute handover pose; bridge remains closed "
                f"(follower_gripper={reference['gripper.pos']:.4f} m, "
                f"first_leader_gripper={first_gripper:.4f} m, "
                f"last_leader_gripper={pose['gripper.pos']:.4f} m, "
                f"joint_error={joint_error:.4f} rad, gripper_error={gripper_error:.4f} m)"
            )
        missing = sorted(set(frame_ids) - seen)
        missing_text = ", ".join(f"0x{arbitration_id:03X}" for arbitration_id in missing)
        raise PiperHardwareError(
            f"no complete fresh Piper pose on {channel!r} within {timeout_s:.3f}s; missing {missing_text}"
        )

    def read_follower_feedback_pose(self, timeout_s: float) -> dict[str, float]:
        return self._read_pose(self.follower_channel, PIPER_POSE_FEEDBACK_IDS, timeout_s)

    def read_master_feedback_pose(self, timeout_s: float) -> dict[str, float]:
        return self._read_pose(self.master_channel, PIPER_POSE_FEEDBACK_IDS, timeout_s)

    def wait_for_master_alignment(
        self,
        reference: dict[str, float],
        config: PiperHardwareConfig,
        *,
        trigger: Callable[[], None],
    ) -> dict[str, float]:
        return self._read_pose(
            self.master_channel,
            PIPER_EXPERT_CONTROL_IDS,
            config.handover_alignment_timeout_s,
            trigger=trigger,
            reference=reference,
            joint_tolerance=config.handover_joint_tolerance,
            gripper_tolerance=config.handover_gripper_tolerance,
            settle_s=config.handover_gripper_settle_s,
        )
