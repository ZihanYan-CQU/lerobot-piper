"""Mirror policy targets to two Panda models and relay the operator's measured master pose."""

import logging
import math
from dataclasses import dataclass, replace
from threading import Lock
from typing import TYPE_CHECKING

from lerobot.robots.utils import read_measured_action_pose

from .base import HandoverRejectedError, InterventionController, Pose

if TYPE_CHECKING:
    from lerobot_robot_mujoco.panda.panda import PandaMujoco

logger = logging.getLogger(__name__)


@dataclass
class PandaPairSettings:
    master_viewer: bool = False
    joint_tolerance_rad: float = 0.02
    gripper_tolerance_m: float = 0.001
    alignment_max_steps: int = 60
    alignment_settle_steps: int = 3

    def __post_init__(self):
        if not 1 <= self.alignment_settle_steps <= self.alignment_max_steps:
            raise ValueError("alignment_settle_steps must be positive and fit within alignment_max_steps")
        for tolerance in (self.joint_tolerance_rad, self.gripper_tolerance_m):
            if not math.isfinite(tolerance) or tolerance <= 0:
                raise ValueError("Panda handover tolerances must be finite and positive")


class PandaPairIntervention(InterventionController):
    reset_feedback_sources = ("master", "follower")

    def __init__(self, follower: "PandaMujoco", config: PandaPairSettings):
        self.config = config
        self.follower = follower
        self._lock = Lock()
        self._mode = "paused"
        self._expert: Pose | None = None
        self._hold_target = read_measured_action_pose(follower)
        self._tolerances = {
            key: config.gripper_tolerance_m
            if key in follower.gripper_action_keys
            else config.joint_tolerance_rad
            for key in follower.action_features
        }
        # The master has its own model, actuator inputs, physics clock and optional viewer.
        self.master = type(follower)(
            replace(follower.config, id=f"{follower.id or 'panda'}_master", viewer=config.master_viewer)
        )
        try:
            self.master.connect()
        except Exception:
            self.master.disconnect()
            raise

    def _require_mode(self, expected: str) -> None:
        if self._mode != expected:
            raise RuntimeError(f"Panda pair is {self._mode}, expected {expected}")

    def _send_to_both(self, target: Pose) -> Pose:
        self.master.send_action(target)
        return self.follower.send_action(target)

    def _hold_here(self) -> Pose:
        self._mode = "paused"
        self._expert = None
        self._hold_target = read_measured_action_pose(self.follower)
        self._send_to_both(self._hold_target)
        return read_measured_action_pose(self.follower)

    def _align_master(self) -> Pose:
        """Hold one fixed follower target and settle the master against fresh follower feedback."""
        stable = 0
        for _ in range(self.config.alignment_max_steps):
            self.follower.send_action(self._hold_target)
            follower = read_measured_action_pose(self.follower)
            self.master.send_action(follower)
            master = read_measured_action_pose(self.master)
            errors = {key: abs(master[key] - follower[key]) for key in self._tolerances}
            if all(error <= self._tolerances[key] for key, error in errors.items()):
                stable += 1
                if stable >= self.config.alignment_settle_steps:
                    return master
            else:
                stable = 0
        raise HandoverRejectedError(
            f"Master alignment timed out after {self.config.alignment_max_steps} simulation steps "
            f"({stable} consecutive aligned samples, last absolute errors {errors})"
        )

    def prepare_autonomy(self) -> Pose:
        with self._lock:
            self._require_mode("paused")
            self._hold_here()
            self._align_master()
            self._mode = "policy"
            return read_measured_action_pose(self.follower)

    def send_policy_action(self, action: Pose) -> Pose:
        with self._lock:
            self._require_mode("policy")
            return self._send_to_both(action)

    def pause_computer_output(self) -> None:
        with self._lock:
            self._require_mode("policy")
            self._hold_here()
            try:
                self._align_master()
            except HandoverRejectedError as exc:
                # The follower holds position. An operator can clear the obstruction and retry.
                logger.warning("%s. Panda pair remains paused.", exc)

    def enter_correction(self) -> None:
        with self._lock:
            self._require_mode("paused")
            # Recheck at takeover even if both arms were aligned when the operator paused.
            master = self._align_master()
            self._dispatch_expert(master)
            self._mode = "expert"

    def _dispatch_expert(self, master: Pose) -> None:
        self.follower.send_action(master)
        self._expert = master

    def step_correction(self) -> None:
        with self._lock:
            self._require_mode("expert")
            self.master.advance_with_current_controls()
            self._dispatch_expert(read_measured_action_pose(self.master))

    def read_expert_action(self) -> Pose:
        with self._lock:
            if self._expert is None:
                raise RuntimeError(
                    f"No expert target has been dispatched while the Panda pair is {self._mode}"
                )
            return self._expert.copy()

    def abort_to_paused(self) -> Pose:
        with self._lock:
            if self._mode == "closed":
                raise RuntimeError("Panda pair is closed")
            return self._hold_here()

    def send_planned_action(self, action: Pose) -> Pose:
        with self._lock:
            self._require_mode("paused")
            return self._send_to_both(action)

    def read_reset_feedback(self, timeout_s: float) -> dict[str, Pose]:
        with self._lock:
            self._require_mode("paused")
            return {
                "master": read_measured_action_pose(self.master),
                "follower": read_measured_action_pose(self.follower),
            }

    def close(self) -> None:
        with self._lock:
            self._mode = "closed"
            self._expert = None
            self.master.disconnect()

    def stop_on_fault(self) -> None:
        self.close()
