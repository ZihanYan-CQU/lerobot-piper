"""Human intervention for a position-controlled robot and an absolute-position teleoperator."""

import math
from dataclasses import dataclass
from threading import Lock

from lerobot.common.control_utils import teleop_smooth_move_to, teleop_supports_feedback
from lerobot.robots import Robot
from lerobot.teleoperators import (  # noqa: F401 (register built-in position teleoperators for the CLI)
    TeleoperatorConfig,
    bi_openarm_leader,
    bi_rebot_102_leader,
    bi_so_leader,
    koch_leader,
    make_teleoperator_from_config,
    omx_leader,
    openarm_leader,
    rebot_102_leader,
    so_leader,
    xtrainer_leader,
)

from .base import HandoverRejectedError, InterventionController, Pose


@dataclass
class TeleoperatorSettings:
    teleop: TeleoperatorConfig
    # Maximum initial difference in each action's native units.
    alignment_tolerance: float | dict[str, float]
    follow_during_autonomy: bool = False

    def __post_init__(self) -> None:
        values = self.alignment_tolerance
        tolerances = values.values() if isinstance(values, dict) else [values]
        if not tolerances or any(not math.isfinite(t) or t < 0 for t in tolerances):
            raise ValueError("alignment_tolerance must contain finite non-negative tolerances")


class TeleoperatorIntervention(InterventionController):
    def __init__(self, robot: Robot, config: TeleoperatorSettings, *, make_teleop=None):
        self.robot = robot
        self.teleop = (make_teleop or make_teleoperator_from_config)(config.teleop)
        self._keys = tuple(robot.action_features)
        if not self._keys or self.teleop.action_features.keys() != robot.action_features.keys():
            raise ValueError("Teleoperator and robot must declare the same absolute action keys")
        tolerances = config.alignment_tolerance
        self._tolerances = (
            tolerances if isinstance(tolerances, dict) else dict.fromkeys(self._keys, tolerances)
        )
        if self._tolerances.keys() != robot.action_features.keys():
            raise ValueError("alignment_tolerance must cover every robot action key")
        self._lock = Lock()
        self._mode = "paused"
        self._expert: Pose | None = None
        self._follow = config.follow_during_autonomy
        self._feedback_active = False
        if self._follow and (
            not teleop_supports_feedback(self.teleop)
            or self.teleop.feedback_features.keys() != robot.action_features.keys()
        ):
            raise ValueError(
                "Following requires an actuated teleoperator with matching position feedback keys"
            )
        try:
            self.teleop.connect()
        except Exception:
            if self.teleop.is_connected:
                self.teleop.stop_on_fault()
            raise

    def _positions(self, sample: dict) -> Pose:
        if sample.keys() != self._tolerances.keys():
            raise ValueError("Joint sample keys do not match robot actions")
        pose = {key: float(sample[key]) for key in self._keys}
        if not all(math.isfinite(value) for value in pose.values()):
            raise ValueError("Non-finite joint position")
        return pose

    def _measured_positions(self) -> Pose:
        read = getattr(self.robot, "read_joint_positions", None)
        feedback = read() if callable(read) else self.robot.get_observation()
        return self._positions({key: feedback[key] for key in self._keys})

    def _require_mode(self, mode: str) -> None:
        if self._mode != mode:
            raise RuntimeError(f"Controller is {self._mode}, expected {mode}")

    def _outside_tolerance(self, measured: Pose, expert: Pose) -> Pose:
        errors = {key: abs(expert[key] - measured[key]) for key in self._keys}
        return {key: err for key, err in errors.items() if err > self._tolerances[key]}

    def prepare_autonomy(self) -> Pose:
        with self._lock:
            self._require_mode("paused")
            pose = self._measured_positions()
            self.seed_command(pose)
            if self._follow:
                expert = self._positions(self.teleop.get_action())
                self._feedback_active = True
                try:
                    if self._outside_tolerance(pose, expert):
                        teleop_smooth_move_to(self.teleop, pose)
                    else:
                        self.teleop.enable_torque()
                        self.teleop.send_feedback(pose)
                except Exception:
                    self._release_feedback()
                    raise
            self._mode = "policy"
            return pose

    def send_policy_action(self, action: Pose) -> Pose:
        with self._lock:
            self._require_mode("policy")
            if not self._feedback_active:
                return self.robot.send_action(action)
            try:
                issued = self.robot.send_action(action)
                self.teleop.send_feedback(self._measured_positions())
                return issued
            except Exception:
                self._hold()
                raise

    def _release_feedback(self) -> None:
        if self._feedback_active:
            self.teleop.disable_torque()
            self._feedback_active = False

    def _hold(self) -> Pose:
        self._mode = "paused"
        self._expert = None
        try:
            self._release_feedback()
        finally:
            pose = self._measured_positions()
            self.seed_command(pose)
            self.robot.send_action(pose)
        return pose

    def pause_computer_output(self) -> None:
        with self._lock:
            self._require_mode("policy")
            self._hold()

    def enter_correction(self) -> None:
        with self._lock:
            self._require_mode("paused")
            measured = self._measured_positions()
            expert = self._positions(self.teleop.get_action())
            outside = self._outside_tolerance(measured, expert)
            if outside:
                raise HandoverRejectedError(f"Teleoperator targets outside handover tolerance: {outside}")
            self._dispatch_expert(expert)
            self._mode = "expert"

    def _dispatch_expert(self, expert: Pose) -> None:
        # Record the operator target only after dispatch succeeds, even when the follower clips it.
        self.robot.send_action(expert.copy())
        self._expert = expert

    def step_correction(self) -> None:
        with self._lock:
            self._require_mode("expert")
            try:
                self._dispatch_expert(self._positions(self.teleop.get_action()))
            except Exception:
                self._hold()
                raise

    def read_expert_action(self) -> Pose:
        with self._lock:
            if self._expert is None:
                raise RuntimeError("No expert target has been dispatched")
            return self._expert.copy()

    def abort_to_paused(self) -> Pose:
        with self._lock:
            if self._mode == "closed":
                raise RuntimeError("Intervention controller is closed")
            return self._hold()

    def send_planned_action(self, action: Pose) -> Pose:
        with self._lock:
            self._require_mode("paused")
            send = getattr(self.robot, "send_action_planned", self.robot.send_action)
            return send(action)

    def read_reset_feedback(self, timeout_s: float) -> dict[str, Pose]:
        with self._lock:
            self._require_mode("paused")
            return {"robot": self._measured_positions()}

    def seed_command(self, pose: Pose) -> None:
        seed = getattr(self.robot, "seed_command", None)
        if seed is not None:
            seed(pose)

    def close(self) -> None:
        with self._lock:
            self._mode = "closed"
            self._expert = None
            if self.teleop.is_connected:
                try:
                    self._release_feedback()
                finally:
                    self.teleop.disconnect()

    def stop_on_fault(self) -> None:
        with self._lock:
            self._mode = "closed"
            self._expert = None
            if self.teleop.is_connected:
                try:
                    self._release_feedback()
                finally:
                    self.teleop.stop_on_fault()
