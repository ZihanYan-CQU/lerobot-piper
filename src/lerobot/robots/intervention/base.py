"""Exclusive policy/expert ownership of a follower robot."""

from abc import ABC, abstractmethod
from typing import ClassVar

Pose = dict[str, float]


class HandoverRejectedError(RuntimeError):
    """A recoverable refusal. The controller has already established a paused state."""

    operator_message = "接管未开启，未采集数据，仍处于暂停。可在检查操作设备后重试。"


class InterventionController(ABC):
    """Coordinate one follower and its source of expert actions in the follower's action space."""

    # Each named device must supply a complete measured pose on every reset check.
    reset_feedback_sources: ClassVar[tuple[str, ...]] = ("robot",)

    @abstractmethod
    def prepare_autonomy(self) -> Pose:
        """Give control to the policy and return measured positions for interpolation."""

    @abstractmethod
    def send_policy_action(self, action: Pose) -> Pose:
        """Dispatch a policy target and return the command issued to the follower."""

    @abstractmethod
    def pause_computer_output(self) -> None:
        """Stop policy output and establish a paused state before accepting an intervention."""

    @abstractmethod
    def enter_correction(self) -> None:
        """Establish exclusive expert control and a valid first expert sample, or raise."""

    @abstractmethod
    def step_correction(self) -> None:
        """Advance software teleoperation or check the health of an independent hardware bridge."""

    @abstractmethod
    def read_expert_action(self) -> Pose:
        """Read the expert target in robot coordinates without advancing or actuating the robot."""

    def leave_correction(self) -> Pose:
        return self.abort_to_paused()

    @abstractmethod
    def abort_to_paused(self) -> Pose:
        """Revoke expert control, hold the follower, and return its measured positions."""

    @abstractmethod
    def send_planned_action(self, action: Pose) -> Pose:
        """Send a reset waypoint while autonomous and expert dispatch are suspended."""

    @abstractmethod
    def read_reset_feedback(self, timeout_s: float) -> dict[str, Pose]:
        """Read fresh positions for every device this backend must verify, or raise."""

    def seed_command(self, pose: Pose) -> None:
        """Seed a backend's optional command filter from measured positions."""
        return None

    @abstractmethod
    def close(self) -> None:
        """Release controller-owned resources. The client owns the follower's lifetime."""

    @abstractmethod
    def stop_on_fault(self) -> None:
        """Release controller resources through a fault stop without commanding a return motion."""
