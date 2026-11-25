"""Control ownership for remote human intervention."""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import draccus

from lerobot.robots import Robot

if TYPE_CHECKING:
    from ..configs.dagger import RobotClientDaggerConfig

Pose = dict[str, float]
logger = logging.getLogger(__name__)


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


@dataclass(frozen=True)
class LegacyOptionGroup:
    section: str
    fields: dict[str, str]

    def translate(self, aliases: dict) -> dict:
        return {field: aliases[alias] for alias, field in self.fields.items() if alias in aliases}


@dataclass
class InterventionConfig(draccus.PluginRegistry, ABC, discover_packages_path=__package__):
    """Discover each built-in backend's configuration in its own module or package."""

    # Optional aliases for configurations predating the registered backend.
    legacy_client_options: ClassVar[LegacyOptionGroup | None] = None

    def to_dict(self) -> dict:
        return draccus.encode(self, declared_type=InterventionConfig)

    def configure_client(self, client: "RobotClientDaggerConfig") -> None:
        """Apply any backend-specific deployment defaults and validate them before connection."""
        return None

    @abstractmethod
    def make_controller(self, robot: Robot, client: "RobotClientDaggerConfig") -> InterventionController:
        """Build the controller for the connected follower."""


class InterventionRobot:
    """Expose follower observations and route all deployment writes through the selected controller."""

    def __init__(self, follower_robot: Robot, controller: InterventionController):
        self._follower_robot = follower_robot
        self._controller = controller
        self._disconnected = False

    def __getattr__(self, name: str):
        return getattr(self._follower_robot, name)

    def send_action(self, action: Pose) -> Pose:
        return self._controller.send_policy_action(action)

    def send_action_planned(self, action: Pose) -> Pose:
        return self._controller.send_planned_action(action)

    def seed_command(self, pose: Pose) -> None:
        self._controller.seed_command(pose)

    def disconnect(self) -> None:
        if self._disconnected:
            return
        self._disconnected = True
        try:
            self._controller.abort_to_paused()
        except Exception:
            logger.exception("Could not establish paused state during shutdown")
        try:
            self._controller.close()
        finally:
            self._follower_robot.disconnect()

    def stop_on_fault(self) -> None:
        if self._disconnected:
            return
        self._disconnected = True
        try:
            self._controller.stop_on_fault()
        finally:
            self._follower_robot.stop_on_fault()
