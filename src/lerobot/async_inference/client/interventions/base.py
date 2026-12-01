"""Control ownership for remote human intervention."""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import draccus

from lerobot.robots import Robot
from lerobot.robots.intervention.base import HandoverRejectedError, InterventionController, Pose

__all__ = [
    "HandoverRejectedError",
    "InterventionConfig",
    "InterventionController",
    "InterventionRobot",
    "LegacyOptionGroup",
    "Pose",
]

if TYPE_CHECKING:
    from ..configs.dagger import RobotClientDaggerConfig

logger = logging.getLogger(__name__)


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
