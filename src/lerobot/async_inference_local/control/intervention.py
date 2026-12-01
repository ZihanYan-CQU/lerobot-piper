"""Local handover backends. The policy and recorder use the follower's action space."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import draccus

from lerobot.robots.intervention.panda import PandaPairIntervention, PandaPairSettings
from lerobot.robots.intervention.teleoperator import TeleoperatorIntervention, TeleoperatorSettings

from .piper_dagger import PiperDaggerController, PiperDaggerHardwareConfig


@dataclass
class LocalIntervention(draccus.ChoiceRegistry, ABC):
    """Select the handover controller for a connected follower."""

    def validate_robot(self, config):
        """Validate any robot-specific requirements before connection."""
        pass

    @abstractmethod
    def make_controller(self, robot, hardware):
        """Construct the controller after the follower has connected."""


@LocalIntervention.register_subclass("piper")
@dataclass
class PiperIntervention(LocalIntervention):
    """Control ownership through a pair of Piper CAN buses."""

    hardware: PiperDaggerHardwareConfig | None = None

    def validate_robot(self, config):
        """Check the follower type and the configured physical CAN route."""
        if config.robot.type != "piper_follower":
            raise ValueError("The default local DAgger intervention requires robot.type=piper_follower")
        if (self.hardware or config.hardware).follower_can_name != "can_follower":
            raise ValueError("The current Piper follower driver uses can_follower")

    def make_controller(self, robot, hardware):
        """Open the master-side Piper control path for the connected follower."""
        return PiperDaggerController(robot, self.hardware or hardware)


@LocalIntervention.register_subclass("teleoperator")
@dataclass
class PositionIntervention(TeleoperatorSettings, LocalIntervention):
    """Handover to an absolute-position teleoperator in follower coordinates."""

    def make_controller(self, robot, hardware):
        """Connect the selected teleoperator and verify its action contract."""
        return TeleoperatorIntervention(robot, self)


@LocalIntervention.register_subclass("mujoco_panda_pair")
@dataclass
class PandaIntervention(PandaPairSettings, LocalIntervention):
    """Handover between two simulated Panda arms."""

    def validate_robot(self, config):
        """Require a Panda follower for the matching simulated master."""
        if config.robot.type != "mujoco_panda":
            raise ValueError("mujoco_panda_pair requires a mujoco_panda follower")

    def make_controller(self, robot, hardware):
        """Build the master simulation for the connected follower."""
        return PandaPairIntervention(robot, self)
