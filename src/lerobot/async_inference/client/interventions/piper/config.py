"""Configuration for the remote Piper dual-CAN intervention backend."""

from dataclasses import dataclass, field, fields, replace

from lerobot.robots.intervention.piper.config import PiperHardwareConfig as PiperHardwareConfig

from ..base import InterventionConfig, InterventionController, LegacyOptionGroup


@InterventionConfig.register_subclass("piper")
@dataclass
class PiperInterventionConfig(InterventionConfig):
    """Mirror both Piper arms during autonomy and switch the master to leader mode for correction."""

    legacy_client_options = LegacyOptionGroup(
        "hardware",
        {f"dagger_{f.name}": f.name for f in fields(PiperHardwareConfig) if f.name != "debug_command_timing"},
    )
    hardware: PiperHardwareConfig = field(default_factory=PiperHardwareConfig)

    def configure_client(self, client) -> None:
        if client.reset_gripper_open_position is None and client.robot.type == "piper_follower":
            client.reset_gripper_open_position = 0.07

    def make_controller(self, robot, client) -> InterventionController:
        from .controller import PiperInterventionController

        hardware = self.hardware
        if client.debug_rtc_diagnostics:
            hardware = replace(hardware, debug_command_timing=True)
        return PiperInterventionController(robot, hardware)
