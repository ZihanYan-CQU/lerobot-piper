import math
from dataclasses import dataclass
from pathlib import Path

from lerobot.teleoperators.config import TeleoperatorConfig

TICKS_PER_TURN = 4096
RAD_PER_TICK = math.tau / TICKS_PER_TURN
CALIBRATION_COMMAND = f"python -m {__package__}.calibrate --settings-path /path/to/dobot_settings.ini"


@TeleoperatorConfig.register_subclass("xtrainer_leader")
@dataclass
class XTrainerLeaderConfig(TeleoperatorConfig):
    settings_path: Path | None = None
    sim_socket: Path | None = None
    # The Dobot reference driver reads 140. Use the actual encoder address for the installed firmware.
    position_address: int = 140
    # Maximum shaft movement from the fresh encoder reading per physical feedback command.
    max_feedback_step_rad: float = 0.17

    def __post_init__(self):
        if self.sim_socket is not None and self.settings_path is not None:
            raise ValueError("Select either sim_socket or settings_path")
        if not 0 <= self.position_address <= 65531:
            raise ValueError("Invalid Dynamixel position register")
        if not RAD_PER_TICK <= self.max_feedback_step_rad <= math.pi:
            raise ValueError("max_feedback_step_rad must be between one encoder tick and pi radians")
