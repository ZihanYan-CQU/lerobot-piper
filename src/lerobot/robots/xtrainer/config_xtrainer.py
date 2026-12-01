import math
from configparser import ConfigParser
from dataclasses import dataclass, field
from pathlib import Path

from lerobot.cameras import CameraConfig
from lerobot.robots.config import RobotConfig

SIDES = ("left", "right")
JOINTS = tuple(f"joint{i}.pos" for i in range(1, 7))
ARM_KEYS = (*JOINTS, "gripper.pos")
ACTION_KEYS = tuple(f"{side}_{key}" for side in SIDES for key in ARM_KEYS)
GRIPPERS = tuple(f"{side}_gripper.pos" for side in SIDES)


def read_settings(path: Path | None) -> ConfigParser:
    if path is None:
        raise ValueError("Set settings_path to your Dobot settings INI, or set sim_socket")
    settings = ConfigParser(interpolation=None)
    with path.open(encoding="utf-8-sig") as stream:
        settings.read_file(stream)
    return settings


def pose_dict(values) -> dict[str, float]:
    pose = dict(zip(ACTION_KEYS, map(float, values), strict=True))
    if not all(math.isfinite(v) for v in pose.values()):
        raise ValueError("Non-finite X-Trainer pose")
    return pose


@RobotConfig.register_subclass("xtrainer")
@dataclass
class XTrainerConfig(RobotConfig):
    settings_path: Path | None = None  # Calibrated Dobot dobot_settings.ini on the robot PC.
    sim_socket: Path | None = None  # Local socket of the separately running Dobot simulation.
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    io_timeout_s: float = 2.0
    servo_time_s: float = 0.03
    max_joint_step_rad: float = 0.17
    speed_factor: int = 20

    def __post_init__(self):
        super().__post_init__()
        if self.sim_socket is not None and self.settings_path is not None:
            raise ValueError("Select either sim_socket or settings_path")
        if self.cameras.keys() & set(ACTION_KEYS):
            raise ValueError("X-Trainer camera names must be distinct from joint feedback keys")
        for value in (self.io_timeout_s, self.servo_time_s, self.max_joint_step_rad):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("X-Trainer timeouts and step limits must be finite and positive")
        if not 1 <= self.speed_factor <= 100:
            raise ValueError("speed_factor must be between 1 and 100")

    def validate_reset_gripper_open_position(self, position: float) -> None:
        if not 0 <= position <= 1:
            raise ValueError("X-Trainer grippers use normalized opening in [0, 1]")
