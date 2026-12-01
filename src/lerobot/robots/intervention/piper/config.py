"""Parameters for the two physical Piper CAN buses."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class PiperHardwareConfig:
    """SocketCAN, firmware checks and takeover tolerances on a pair of Piper arms."""

    master_can_name: str = "can_master"
    follower_can_name: str = "can_follower"
    # Maximum receive/send wait on the takeover bridge.
    bridge_receive_timeout_s: float = 0.01
    # Timeout for a fresh follower feedback frame.
    feedback_timeout_s: float = 1.0
    minimum_firmware: str = "1.8.9"
    require_safe_firmware: bool = True
    require_matching_firmware: bool = True
    require_master_enabled: bool = True
    master_enable_timeout_s: float = 5.0
    follower_first: bool = True
    debug_command_timing: bool = False
    handover_alignment_timeout_s: float = 2.0
    # Maximum absolute joint error at takeover, in radians.
    handover_joint_tolerance: float = 0.035
    # Maximum absolute gripper opening error at takeover, in metres.
    handover_gripper_tolerance: float = 0.001
    # Time both arms must stay aligned before enabling the correction bridge.
    handover_gripper_settle_s: float = 0.05

    def __post_init__(self) -> None:
        if not self.master_can_name:
            raise ValueError("master_can_name cannot be empty")
        if not self.follower_can_name:
            raise ValueError("follower_can_name cannot be empty")
        if self.master_can_name == self.follower_can_name:
            raise ValueError("master and follower must use different CAN interfaces")
        if self.bridge_receive_timeout_s <= 0:
            raise ValueError("bridge_receive_timeout_s must be positive")
        if self.feedback_timeout_s <= 0:
            raise ValueError("feedback_timeout_s must be positive")
        if self.master_enable_timeout_s <= 0:
            raise ValueError("master_enable_timeout_s must be positive")
        if self.handover_alignment_timeout_s <= 0:
            raise ValueError("handover_alignment_timeout_s must be positive")
        if self.handover_joint_tolerance <= 0:
            raise ValueError("handover_joint_tolerance must be positive")
        if self.handover_gripper_tolerance <= 0:
            raise ValueError("handover_gripper_tolerance must be positive")
        if self.handover_gripper_settle_s < 0:
            raise ValueError("handover_gripper_settle_s must be non-negative")
        _parse_firmware_version(self.minimum_firmware)


def _parse_firmware_version(value: str) -> tuple[int, ...]:
    """Parse variants such as ``S-V1.8-9`` and ``1.9.0`` for ordering."""

    match = re.search(r"(\d+)[._-](\d+)[._-](\d+)", value)
    if match is None:
        raise ValueError(f"cannot parse Piper firmware version {value!r}")
    return tuple(int(part) for part in match.groups())
