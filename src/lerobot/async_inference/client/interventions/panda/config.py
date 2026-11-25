"""Remote handover between two independently simulated Panda arms."""

import math
from dataclasses import dataclass

from ..base import InterventionConfig, InterventionController


@InterventionConfig.register_subclass("mujoco_panda_pair")
@dataclass
class PandaPairInterventionConfig(InterventionConfig):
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

    def configure_client(self, client) -> None:
        if client.robot.type != "mujoco_panda":
            raise ValueError("mujoco_panda_pair requires a mujoco_panda follower")

    def make_controller(self, robot, client) -> InterventionController:
        from .controller import PandaPairIntervention

        return PandaPairIntervention(robot, self)
