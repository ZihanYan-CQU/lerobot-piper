"""Remote handover between two independently simulated Panda arms."""

from dataclasses import dataclass

from lerobot.robots.intervention.panda import PandaPairSettings

from ..base import InterventionConfig, InterventionController


@InterventionConfig.register_subclass("mujoco_panda_pair")
@dataclass
class PandaPairInterventionConfig(PandaPairSettings, InterventionConfig):
    def configure_client(self, client) -> None:
        if client.robot.type != "mujoco_panda":
            raise ValueError("mujoco_panda_pair requires a mujoco_panda follower")

    def make_controller(self, robot, client) -> InterventionController:
        from .controller import PandaPairIntervention

        return PandaPairIntervention(robot, self)
