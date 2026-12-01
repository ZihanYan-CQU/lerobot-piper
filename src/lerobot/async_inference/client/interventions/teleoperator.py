"""Remote configuration for an absolute-position teleoperator."""

from dataclasses import dataclass

from lerobot.robots.intervention.teleoperator import (
    TeleoperatorIntervention as PositionIntervention,
    TeleoperatorSettings,
)
from lerobot.teleoperators import make_teleoperator_from_config

from .base import InterventionConfig


@InterventionConfig.register_subclass("teleoperator")
@dataclass
class TeleoperatorInterventionConfig(TeleoperatorSettings, InterventionConfig):
    def make_controller(self, robot, client):
        return TeleoperatorIntervention(robot, self)


class TeleoperatorIntervention(PositionIntervention):
    def __init__(self, robot, config):
        super().__init__(robot, config, make_teleop=make_teleoperator_from_config)
