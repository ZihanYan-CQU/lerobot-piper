"""A repeatable absolute-position input device for the simulation checks."""

from lerobot.teleoperators import Teleoperator
from lerobot.utils.errors import DeviceNotConnectedError


class ScriptedJointTeleop(Teleoperator):
    joint_keys: tuple[str, ...]

    def __init__(self, config):
        super().__init__(config)
        self._target = dict(zip(self.joint_keys, config.target, strict=True))
        self._connected = False

    @property
    def action_features(self):
        return dict.fromkeys(self.joint_keys, float)

    @property
    def feedback_features(self):
        return {}

    @property
    def is_connected(self):
        return self._connected

    @property
    def is_calibrated(self):
        return True

    def connect(self, calibrate=True):
        self._connected = True

    def configure(self):
        pass

    def calibrate(self):
        pass

    def get_action(self):
        if not self.is_connected:
            raise DeviceNotConnectedError(f"Connect {self.name} first")
        return self._target.copy()

    def send_feedback(self, feedback):
        pass

    def disconnect(self):
        self._connected = False
