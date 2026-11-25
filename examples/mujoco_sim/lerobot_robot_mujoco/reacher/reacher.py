"""Two-joint MuJoCo follower and absolute-position teleoperator for remote deployment checks."""

from importlib.resources import files
from threading import Lock

import mujoco
import numpy as np

from lerobot.robots import Robot
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..scripted_teleop import ScriptedJointTeleop
from .config_reacher import JOINT_KEYS, ReacherConfig, ScriptedReacherTeleopConfig


class Reacher(Robot):
    """Position servo over the two torque motors in Gymnasium's bundled Reacher XML."""

    config_class = ReacherConfig
    name = "mujoco_reacher"
    target_limit = 0.18  # radians

    def __init__(self, config: ReacherConfig):
        super().__init__(config)
        self._lock = Lock()
        self._data: mujoco.MjData | None = None

    @property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(JOINT_KEYS, float)

    @property
    def observation_features(self) -> dict[str, type]:
        return self.action_features

    @property
    def is_connected(self) -> bool:
        return self._data is not None

    @property
    def is_calibrated(self) -> bool:
        return self.is_connected

    @property
    def data(self) -> mujoco.MjData:
        if self._data is None:
            raise DeviceNotConnectedError("Connect the virtual Reacher first")
        return self._data

    def connect(self, calibrate: bool = True) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError("The virtual Reacher is already connected")
        asset = files("gymnasium").joinpath("envs", "mujoco", "assets", "reacher.xml")
        self.model = mujoco.MjModel.from_xml_string(asset.read_text(encoding="utf-8"))
        self.model.opt.timestep = 1 / 240
        self._data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

    def configure(self) -> None:
        pass

    def calibrate(self) -> None:
        pass

    def get_observation(self) -> dict[str, float]:
        # The other two coordinates in this model position the target marker.
        with self._lock:
            return dict(zip(JOINT_KEYS, map(float, self.data.qpos[:2]), strict=True))

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        requested = np.array([action[key] for key in JOINT_KEYS], dtype=float)
        if not np.isfinite(requested).all():
            raise ValueError("Non-finite Reacher target")
        target = np.clip(requested, -self.target_limit, self.target_limit)
        with self._lock:
            data = self.data
            # One 60 Hz motor tick, with feedback at each physics substep.
            for _ in range(4):
                torque = 45 * (target - data.qpos[:2]) - 8 * data.qvel[:2]
                data.ctrl[:] = np.clip(torque / self.model.actuator_gear[:, 0], -1, 1)
                mujoco.mj_step(self.model, data)
        return dict(zip(JOINT_KEYS, map(float, target), strict=True))

    def disconnect(self) -> None:
        with self._lock:
            self._data = None


class ScriptedReacherTeleop(ScriptedJointTeleop):
    """A repeatable expert target in the Reacher's two joint coordinates (radians)."""

    config_class = ScriptedReacherTeleopConfig
    name = "scripted_reacher"
    joint_keys = JOINT_KEYS
