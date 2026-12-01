import threading
from contextlib import ExitStack, contextmanager

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.robots.robot import Robot
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from .config_xtrainer import ACTION_KEYS, GRIPPERS, SIDES, XTrainerConfig, pose_dict, read_settings
from .hardware import FollowerArm
from .sim_client import sim_request


class XTrainer(Robot):
    config_class = XTrainerConfig
    name = "xtrainer"
    gripper_action_keys = GRIPPERS

    def __init__(self, config: XTrainerConfig):
        super().__init__(config)
        self.config = config
        self.cameras = make_cameras_from_configs(config.cameras)
        self._arms = []
        self._cleanup = None
        self._last_target = None
        self._lock = threading.RLock()

    @property
    def action_features(self):
        return dict.fromkeys(ACTION_KEYS, float)

    @property
    def observation_features(self):
        return {**self.action_features, **{k: (c.height, c.width, 3) for k, c in self.config.cameras.items()}}

    @property
    def is_connected(self):
        return self._cleanup is not None

    @property
    def is_calibrated(self):
        return self.is_connected

    def calibrate(self):
        # Joint zeros live in the controller. Gripper endpoints come from the calibrated INI.
        self.read_joint_positions()

    def configure(self):
        pass

    def connect(self, calibrate=True):
        with self._lock, ExitStack() as cleanup:
            if self.is_connected:
                raise DeviceAlreadyConnectedError("X-Trainer is already connected")
            self._arms = []
            if self.config.sim_socket is None:
                settings = read_settings(self.config.settings_path)
                if settings["ROBOT_LEFT"]["ip"] == settings["ROBOT_RIGHT"]["ip"]:
                    raise ValueError("The two X-Trainer followers need distinct controller addresses")
                for side in SIDES:
                    arm = FollowerArm(settings, side, self.config)
                    cleanup.callback(arm.close)
                    self._arms.append(arm)
            for camera in self.cameras.values():
                camera.connect()
                cleanup.callback(camera.disconnect)
            self._last_target = self._measure()
            self._cleanup = cleanup.pop_all()

    def _measure(self):
        if self.config.sim_socket is not None:
            return pose_dict(sim_request(self.config.sim_socket, "observe", timeout=self.config.io_timeout_s))
        return pose_dict(value for arm in self._arms for value in arm.read())

    @contextmanager
    def _connected(self):
        with self._lock:
            if not self.is_connected:
                raise DeviceNotConnectedError("Connect X-Trainer before using it")
            yield

    def read_joint_positions(self):
        with self._connected():
            return self._measure()

    def joint_positions_from_observation(self, observation):
        return pose_dict(observation[key] for key in ACTION_KEYS)

    def get_observation(self):
        with self._connected():
            return {**self._measure(), **{k: cam.async_read() for k, cam in self.cameras.items()}}

    def send_action(self, action):
        with self._connected():
            if action.keys() != self.action_features.keys():
                raise ValueError("X-Trainer requires all fourteen named action targets")
            requested = pose_dict(action[key] for key in ACTION_KEYS)
            target = []
            for key, value in requested.items():
                if key in GRIPPERS:
                    target.append(min(1.0, max(0.0, value)))
                else:
                    limit = self.config.max_joint_step_rad
                    previous = self._last_target[key]
                    target.append(min(previous + limit, max(previous - limit, value)))
            try:
                if self.config.sim_socket is not None:
                    sent = sim_request(
                        self.config.sim_socket, "send", target=target, timeout=self.config.io_timeout_s
                    )
                else:
                    sent = self._arms[0].send(target[:7]) + self._arms[1].send(target[7:])
                self._last_target = pose_dict(sent)
            except Exception:
                self.disconnect()
                raise
            return self._last_target.copy()

    def seed_command(self, pose):
        with self._connected():
            self._last_target = pose_dict(pose[key] for key in ACTION_KEYS)

    def disconnect(self):
        with self._lock:
            cleanup, self._cleanup = self._cleanup, None
            self._arms.clear()
            self._last_target = None
            if cleanup is not None:
                cleanup.close()
