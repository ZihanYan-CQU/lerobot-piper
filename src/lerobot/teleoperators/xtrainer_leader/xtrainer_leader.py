from contextlib import ExitStack
from threading import Lock

from lerobot.robots.xtrainer.config_xtrainer import ACTION_KEYS, pose_dict, read_settings
from lerobot.robots.xtrainer.sim_client import sim_request
from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from .config_xtrainer_leader import CALIBRATION_COMMAND, RAD_PER_TICK, XTrainerLeaderConfig
from .hardware import open_leader_hands


class XTrainerLeader(Teleoperator):
    config_class = XTrainerLeaderConfig
    name = "xtrainer_leader"

    def __init__(self, config: XTrainerLeaderConfig):
        super().__init__(config)
        self.config = config
        self._hands = []
        self._cleanup = None
        self._lock = Lock()
        self._feedback_state = "manual"

    @property
    def action_features(self):
        return dict.fromkeys(ACTION_KEYS, float)

    @property
    def feedback_features(self):
        return self.action_features

    @property
    def is_connected(self):
        return self._cleanup is not None

    @property
    def is_calibrated(self):
        # Connecting validates the physical calibration or opens the fixed-calibration simulation.
        return self.is_connected

    def connect(self, calibrate=True):
        """Use the existing Dobot calibration for both values of the shared calibrate flag."""
        with self._lock, ExitStack() as cleanup:
            if self.is_connected:
                raise DeviceAlreadyConnectedError("X-Trainer leaders are already connected")
            self._hands = []
            if self.config.sim_socket is not None:
                pose_dict(sim_request(self.config.sim_socket, "leader"))
            else:
                settings = read_settings(self.config.settings_path)
                self._hands = cleanup.enter_context(open_leader_hands(settings, self.config.position_address))
                self._feedback_state = "manual"  # Both newly opened buses confirmed torque-off.
            self._cleanup = cleanup.pop_all()

    def calibrate(self):
        if self.config.sim_socket is None:
            raise NotImplementedError(f"Use the standalone Dobot calibration tool. Run {CALIBRATION_COMMAND}")

    def configure(self):
        pass

    def get_action(self):
        with self._lock:
            if not self.is_connected:
                raise DeviceNotConnectedError("Connect the X-Trainer leaders before reading their positions")
            try:
                if self.config.sim_socket is not None:
                    return pose_dict(sim_request(self.config.sim_socket, "leader"))
                return pose_dict(v for hand in self._hands for v in hand.read())
            except BaseException:
                self._release()
                raise

    def send_feedback(self, feedback):
        if not feedback:
            return
        with self._lock:
            if not self.is_connected or self._feedback_state != "active":
                raise RuntimeError("Enable X-Trainer position feedback before sending a target")
            try:
                if feedback.keys() != self.action_features.keys():
                    raise ValueError("X-Trainer feedback requires all fourteen named positions")
                pose = list(pose_dict(feedback[key] for key in ACTION_KEYS).values())
                if not 0 <= pose[6] <= 1 or not 0 <= pose[13] <= 1:
                    raise ValueError("X-Trainer gripper openings must be in [0, 1]")
                if self.config.sim_socket is not None:
                    sim_request(self.config.sim_socket, "hand_feedback", pose=pose)
                else:
                    max_ticks = int(self.config.max_feedback_step_rad / RAD_PER_TICK)
                    # Read and validate both sides before writing either serial bus.
                    targets = [
                        hand.target_ticks(side, max_ticks)
                        for hand, side in zip(self._hands, (pose[:7], pose[7:]), strict=True)
                    ]
                    for hand, ticks in zip(self._hands, targets, strict=True):
                        hand.write(ticks)
            except BaseException:
                self._release()
                raise

    def enable_torque(self):
        with self._lock:
            if not self.is_connected:
                raise DeviceNotConnectedError("Connect the X-Trainer leaders before enabling feedback")
            if self._feedback_state == "active":
                return
            self._release()  # Retry an unconfirmed release before re-arming.
            self._feedback_state = "release_pending"
            try:
                if self.config.sim_socket is not None:
                    sim_request(self.config.sim_socket, "hand_control", active=True)
                else:
                    for hand in self._hands:
                        hand.check_position_modes()
                    holds = [hand.preload() for hand in self._hands]
                    for hand, hold in zip(self._hands, holds, strict=True):
                        hand.enable(hold)
                self._feedback_state = "active"
            except BaseException:
                self._release()
                raise

    def _release(self):
        if self._feedback_state == "manual":
            return
        self._feedback_state = "release_pending"
        if self.config.sim_socket is not None:
            sim_request(self.config.sim_socket, "hand_control", active=False)
        else:
            with ExitStack() as releases:
                for hand in self._hands:
                    releases.callback(hand.release)
        self._feedback_state = "manual"

    def disable_torque(self):
        with self._lock:
            if not self.is_connected and self._feedback_state != "manual":
                raise DeviceNotConnectedError("Reconnect the X-Trainer leaders to confirm torque release")
            self._release()

    def disconnect(self):
        with self._lock:
            if not self.is_connected:
                return
            try:
                self._release()
            finally:
                cleanup, self._cleanup = self._cleanup, None
                self._hands.clear()
                if cleanup is not None:
                    cleanup.close()
