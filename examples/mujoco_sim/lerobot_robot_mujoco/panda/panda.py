"""LeRobot devices for the MuJoCo Menagerie Franka Emika Panda."""

import math
import time
from pathlib import Path
from threading import Lock

import mujoco
import numpy as np

from lerobot.robots import Robot
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..scripted_teleop import ScriptedJointTeleop
from .config_panda import (
    ARM_JOINTS,
    MAX_GRIPPER_WIDTH,
    PandaMujocoConfig,
    ScriptedPandaTeleopConfig,
    default_panda_model_path,
)


class PandaMujoco(Robot):
    config_class = PandaMujocoConfig
    name = "mujoco_panda"

    def __init__(self, config: PandaMujocoConfig):
        super().__init__(config)
        self.config = config
        self.gripper_action_keys = (config.action_keys[-1],)
        self._observation_keys = config.observation_keys or config.action_keys
        self._lock = Lock()
        self._data: mujoco.MjData | None = None
        self._viewer = None

    @property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(self.config.action_keys, float)

    @property
    def observation_features(self) -> dict[str, type]:
        return dict.fromkeys(self._observation_keys, float)

    @property
    def is_connected(self) -> bool:
        return self._data is not None

    @property
    def is_calibrated(self) -> bool:
        return self.is_connected

    @property
    def data(self) -> mujoco.MjData:
        if self._data is None:
            raise DeviceNotConnectedError("Connect the virtual Panda first")
        return self._data

    def connect(self, calibrate: bool = True) -> None:
        with self._lock:
            if self.is_connected:
                raise DeviceAlreadyConnectedError("The virtual Panda is already connected")
            path = Path(self.config.model_path or default_panda_model_path())
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. Run 'mujoco-sim prepare --robot panda'.")
            model = mujoco.MjModel.from_xml_path(str(path))
            # Advance one exact control period with steps no larger than the original MJCF timestep.
            self._substeps = math.ceil(1 / (self.config.control_hz * model.opt.timestep))
            model.opt.timestep = 1 / (self.config.control_hz * self._substeps)
            self._arm_qpos = [model.joint(name).qposadr[0] for name in ARM_JOINTS]
            self._finger_qpos = [model.joint(f"finger_joint{i}").qposadr[0] for i in (1, 2)]
            self._arm_ctrl = [model.actuator(f"actuator{i}").id for i in range(1, 8)]
            self._hand_ctrl = model.actuator("actuator8").id
            self._limits = np.vstack((model.actuator_ctrlrange[self._arm_ctrl], [0.0, MAX_GRIPPER_WIDTH]))
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
            mujoco.mj_forward(model, data)
            if self.config.viewer:
                import glfw
                from mujoco.viewer import launch_passive

                # launch_passive starts a thread and waits for its window. Report a missing
                # display here so a headless client does not block waiting for that thread.
                if not glfw.init():
                    raise RuntimeError("The Panda viewer requires a working graphical display")
                self._viewer = launch_passive(model, data)
            self.model = model
            self._data = data

    def configure(self) -> None:
        pass

    def calibrate(self) -> None:
        pass

    def get_observation(self) -> dict[str, float]:
        with self._lock:
            qpos = self.data.qpos
            state = [*qpos[self._arm_qpos], qpos[self._finger_qpos].sum()]
            return dict(zip(self._observation_keys, map(float, state), strict=True))

    def joint_positions_from_observation(self, observation: dict[str, float]) -> dict[str, float]:
        return {
            action: observation[feedback]
            for action, feedback in zip(self.config.action_keys, self._observation_keys, strict=True)
        }

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        with self._lock:
            issued = self._set_targets_unlocked(action)
            self._advance_unlocked()
            return issued

    def set_operator_target(self, action: dict[str, float]) -> None:
        """Set actuator inputs, like the viewer's Control panel. The control loop advances physics."""
        with self._lock:
            self._set_targets_unlocked(action)

    def _set_targets_unlocked(self, action: dict[str, float]) -> dict[str, float]:
        data = self.data
        if action.keys() != self.action_features.keys():
            raise ValueError(f"Panda action must have these keys: {self.config.action_keys}")
        target = np.asarray([action[key] for key in self.config.action_keys], dtype=float)
        if target.shape != (len(self.config.action_keys),) or not np.isfinite(target).all():
            raise ValueError("Panda targets must be finite scalars")
        issued = np.clip(target, self._limits[:, 0], self._limits[:, 1])
        data.ctrl[self._arm_ctrl] = issued[:-1]
        # Menagerie's tendon servo maps 0..255 to 0..0.04 m per finger.
        data.ctrl[self._hand_ctrl] = np.interp(
            issued[-1], self._limits[-1], self.model.actuator_ctrlrange[self._hand_ctrl]
        )
        return dict(zip(self.config.action_keys, map(float, issued), strict=True))

    def advance_with_current_controls(self) -> None:
        """Advance one physical control period using the current MuJoCo actuator inputs."""
        with self._lock:
            self._advance_unlocked()

    def _advance_unlocked(self) -> None:
        mujoco.mj_step(self.model, self.data, nstep=self._substeps)
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()

    def disconnect(self) -> None:
        with self._lock:
            viewer = self._viewer
            if viewer is not None:
                if viewer.is_running():
                    viewer.close()
                # close() only signals the render thread. Let it release the model and GLFW
                # window before the CLI exits and the interpreter tears down the GL driver.
                deadline = time.monotonic() + 5
                try:
                    while viewer.m is not None:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("MuJoCo viewer did not release the Panda model")
                        time.sleep(0.01)
                except mujoco.UnexpectedError:
                    # The native viewer can finish teardown between handle lookups.
                    pass
                self._viewer = None
            self._data = None


class ScriptedPandaTeleop(ScriptedJointTeleop):
    config_class = ScriptedPandaTeleopConfig
    name = "scripted_panda"

    def __init__(self, config: ScriptedPandaTeleopConfig):
        self.joint_keys = config.action_keys
        super().__init__(config)
