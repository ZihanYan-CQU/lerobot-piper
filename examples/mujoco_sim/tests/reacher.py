"""Manual test driver for deterministic, single-tick intervention tests."""

from lerobot_robot_mujoco.reacher.config_reacher import JOINT_KEYS, ReacherConfig as ReacherConfig
from lerobot_robot_mujoco.reacher.reacher import Reacher

from lerobot.async_inference.client.interventions import InterventionController


class ScriptedOperator(InterventionController):
    """Give the policy and the scripted operator exclusive access to the same simulated joints."""

    # The client creates its follower during construction. The test binds it before starting a rollout.
    robot: Reacher

    def __init__(self):
        self.mode = "paused"
        self._expert_target: dict[str, float] = {}

    def prepare_autonomy(self) -> dict[str, float]:
        self.mode = "policy"
        return self.robot.get_observation()

    def send_policy_action(self, target: dict[str, float]) -> dict[str, float]:
        assert self.mode == "policy"
        return self.robot.send_action(target)

    def pause_computer_output(self) -> None:
        self.mode = "paused"

    def enter_correction(self) -> None:
        assert self.mode == "paused"
        self._expert_target = self.robot.get_observation()
        self.mode = "operator"

    def step_correction(self) -> None:
        assert self.mode == "operator"

    def send_planned_action(self, target):
        assert self.mode == "paused"
        return self.robot.send_action(target)

    def read_reset_feedback(self, timeout_s):
        return {"robot": self.robot.read_joint_positions()}

    def stop_on_fault(self) -> None:
        self.close()

    def operate(self, target: tuple[float, float]) -> dict[str, float]:
        assert self.mode == "operator"
        command = dict(zip(JOINT_KEYS, target, strict=True))
        applied = self.robot.send_action(command)
        # The expert reader samples the leader's target, independently of follower servo limits.
        self._expert_target = command
        return applied

    def read_expert_action(self) -> dict[str, float]:
        assert self.mode == "operator"
        return self._expert_target.copy()

    def leave_correction(self) -> dict[str, float]:
        assert self.mode == "operator"
        return self.abort_to_paused()

    def abort_to_paused(self) -> dict[str, float]:
        self.mode = "paused"
        return self.robot.get_observation()

    def close(self) -> None:
        self.mode = "closed"
