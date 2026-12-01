"""Checked Dobot dashboard/motion I/O and measured Feetech gripper feedback."""

import math
import socket
from contextlib import ExitStack

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus


class DobotChannel:
    def __init__(self, host: str, port: int, timeout: float):
        self.socket = socket.create_connection((host, port), timeout)

    def command(self, command: str) -> str:
        self.socket.sendall(command.encode("ascii"))
        reply = bytearray()
        while b";" not in reply:
            block = self.socket.recv(4096)
            if not block or len(reply) + len(block) > 16384:
                raise ConnectionError(f"Incomplete Dobot response to {command.split('(')[0]}")
            reply.extend(block)
        status, separator, payload = reply.decode("ascii").strip().partition(",")
        if not separator or status.strip() != "0":
            raise RuntimeError(f"Dobot rejected {command.split('(')[0]}: {reply!r}")
        return payload

    def close(self) -> None:
        self.socket.close()


class FollowerArm:
    def __init__(self, settings, side, config):
        host = settings[f"ROBOT_{side.upper()}"]["ip"]
        jaw = settings[f"GRIPPER_{side.upper()}"]
        self.closed_tick, self.open_tick = (int(p.strip()) for p in jaw["pos"].split(","))
        if self.closed_tick == self.open_tick:
            raise ValueError(f"Identical {side} gripper calibration endpoints")
        # Dobot specifies the SMS/STS register layout and ID, without a particular servo model number.
        self.gripper = FeetechMotorsBus(
            jaw["port"], {"jaw": Motor(jaw.getint("id"), "sts_series", MotorNormMode.RANGE_0_100)}
        )
        self.servo_time = config.servo_time_s
        with ExitStack() as cleanup:
            self.dashboard = DobotChannel(host, 29999, config.io_timeout_s)
            cleanup.callback(self.dashboard.close)
            self.motion = DobotChannel(host, 30003, config.io_timeout_s)
            cleanup.callback(self.motion.close)
            cleanup.callback(self._close_gripper)
            self.gripper.connect(handshake=False)
            self.gripper.ping("jaw", raise_on_error=True)
            self.gripper.write("Torque_Limit", "jaw", 300, normalize=False)
            present = self.gripper.read("Present_Position", "jaw", normalize=False)
            self.gripper.write("Goal_Position", "jaw", present, normalize=False)
            self.gripper.write("Torque_Enable", "jaw", 1, normalize=False)
            cleanup.callback(self.dashboard.command, "DisableRobot()")
            self.dashboard.command("EnableRobot()")
            self.dashboard.command(f"SpeedFactor({config.speed_factor})")
            self.dashboard.command("StopDrag()")
            self._cleanup = cleanup.pop_all()

    def _close_gripper(self):
        if self.gripper.is_connected:
            self.gripper.disconnect(disable_torque=False)

    def read(self) -> list[float]:
        payload = self.dashboard.command("GetAngle()")
        angles, sep, _ = payload.removeprefix("{").partition("}")
        if not payload.startswith("{") or not sep:
            raise ValueError(f"Invalid GetAngle feedback: {payload!r}")
        joints = [math.radians(float(value)) for value in angles.split(",")]
        if len(joints) != 6 or not all(map(math.isfinite, joints)):
            raise ValueError(f"Incomplete GetAngle feedback: {payload!r}")
        ticks = self.gripper.read("Present_Position", "jaw", normalize=False)
        opening = (ticks - self.closed_tick) / (self.open_tick - self.closed_tick)
        return [*joints, min(1.0, max(0.0, opening))]

    def send(self, target: list[float]) -> list[float]:
        angles = ",".join(f"{math.degrees(value):.8f}" for value in target[:6])
        self.motion.command(f"ServoJ({angles},{self.servo_time},gain=500)")
        ticks = round(self.closed_tick + target[6] * (self.open_tick - self.closed_tick))
        self.gripper.write("Goal_Position", "jaw", ticks, normalize=False)
        return [*target[:6], (ticks - self.closed_tick) / (self.open_tick - self.closed_tick)]

    def close(self) -> None:
        self._cleanup.close()
