"""Dobot master hand encoder and Dynamixel Protocol 2 position feedback."""

import math
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, NamedTuple

from lerobot.motors.encoding_utils import decode_twos_complement
from lerobot.robots.xtrainer.config_xtrainer import SIDES
from lerobot.utils.import_utils import _dynamixel_sdk_available, require_package

from .config_xtrainer_leader import CALIBRATION_COMMAND, RAD_PER_TICK, TICKS_PER_TURN

if TYPE_CHECKING or _dynamixel_sdk_available:
    import dynamixel_sdk as dxl

GOAL_POSITION = 116
TORQUE_ENABLE = 64


class _SingleTurnRange(NamedTuple):
    minimum: int
    maximum: int
    homing_offset: int


def _numbers(section, name, kind, count):
    result = [kind(value.strip()) for value in section[name].split(",")]
    if len(result) != count or not all(map(math.isfinite, result)):
        raise ValueError(f"{section.name}.{name} needs {count} finite values")
    return result


def _read_calibration(section):
    try:
        offsets = _numbers(section, "joint_offsets", float, 6)
        _, closed, opened = _numbers(section, "gripper_config", int, 3)
        if closed == opened:
            raise ValueError("identical trigger endpoints")
    except (KeyError, ValueError) as exc:
        raise ValueError(
            f"{section.name} needs a calibrated Dobot INI ({exc}). Run {CALIBRATION_COMMAND}"
        ) from exc
    return offsets, (math.radians(closed), math.radians(opened))


@contextmanager
def open_leader_hands(settings, position_address, *, raw_encoders=False):
    sections = [settings[f"HAND_{side.upper()}"] for side in SIDES]
    if sections[0]["port"] == sections[1]["port"]:
        raise ValueError("The two X-Trainer leaders need distinct serial ports")
    # Validate both hands before touching either port. Only the setup tool needs raw encoders.
    hands = [LeaderHand(section, position_address, raw_encoders=raw_encoders) for section in sections]
    with ExitStack() as ports:
        for hand in hands:
            ports.enter_context(hand.connected())
        yield hands


class LeaderHand:
    def __init__(self, section, position_address, *, raw_encoders=False):
        require_package("dynamixel-sdk", extra="dynamixel", import_name="dynamixel_sdk")
        self.name = section.name
        self.ids = _numbers(section, "joint_ids", int, 6)
        try:
            grip_id = int(section.get("gripper_config", "").split(",", 1)[0])
        except ValueError as exc:
            raise ValueError(
                f"{self.name}.gripper_config must start with the teaching trigger servo ID"
            ) from exc
        self.ids.append(grip_id)
        self.all_ids = [*self.ids, section.getint("append_id")]
        if len(set(self.all_ids)) != 8 or any(not 0 <= motor <= dxl.MAX_ID for motor in self.all_ids):
            raise ValueError(f"{self.name}: expected eight distinct unicast servo IDs")
        self.sign = _numbers(section, "joint_signs", int, 6)
        if any(s not in (-1, 1) for s in self.sign):
            raise ValueError(f"{self.name}.joint_signs must contain +1 or -1")
        self.start_joints = _numbers(section, "start_joints", float, 6)
        self.reference = self.start_joints
        self.offset, self.gripper_range = (None, None) if raw_encoders else _read_calibration(section)
        self.baud_rate = section.getint("baud_rate")
        self.address = position_address
        self.port = dxl.PortHandler(section["port"])
        self.packet = dxl.PacketHandler(2.0)
        self.reader = dxl.GroupSyncRead(self.port, self.packet, position_address, 4)
        self.goal_reader = dxl.GroupSyncRead(self.port, self.packet, GOAL_POSITION, 4)
        self.writer = dxl.GroupSyncWrite(self.port, self.packet, GOAL_POSITION, 4)
        for motor in self.ids:
            if not self.reader.addParam(motor) or not self.goal_reader.addParam(motor):
                raise ValueError(f"Cannot register {self.name} encoder {motor}")
        self._limits: list[_SingleTurnRange | None] = []

    @contextmanager
    def connected(self):
        with ExitStack() as cleanup:
            if not self.port.openPort():
                raise ConnectionError(f"Could not open {self.name}")
            cleanup.callback(self.port.closePort)
            if not self.port.setBaudRate(self.baud_rate):
                raise ConnectionError(f"Could not set baud rate for {self.name}")
            self._needs_release = True
            cleanup.callback(self.release)
            self.release()
            ticks = self.read_encoder_ticks()
            if self.offset is not None:
                self._decode(ticks)
            yield self

    def _ticks(self, reader, address):
        if reader.txRxPacket() != dxl.COMM_SUCCESS:
            raise ConnectionError(f"{self.name} failed to read register {address}")
        ticks = []
        for motor in self.ids:
            if not reader.isAvailable(motor, address, 4):
                raise ConnectionError(f"Missing X-Trainer leader encoder {motor} at register {address}")
            ticks.append(decode_twos_complement(reader.getData(motor, address, 4), 4))
        return ticks

    def read_encoder_ticks(self):
        return self._ticks(self.reader, self.address)

    def _gripper_angle(self, ticks):
        angle = ticks * RAD_PER_TICK
        closed, opened = self.gripper_range
        if abs(opened - closed) < math.tau:
            middle = (closed + opened) / 2
            angle = middle + math.remainder(angle - middle, math.tau)
        return angle

    def _decode(self, ticks):
        joints = []
        for tick, offset, sign, near in zip(ticks[:6], self.offset, self.sign, self.reference, strict=True):
            angle = (tick * RAD_PER_TICK - offset) * sign
            joints.append(near + math.remainder(angle - near, math.tau))
        self.reference = joints
        closed, opened = self.gripper_range
        opening = (self._gripper_angle(ticks[-1]) - closed) / (opened - closed)
        return [*joints, min(1.0, max(0.0, opening))]

    def read(self):
        return self._decode(self.read_encoder_ticks())

    def _read_register(self, motor, address, size):
        value, result, error = self.packet.readTxRx(self.port, motor, address, size)
        if result != dxl.COMM_SUCCESS or error or len(value) != size:
            raise ConnectionError(f"{self.name} motor {motor} read {address} failed: {result}, {error}")
        return int.from_bytes(value, "little")

    def _position_limits(self, motor):
        mode = self._read_register(motor, 11, 1)
        if mode == 3:  # Single-turn position mode uses the servo's configured min/max stops.
            maximum = self._read_register(motor, 48, 4)
            minimum = self._read_register(motor, 52, 4)
            if not 0 <= minimum < maximum < TICKS_PER_TURN:
                raise ValueError(f"{self.name} motor {motor}: invalid position limits {minimum}, {maximum}")
            offset = decode_twos_complement(self._read_register(motor, 20, 4), 4)
            return _SingleTurnRange(minimum, maximum, offset)
        if mode in (4, 5):  # Extended and current-based position modes accept signed goal counts.
            return None
        raise ValueError(f"{self.name} motor {motor} requires position control, found operating mode {mode}")

    def _native_ticks(self, measured):
        # Torque-on in position mode resets the turn count before adding the firmware's homing offset.
        return [
            tick if limit is None else (tick - limit.homing_offset) % TICKS_PER_TURN + limit.homing_offset
            for tick, limit in zip(measured, self._limits, strict=True)
        ]

    def _check_limits(self, ticks):
        for motor, tick, limit in zip(self.ids, ticks, self._limits, strict=True):
            low, high = (limit.minimum, limit.maximum) if limit is not None else (-(1 << 31), (1 << 31) - 1)
            if not low <= tick <= high:
                raise ValueError(f"{self.name} motor {motor} goal {tick} outside [{low}, {high}]")

    def check_position_modes(self):
        self._limits = [self._position_limits(motor) for motor in self.ids]

    def preload(self):
        measured = self.read_encoder_ticks()
        self._decode(measured)
        hold = self._native_ticks(measured)
        self._check_limits(hold)
        self._needs_release = True
        self.write(hold)
        return hold

    def target_ticks(self, pose, max_step_ticks):
        measured = self.read_encoder_ticks()
        joints = self._decode(measured)
        # The decoded angle already includes the encoder's turn relative to start_joints.
        # Preserve absolute targets: wrapping this difference can reverse a legal long move.
        deltas = [
            sign * (target - current)
            for target, current, sign in zip(pose[:6], joints[:6], self.sign, strict=True)
        ]
        closed, opened = self.gripper_range
        deltas.append(closed + pose[-1] * (opened - closed) - self._gripper_angle(measured[-1]))
        current_ticks = self._native_ticks(measured)
        steps = [round(delta / RAD_PER_TICK) for delta in deltas]
        self._check_limits([tick + step for tick, step in zip(current_ticks, steps, strict=True)])
        return [
            tick + min(max_step_ticks, max(-max_step_ticks, step))
            for tick, step in zip(current_ticks, steps, strict=True)
        ]

    def write(self, ticks):
        try:
            for motor, tick in zip(self.ids, ticks, strict=True):
                if not self.writer.addParam(motor, tick.to_bytes(4, "little", signed=True)):
                    raise RuntimeError(f"{self.name} could not stage target for motor {motor}")
            if self.writer.txPacket() != dxl.COMM_SUCCESS:
                raise ConnectionError(f"{self.name} failed to transmit goal positions")
        finally:
            self.writer.clearParam()
        # Broadcast writes have no acknowledgement. Check what every servo actually latched.
        if self._ticks(self.goal_reader, GOAL_POSITION) != ticks:
            raise ConnectionError(f"{self.name} goal position readback differs from the transmitted targets")

    def _torque(self, motor, enabled):
        result, error = self.packet.write1ByteTxRx(self.port, motor, TORQUE_ENABLE, int(enabled))
        if result != dxl.COMM_SUCCESS or error:
            raise ConnectionError(f"{self.name} motor {motor} torque write failed: {result}, {error}")
        if self._read_register(motor, TORQUE_ENABLE, 1) != int(enabled):
            raise ConnectionError(f"{self.name} motor {motor} torque readback differs from requested state")

    def enable(self, hold):
        # Only the six calibrated axes and the calibrated trigger receive position goals.
        self._needs_release = True
        # The operator may have moved this unpowered hand while the other bus was being prepared.
        current = self._native_ticks(self.read_encoder_ticks())
        if current != hold:
            self._check_limits(current)
            self.write(current)
        for motor in self.ids:
            self._torque(motor, True)

    def release(self):
        if self._needs_release:
            # Attempt every ID even if one servo is unreachable. A failed release is retried on cleanup.
            with ExitStack() as releases:
                for motor in self.all_ids:
                    releases.callback(self._torque, motor, False)
            self._needs_release = False
