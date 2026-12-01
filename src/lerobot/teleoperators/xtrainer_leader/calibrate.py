"""Measure both Dobot X-Trainer leader hands and save their offsets and trigger endpoints."""

import argparse
import codecs
import math
import os
import re
import stat
from configparser import ConfigParser
from pathlib import Path
from tempfile import TemporaryDirectory

from lerobot.robots.xtrainer.config_xtrainer import read_settings

from .config_xtrainer_leader import RAD_PER_TICK, TICKS_PER_TURN, XTrainerLeaderConfig
from .hardware import LeaderHand, open_leader_hands


def _capture_hand(hand: LeaderHand) -> dict[str, str]:
    pose = ", ".join(f"{math.degrees(q):.1f}" for q in hand.start_joints)
    input(f"{hand.name}: place joints 1–6 at [{pose}] degrees (start_joints), then press Enter: ")
    encoders = hand.read_encoder_ticks()
    offsets = [
        tick * RAD_PER_TICK - sign * reference
        for tick, sign, reference in zip(encoders[:6], hand.sign, hand.start_joints, strict=True)
    ]
    input(f"{hand.name}: fully CLOSE the teaching trigger and press Enter: ")
    closed_tick = hand.read_encoder_ticks()[-1]
    input(f"{hand.name}: fully OPEN the teaching trigger and press Enter: ")
    open_tick = hand.read_encoder_ticks()[-1]
    # The short trigger stroke may cross the encoder's 0/360-degree boundary.
    travel = math.remainder(open_tick - closed_tick, TICKS_PER_TURN)
    degrees_per_tick = 360 / TICKS_PER_TURN
    # Dobot's INI uses integer degrees. Round into the measured stroke so both stops are reachable.
    closed = (math.ceil if travel > 0 else math.floor)(closed_tick * degrees_per_tick)
    opened = (math.floor if travel > 0 else math.ceil)((closed_tick + travel) * degrees_per_tick)
    if (opened - closed) * travel <= 0:
        raise ValueError(f"{hand.name}: trigger endpoints too close; check its stroke and --position-address")
    return {
        "joint_offsets": ", ".join(map(str, offsets)),
        "gripper_config": f"{hand.ids[-1]}, {closed}, {opened}",
    }


def _update_options(text: str, changes: dict[str, dict[str, str]]) -> str:
    # ConfigParser.write() would discard the operator's comments throughout the shared INI.
    lines = text.splitlines(keepends=True)
    pending = {section: options.copy() for section, options in changes.items()}
    headers = {}
    indentation = {}
    section = None
    options = {}
    indent = None
    replacing = False
    for index, line in enumerate(lines):
        content = line.strip()
        if not content or content.startswith(("#", ";")):
            continue
        width = len(line) - len(line.lstrip())
        if indent is not None and width > indent:  # continuation of the previous option
            if replacing:
                lines[index] = ""
            continue
        replacing = False
        header = ConfigParser.SECTCRE.match(content)
        if header:
            section = header["header"]
            headers[section] = index
            options = pending.get(section, {})
            indent = None
            continue
        indent = width
        indentation.setdefault(section, line[:width])
        option = re.match(r"([^:=]+?)[ \t]*[:=][ \t]*", line)
        if option and (key := option[1].strip().lower()) in options:
            ending = line[len(line.rstrip("\r\n")) :]
            lines[index] = option[0] + options.pop(key) + ending
            replacing = True

    for section, missing in pending.items():
        if missing:
            index = headers[section]
            header = lines[index].rstrip("\r\n")
            ending = lines[index][len(header) :] or "\n"
            prefix = indentation.get(section, "")
            additions = "".join(f"{prefix}{key} = {value}{ending}" for key, value in missing.items())
            lines[index] = header + ending + additions
    return "".join(lines)


def _save_calibration(
    path: Path, connected_settings: ConfigParser, changes: dict[str, dict[str, str]]
) -> None:
    path = path.resolve(strict=True)
    original = path.read_bytes()
    encoding = "utf-8-sig" if original.startswith(codecs.BOM_UTF8) else "utf-8"
    text = original.decode(encoding)
    settings = ConfigParser(interpolation=None)
    settings.read_string(text)
    for section in changes:
        if not settings.has_section(section) or dict(settings[section]) != dict(connected_settings[section]):
            raise RuntimeError(f"{section} settings changed while connected. Reconnect before calibrating.")
    updated = _update_options(text, changes)
    saved = ConfigParser(interpolation=None)
    saved.read_string(updated)
    for section, options in changes.items():
        settings[section].update(options)
    if saved != settings:
        raise ValueError("Could not preserve the other Dobot settings while saving calibration")
    with TemporaryDirectory(dir=path.parent, prefix=".xtrainer-calibration-") as directory:
        temporary = Path(directory) / path.name
        with temporary.open("wb") as stream:
            stream.write(updated.encode(encoding))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(stat.S_IMODE(path.stat().st_mode))
        if path.read_bytes() != original:
            raise RuntimeError("Dobot settings changed during save. Retry calibration.")
        temporary.replace(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings-path", type=Path, required=True, help="Dobot settings INI to update")
    parser.add_argument(
        "--position-address",
        type=int,
        default=XTrainerLeaderConfig.position_address,
        help="Measured encoder register for the installed leader servos (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    config = XTrainerLeaderConfig(settings_path=args.settings_path, position_address=args.position_address)
    settings = read_settings(config.settings_path)
    with open_leader_hands(settings, config.position_address, raw_encoders=True) as hands:
        print("X-Trainer leader calibration. Both hands are torque-free. Press Ctrl-C to cancel.")
        changes = {hand.name: _capture_hand(hand) for hand in hands}
        _save_calibration(args.settings_path, settings, changes)
    print(f"Saved both hands' calibration to {args.settings_path}")


if __name__ == "__main__":
    main()
