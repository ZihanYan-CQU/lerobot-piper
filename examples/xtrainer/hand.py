"""Read the virtual hands or enter seven absolute coordinates per hand (six radians, then opening)."""

import argparse
from pathlib import Path

from lerobot.robots.xtrainer.sim_client import sim_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--left", type=float, nargs=7)
    parser.add_argument("--right", type=float, nargs=7)
    args = parser.parse_args()
    for side in ("left", "right"):
        if (pose := getattr(args, side)) is not None:
            sim_request(args.socket, "set_hand", side=side, pose=pose)
    for method, label in (("observe", "followers"), ("leader", "hands")):
        values = sim_request(args.socket, method)
        print(f"{label}: left {[round(v, 4) for v in values[:7]]}, right {[round(v, 4) for v in values[7:]]}")


if __name__ == "__main__":
    main()
