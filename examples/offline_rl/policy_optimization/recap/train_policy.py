"""Run only the independent RECAP policy trainer."""

import sys

from lerobot.rl.recap.policy_cli import main

if __name__ == "__main__":
    main(["train", *sys.argv[1:]])
