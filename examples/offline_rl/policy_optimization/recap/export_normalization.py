"""Export ordinary PI05 numeric statistics with an explicit RECAP contract."""

import sys

from lerobot.rl.recap.policy_cli import main

if __name__ == "__main__":
    main(["export-normalization", *sys.argv[1:]])
