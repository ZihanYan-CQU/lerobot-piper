# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
"""Explicit RECAP value-training entry point."""

import sys

from lerobot.rl.recap.cli import main

if __name__ == "__main__":
    main(["train-value", *sys.argv[1:]])
