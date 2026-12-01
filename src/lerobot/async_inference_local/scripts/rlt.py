"""Launch local fixed-window RLT collection and optional online learning."""

from lerobot.robots import make_robot_from_config

from ..runtime.rlt import LocalRLT
from ..shared.rlt import LocalRLTConfig
from .deploy import run_cli, run_session


def run(config):
    """Start the local RLT robot session and its reward console."""
    runtime = LocalRLT(config, make_robot_from_config(config.robot))
    run_session(runtime, name="Local RLT", outcomes=("success", "failure", "truncate"))


def main():
    """Parse and run the standalone RLT configuration."""
    run_cli(LocalRLTConfig, run)


if __name__ == "__main__":
    main()
