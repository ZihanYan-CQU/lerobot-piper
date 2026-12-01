"""Explicit RECAP CLI; reuse the local runtime with an independent engine factory."""

from __future__ import annotations

from lerobot.robots import make_robot_from_config

from ..inference.engine_recap import LocalRecapEngine
from ..runtime.deployment import LocalDeployment
from ..shared.configs_recap import LocalRecapConfig
from .deploy import run_cli, run_session


def run(config: LocalRecapConfig) -> None:
    """Deploy the conditioned policy using the same robot and operator lifecycle."""
    robot = make_robot_from_config(config.robot)
    run_session(LocalDeployment(config, robot, engine_factory=LocalRecapEngine), name="Local RECAP")


def main() -> None:
    """Launch deployment with the explicit RECAP checkpoint loader."""
    run_cli(LocalRecapConfig, run)


if __name__ == "__main__":
    main()
