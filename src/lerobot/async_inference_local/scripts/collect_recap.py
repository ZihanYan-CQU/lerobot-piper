"""Collect a whole local RECAP rollout with explicit success/failure labels."""

from lerobot.robots import make_robot_from_config

from ..runtime.collection_recap import LocalRecapCollection
from ..shared.collection_recap import LocalCollectionRecapConfig
from .dagger import run_collection
from .deploy import run_cli


def run(config):
    """Start local whole-rollout recording with explicit success and failure commands."""
    run_collection(
        LocalRecapCollection(config, make_robot_from_config(config.robot)),
        config,
        name="RECAP",
        outcome_keys={config.success_key: "success", config.failure_key: "failure"},
    )


def main():
    """Parse and run the local RECAP collection configuration."""
    run_cli(LocalCollectionRecapConfig, run)


if __name__ == "__main__":
    main()
