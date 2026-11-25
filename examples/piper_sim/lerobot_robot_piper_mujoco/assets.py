"""Compatibility API for the original Piper asset command."""

from pathlib import Path

from lerobot_robot_mujoco.assets import BASE_URL, REVISION, prepare_assets as prepare_model_assets

__all__ = ["BASE_URL", "REVISION", "prepare_assets"]


def prepare_assets(
    destination: Path | None = None, source: Path | None = None, *, robot: str = "piper"
) -> Path:
    return prepare_model_assets(destination, source, robot=robot)
