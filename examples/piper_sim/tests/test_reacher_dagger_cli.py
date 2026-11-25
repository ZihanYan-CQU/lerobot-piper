"""Keep the previously documented pytest command pointing at the shared remote DAgger test."""

from examples.mujoco_sim.tests.conftest import panda_model_path as panda_model_path
from examples.mujoco_sim.tests.test_remote_dagger import (
    test_dagger_cli_takeover_save_reset_and_restart as test_dagger_cli_takeover_save_reset_and_restart,
)
