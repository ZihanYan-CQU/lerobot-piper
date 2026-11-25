import os
from importlib.resources import files

import pytest
from lerobot_robot_mujoco.panda.config_panda import default_panda_model_path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


@pytest.fixture
def sim_profile(request):
    """Installed intervention profile used to configure the actual client and its simulated devices."""
    return files("lerobot.async_inference.client.interventions").joinpath(f"{request.param}.json")


@pytest.fixture(scope="session")
def panda_model_path():
    path = default_panda_model_path()
    if not path.is_file():
        pytest.skip("Prepare the Panda with 'mujoco-sim prepare --robot panda'")
    return path.resolve()
