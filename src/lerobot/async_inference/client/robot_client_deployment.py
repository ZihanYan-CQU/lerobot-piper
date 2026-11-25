# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Start remote RTC deployment. Enable online RLT with ``--rlt.enabled=true``.

Example:

.. code-block:: shell

   uv run --locked --extra piper-client python -m lerobot.async_inference.client.robot_client_deployment \
       --config_path=src/lerobot/async_inference/config/robot_client_deployment.json

Individual CLI arguments override values from the configuration file. The original
CLI-only form is also supported:

.. code-block:: shell

   python -m lerobot.async_inference.client.robot_client_deployment \
       --robot.type=piper_follower --server_address=10.0.0.2:8080 \
       --policy_type=smolvla --pretrained_name_or_path=user/model \
       --actions_per_chunk=50 --fps=30 --interpolation_multiplier=2 \
       --reset_gripper_open_position=0.07 \
       --task="pick the cube"
"""

import logging
import threading
from dataclasses import asdict
from pprint import pformat

import draccus

from lerobot.utils.import_utils import register_third_party_plugins

from ..shared.deployment_diagnostics import configure_deployment_logging
from ..shared.helpers import visualize_action_queue_size
from .configs.deployment import RobotClientDeploymentConfig
from .runtime.deployment import (
    RobotClientDeployment,
    RolloutState as RolloutState,
    _interactive_prompt,
    _run_interactive_prompt,
)

_THREAD_JOIN_TIMEOUT_SECONDS = 3.0

RobotClient = RobotClientDeployment


@draccus.wrap()
def async_client(cfg: RobotClientDeploymentConfig) -> None:
    configure_deployment_logging(debug=cfg.debug_rtc_diagnostics)
    logging.info(pformat(asdict(cfg)))
    client = RobotClientDeployment(cfg)
    if not client.start():
        client.stop()
        return

    if client._rlt_runtime is not None:
        threads = [threading.Thread(target=client._rlt_runtime.run, daemon=True, name="RLTLocalControl")]
    else:
        threads = [
            threading.Thread(
                target=client.receive_actions,
                daemon=True,
                name="RTCActionReceiver",
            ),
            threading.Thread(
                target=client.observation_sender,
                daemon=True,
                name="RTCObservationSender",
            ),
            threading.Thread(
                target=client.control_loop,
                daemon=True,
                name="RTCLocalControl",
            ),
        ]
    for thread in threads:
        thread.start()

    try:
        _run_interactive_prompt(client, _interactive_prompt)
    finally:
        client.stop()
        for thread in threads:
            thread.join(timeout=_THREAD_JOIN_TIMEOUT_SECONDS)
        if cfg.debug_visualize_queue_size and client.action_queue_size:
            visualize_action_queue_size(list(client.action_queue_size))
        client.logger.info("Deployment robot client stopped")

    if client.worker_error is not None:
        raise RuntimeError(f"RTC client stopped after a worker failure: {client.worker_error}")


if __name__ == "__main__":
    register_third_party_plugins()
    async_client()
