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

"""Remote dynamic-takeover DAgger client.

It extends ``robot_client_deployment`` and selects control handover through
``intervention.type`` or the supplied teleoperator. Every robot follows the same selection rule.

The keyboard workflow is intentionally sequential and task-reset oriented:

``READY --right--> AUTONOMOUS --right--> PAUSED --right--> CORRECTING``.

Pressing right once more saves the correction as one episode and resets the
robot to its rollout reset pose.  Pressing left in PAUSED or CORRECTING aborts
the current rollout, discards only unsaved correction frames, and performs the
same reset.  Both paths then wait in READY while the operator restores the
physical environment; they never resume policy execution from a world state
that a bad human correction may have changed.  The exception is the final
configured episode: it exits immediately after saving, and the selected
controller and follower perform their own shutdown sequence.

Pausing advances the encoded RTC generation and clears all local schedule,
interpolator, latency, and pending-request state.  Therefore an inference already in
flight may return, but it cannot mutate or command the post-intervention run.
Starting the next rollout sends the first observation with an empty action
prefix, which makes the deployment server reset its episode state while keeping
the model loaded.

Piper dual-CAN example (corrections-only dataset):

.. code-block:: shell

   python -m lerobot.async_inference.client.robot_client_dagger \
       --robot.type=piper_follower --intervention.type=piper --server_address=10.0.0.2:8080 \
       --policy_type=smolvla --pretrained_name_or_path=user/model \
       --actions_per_chunk=50 --fps=30 --interpolation_multiplier=2 \
       --task="pick the cube" \
       --dagger_dataset_repo_id=user/rollout_piper_dagger \
       --dagger_dataset_root=/data/rollout_piper_dagger \
       --dagger_num_episodes=20

The default keyboard controls are right arrow (advance), left arrow (abort and
reset), and Esc (stop).  Equivalent prompt controls are ``/start``, ``/pause``,
``/correct`` (start, or save and reset), ``/reset``, ``/status``, and ``/stop``.
"""

import logging
import threading
from pprint import pformat

from lerobot.robots.utils import register_builtin_robot_configs
from lerobot.utils.import_utils import register_third_party_plugins

from ..shared.deployment_diagnostics import configure_deployment_logging
from ..shared.helpers import visualize_action_queue_size
from .configs.dagger import RobotClientDaggerConfig
from .configs.intervention import intervention_client_cli
from .runtime.dagger import (
    DAggerPhase as DAggerPhase,
    RobotClientDagger,
    _interactive_prompt,
    _make_collection_progress,
    _monitor_collection_progress,
    _progress_safe_logging,
    _refresh_collection_progress,
)
from .runtime.deployment import _run_interactive_prompt

_THREAD_JOIN_TIMEOUT_SECONDS = 3.0

RobotClient = RobotClientDagger


@intervention_client_cli(RobotClientDaggerConfig)
def async_client(cfg: RobotClientDaggerConfig) -> None:
    configure_deployment_logging(debug=cfg.debug_rtc_diagnostics)
    logging.info(pformat(cfg.to_dict()))
    client = RobotClientDagger(cfg)
    if not client.start():
        client.stop()
        return

    threads = [
        threading.Thread(target=client.receive_actions, daemon=True, name="RTCActionReceiver"),
        threading.Thread(target=client.observation_sender, daemon=True, name="RTCObservationSender"),
        threading.Thread(target=client.control_loop, daemon=True, name="RTCLocalControl"),
    ]
    for thread in threads:
        thread.start()

    progress = _make_collection_progress(client)
    progress_shutdown = threading.Event()
    progress_thread = threading.Thread(
        target=_monitor_collection_progress,
        args=(progress, client, progress_shutdown),
        daemon=True,
        name="DAggerCollectionProgress",
    )
    progress_thread.start()

    try:
        # Route every console log through tqdm.write() while the live bar is
        # active. This keeps key-transition messages and genuine warnings as
        # complete lines above the bar instead of cutting through it.
        with _progress_safe_logging():
            if cfg.dagger_input_device == "prompt":
                _run_interactive_prompt(client, _interactive_prompt)
            else:
                client.start_operator_input()
                while client.running and not client.operator_stop_event.wait(timeout=0.2):
                    pass
    finally:
        progress_shutdown.set()
        progress_thread.join(timeout=1.0)
        _refresh_collection_progress(progress, client)
        progress.close()
        client.stop()
        for thread in threads:
            thread.join(timeout=_THREAD_JOIN_TIMEOUT_SECONDS)
        if cfg.debug_visualize_queue_size and client.action_queue_size:
            visualize_action_queue_size(list(client.action_queue_size))
        client.logger.info("Remote RTC DAgger client stopped")

    if client.worker_error is not None:
        raise RuntimeError(f"RTC client stopped after a worker failure: {client.worker_error}")


if __name__ == "__main__":
    register_builtin_robot_configs()
    register_third_party_plugins()
    async_client()
