# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Independent full-rollout RECAP entry point using remote DAgger intervention and RTC control.

Right: start -> pause -> intervene -> pause. S/F save a task with an explicit
result, then reset. Left discards an unconfirmed task and resets. Esc disconnects
hardware before discarding an unconfirmed task or finishing an accepted save.
"""

import threading

from lerobot.robots.utils import register_builtin_robot_configs
from lerobot.utils.import_utils import register_third_party_plugins

from ..shared.deployment_diagnostics import configure_deployment_logging
from .configs.collection_recap import RobotClientRecapConfig
from .configs.intervention import intervention_client_cli
from .runtime.collection_recap import RobotClientRecap, _interactive_prompt
from .runtime.deployment import _run_interactive_prompt


@intervention_client_cli(RobotClientRecapConfig)
def async_client(cfg: RobotClientRecapConfig) -> None:
    configure_deployment_logging(debug=cfg.debug_rtc_diagnostics)
    client = RobotClientRecap(cfg)
    threads = []
    try:
        if not client.start():
            return
        for target in (client.receive_actions, client.observation_sender, client.control_loop):
            thread = threading.Thread(target=target, daemon=True)
            thread.start()
            threads.append(thread)
        if cfg.dagger_input_device == "prompt":
            _run_interactive_prompt(client, _interactive_prompt)
        else:
            client.start_operator_input()
            while client.running and not client.operator_stop_event.wait(0.2):
                pass
    finally:
        client.stop()
        for thread in threads:
            thread.join(timeout=3.0)
    if client.worker_error or client.recap_error:
        raise RuntimeError(client.worker_error or client.recap_error)


if __name__ == "__main__":
    register_builtin_robot_configs()
    register_third_party_plugins()
    async_client()
