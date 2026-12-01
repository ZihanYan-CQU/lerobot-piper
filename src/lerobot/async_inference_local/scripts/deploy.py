"""Run one local PI05 deployment process: python -m lerobot.async_inference_local."""

from __future__ import annotations

import json
import logging
import sys
import time
from concurrent.futures import Future
from queue import Empty, Queue
from threading import Thread

import draccus

from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.zmq import ZMQCameraConfig  # noqa: F401
from lerobot.robots import make_robot_from_config
from lerobot.robots.utils import register_builtin_robot_configs
from lerobot.utils.import_utils import _pyrealsense2_available, register_third_party_plugins

if _pyrealsense2_available:
    from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401

from ..runtime.deployment import LocalDeployment, LocalRobotSession, State
from ..shared.configs import LocalDeploymentConfig


def _read_commands(commands: Queue) -> None:
    for line in sys.stdin:
        commands.put(line.strip())
    commands.put(None)


def _reset(runtime: LocalDeployment, result: Future[None]) -> None:
    """Run the interruptible pose restoration without blocking operator commands."""
    try:
        runtime.reset()
    except Exception as exc:
        result.set_exception(exc)
    else:
        result.set_result(None)


def run(config: LocalDeploymentConfig) -> None:
    """Run deployment and interactive lifecycle commands until exit or a worker fault."""
    robot = make_robot_from_config(config.robot)
    run_session(LocalDeployment(config, robot))


def run_session(runtime: LocalRobotSession, *, name: str = "Local deployment", outcomes=()) -> None:
    """Drive a local deployment instance through its operator commands."""
    config = runtime.config
    reset_result: Future[None] | None = None
    reset_worker: Thread | None = None
    try:
        runtime.start()
        commands = Queue()
        Thread(target=_read_commands, args=(commands,), name="LocalPrompt", daemon=True).start()
        commands_help = " ".join(
            [
                "/start /pause /reset /task TEXT /status /stop (/quit)",
                *("/" + outcome for outcome in outcomes),
            ]
        )
        print(f"{name} ready: {commands_help}", flush=True)
        run_started = time.monotonic() if runtime.state == State.RUNNING else None
        while not runtime.stop_event.is_set():
            if (
                run_started is not None
                and config.duration_s is not None
                and time.monotonic() - run_started >= config.duration_s
            ):
                break
            try:
                command = commands.get(timeout=0.1)
            except Empty:
                command = ""
            if reset_result is not None and reset_result.done():
                reset_result.result()
                reset_result = None
            if runtime.stop_event.is_set():
                break
            if command is None:
                if config.duration_s is None or run_started is None:
                    break
                continue
            try:
                if reset_result is not None and (
                    command in {"/start", "/resume", "/pause", "/reset"} or command.startswith("/task ")
                ):
                    raise RuntimeError("Reset in progress; /status and /quit remain available")
                if command in {"/start", "/resume"}:
                    runtime.resume()
                    run_started = time.monotonic()
                elif command == "/pause":
                    runtime.pause()
                    run_started = None
                elif command == "/reset":
                    run_started = None
                    reset_result = Future()
                    reset_worker = Thread(
                        target=_reset, args=(runtime, reset_result), name="LocalReset", daemon=True
                    )
                    reset_worker.start()
                elif command.startswith("/task "):
                    runtime.set_task(command.removeprefix("/task "))
                elif command.startswith("/") and command[1:] in outcomes:
                    runtime.mark_outcome(command[1:])
                elif command == "/status":
                    print(json.dumps(runtime.status(), ensure_ascii=False, indent=2), flush=True)
                elif command in {"/stop", "/quit", "/exit"}:
                    break
                elif command:
                    print(commands_help, flush=True)
            except (ValueError, RuntimeError) as exc:
                logging.error("%s", exc)
        if runtime.failure:
            raise RuntimeError(runtime.failure)
    finally:
        runtime.stop()
        if reset_worker is not None:
            reset_worker.join(timeout=config.stop_timeout_s)
        logging.info("Local deployment final status: %s", json.dumps(runtime.status(), ensure_ascii=False))


def run_cli(config_type, runner) -> None:
    """Register devices and launch the selected local deployment entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(threadName)s: %(message)s")
    logging.getLogger("can").setLevel(logging.WARNING)
    register_builtin_robot_configs()
    register_third_party_plugins()
    config = draccus.parse(config_type)
    try:
        runner(config)
    except KeyboardInterrupt:
        logging.info("Local deployment interrupted")


def main() -> None:
    """Launch ordinary local deployment."""
    run_cli(LocalDeploymentConfig, run)


if __name__ == "__main__":
    main()
