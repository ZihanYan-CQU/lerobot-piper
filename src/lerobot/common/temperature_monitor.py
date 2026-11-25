"""Shared temperature monitoring for recording and teleoperation."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from threading import Event, Thread
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lerobot.robots import Robot
    from lerobot.teleoperators import Teleoperator

logger = logging.getLogger(__name__)


@contextmanager
def monitor_temperatures(
    robot: Robot,
    teleop: Teleoperator | None,
    events: dict[str, bool],
    overheated: Event,
    *,
    limit: float,
    check_interval: float,
    display_temperature: bool,
    on_overheat: Callable[[], None],
) -> Iterator[None]:
    """Poll the driver's temperature readings and request a fault shutdown on overheat.

    The worker only reads and signals. Device shutdown runs on the control thread
    after it has exited the command loop.
    """
    if not math.isfinite(limit) or not math.isfinite(check_interval) or check_interval <= 0:
        raise ValueError(
            "Temperature limit must be finite and the check interval must be finite and positive"
        )
    stop = Event()

    def poll() -> None:
        window = label = None
        show_window = display_temperature
        try:
            while not stop.is_set():
                try:
                    sample = robot.read_temperatures()
                    temperatures = (
                        None
                        if sample is None
                        else {name: value for name, value in sample.items() if math.isfinite(value)}
                    )
                except Exception:
                    logger.warning("Failed to read %s temperatures", robot.name, exc_info=True)
                    stop.wait(check_interval)
                    continue
                if stop.is_set():
                    return
                if temperatures is None:
                    logger.warning("Robot %s does not expose temperature readings", robot.name)
                    return
                if temperatures:
                    sensor = max(temperatures, key=temperatures.__getitem__)
                    maximum = temperatures[sensor]
                    if maximum > limit:
                        events["stop_recording"] = True
                        overheated.set()
                        logger.error(
                            "%s reached %.1f °C (limit %.1f °C). Stopping control.", sensor, maximum, limit
                        )
                        try:
                            on_overheat()
                        except Exception:
                            logger.warning("Failed to show overheat warning", exc_info=True)
                        return
                    if show_window:
                        try:
                            if window is None:
                                import tkinter as tk

                                window = tk.Tk()
                                window.title("关节温度监控")
                                window.attributes("-topmost", True)
                                label = tk.Label(
                                    window, font=("Monospace", 14), justify="left", padx=12, pady=8
                                )
                                label.pack()
                            label.configure(
                                text="\n".join(
                                    f"{name}  {value:.1f} °C" for name, value in temperatures.items()
                                )
                            )
                            window.update()
                        except Exception as exc:
                            logger.warning("Temperature display unavailable: %s", exc)
                            show_window = False
                stop.wait(check_interval)
        finally:
            if window is not None:
                with suppress(Exception):
                    window.destroy()

    worker = Thread(target=poll, name="TemperatureMonitor", daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join(timeout=2.0)
        if overheated.is_set():
            errors = []
            for device in (robot, teleop):
                if device is not None:
                    try:
                        device.stop_on_fault()
                    except Exception as exc:
                        errors.append(exc)
            if errors:
                raise ExceptionGroup("Temperature shutdown failed", errors)
