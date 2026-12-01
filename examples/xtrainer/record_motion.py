"""Sample all four Dobot arms on the running simulator's clock for a video replay."""

import argparse
import os
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from lerobot.robots.xtrainer.sim_client import sim_request


class MotionRecorder:
    def __init__(self, socket: Path, fps: int = 30):
        if not 1 <= fps <= 180:
            raise ValueError("Capture rate must be between 1 and 180 Hz")
        self.socket = socket
        self.fps = fps
        self.label = ""
        self.frames = []
        self._stop = threading.Event()
        self._error = None
        self._thread = threading.Thread(target=self._capture, name="xtrainer-motion-capture")

    def __enter__(self):
        self.link_names = sim_request(self.socket, "info")["links"]
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._stop.set()
        self._thread.join()
        if self._error is not None and exc_type is None:
            raise RuntimeError("Dobot motion capture failed") from self._error

    def _capture(self):
        try:
            deadline = time.monotonic()
            while not self._stop.is_set():
                frame = sim_request(self.socket, "frame")
                if not self.frames or frame["time"] > self.frames[-1]["time"]:
                    self.frames.append({**frame, "label": self.label})
                deadline = max(deadline + 1 / self.fps, time.monotonic())
                self._stop.wait(max(0.0, deadline - time.monotonic()))
        except Exception as exc:
            self._error = exc

    def save(self, path: Path):
        if len(self.frames) < 2:
            raise ValueError("At least two different physics frames are needed")
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            archive = Path(tmp) / "motion.npz"
            np.savez_compressed(
                archive,
                link_names=self.link_names,
                fps=self.fps,
                **{key: np.asarray([frame[key] for frame in self.frames]) for key in self.frames[0]},
            )
            os.link(archive, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0 or args.output.exists():
        parser.error("Use a positive capture duration and a new output path")
    with MotionRecorder(args.socket, args.fps) as recorder:
        time.sleep(args.seconds)
    recorder.save(args.output)
