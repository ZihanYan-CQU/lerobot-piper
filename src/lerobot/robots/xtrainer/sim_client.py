"""One local, bounded request to the physics process (which owns the simulator thread)."""

import json
import socket
from pathlib import Path


def sim_request(path: Path, method: str, *, timeout: float = 3.0, **params):
    request = json.dumps({"method": method, **params}, allow_nan=False).encode() + b"\n"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        connection.connect(str(path))
        connection.sendall(request)
        with connection.makefile("rb") as stream:
            reply = json.loads(stream.readline(65536))
    if "error" in reply:
        raise RuntimeError(f"X-Trainer simulation {method}: {reply['error']}")
    return reply["result"]
