"""Fetch the pinned, composable Dobot USD articulation used by X-trainer-tube."""

import argparse
import hashlib
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

REVISION = "6b3fc97514a0f47fa17170603ceabbb4936aea8b"
MODEL = "x-trainer_asm-0226.SLDASM"
BASE = f"X-Trainer-URDF/urdf/{MODEL}"
FILES = {
    "x_trainer.usd": "c8c96c029f844682e2df76e219f5be004ce112c654da01fe78c2ce92d9add3d9",
    f"{BASE}/{MODEL}.usd": "3fe70ed88e720225471984e105fbe6e0955309c7e125391577e58fce26a820be",
    f"{BASE}/configuration/{MODEL}_base.usd": "c31afee5695353406e0b1cacf8b203bf2aeeb9a422d92e81834dcb5228e74f5b",
    f"{BASE}/configuration/{MODEL}_physics.usd": "6b961adb90c4146b7008241c053e1ed92ee74cb63b850a2159ad521064372966",
    f"{BASE}/configuration/{MODEL}_sensor.usd": "edd5cdbb73d24d6d5480e7be66f7b12112820574334f60438b98131339c215fd",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as temp:
        for name, expected in FILES.items():
            target = destination / name
            if target.exists():
                if digest(target) != expected:
                    raise ValueError(f"Conflicting asset: {target}")
                continue
            url = f"https://media.githubusercontent.com/media/Dobot-Edu/X-trainer-tube/{REVISION}/assets/robots/{name}"
            download = Path(temp) / target.name
            with urlopen(url, timeout=120) as source, download.open("wb") as output:  # noqa: S310
                shutil.copyfileobj(source, output)
            if digest(download) != expected:
                raise ValueError(f"Unexpected digest for {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(download, target)
            except FileExistsError:
                if digest(target) != expected:
                    raise ValueError(f"Conflicting asset: {target}") from None
    return destination / "x_trainer.usd"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path("outputs/xtrainer/assets"))
    print(prepare(parser.parse_args().destination))
