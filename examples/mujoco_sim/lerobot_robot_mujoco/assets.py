"""Prepare pinned Menagerie models and their upstream licenses."""

import argparse
import hashlib
import json
import os
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from tempfile import TemporaryDirectory

REVISION = "71f066ad0be9cd271f7ed58c030243ef157af9f4"
BASE_URL = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{REVISION}"
MODEL_ENTRY_POINTS = "lerobot_mujoco.models"


@dataclass(frozen=True)
class MenagerieModel:
    name: str
    directory: str
    model_xml: str
    scene_xml: str

    def default_path(self) -> Path:
        repo = Path(__file__).resolve().parents[3]
        default = repo / "outputs" / f"{self.name}_sim" / "assets"
        return Path(os.environ.get(f"{self.name.upper()}_SIM_ASSETS", default)) / self.scene_xml


def prepare_assets(destination: Path | None = None, source: Path | None = None, *, robot: str) -> Path:
    """Copy an existing model, or download only files referenced by its MJCF.

    Downloads are fixed to a commit, never executed, and recorded with SHA-256 hashes.
    Existing destination files are never silently overwritten with different contents.
    """
    matches = entry_points(group=MODEL_ENTRY_POINTS, name=robot)
    if len(matches) != 1:
        raise ValueError(f"Expected one installed Menagerie model named {robot!r}, found {len(matches)}")
    spec: MenagerieModel = next(iter(matches)).load()
    directory, model, entry = spec.directory, spec.model_xml, spec.default_path()
    destination = (destination or entry.parent).resolve()
    if source is not None:
        source = source.resolve()
        if source == destination:
            raise ValueError("Source and destination must be different")
    destination.mkdir(parents=True, exist_ok=True)

    def obtain(relative: str) -> bytes:
        if source is not None:
            return (source / relative).read_bytes()
        with urllib.request.urlopen(f"{BASE_URL}/{directory}/{relative}", timeout=60) as response:
            return response.read()

    with TemporaryDirectory(dir=destination) as temporary:
        staging = Path(temporary)

        def save(relative: str, content: bytes) -> dict[str, str]:
            staged = staging / relative
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(content)
            path = destination / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(staged, path)  # Publish complete files without replacing other model versions.
            except FileExistsError:
                if path.read_bytes() != content:
                    raise FileExistsError(
                        f"Different asset already exists: {path}; use another destination"
                    ) from None
            return {"path": relative, "sha256": hashlib.sha256(content).hexdigest()}

        def copy_asset(name: str) -> dict[str, str]:
            return save(name, obtain(name))

        xml = obtain(model)
        meshes = {Path(mesh.attrib["file"]) for mesh in ET.fromstring(xml).findall("./asset/mesh")}
        if any(mesh.is_absolute() or ".." in mesh.parts for mesh in meshes):
            raise ValueError("Mesh paths must be relative to the model's assets directory")
        files = ["LICENSE", "README.md", *(f"assets/{mesh}" for mesh in sorted(meshes))]
        with ThreadPoolExecutor(max_workers=4) as workers:
            records = list(workers.map(copy_asset, files))
        records.append(save(model, xml))
        if entry.name != model:
            records.append(copy_asset(entry.name))
        if source is not None and (source / "SOURCE.json").is_file():
            save("original-source.json", obtain("SOURCE.json"))
        provenance = {
            "repository": "https://github.com/google-deepmind/mujoco_menagerie",
            "directory": directory,
            "revision": REVISION if source is None else "local-copy; see original-source.json when present",
            "files": records,
        }
        manifest = staging / "provenance.json"
        manifest.write_text(json.dumps(provenance, indent=2) + "\n")
        manifest.replace(destination / manifest.name)
    return destination / entry.name


def add_prepare_command(commands, *, default_robot: str | None = None) -> None:
    prepare = commands.add_parser("prepare", help="Copy or download a pinned Menagerie model")
    prepare.add_argument(
        "--robot",
        choices=sorted(entry_points(group=MODEL_ENTRY_POINTS).names),
        default=default_robot,
        required=default_robot is None,
    )
    prepare.add_argument("--source", type=Path)
    prepare.add_argument("--destination", type=Path)


def main() -> None:
    parser = argparse.ArgumentParser(description="MuJoCo simulation resources for LeRobot")
    add_prepare_command(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args()
    print(prepare_assets(args.destination, args.source, robot=args.robot))
