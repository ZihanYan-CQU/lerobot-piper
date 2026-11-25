# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Content-addressed, separate offline-stage artifacts; sources stay read-only."""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from .snapshot import fingerprint, load_json, write_new_json


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(root: Path) -> list[dict]:
    result = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Artifact files must be materialized: {path}")
        if path.is_file() and path != root / "manifest.json":
            before = path.stat()
            sha = file_hash(path)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_size,
                after.st_mtime_ns,
                after.st_ctime_ns,
            ):
                raise ValueError(f"Artifact changed while hashing: {path}")
            result.append({"path": path.relative_to(root).as_posix(), "size": after.st_size, "sha256": sha})
    return result


def create_output(path: str | Path, inputs: list[Path]) -> Path:
    destination = Path(path).resolve()
    for original in inputs:
        original = original.resolve()
        if destination == original or original in destination.parents:
            raise ValueError(f"Output must be outside input: {original}")
    destination.mkdir(parents=True, exist_ok=False)
    return destination


@dataclass(frozen=True)
class Artifact:
    root: Path
    manifest: dict

    @property
    def identity(self) -> str:
        return self.manifest["artifact_id"]

    @classmethod
    def open(cls, path: str | Path, stage: str) -> "Artifact":
        root = Path(path).resolve(strict=True)
        manifest = load_json(root / "manifest.json")
        identity = manifest.get("artifact_id")
        content = {key: value for key, value in manifest.items() if key != "artifact_id"}
        if (
            manifest.get("schema_version") != 1
            or manifest.get("stage") != stage
            or manifest.get("status") != "complete"
            or identity != fingerprint(content)
            or manifest.get("files") != inventory(root)
        ):
            raise ValueError(f"Incomplete, changed, or wrong-stage artifact: {root}")
        return cls(root, manifest)

    def assert_unchanged(self) -> None:
        if Artifact.open(self.root, self.manifest["stage"]).identity != self.identity:
            raise ValueError("Input artifact changed during processing")


def seal_artifact(root: Path, stage: str, metadata: dict) -> Artifact:
    manifest = {
        "schema_version": 1,
        "stage": stage,
        "status": "complete",
        "metadata": metadata,
        "files": inventory(root),
    }
    manifest["artifact_id"] = fingerprint(manifest)
    temporary = root / ".manifest.pending"
    write_new_json(temporary, manifest)
    os.replace(temporary, root / "manifest.json")
    return Artifact(root, manifest)
