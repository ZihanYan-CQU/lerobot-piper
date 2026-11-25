# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Read-only identity of local dataset content, independent of HF cache state."""

import hashlib
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path


def load_json(path: Path) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key in {path}: {key}")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError(f"Non-finite JSON number in {path}: {value}")

    result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique, parse_constant=invalid)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return result


def fingerprint(value: dict | list) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()


def _signature(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _inventory(root: Path) -> dict[str, tuple[int, ...]]:
    result = {}
    for directory in ("meta", "data", "videos", "images"):
        base = root / directory
        if base.is_symlink():
            raise ValueError(f"Use a materialized local dataset, not a symlink: {base}")
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Use a materialized local dataset, not a symlink: {path}")
            if path.is_file():
                result[path.relative_to(root).as_posix()] = _signature(path)
    return result


@dataclass(frozen=True)
class SourceFile:
    path: str
    size: int
    sha256: str
    signature: tuple[int, ...]

    def to_dict(self) -> dict:
        return {"path": self.path, "size": self.size, "sha256": self.sha256}


@dataclass(frozen=True)
class SourceSnapshot:
    root: Path
    files: tuple[SourceFile, ...]
    snapshot_id: str

    @cached_property
    def _by_path(self) -> dict[str, SourceFile]:
        return {entry.path: entry for entry in self.files}

    @classmethod
    def capture(cls, root: str | Path) -> "SourceSnapshot":
        root = Path(root).resolve(strict=True)
        before = _inventory(root)
        if "meta/info.json" not in before or not any(name.startswith("data/") for name in before):
            raise ValueError("Expected a complete local LeRobot dataset with meta/info.json and data/")
        files = []
        for relative, signature in sorted(before.items()):
            digest = hashlib.sha256()
            with (root / relative).open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if _signature(root / relative) != signature:
                raise ValueError(f"Source changed while hashing: {relative}")
            files.append(SourceFile(relative, signature[2], digest.hexdigest(), signature))
        if _inventory(root) != before:
            raise ValueError("Source changed while hashing; stop recording and retry")
        identity = fingerprint([entry.to_dict() for entry in files])
        return cls(root, tuple(files), identity)

    def assert_unchanged(self) -> None:
        if _inventory(self.root) != {entry.path: entry.signature for entry in self.files}:
            raise ValueError("Source changed after inspection; inspect and review the new snapshot")

    def checked_path(self, relative: str) -> Path:
        # Resolve only inventoried paths; metadata cannot escape the audited dataset.
        entry = self._by_path.get(relative)
        if entry is None:
            raise ValueError(f"File is not in the source snapshot: {relative}")
        path = self.root / relative
        if path.is_symlink() or _signature(path) != entry.signature:
            raise ValueError(f"Source changed after inspection: {relative}")
        return path


def new_output_directory(path: str | Path, source: SourceSnapshot) -> Path:
    destination = Path(path).resolve()
    if destination == source.root or source.root in destination.parents:
        raise ValueError("RECAP output must be outside the source dataset")
    source.assert_unchanged()
    destination.mkdir(parents=True, exist_ok=False)
    return destination


def write_new_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
