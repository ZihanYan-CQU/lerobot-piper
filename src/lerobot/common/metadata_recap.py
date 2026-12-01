# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Small shared RECAP metadata helpers, independent of policy/server imports."""

import hashlib
import json
import os
import re
import uuid
from pathlib import Path

LOAD_ID_FIELDS = {"server_checkpoint_files": "server_load_id", "local_checkpoint_files": "local_load_id"}


def validate_policy_identity(identity: dict) -> dict:
    if (
        not isinstance(identity, dict)
        or identity.get("schema_version") != 1
        or identity.get("identity_source") not in LOAD_ID_FIELDS
        or not isinstance(identity.get("model_version"), str)
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", identity.get("model_version", ""))
        or not identity.get(LOAD_ID_FIELDS[identity["identity_source"]])
        or not identity.get("policy_type")
    ):
        raise ValueError("Missing or invalid checkpoint-verified RECAP model identity")
    return identity


def atomic_write_json(path: Path, value: dict) -> None:
    """Publish one complete sidecar, retaining a previous version on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


_RUNTIME_SUFFIXES = {".safetensors", ".json", ".model", ".txt", ".tiktoken"}


def checkpoint_files(root: Path, *, tokenizer: bool = False) -> dict[Path, tuple[int, int, int, int]]:
    """Stat the weights, configs, processors and tokenizer assets in this tree."""
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and (tokenizer or path.suffix in _RUNTIME_SUFFIXES):
            stat = path.stat()
            files[path.relative_to(root)] = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if tokenizer and not files:
        raise ValueError(f"Empty RECAP tokenizer directory: {root}")
    if not tokenizer and not any(path.suffix == ".safetensors" for path in files):
        raise ValueError(f"RECAP checkpoint has no safetensors weights: {root}")
    return files


def checkpoint_digest(root: Path, files: dict[Path, tuple[int, int, int, int]]) -> str:
    """Hash names and file contents, independent of checkpoint location/mtime."""
    digest = hashlib.sha256()
    for relative_path in files:
        file_digest = hashlib.sha256()
        with (root / relative_path).open("rb") as stream:
            while block := stream.read(8 * 1024 * 1024):
                file_digest.update(block)
        digest.update(relative_path.as_posix().encode("utf-8") + b"\0" + file_digest.digest())
    return digest.hexdigest()
