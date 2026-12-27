"""JSON manifest persistence and SHA-256 file hashing for ingestion."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    """Return the hex-encoded SHA-256 digest of *path*."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"sources": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class ManifestStore:
    """Encapsulates read/write access to the ingestion manifest JSON file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> dict[str, Any]:
        return load_manifest(self.path)

    def save(self, payload: dict[str, Any]) -> None:
        save_manifest(self.path, payload)

    def exists(self) -> bool:
        return self.path.exists()

    def last_modified(self) -> float | None:
        return self.path.stat().st_mtime if self.path.exists() else None
