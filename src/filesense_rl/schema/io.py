"""Canonical serialization, hashing, and file IO for tree specs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from filesense_rl.schema.filespec import TreeSpec


def canonical_json(spec: TreeSpec) -> str:
    """Key-sorted, whitespace-free JSON: identical specs always give identical strings."""
    return json.dumps(
        spec.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def spec_hash(spec: TreeSpec) -> str:
    """SHA-256 hex digest of the spec's canonical JSON."""
    return hashlib.sha256(canonical_json(spec).encode("utf-8")).hexdigest()


def load_spec(path: str | Path) -> TreeSpec:
    return TreeSpec.model_validate_json(Path(path).read_bytes())


def save_spec(spec: TreeSpec, path: str | Path) -> None:
    Path(path).write_text(spec.model_dump_json(indent=2) + "\n", encoding="utf-8")
