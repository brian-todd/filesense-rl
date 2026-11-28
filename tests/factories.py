"""Helpers for building specs in tests."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from filesense_rl.schema import DirSpec, DocType, FileSpec, HiddenLabels, Persona, TreeSpec

T0 = datetime(2024, 3, 1, 12, 0, 0, tzinfo=UTC)

# Legal but awkward file names every layer must survive.
AWKWARD_NAMES = [
    "has space.txt",
    " leading space",
    "trailing space ",
    "-rf",
    "--help",
    ".hidden",
    "it's.txt",
    'say "hi".txt',
    "back\\slash",
    "*glob?[x]",
    "$HOME",
    "new\nline",
    "名前.txt",
    "émoji 😀.png",
    "a" * 255,
    "é" * 127,  # 254 bytes
]


def labels(**overrides: Any) -> HiddenLabels:
    fields: dict[str, Any] = {
        "event_id": None,
        "doc_type": DocType.NOTES,
        "is_final": None,
        "duplicate_of": None,
        "bundle_id": None,
        "sensitivity": "none",
        "deletable": False,
        "protected": False,
        "description": "test file",
    }
    fields.update(overrides)
    return HiddenLabels(**fields)


def file(path: str, size: int = 0, **overrides: Any) -> FileSpec:
    fields: dict[str, Any] = {
        "path": path,
        "size": size,
        "mtime": T0,
        "ctime": T0,
        "atime": T0,
        "hidden": labels(),
        "content": None,
    }
    fields.update(overrides)
    return FileSpec(**fields)


def persona() -> Persona:
    return Persona(
        id="p0",
        archetype="developer",
        source_ref=None,
        tidiness=0.5,
        naming_style="snake",
        os_flavor="linux",
    )


def tree(
    files: list[FileSpec],
    dirs: Sequence[str | DirSpec] | None = None,
    seed: int = 0,
    now: datetime | None = None,
) -> TreeSpec:
    """Build a spec; bare-string dirs get their mtime derived from their children, and
    `now` defaults to the newest timestamp."""
    return TreeSpec(
        seed=seed,
        generator_version="test",
        now=now,
        persona=persona(),
        events=[],
        dirs=[DirSpec(path=d) if isinstance(d, str) else d for d in dirs or []],
        files=files,
    )
