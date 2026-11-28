"""Observable filesystem state: what a snapshot reads and what verifiers compare."""

from __future__ import annotations

from pydantic import ConfigDict

from filesense_rl.schema.base import SpecModel


class FileState(SpecModel):
    """What the filesystem records about one non-directory entry."""

    model_config = ConfigDict(frozen=True)

    path: str
    size: int  # 0 for symlinks, matching the spec convention
    mtime_ns: int
    mode: int | None  # permission bits; None for symlinks (not settable on Linux)
    symlink_to: str | None = None


class DirState(SpecModel):
    """What the filesystem records about one directory."""

    model_config = ConfigDict(frozen=True)

    path: str
    mtime_ns: int


class TreeState(SpecModel):
    """Canonical (sorted) state of a tree: directly comparable with `==`."""

    model_config = ConfigDict(frozen=True)

    dirs: tuple[DirState, ...]
    files: tuple[FileState, ...]
