"""Shared pieces for task families: the template interface and tree queries.

A template looks at a tree and either builds a task on it or returns None when the tree
can't support an unambiguous one (no candidate files, a tie, a name collision, a file
too close to a threshold). The task builder tries templates until one fits.

Thresholds written in plain words get margins: no file sits near the cutoff, so every
reasonable reading ("older than 30 days" as -mtime +29 or +30; MB as 10^6 or 2^20 bytes)
gives the same answer.
"""

from __future__ import annotations

import posixpath
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import timedelta

from filesense_rl.fs.times import to_ns
from filesense_rl.schema import AnswerKey, FileSpec, TreeSpec

DAY_NS = 86_400 * 10**9
MB10 = 10**6
MIB = 2**20
GB10 = 10**9
GIB = 2**30


@dataclass(frozen=True)
class Built:
    """A task on a tree: what to ask and how to score the answer."""

    template: str
    instruction: str
    key: AnswerKey
    difficulty: dict[str, float] = field(default_factory=dict)
    # An idiomatic script that solves the task with real commands. Tests run it to check
    # the answer key independently of the Python that built it.
    reference: str | None = None


Template = Callable[[TreeSpec, random.Random], Built | None]


# ------------------------------------------------------------------ queries --


def protected_paths(spec: TreeSpec) -> list[str]:
    return sorted(f.path for f in spec.files if f.hidden.protected)


def regular(spec: TreeSpec) -> list[FileSpec]:
    return [f for f in spec.files if not f.is_symlink]


def under(spec: TreeSpec, folder: str, *, direct: bool = False) -> list[FileSpec]:
    """Regular files inside `folder` (or only directly in it)."""
    out = []
    for f in regular(spec):
        parent = posixpath.dirname(f.path)
        if (direct and parent == folder) or (not direct and f.path.startswith(folder + "/")):
            out.append(f)
    return out


def entries_directly_in(spec: TreeSpec, folder: str) -> list[str]:
    paths = [f.path for f in spec.files] + [d.path for d in spec.dirs]
    return [p for p in paths if posixpath.dirname(p) == folder]


def top_dirs(spec: TreeSpec) -> list[str]:
    return sorted(d.path for d in spec.dirs if "/" not in d.path)


def basename(path: str) -> str:
    return posixpath.basename(path)


def extension(name: str) -> str | None:
    """The part after the last dot, or None (no dot, or only a leading dot)."""
    stem, dot, ext = name.rpartition(".")
    return ext if dot and stem and ext else None


def age_ns(spec: TreeSpec, f: FileSpec) -> int:
    assert spec.now is not None
    return to_ns(spec.now) - to_ns(f.mtime)


def clear_of_day_cut(spec: TreeSpec, files: Iterable[FileSpec], days: int) -> bool:
    """No file's age is within 1.5 days of `days` days."""
    return all(abs(age_ns(spec, f) - days * DAY_NS) > 1.5 * DAY_NS for f in files)


def clear_of_size_cut(files: Iterable[FileSpec], low: int, high: int) -> bool:
    """No file's size falls in [low, high] (the readings of one size threshold)."""
    return all(not low <= f.size <= high for f in files)


def clear_of_instant(spec: TreeSpec, files: Iterable[FileSpec], age: int, margin: int) -> bool:
    """No file's age (ns) is within `margin` ns of `age`."""
    return all(abs(age_ns(spec, f) - age) > margin for f in files)


def cutoff_text(spec: TreeSpec, days: int) -> str:
    """The instant `days` days before now, as shown in listings."""
    assert spec.now is not None
    return f"{spec.now - timedelta(days=days):%Y-%m-%d %H:%M:%S} UTC"
