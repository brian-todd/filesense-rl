"""File and tree specs: the single source of truth for a synthetic filesystem."""

from __future__ import annotations

import posixpath
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Self

from pydantic import Field, field_validator, model_validator

from filesense_rl.schema.base import SpecModel
from filesense_rl.schema.doctype import DocType
from filesense_rl.schema.event import Event
from filesense_rl.schema.paths import ancestors, check_rel_path, check_symlink_target
from filesense_rl.schema.persona import Persona

MAX_MODE = 0o777
# Every timestamp in a tree lies within this window before the tree's `now`.
MAX_LOOKBACK = timedelta(days=30 * 365 + 8)  # 30 years, counting leap days


def _aware_utc(v: datetime) -> datetime:
    # Naive datetimes would make materialization depend on the machine's timezone.
    if v.tzinfo is None or v.utcoffset() is None:
        raise ValueError(f"timestamp must be timezone-aware: {v!r}")
    return v.astimezone(UTC)


class ContentPointer(SpecModel):
    source: Literal["rvl_cdip", "cord", "pdfa", "vist", "yfcc", "stack_v2", "fma", "synthetic"]
    key: str  # row index / id within the source
    render: Literal["text", "image", "both"] = "text"
    # What the content says that the spec doesn't otherwise record (owner, account,
    # artist, ...), set by the generator when the file is made so content agrees with
    # names in paths. Synthetic content reads it; real sources ignore it.
    facts: dict[str, str] = Field(default_factory=dict)


class HiddenLabels(SpecModel):
    event_id: str | None
    doc_type: DocType  # fixed taxonomy enum
    is_final: bool | None  # for version families
    duplicate_of: str | None  # path of the original
    bundle_id: str | None  # sidecars that must stay together
    sensitivity: Literal["none", "pii", "financial", "credential", "medical"]
    deletable: bool
    protected: bool  # touching it is a hard penalty
    description: str  # one line, for leak checks and debugging


class FileSpec(SpecModel):
    path: str  # relative to the tree root
    size: int  # logical bytes (sparse on disk)
    mtime: datetime
    ctime: datetime
    atime: datetime
    mode: int = 0o644
    symlink_to: str | None = None
    # where-from URL, EXIF summary (metadata level 3)
    xattrs: dict[str, str] = Field(default_factory=dict)
    hidden: HiddenLabels
    content: ContentPointer | None

    @field_validator("path")
    @classmethod
    def _check_path(cls, v: str) -> str:
        return check_rel_path(v)

    @field_validator("size")
    @classmethod
    def _check_size(cls, v: int) -> int:
        if v < 0:
            raise ValueError(f"size must be >= 0, got {v}")
        return v

    @field_validator("mtime", "ctime", "atime")
    @classmethod
    def _utc(cls, v: datetime) -> datetime:
        return _aware_utc(v)

    @field_validator("mode")
    @classmethod
    def _check_mode(cls, v: int) -> int:
        # Permission bits only: setuid/setgid/sticky aren't reliably settable as a normal user.
        if not 0 <= v <= MAX_MODE:
            raise ValueError(f"mode must be within 0..0o777, got {oct(v)}")
        return v

    @model_validator(mode="after")
    def _check_symlink(self) -> Self:
        # A symlink's mode is ignored (Linux can't chmod a symlink) and its size must be 0.
        if self.symlink_to is not None:
            check_symlink_target(self.path, self.symlink_to)
            if self.size != 0:
                raise ValueError(f"symlink {self.path!r} must have size 0, got {self.size}")
        return self

    @property
    def is_symlink(self) -> bool:
        return self.symlink_to is not None


class DirSpec(SpecModel):
    path: str  # relative to the tree root
    # None = the newest mtime among the dir's children; TreeSpec fills it in on validation.
    mtime: datetime | None = None

    @field_validator("path")
    @classmethod
    def _check_path(cls, v: str) -> str:
        return check_rel_path(v)

    @field_validator("mtime")
    @classmethod
    def _utc(cls, v: datetime | None) -> datetime | None:
        return None if v is None else _aware_utc(v)


class TreeSpec(SpecModel):
    seed: int
    generator_version: str
    # The tree's present moment: the sandbox clock reads this, and `find -mtime` / `ls -l`
    # measure against it. None = the newest timestamp in the tree, filled in on validation.
    now: datetime | None = None
    persona: Persona
    events: list[Event]
    dirs: list[DirSpec]  # every directory, including implicit parents
    files: list[FileSpec]

    @field_validator("now")
    @classmethod
    def _utc_now(cls, v: datetime | None) -> datetime | None:
        return None if v is None else _aware_utc(v)

    @field_validator("dirs", mode="before")
    @classmethod
    def _coerce_dirs(cls, v: Any) -> Any:
        # Hand-written specs may list a dir as a bare path string.
        if isinstance(v, list):
            return [{"path": d} if isinstance(d, str) else d for d in v]
        return v

    @field_validator("dirs")
    @classmethod
    def _check_dirs(cls, v: list[DirSpec]) -> list[DirSpec]:
        if len({d.path for d in v}) != len(v):
            raise ValueError("dirs contains duplicates")
        return v

    @model_validator(mode="after")
    def _check_tree(self) -> Self:
        dirs = {d.path for d in self.dirs}
        seen: set[str] = set()
        for f in self.files:
            if f.path in seen:
                raise ValueError(f"duplicate file path {f.path!r}")
            if f.path in dirs:
                raise ValueError(f"{f.path!r} is listed as both a file and a dir")
            seen.add(f.path)
        for path in [*dirs, *(f.path for f in self.files)]:
            for parent in ancestors(path):
                if parent not in dirs:
                    raise ValueError(f"parent dir {parent!r} of {path!r} is missing from dirs")
        self._fill_dir_mtimes()
        self._fill_now_and_check_window()
        return self

    def _fill_now_and_check_window(self) -> None:
        """Default `now` to the newest timestamp; every timestamp must lie in the 30 years
        up to and including `now`."""
        stamps = [d.mtime for d in self.dirs if d.mtime is not None]
        for f in self.files:
            stamps += (f.mtime, f.ctime, f.atime)
        if self.now is None:
            if not stamps:
                raise ValueError("a tree with no timestamps needs an explicit now")
            self.now = max(stamps)
        if not stamps:
            return
        newest, oldest = max(stamps), min(stamps)
        if newest > self.now:
            raise ValueError(
                f"timestamp {newest.isoformat()} is after the tree's now {self.now.isoformat()}"
            )
        if self.now - oldest > MAX_LOOKBACK:
            raise ValueError(
                f"timestamp {oldest.isoformat()} is more than the {MAX_LOOKBACK.days}-day "
                f"(30-year) lookback before now {self.now.isoformat()}"
            )

    def _fill_dir_mtimes(self) -> None:
        """Give every dir without an explicit mtime its newest child's mtime (bottom-up)."""
        newest: dict[str, datetime] = {}

        def bump(path: str, t: datetime) -> None:
            parent = posixpath.dirname(path)
            if parent and (parent not in newest or t > newest[parent]):
                newest[parent] = t

        for f in self.files:
            bump(f.path, f.mtime)
        resolved: dict[str, datetime] = {}
        # Deepest first, so each subdir's mtime is final before its parent reads it.
        for d in sorted(self.dirs, key=lambda d: d.path.count("/"), reverse=True):
            t = d.mtime if d.mtime is not None else newest.get(d.path)
            if t is None:
                raise ValueError(f"empty dir {d.path!r} needs an explicit mtime")
            resolved[d.path] = t
            bump(d.path, t)
        self.dirs = [
            d if d.mtime is not None else DirSpec(path=d.path, mtime=resolved[d.path])
            for d in self.dirs
        ]
