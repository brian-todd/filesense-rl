"""File and tree specs: the single source of truth for a synthetic filesystem."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from filesense_rl.schema.base import SpecModel
from filesense_rl.schema.doctype import DocType
from filesense_rl.schema.event import Event
from filesense_rl.schema.paths import ancestors, check_rel_path, check_symlink_target
from filesense_rl.schema.persona import Persona

MAX_MODE = 0o777


class ContentPointer(SpecModel):
    source: Literal["rvl_cdip", "cord", "pdfa", "vist", "yfcc", "stack_v2", "fma", "synthetic"]
    key: str  # row index / id within the source
    render: Literal["text", "image", "both"] = "text"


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
    xattrs: dict[str, str] = Field(
        default_factory=dict
    )  # where-from URL, EXIF summary (metadata level 3)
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
        # Naive datetimes would make materialization depend on the machine's timezone.
        if v.tzinfo is None or v.utcoffset() is None:
            raise ValueError(f"timestamp must be timezone-aware: {v!r}")
        return v.astimezone(UTC)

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


class TreeSpec(SpecModel):
    seed: int
    generator_version: str
    persona: Persona
    events: list[Event]
    dirs: list[str]  # every directory, including implicit parents
    files: list[FileSpec]

    @field_validator("dirs")
    @classmethod
    def _check_dirs(cls, v: list[str]) -> list[str]:
        for d in v:
            check_rel_path(d)
        if len(set(v)) != len(v):
            raise ValueError("dirs contains duplicates")
        return v

    @model_validator(mode="after")
    def _check_tree(self) -> Self:
        dirs = set(self.dirs)
        seen: set[str] = set()
        for f in self.files:
            if f.path in seen:
                raise ValueError(f"duplicate file path {f.path!r}")
            if f.path in dirs:
                raise ValueError(f"{f.path!r} is listed as both a file and a dir")
            seen.add(f.path)
        for path in [*self.dirs, *(f.path for f in self.files)]:
            for parent in ancestors(path):
                if parent not in dirs:
                    raise ValueError(f"parent dir {parent!r} of {path!r} is missing from dirs")
        return self
