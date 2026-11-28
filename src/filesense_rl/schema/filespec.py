"""File and tree specs: the single source of truth for a synthetic filesystem."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from filesense_rl.schema.doctype import DocType
from filesense_rl.schema.event import Event
from filesense_rl.schema.persona import Persona


class ContentPointer(BaseModel):
    source: Literal["rvl_cdip", "cord", "pdfa", "vist", "yfcc", "stack_v2", "fma", "synthetic"]
    key: str  # row index / id within the source
    render: Literal["text", "image", "both"] = "text"


class HiddenLabels(BaseModel):
    event_id: str | None
    doc_type: DocType  # fixed taxonomy enum
    is_final: bool | None  # for version families
    duplicate_of: str | None  # path of the original
    bundle_id: str | None  # sidecars that must stay together
    sensitivity: Literal["none", "pii", "financial", "credential", "medical"]
    deletable: bool
    protected: bool  # touching it is a hard penalty
    description: str  # one line, for leak checks and debugging


class FileSpec(BaseModel):
    path: str  # relative to the tree root
    size: int  # logical bytes (sparse on disk)
    mtime: datetime
    ctime: datetime
    atime: datetime
    mode: int = 0o644
    symlink_to: str | None = None
    xattrs: dict[str, str] = {}  # where-from URL, EXIF summary (metadata level 3)
    hidden: HiddenLabels
    content: ContentPointer | None


class TreeSpec(BaseModel):
    seed: int
    generator_version: str
    persona: Persona
    events: list[Event]
    dirs: list[str]
    files: list[FileSpec]
