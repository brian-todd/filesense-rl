"""Resolving a file's content pointer into what `peek` shows.

Resolution is lazy: nothing is rendered, drawn, or fetched until a file is peeked.
Real sources (Phase 5b) plug in here by `ContentPointer.source`; until then only
`synthetic` resolves, and other sources have no preview.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from filesense_rl.content.synthetic import render_text
from filesense_rl.content.thumbnail import page_png
from filesense_rl.schema import FileSpec, TreeSpec


@dataclass(frozen=True)
class Preview:
    text: str
    image: bytes | None = None  # a PNG thumbnail, when asked for and the source can draw one


# (tree, file, want an image?) -> what peek shows, or None for "no preview available".
Resolver = Callable[[TreeSpec, FileSpec, bool], "Preview | None"]


def no_content(_spec: TreeSpec, _f: FileSpec, _image: bool) -> Preview | None:
    return None


def resolve(spec: TreeSpec, f: FileSpec, image: bool) -> Preview | None:
    p = f.content
    if p is None or p.source != "synthetic":
        return None
    text = render_text(spec, f)
    if text is None:
        return None
    png = page_png(text) if image and p.render in ("image", "both") else None
    return Preview(text, png)
