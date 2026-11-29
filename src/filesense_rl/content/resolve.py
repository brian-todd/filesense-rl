"""Resolving a file's content pointer into what `peek` shows.

Resolution is lazy: nothing is rendered, drawn, or read from the cache until a file is
peeked. `synthetic` pointers render from the spec (content/synthetic.py) and documents are
drawn as pages. `open_images` photos show the fetched photo's caption and thumbnail; if
the photos haven't been fetched, they fall back to synthetic text. Other sources have no
preview yet.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from filesense_rl.content.adapters import open_images
from filesense_rl.content.synthetic import render_text
from filesense_rl.content.thumbnail import DEFAULT_CACHE, page_png, page_text
from filesense_rl.schema import FileSpec, TreeSpec


@dataclass(frozen=True)
class Preview:
    text: str
    image: bytes | None = None  # PNG or JPEG, when asked for and the source can draw one


# (tree, file, want an image?) -> what peek shows, or None for "no preview available".
Resolver = Callable[[TreeSpec, FileSpec, bool], "Preview | None"]


def no_content(_spec: TreeSpec, _f: FileSpec, _image: bool) -> Preview | None:
    return None


class Content:
    """The default resolver, reading fetched sources from `root` (the content cache)."""

    def __init__(self, root: Path = DEFAULT_CACHE) -> None:
        self.root = Path(root)

    def __call__(self, spec: TreeSpec, f: FileSpec, image: bool) -> Preview | None:
        p = f.content
        if p is None:
            return None
        if p.source == "open_images":
            pic = open_images.photo(self.root, p.key)
            if pic is None:
                text = render_text(spec, f)
                return Preview(text) if text else None
            text = render_text(spec, f, scene=pic.caption, dims=(pic.width, pic.height))
            return Preview(text or "", pic.jpeg() if image else None)
        if p.source != "synthetic":
            return None
        text = render_text(spec, f)
        if text is None:
            return None
        png = page_png(text) if image and p.render in ("image", "both") else None
        return Preview(text, png)


def peek_shows(resolver: Resolver, spec: TreeSpec, f: FileSpec, image: bool) -> str | None:
    """The text a peek of `f` shows, None if it has no preview. A text peek shows the
    rendering; an image peek of a page shows only the lines drawn on it, and a photo's
    thumbnail shows no text at all (its date and caption stay in the rendering)."""
    preview = resolver(spec, f, image)
    if preview is None:
        return None
    if preview.image is None:
        return preview.text  # printed as text, image mode or not
    if f.content is not None and f.content.source == "synthetic":
        return page_text(preview.text)
    return ""
