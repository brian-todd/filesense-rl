"""Thumbnails: a text rendering drawn as a small page, and a cache to keep them in.

Pages are a fixed size (portrait, US-letter shaped), so content work doesn't depend on
the model; the model's per-image token budget is set at training time. Drawing uses
Pillow's bundled font, so output depends only on the text and the Pillow version.
"""

from __future__ import annotations

import hashlib
import io
import os
import textwrap
from functools import cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PAGE = (448, 580)  # pixels; 8.5 x 11 at about 53 dpi
MARGIN = 28
BODY_PT, TITLE_PT = 13, 17
WRAP = 56  # characters per line at BODY_PT
DEFAULT_CACHE = Path("/data/projects/filesense-rl/cache/content")


@cache
def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def page_png(text: str) -> bytes:
    """`text` drawn as a page: the first line as a heading, the rest wrapped below."""
    img = Image.new("L", PAGE, 255)
    draw = ImageDraw.Draw(img)
    lines = text.rstrip("\n").split("\n")
    y = MARGIN
    for i, line in enumerate(lines):
        font = _font(TITLE_PT if i == 0 else BODY_PT)
        for part in textwrap.wrap(line, WRAP) or [""]:
            if y > PAGE[1] - MARGIN:
                break
            draw.text((MARGIN, y), part, font=font, fill=30)
            y += (TITLE_PT if i == 0 else BODY_PT) + 6
        y += 6 if i == 0 else 0
    out = io.BytesIO()
    img.save(out, format="PNG", optimize=True)
    return out.getvalue()


def _suffix(data: bytes) -> str:
    if data.startswith(b"\x89PNG"):
        return ".png"
    if data.startswith(b"\xff\xd8"):
        return ".jpg"
    raise ValueError("thumbnails must be PNG or JPEG")


class ThumbStore:
    """Thumbnails (PNG pages, JPEG photos) on disk, named by their SHA-256 and written only
    when first peeked."""

    def __init__(self, root: Path = DEFAULT_CACHE) -> None:
        self.root = Path(root) / "thumbs"

    def path(self, sha: str, suffix: str = ".png") -> Path:
        return self.root / sha[:2] / f"{sha}{suffix}"

    def put(self, data: bytes) -> str:
        sha = hashlib.sha256(data).hexdigest()
        dest = self.path(sha, _suffix(data))
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)  # atomic, so parallel rollouts never see half a file
        return sha

    def get(self, sha: str) -> bytes:
        for suffix in (".png", ".jpg"):
            if (p := self.path(sha, suffix)).exists():
                return p.read_bytes()
        raise FileNotFoundError(f"no thumbnail {sha}")
