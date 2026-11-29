"""Open Images photos: real personal-style photos, by scene, for photo peeks.

`fetch` downloads a few parquet files of `Fhrozen/openimages-narratives-v2` (Open Images V7
photos from Flickr, CC BY 2.0, with model-written captions) at a pinned commit, one file
at a time (each is downloaded in full, ~494 MB, then deleted), into the content cache. It
keeps photos whose caption matches a scene (wedding, party, beach ...) as small JPEG
thumbnails in the cache's ThumbStore, so image-mode peeks reuse them rather than copying,
plus an index with each photo's caption, author, and source URL (for attribution).
Nothing is ever written outside the cache root.

Trees stay offline: the generator picks a scene from the event, and a pointer's key
"scene:k" means the k-th photo of that scene (mod how many were kept), so it resolves
the same way on any machine that fetched the same files.
"""

from __future__ import annotations

import io
import json
import re
import shutil
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from PIL import Image

from filesense_rl.content.thumbnail import ThumbStore

REPO = "Fhrozen/openimages-narratives-v2"
REVISION = "e4eff2b2d518549dd3236a62f568323f2129242a"
FILES = tuple(f"data/train_0-{i:05d}-of-00100.parquet" for i in range(10))
CAP = 400  # photos kept per scene
THUMB = 448  # longest side, pixels
# Scenes, rarest first: a caption takes the first scene its opening sentences match.
SCENES: tuple[tuple[str, str], ...] = (
    ("wedding", r"\b(wedding|bride|groom)\b"),
    ("party", r"\b(birthday|cake|candles|balloons?|party|celebrat\w*)\b"),
    ("beach", r"\b(beach|ocean|seashore|sand)\b"),
    ("mountain", r"\b(mountains?(?! bike)|hiking|hikers?|(hiking|mountain|dirt|forest) trail)\b"),
    ("room", r"\b(living room|kitchen|bedroom|sofa|couch)\b"),
    ("food", r"\b(plate of|bowl of|meal)\b|(?<!(cat|dog) )\bfood\b(?! truck)"),
    ("city", r"\b(street|skyline|city|downtown)\b"),
    ("group", r"\b(group of people|friends)\b"),
)
SCENE_NAMES = tuple(name for name, _ in SCENES)
_PATTERNS = tuple((name, re.compile(pat, re.IGNORECASE)) for name, pat in SCENES)


def _dir(root: Path) -> Path:
    return Path(root) / "open_images"


def opening(caption: str, sentences: int = 2, limit: int = 300) -> str:
    """The first sentences of a caption, cut to `limit` characters."""
    parts = re.split(r"(?<=[.!?])\s+", " ".join(caption.split()))
    text = " ".join(parts[:sentences])
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def scene_of(caption: str) -> str | None:
    head = opening(caption)
    return next((name for name, pat in _PATTERNS if pat.search(head)), None)


def _download(filename: str, dest: Path) -> Path:
    from huggingface_hub import hf_hub_url

    url = hf_hub_url(REPO, filename, repo_type="dataset", revision=REVISION)
    out = dest / Path(filename).name
    req = urllib.request.Request(url, headers={"User-Agent": "filesense-rl"})
    with urllib.request.urlopen(req) as r, out.open("wb") as fh:
        shutil.copyfileobj(r, fh, length=1 << 20)
    return out


def _thumbnail(data: bytes) -> tuple[bytes, tuple[int, int]]:
    img = Image.open(io.BytesIO(data))
    size = img.size
    img = img.convert("RGB")
    img.thumbnail((THUMB, THUMB))
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=82)
    return out.getvalue(), size


def fetch(
    root: Path,
    files: Sequence[str] = FILES,
    *,
    download: Callable[[str, Path], Path] | None = None,
    cap: int = CAP,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Build the photo index under `root`; returns photos kept per scene."""
    import pyarrow.parquet as pq  # only fetching needs it

    download = download or _download

    base = _dir(root)
    store = ThumbStore(root)
    tmp = base / "download"
    base.mkdir(parents=True, exist_ok=True)
    for old in _shas(base):  # a re-fetch starts clean: drop the last fetch's photos
        store.path(old, ".jpg").unlink(missing_ok=True)
    kept: dict[str, list[dict]] = {name: [] for name in SCENE_NAMES}
    for filename in files:
        tmp.mkdir(exist_ok=True)
        log(f"downloading {filename}")
        path = download(filename, tmp)
        try:
            pf = pq.ParquetFile(path)
            cols = ["ImageId", "caption", "Author", "OriginalURL", "image"]
            for batch in pf.iter_batches(batch_size=64, columns=cols):
                for row in batch.to_pylist():
                    scene = scene_of(row["caption"] or "")
                    if scene is None or len(kept[scene]) >= cap:
                        continue
                    image = row["image"]
                    data = image["bytes"] if isinstance(image, dict) else image
                    try:
                        jpeg, (w, h) = _thumbnail(data)
                    except OSError:
                        continue  # an undecodable image: skip it
                    kept[scene].append(
                        {
                            "id": row["ImageId"],
                            "sha": store.put(jpeg),
                            "caption": opening(row["caption"]),
                            "author": row["Author"],
                            "url": row["OriginalURL"],
                            "width": w,
                            "height": h,
                        }
                    )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        log("kept " + ", ".join(f"{k} {len(v)}" for k, v in kept.items()))
    index = {
        "repo": REPO,
        "revision": REVISION,
        "files": list(files),
        "cap": cap,
        "scenes": dict(SCENES),
        "photos": {k: sorted(v, key=lambda p: p["id"]) for k, v in kept.items()},
    }
    out = base / "index.json"
    out.with_suffix(".tmp").write_text(json.dumps(index, indent=1, sort_keys=True))
    out.with_suffix(".tmp").replace(out)
    _load.cache_clear()
    return {k: len(v) for k, v in kept.items()}


def _shas(base: Path) -> list[str]:
    try:
        index = json.loads((base / "index.json").read_text())
    except FileNotFoundError:
        return []
    return [p["sha"] for photos in index["photos"].values() for p in photos if "sha" in p]


@dataclass(frozen=True)
class Photo:
    id: str
    caption: str
    author: str
    url: str
    width: int
    height: int
    sha: str
    thumb: Path

    def jpeg(self) -> bytes:
        return self.thumb.read_bytes()


@cache
def _load(root: Path) -> dict[str, list[Photo]] | None:
    try:
        index = json.loads((_dir(root) / "index.json").read_text())
    except FileNotFoundError:
        return None
    store = ThumbStore(root)
    return {
        scene: [Photo(**p, thumb=store.path(p["sha"], ".jpg")) for p in photos]
        for scene, photos in index["photos"].items()
    }


def photo(root: Path, key: str) -> Photo | None:
    """The photo a "scene:k" key names, or None if not fetched (or none kept for it)."""
    photos = _load(Path(root))
    scene, _, k = key.partition(":")
    pool = (photos or {}).get(scene)
    if not pool or not k.isdigit():
        return None
    return pool[int(k) % len(pool)]
