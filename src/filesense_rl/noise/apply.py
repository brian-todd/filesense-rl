"""Noise: the ways real folders drift from how their files were made.

- hashed names: a file renamed to something that says nothing (a hex blob, a chat-app
  export name, "scan0042"); its doc_type and event stay true.
- misleading names: a file renamed to words that suggest another type (a lease called
  "receipt 12.pdf").
- mtime damage: a whole folder copied at some later time, resetting every mtime, so dates
  stop pointing at the event.
- duplicates: "name (1).ext" copies of event files beside the original, labeled
  deletable with duplicate_of set (the visible clue one-shot tasks rely on). Browser
  re-downloads of background files come from the Downloads area, not from here.

Rates come from NoiseConfig, scaled by messiness: 2 * (1 - tidiness), so a perfectly tidy
persona gets none and a chaotic one gets double. Only user files are touched: never
protected, deletable, or symlinked-to files, code and config, bundle members, or version
families (whose names carry their own signal).
"""

from __future__ import annotations

import posixpath
import random
from datetime import datetime, timedelta

from filesense_rl.emit.template import TreeBuilder
from filesense_rl.schema import DocType, FileSpec
from filesense_rl.schema.config import NoiseConfig

SKIP_TYPES = {DocType.SOURCE_CODE, DocType.CONFIG, DocType.LOG, DocType.INSTALLER}
# Words a misleading name may borrow, by the type they suggest.
SUGGESTS: dict[DocType, str] = {
    DocType.RECEIPT: "receipt",
    DocType.INVOICE: "invoice",
    DocType.TAX_FORM: "tax form",
    DocType.LEASE: "lease",
    DocType.RESUME: "resume",
    DocType.PAY_STUB: "pay stub",
    DocType.BANK_STATEMENT: "statement",
    DocType.NOTES: "notes",
    DocType.PRESENTATION: "slides",
    DocType.LETTER: "letter",
    DocType.PHOTO: "photo",
    DocType.BOARDING_PASS: "ticket",
    DocType.CONTRACT: "contract",
    DocType.ESSAY: "essay",
}


def _split(name: str) -> tuple[str, str]:
    """("stem", ".ext"), treating .tar.gz as one extension."""
    if name.endswith(".tar.gz"):
        return name[: -len(".tar.gz")], ".tar.gz"
    stem, dot, ext = name.rpartition(".")
    return (stem, dot + ext) if stem else (name, "")


def _candidates(b: TreeBuilder) -> list[FileSpec]:
    targets = {
        posixpath.normpath(posixpath.join(posixpath.dirname(f.path), f.symlink_to))
        for f in b.files.values()
        if f.symlink_to is not None
    }
    out = []
    for path in sorted(b.files):
        f = b.files[path]
        h = f.hidden
        if (
            h.protected
            or h.deletable
            or f.symlink_to is not None
            or path in targets
            or h.doc_type in SKIP_TYPES
            or h.bundle_id is not None
            or h.is_final is not None
            or h.event_id is None
            or path.startswith(".")
        ):
            continue
        out.append(f)
    return out


def _rename(b: TreeBuilder, f: FileSpec, name: str, note: str) -> bool:
    folder = f.path.rpartition("/")[0]
    path = f"{folder}/{name}" if folder else name
    if b.taken(path):
        return False
    del b.files[f.path]
    hidden = f.hidden.model_copy(update={"description": f"{f.hidden.description} ({note})"})
    b.files[path] = f.model_copy(update={"path": path, "hidden": hidden})
    return True


def _hashed(rng: random.Random, f: FileSpec) -> str:
    _, ext = _split(f.path.rpartition("/")[2])
    r = rng.random()
    if f.hidden.doc_type in (DocType.PHOTO, DocType.VIDEO):
        if r < 0.5:
            return f"IMG-{f.mtime:%Y%m%d}-WA{rng.randint(0, 9999):04d}{ext}"
        return f"{rng.getrandbits(64):016x}{ext}"
    if r < 0.4:
        return f"{rng.getrandbits(32):08x}{ext}"
    if r < 0.7:
        return f"scan{rng.randint(1, 9999):04d}{ext}"
    return f"file_{rng.getrandbits(24):06x}{ext}"


def _misleading(rng: random.Random, b: TreeBuilder, f: FileSpec) -> str:
    _, ext = _split(f.path.rpartition("/")[2])
    word = rng.choice(sorted(w for t, w in SUGGESTS.items() if t != f.hidden.doc_type))
    return b.name(f"{word} {rng.randint(1, 99)}", ext.lstrip(".") or None, f.mtime, user=False)


def _damage(rng: random.Random, b: TreeBuilder, budget: int, now: datetime) -> None:
    """Reset mtimes folder by folder (a copy from a backup) until `budget` files."""
    by_folder: dict[str, list[FileSpec]] = {}
    for f in _candidates(b):
        by_folder.setdefault(f.path.rpartition("/")[0], []).append(f)
    folders = sorted(by_folder)
    rng.shuffle(folders)
    for folder in folders:
        if budget <= 0:
            return
        files = by_folder[folder]
        newest = max(f.mtime for f in files)
        if newest >= now - timedelta(hours=1):
            continue
        span = (now - newest).total_seconds()
        t = newest + timedelta(seconds=int(rng.uniform(0.1 * span, span - 3_600)))
        for i, f in enumerate(files):
            when = min(now, t + timedelta(seconds=i * rng.randint(0, 2)))
            hidden = f.hidden.model_copy(
                update={"description": f"{f.hidden.description} (mtime reset by a copy)"}
            )
            b.files[f.path] = f.model_copy(
                update={"mtime": when, "ctime": when, "atime": when, "hidden": hidden}
            )
        budget -= len(files)


def _duplicate(rng: random.Random, b: TreeBuilder, f: FileSpec, now: datetime) -> None:
    folder, _, name = f.path.rpartition("/")
    stem, ext = _split(name)
    path = f"{folder}/{stem} (1){ext}" if folder else f"{stem} (1){ext}"
    later = min(now, f.mtime + timedelta(seconds=rng.randint(60, 60 * 86_400)))
    b.add(
        path,
        f.size,
        later,
        f.hidden.doc_type,
        event_id=f.hidden.event_id,
        sensitivity=f.hidden.sensitivity,
        deletable=True,
        duplicate_of=f.path,
        description=f"duplicate of {f.path}",
        content=f.content,
    )


def apply_noise(rng: random.Random, b: TreeBuilder, tidiness: float, cfg: NoiseConfig) -> None:
    m = 2.0 * (1.0 - tidiness)
    for f in _candidates(b):
        if rng.random() < cfg.hashed_name_rate * m:
            _rename(b, f, _hashed(rng, f), "hashed name")
    for f in _candidates(b):
        if rng.random() < cfg.misleading_name_rate * m:
            _rename(b, f, _misleading(rng, b, f), "misleading name")
    n = len(_candidates(b))
    _damage(rng, b, round(n * cfg.mtime_damage_rate * m), b.now)
    for f in _candidates(b):
        if rng.random() < cfg.duplicate_rate * m:
            _duplicate(rng, b, f, b.now)
