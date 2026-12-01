"""Tokenized SFT examples, cached on disk.

Tokenizing renders every prefix of each conversation through the chat template: minutes
for ~10k examples on one core. The first run tokenizes on every CPU core and saves the
tokens; later runs, and the other processes of a multi-GPU run, load them. The cache key
covers the examples (their ids), the tokenizer and its chat template, the thinking
setting, the image settings for a vision model, and VERSION (bump it when
`model.tokenize` changes).

Files are .npz (no pickle) in the data root's cache, one per key: flat token arrays,
and each example's thumbnail SHA-256s.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, overload

import numpy as np
import transformers

from filesense_rl.schema import SFTExample

from .dist import Dist
from .model import HF_CACHE, IGNORE, Tokenized, chat_template, load_tokenizer, tokenize
from .vision import Vision

VERSION = 2
CACHE = HF_CACHE.parent / "tokenized"
WAIT_SECONDS = 3 * 3600  # other processes wait this long for the first to tokenize


class TokenStore(Sequence[Tokenized]):
    """Tokenized examples held as flat arrays; a Tokenized is built only when indexed."""

    def __init__(self, ids: np.ndarray, mask: np.ndarray, offsets: np.ndarray,
                 images: np.ndarray | None = None, image_offsets: np.ndarray | None = None,
                 rows: Sequence[int] | None = None) -> None:  # fmt: skip
        self.ids, self.mask, self.offsets = ids, mask, offsets
        n = len(offsets) - 1
        self.images = np.zeros(0, "<U64") if images is None else images
        self.image_offsets = np.zeros(n + 1, np.int64) if image_offsets is None else image_offsets
        self.rows = list(range(len(offsets) - 1)) if rows is None else list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    @overload
    def __getitem__(self, i: int) -> Tokenized: ...
    @overload
    def __getitem__(self, i: slice) -> Sequence[Tokenized]: ...
    def __getitem__(self, i: int | slice) -> Tokenized | Sequence[Tokenized]:
        if isinstance(i, slice):
            return self.subset(range(len(self))[i])
        a, b = self.offsets[self.rows[i]], self.offsets[self.rows[i] + 1]
        ids = self.ids[a:b]
        labels = np.where(self.mask[a:b], ids, IGNORE)
        c, e = self.image_offsets[self.rows[i]], self.image_offsets[self.rows[i] + 1]
        return Tokenized(ids.tolist(), labels.tolist(), tuple(self.images[c:e].tolist()))

    def length(self, i: int) -> int:
        r = self.rows[i]
        return int(self.offsets[r + 1] - self.offsets[r])

    def subset(self, keep: Sequence[int]) -> TokenStore:
        return TokenStore(self.ids, self.mask, self.offsets, self.images, self.image_offsets,
                          [self.rows[i] for i in keep])  # fmt: skip


def cache_key(
    examples: Sequence[SFTExample], tok: Any, thinking: bool, vision: Vision | None = None
) -> str:
    h = hashlib.sha256()
    meta = {"version": VERSION, "transformers": transformers.__version__, "thinking": thinking,
            "tokenizer": tok.name_or_path, "vocab": len(tok),
            "vision": vision.settings() if vision else None}  # fmt: skip
    h.update(json.dumps(meta, sort_keys=True).encode())
    h.update(chat_template(tok).encode())
    for e in examples:
        h.update(e.id.encode() + b"\n")
    return h.hexdigest()[:24]


_TOK: Any = None
_VISION: Vision | None = None


def _init(model: str, vision: Vision | None) -> None:
    global _TOK, _VISION
    _TOK, _VISION = load_tokenizer(model), vision


def _one(job: tuple[SFTExample, bool]) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    example, thinking = job
    t = tokenize(example, _TOK, thinking=thinking, vision=_VISION)
    ids = np.asarray(t.input_ids, dtype=np.int32)
    return ids, np.asarray(t.labels, dtype=np.int64) != IGNORE, t.images


def build(examples: Sequence[SFTExample], model: str, *, thinking: bool,
          vision: Vision | None = None, workers: int | None = None) -> TokenStore:  # fmt: skip
    """Tokenize `examples` (in order) on `workers` processes (default: every core)."""
    workers = max(1, min(workers or os.cpu_count() or 1, len(examples)))
    jobs = [(e, thinking) for e in examples]
    if workers == 1:
        _init(model, vision)
        parts = [_one(j) for j in jobs]
    else:
        with multiprocessing.get_context("spawn").Pool(workers, _init, (model, vision)) as pool:
            parts = pool.map(_one, jobs, chunksize=max(1, len(jobs) // (workers * 8)))
    offsets = np.zeros(len(parts) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(p[0]) for p in parts])
    image_offsets = np.zeros(len(parts) + 1, dtype=np.int64)
    image_offsets[1:] = np.cumsum([len(p[2]) for p in parts])
    images = np.asarray([s for p in parts for s in p[2]], dtype="<U64")
    if not parts:
        return TokenStore(np.zeros(0, np.int32), np.zeros(0, bool), offsets)
    ids = np.concatenate([p[0] for p in parts])
    mask = np.concatenate([p[1] for p in parts])
    return TokenStore(ids, mask, offsets, images, image_offsets)


def save(store: TokenStore, path: Path) -> None:
    """Write atomically: other processes never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(tmp, ids=store.ids, mask=store.mask, offsets=store.offsets,
             images=store.images, image_offsets=store.image_offsets)  # fmt: skip
    tmp.replace(path)


def load(path: Path) -> TokenStore:
    with np.load(path, allow_pickle=False) as z:
        return TokenStore(z["ids"], z["mask"], z["offsets"], z["images"], z["image_offsets"])


def tokenized(examples: Sequence[SFTExample], model: str, *, thinking: bool,
              vision: Vision | None = None, d: Dist | None = None,
              cache: Path = CACHE) -> tuple[TokenStore, bool]:  # fmt: skip
    """The examples tokenized, from the cache if there; (store, whether it was cached).
    With several processes the first builds the file and the others wait for it."""
    d = d or Dist()
    path = cache / f"{cache_key(examples, load_tokenizer(model), thinking, vision)}.npz"
    if path.exists():
        return load(path), True
    if d.main:
        save(build(examples, model, thinking=thinking, vision=vision), path)
        return load(path), False
    deadline = time.time() + WAIT_SECONDS
    while not path.exists():  # if the first process fails, torchrun stops this one
        if time.time() > deadline:
            raise TimeoutError(f"no tokenized examples at {path} after {WAIT_SECONDS}s")
        time.sleep(2)
    return load(path), False
