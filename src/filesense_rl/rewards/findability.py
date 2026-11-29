"""Family M findability: can someone find things in the reorganized tree?

A `Finder` gets the final tree and one request in the owner's words ("the boarding pass
from my 2021 trip to Montreal") and names the file it settles on, after listing at most
`max_steps` folders. A query counts as found when that file is one of its targets.

`LexicalFinder` is the deterministic stand-in used until a model evaluator exists
(PLAN.md: the frozen base model, from Phase 9). It walks best-first: list the folder
whose path shares the most words with the query, remember the best-matching file seen,
and stop early once a file matches every query word. Media files also carry their kind
("photo", "video") as a word, since a camera name rarely says it. Hidden entries are
skipped, as a person browsing would.
"""

from __future__ import annotations

import heapq
import posixpath
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from filesense_rl.schema import TreeState

MAX_STEPS = 6  # folder listings per query

Finder = Callable[[TreeState, str], str | None]

_STOP = frozenset(
    {
        "a", "an", "the", "my", "of", "from", "to", "for", "in", "at", "on", "and", "or",
        "with", "s", "file", "files", "folder",
    }
)  # fmt: skip
_KIND = {
    **dict.fromkeys(("jpg", "jpeg", "heic", "png", "nef", "cr2", "arw", "dng"), "photo"),
    **dict.fromkeys(("mp4", "mov"), "video"),
    **dict.fromkeys(("mp3", "m4a", "flac", "wav"), "song"),
}
_YEAR = re.compile(r"(?<!\d)(19\d\d|20\d\d)(?=\d{4}(?!\d)|(?!\d))")


def _norm(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def terms(text: str) -> set[str]:
    """Content words, lowercased and singular, plus any year inside a date or a run of
    digits ("20210707_131952" -> "2021")."""
    low = text.lower()
    out = {_norm(w) for w in re.split(r"[\W_]+", low) if w and w not in _STOP}
    out |= set(_YEAR.findall(low))
    return out


def _file_terms(path: str) -> set[str]:
    t = terms(path)
    ext = posixpath.splitext(path)[1].lower().lstrip(".")
    if ext in _KIND:
        t.add(_KIND[ext])
    return t


@dataclass(frozen=True)
class _View:
    subdirs: dict[str, list[str]]
    files: dict[str, list[str]]

    @staticmethod
    def of(state: TreeState) -> _View:
        subdirs: dict[str, list[str]] = {}
        files: dict[str, list[str]] = {}

        def visible(path: str) -> bool:
            return not any(part.startswith(".") for part in path.split("/"))

        for d in state.dirs:
            if visible(d.path):
                subdirs.setdefault(posixpath.dirname(d.path), []).append(d.path)
        for f in state.files:
            if visible(f.path):
                files.setdefault(posixpath.dirname(f.path), []).append(f.path)
        return _View(subdirs, files)


class LexicalFinder:
    """Best-first word matching over folder and file paths."""

    def __init__(self, max_steps: int = MAX_STEPS) -> None:
        self.max_steps = max_steps

    def __call__(self, state: TreeState, query: str) -> str | None:
        return self.find(_View.of(state), query)

    def find(self, view: _View, query: str) -> str | None:
        want = terms(query)
        if not want:
            return None
        frontier: list[tuple[int, int, str]] = [(0, 0, "")]
        best: tuple[int, str] | None = None
        for _ in range(self.max_steps):
            if not frontier:
                break
            _, _, folder = heapq.heappop(frontier)
            for path in sorted(view.files.get(folder, [])):
                hit = len(want & _file_terms(path))
                if hit and (best is None or hit > best[0]):
                    best = (hit, path)
            if best is not None and best[0] == len(want):
                break
            for sub in view.subdirs.get(folder, []):
                heapq.heappush(frontier, (-len(want & terms(sub)), sub.count("/"), sub))
        return best[1] if best else None


def findability(
    state: TreeState,
    queries: Iterable[tuple[str, set[str]]],
    finder: Finder | None = None,
) -> float:
    """Fraction of (query, final target paths) pairs the finder gets right (1.0 if none)."""
    finder = finder or LexicalFinder()
    results = [finder(state, text) in targets for text, targets in queries]
    return sum(results) / len(results) if results else 1.0
