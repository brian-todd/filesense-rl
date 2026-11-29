"""Family M findability: can someone find things in the reorganized tree?

A `Finder` gets the final tree and one request in the owner's words ("the hotel
confirmation Kyoto, from my 2026 trip to Kyoto") and returns the files it would pick, all
equally good; a query scores the share of them that are its targets (none = 0).

`LexicalFinder` is the deterministic stand-in used until a model evaluator exists
(PLAN.md: the frozen base model, from Phase 9). It searches every visible path at once,
the way `find` would, and scores a file by the query words its path carries (its folders'
names and its own). Words are weighted by how rare they are among the tree's names: a word
in every photo's folder says little, "Kyoto" says a lot, and a query word no name carries
counts as the rarest of all. The best files win, but only if they carry at least half the
query's weight, so a photo from the wrong trip doesn't count; ties split the credit.

So a photo named IMG_0481.HEIC is findable only inside a folder that names its event, and
a file renamed to noise only once it gets a real name. Media files also carry their kind
("photo", "screenshot", "video", "audio track") as words, since a camera name rarely says
it. Words for the kind of
event ("trip", "job") don't count: the event's own name finds it. Hidden entries are
skipped.
"""

from __future__ import annotations

import math
import posixpath
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from filesense_rl.schema import TreeState

MIN_SHARE = 0.5  # of the query's weight a file must carry to be picked

Finder = Callable[[TreeState, str], list[str]]

_STOP = frozenset(
    {
        "a", "an", "the", "my", "of", "from", "to", "for", "in", "at", "on", "and", "or",
        "with", "s", "file", "files", "folder",
        # How events are named ("my 2023 trip to Lima"): the name, not the kind, finds it.
        "trip", "term", "job", "hobby", "visit", "project", "move", "buying",
    }
)  # fmt: skip
# What a media file is, by extension, in the words a request would use ("a photo from
# my trip", "an audio track from ..."), since a camera or player name rarely says it.
KINDS: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(("jpg", "jpeg", "heic", "nef", "cr2", "arw", "dng"), ("photo",)),
    "png": ("screenshot",),
    **dict.fromkeys(("mp4", "mov"), ("video",)),
    **dict.fromkeys(("mp3", "m4a", "flac", "wav"), ("audio", "track")),
}
YEAR = re.compile(r"(?<!\d)(19\d\d|20\d\d)(?=\d{4}(?!\d)|(?!\d))")


def singular(w: str) -> str:
    if w.endswith(("xes", "sses", "ches", "shes")):
        return w[:-2]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def terms(text: str) -> set[str]:
    """Content words, lowercased and singular, plus any year inside a date or a run of
    digits ("20210707_131952" -> "2021")."""
    low = text.lower()
    out = {singular(w) for w in re.split(r"[\W_]+", low) if w and w not in _STOP}
    out |= set(YEAR.findall(low))
    return out


def kind_words(path: str) -> set[str]:
    """The words a media file's kind adds to its name (empty for other files)."""
    ext = posixpath.splitext(path)[1].lower().lstrip(".")
    return set(KINDS.get(ext, ()))


def _name_terms(path: str, *, is_file: bool) -> set[str]:
    t = terms(posixpath.basename(path))
    return t | kind_words(path) if is_file else t


@dataclass(frozen=True)
class _View:
    files: list[str]
    path_terms: dict[str, set[str]]  # a file's own words plus its folders'
    weight: dict[str, float]  # idf over entry names
    rarest: float  # the weight of a word no name carries: above any word in the tree

    @staticmethod
    def of(state: TreeState) -> _View:
        def visible(path: str) -> bool:
            return not any(part.startswith(".") for part in path.split("/"))

        own: dict[str, set[str]] = {}
        for d in state.dirs:
            if visible(d.path):
                own[d.path] = _name_terms(d.path, is_file=False)
        files = sorted(f.path for f in state.files if visible(f.path))
        for f in files:
            own[f] = _name_terms(f, is_file=True)
        path_terms: dict[str, set[str]] = {"": set()}
        for p in sorted(own, key=lambda p: p.count("/")):
            path_terms[p] = own[p] | path_terms.get(posixpath.dirname(p), set())
        df = Counter(t for ts in own.values() for t in ts)
        n = len(own) + 1
        weight = {t: math.log(n / c) + 0.1 for t, c in df.items()}
        return _View(files, path_terms, weight, math.log(n + 1) + 0.1)


class LexicalFinder:
    """Rarity-weighted word matching over every visible file path."""

    def __call__(self, state: TreeState, query: str) -> list[str]:
        return self.find(_View.of(state), query)

    def find(self, view: _View, query: str) -> list[str]:
        # A word no name in the tree carries counts as rare as can be: the tree has lost it.
        # Sorted, so float sums don't depend on set order.
        want = {t: view.weight.get(t, view.rarest) for t in sorted(terms(query))}
        total = sum(want.values())
        if not total:
            return []
        scored = [
            (sum(w for t, w in want.items() if t in view.path_terms[p]), p) for p in view.files
        ]
        best = max((s for s, _ in scored), default=0.0)
        if best < MIN_SHARE * total - 1e-9:
            return []
        return [p for s, p in scored if s >= best - 1e-9]


def _share(picked: list[str], targets: set[str]) -> float:
    return sum(p in targets for p in picked) / len(picked) if picked else 0.0


def findability(
    state: TreeState,
    queries: Iterable[tuple[str, set[str]]],
    finder: Finder | None = None,
) -> float:
    """Mean share of the finder's picks that are targets, over (query, final target
    paths) pairs (1.0 if there are none)."""
    queries = list(queries)
    if not queries:
        return 1.0
    if finder is None:  # build the view once for every query
        lexical, view = LexicalFinder(), _View.of(state)
        results = [_share(lexical.find(view, text), targets) for text, targets in queries]
    else:
        results = [_share(finder(state, text), targets) for text, targets in queries]
    return sum(results) / len(results)
