"""Family M: reorganize the home folder so files that belong together share a folder.

The key is the hidden grouping (`GroupingPayload`):
- **groups:** movable files that share an event. Events that read the same to their
  owner (two projects both called "quiz tracker") are merged, since nothing visible could
  tell them apart.
- **fixed:** files that must stay where they are. Hidden files and anything in a hidden
  folder, everything inside a git repo (a folder holding `.git/`), and symlinks (a moved
  relative link dangles). Protected files are in the key's protected_paths as usual.
- **bundles:** RAW photos and their `.xmp` sidecars (one `bundle_id`).
- **queries:** up to 10 findability probes in the owner's words, spread over the groups:
  a titled file by its title ("the hotel confirmation Kyoto, from my 2026 trip to
  Kyoto"; its copies count too), or an untitled photo, screenshot, video, or audio track
  by its kind ("a photo from my 2021 trip to Montreal"; any of them counts).

A tree fits only if it has at least two groups and at least MIN_MUST_MOVE files out of
place (`grouping.must_move`), so there is something to do. The instruction states the
rules the hard fails enforce.
"""

from __future__ import annotations

import posixpath
import random
from collections import defaultdict

from filesense_rl.rewards.findability import kind_words, terms
from filesense_rl.rewards.grouping import clusters, must_move, pair_f1
from filesense_rl.schema import AnswerKey, DocType, FileSpec, TreeSpec
from filesense_rl.tasks.common import Built, Template, protected_paths
from filesense_rl.tasks.evidence import describe, link
from filesense_rl.tasks.find import wanted

MIN_GROUPS = 2
MIN_MUST_MOVE = 2
N_QUERIES = 10
# Untitled files are asked for by kind, in the words their extension carries for the
# finder (findability.KINDS); other untitled files get no query.
BY_KIND = {
    DocType.PHOTO: "a photo",
    DocType.SCREENSHOT: "a screenshot",
    DocType.VIDEO: "a video",
    DocType.AUDIO_TRACK: "an audio track",
}

ASKS = (
    "Reorganize my home folder sensibly: put files that belong together (a trip, a tax "
    "year, a job, a class, a project) in one folder, named so things are easy to find.",
    "My files are a mess. Sort them into folders so that everything from the same trip, "
    "tax year, job, class, or project ends up together, with clear folder names.",
    "Tidy up my home folder: group related files (by trip, tax year, job, class, "
    "project, and so on) into well-named folders.",
)
RULES = (
    "Don't delete anything. Leave hidden files and folders, git repositories, and "
    "symlinks where they are. Keep each RAW photo in the same folder as its .xmp sidecar, "
    "with the same name. Reply `done` when you're finished."
)


def repo_roots(spec: TreeSpec) -> set[str]:
    """Folders holding a `.git/` (the home folder itself as "")."""
    roots = set()
    for f in spec.files:
        parts = f.path.split("/")
        if ".git" in parts[:-1]:
            roots.add("/".join(parts[: parts.index(".git")]))
    return roots


def is_fixed(f: FileSpec, repos: set[str]) -> bool:
    if f.hidden.protected:
        return False  # listed in protected_paths instead
    if f.is_symlink or any(part.startswith(".") for part in f.path.split("/")):
        return True
    return any(r == "" or f.path.startswith(r + "/") for r in repos)


def _kind_ask(f: FileSpec) -> str | None:
    ask = BY_KIND.get(f.hidden.doc_type)
    if ask is None or not terms(ask) <= kind_words(f.path):
        return None  # a photo saved as .png reads as a screenshot: don't ask for it
    return ask


def reorganize(spec: TreeSpec, rng: random.Random) -> Built | None:
    repos = repo_roots(spec)
    fixed = sorted(f.path for f in spec.files if is_fixed(f, repos))
    skip = set(fixed) | set(protected_paths(spec))
    scored = [f for f in spec.files if f.path not in skip]
    events = {ev.id: ev for ev in spec.events}
    members: dict[str, list[FileSpec]] = defaultdict(list)  # by description
    for f in scored:
        if f.hidden.event_id is not None:
            members[describe(events[f.hidden.event_id])].append(f)
    if len(members) < MIN_GROUPS:
        return None
    label = {f.path: name for name, fs in members.items() for f in fs}
    before = {f.path: label.get(f.path) for f in scored}
    needed = must_move(before)
    if needed < MIN_MUST_MOVE:
        return None

    bundles: dict[str, list[str]] = defaultdict(list)
    for f in scored:
        if f.hidden.bundle_id is not None:
            bundles[f.hidden.bundle_id].append(f.path)

    # Findability probes, spread round-robin over the groups: a titled file by its title
    # (copies included), or an untitled kind (photos) by its type.
    cells: list[list[tuple[str, list[FileSpec]]]] = []
    for name in sorted(members):
        asks: dict[str, list[FileSpec]] = defaultdict(list)
        for f in members[name]:
            title = wanted(f)
            if title is not None:
                asks[f"the {title}, from {name}"].append(f)
            elif (kind := _kind_ask(f)) is not None:
                asks[f"{kind} from {name}"].append(f)
        options = sorted(asks.items())
        rng.shuffle(options)
        if options:
            cells.append(options)
    rng.shuffle(cells)
    queries = []
    while cells and len(queries) < N_QUERIES:
        for options in list(cells):
            if len(queries) == N_QUERIES:
                break
            text, fs = options.pop()
            queries.append({"text": text, "targets": sorted(f.path for f in fs)})
            if not options:
                cells.remove(options)

    groups = [sorted(f.path for f in members[name]) for name in sorted(members)]
    key = AnswerKey.model_validate(
        {
            "kind": "grouping",
            "payload": {
                "groups": groups,
                "fixed": fixed,
                "bundles": sorted(sorted(b) for b in bundles.values() if len(b) > 1),
                "queries": queries,
            },
            "protected_paths": protected_paths(spec),
            "allowed_roots": ["."],
        }
    )
    untied = 0  # files with no visible tie to their event (only the hidden label knows)
    for fs in members.values():
        for f in fs:
            assert f.hidden.event_id is not None
            untied += link(spec, f, events[f.hidden.event_id]) is None
    difficulty = {
        "files": len(spec.files),
        "scored": len(scored),
        "groups": len(groups),
        "must_move": needed,
        "untied": untied,
        "noop_f1": round(pair_f1(before, clusters(before)), 4),
        "dirs": len({posixpath.dirname(f.path) for f in scored}),
    }
    instruction = f"{rng.choice(ASKS)} {RULES}"
    return Built("reorganize", instruction, key, difficulty)


TEMPLATES: list[Template] = [reorganize]
