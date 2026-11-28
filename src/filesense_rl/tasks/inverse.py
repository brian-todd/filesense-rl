"""Family E: inverse. Given the target listing, write the commands that produce it.

The prompt already lists the tree as it is; the instruction adds the files as they should
end up. Hidden changes are 1-6 random renames, moves (into existing or new folders),
deletions, and permission flips. Every changed file has a unique (size, mtime) pair, so
the model can tell which file went where from the listings alone.
"""

from __future__ import annotations

import posixpath
import random
from collections import Counter

from filesense_rl.fs import state_from_spec
from filesense_rl.render.listing import render_rows, rows_from_state
from filesense_rl.schema import AnswerKey, FileSpec, TreeSpec, TreeState, check_key
from filesense_rl.tasks.common import Built, Template, basename, protected_paths, regular

MAX_FILES = 80  # the listing appears twice in the prompt
NEW_FOLDERS = ("Archive", "Old", "Sorted", "Keep", "To review", "2020s", "misc")
SKIP_DIRS = (".ssh", ".cache", ".git", "__pycache__")


def _candidates(spec: TreeSpec) -> list[FileSpec]:
    files = regular(spec)
    sig = Counter((f.size, f.mtime) for f in files)
    return [
        f
        for f in files
        if not f.hidden.protected
        and not basename(f.path).startswith(".")
        and sig[(f.size, f.mtime)] == 1
        and not any(part in SKIP_DIRS for part in f.path.split("/"))
    ]


def _renamed(rng: random.Random, name: str) -> str:
    stem, dot, ext = name.rpartition(".")
    if not dot or not stem:
        stem, ext = name, ""
    choice = rng.randrange(4)
    if choice == 0:
        new = stem.lower().replace(" ", "_")
    elif choice == 1:
        new = f"old {stem}"
    elif choice == 2:
        new = f"{stem}-backup"
    else:
        new = stem.upper()
    return f"{new}.{ext}" if ext else new


def _target(rng: random.Random, spec: TreeSpec, f: FileSpec) -> tuple[str | None, int | None]:
    dirs = [d.path for d in spec.dirs if not any(part in SKIP_DIRS for part in d.path.split("/"))]
    folder, name = posixpath.dirname(f.path), basename(f.path)
    op = rng.choice(["rename", "move", "move_new", "delete", "chmod"])
    if op == "rename":
        return posixpath.join(folder, _renamed(rng, name)), None
    if op == "move" and dirs:
        return posixpath.join(rng.choice(sorted(dirs)), name), None
    if op == "move_new":
        parent = rng.choice(["", folder])
        return posixpath.join(parent, rng.choice(NEW_FOLDERS), name), None
    if op == "chmod":
        return f.path, f.mode & ~0o111 if f.mode & 0o111 else f.mode | 0o111  # chmod -x / +x
    return None, None  # delete


def reproduce(spec: TreeSpec, rng: random.Random) -> Built | None:
    if len(spec.files) > MAX_FILES:
        return None
    candidates = _candidates(spec)
    if not candidates:
        return None
    chosen = rng.sample(candidates, min(len(candidates), rng.randint(1, 6)))
    placements: list[dict[str, str | int | None]] = []
    for f in chosen:
        target, mode = _target(rng, spec, f)
        if target == f.path and mode is None:
            continue
        placements.append({"path": f.path, "target": target, "mode": mode})
    if not placements:
        return None
    key = AnswerKey(
        kind="state",
        payload={"placements": sorted(placements, key=lambda p: str(p["path"]))},
        protected_paths=protected_paths(spec),
        allowed_roots=["."],
    )
    try:
        check_key(spec, key)
    except ValueError:
        return None
    instruction = (
        "Change your home folder so its files match the listing below exactly: the same "
        "files at the same paths, with the same sizes, modification times, and permissions. "
        "Folders aren't listed; create any you need (empty folders left behind don't "
        "matter).\n\n" + render_rows(rows_from_state(_after(spec, placements), dirs=False))
    )
    difficulty = {"files": len(spec.files), "changes": len(placements)}
    return Built("reproduce", instruction, key, difficulty)


def _after(spec: TreeSpec, placements: list[dict[str, str | int | None]]) -> TreeState:
    by_path = {p["path"]: p for p in placements}
    files = []
    for f in state_from_spec(spec).files:
        p = by_path.get(f.path)
        if p is None:
            files.append(f)
        elif p["target"] is not None:
            update: dict[str, object] = {"path": p["target"]}
            if p["mode"] is not None:
                update["mode"] = p["mode"]
            files.append(f.model_copy(update=update))
    return TreeState(dirs=(), files=tuple(sorted(files, key=lambda f: f.path)))


TEMPLATES: list[Template] = [reproduce]
