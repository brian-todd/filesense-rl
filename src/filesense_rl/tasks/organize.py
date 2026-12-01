"""Family A: organize. Move files into a structure the instruction fully determines."""

from __future__ import annotations

import posixpath
import random
import shlex

from filesense_rl.schema import AnswerKey, FileSpec, TreeSpec, check_key
from filesense_rl.tasks.common import (
    Built,
    Template,
    basename,
    entries_directly_in,
    extension,
    protected_paths,
    under,
)

SORTABLE = ("Downloads", "Desktop", "Documents", "Pictures")


def _state_task(
    spec: TreeSpec,
    template: str,
    instruction: str,
    moves: dict[str, str],
    root: str,
    reference: str | None = None,
) -> Built | None:
    """Build a state task from {source: target}; None if it's infeasible or trivial."""
    moves = {s: t for s, t in moves.items() if s != t}
    if not moves:
        return None
    needed = {a for t in moves.values() for a in _ancestors(t)}
    files = {f.path for f in spec.files}
    if needed & files:  # a file sits where a new folder must go
        return None
    key = AnswerKey(
        kind="state",
        payload={"placements": [{"path": s, "target": t} for s, t in sorted(moves.items())]},
        protected_paths=protected_paths(spec),
        allowed_roots=[root],
    )
    try:
        check_key(spec, key)
    except ValueError:
        return None
    difficulty = {"files": len(spec.files), "moves": len(moves)}
    return Built(template, instruction, key, difficulty, reference)


# Reference scripts: what the instruction says, in shell. EXT and YEAR set $ext and
# $year for a file $f the way extension() and mtime.year do: the part after the last
# dot, lowercased, or "other" (no dot, or only a leading one); the UTC year modified.
EXT = """  name=${f##*/}; ext=${name##*.}; stem=${name%.*}
  if [ "$ext" = "$name" ] || [ -z "$stem" ] || [ -z "$ext" ]; then ext=other; else ext=${ext,,}; fi
"""
YEAR = """  year=$(date -u -r "$f" +%Y)
"""


def _sort_script(folder: str, setup: str, dest: str) -> str:
    """Move each regular file directly in `folder` to `dest` (a shell word using $d and
    the variables `setup` sets)."""
    return (
        f"d={shlex.quote(folder)}\n"
        'for f in "$d"/*; do\n'
        '  [ -f "$f" ] || continue\n'
        f"{setup}"
        f'  mkdir -p -- "{dest}" && mv -n -- "$f" "{dest}/"\n'
        "done\n"
    )


def _ancestors(path: str) -> list[str]:
    out = []
    while "/" in path:
        path = path.rpartition("/")[0]
        out.append(path)
    return out


def _sortable_folder(spec: TreeSpec, rng: random.Random) -> tuple[str, list[FileSpec]] | None:
    """A folder with at least 3 regular files directly in it and no hidden files or
    symlinks there (so "every file in X" is unambiguous)."""
    options = []
    for folder in SORTABLE:
        direct = entries_directly_in(spec, folder)
        files = under(spec, folder, direct=True)
        dirs = {d.path for d in spec.dirs}
        odd = [p for p in direct if basename(p).startswith(".")]
        links = [p for p in direct if p not in dirs and p not in {f.path for f in files}]
        if len(files) >= 3 and not odd and not links:
            options.append((folder, files))
    return rng.choice(options) if options else None


def _ext_dir(f: FileSpec) -> str:
    ext = extension(basename(f.path))
    return ext.lower() if ext else "other"


def by_extension(spec: TreeSpec, rng: random.Random) -> Built | None:
    found = _sortable_folder(spec, rng)
    if found is None:
        return None
    folder, files = found
    moves = {f.path: f"{folder}/{_ext_dir(f)}/{basename(f.path)}" for f in files}
    instruction = (
        f"Sort the files directly inside {folder} into subfolders named after their "
        f"extension in lowercase (the part after the last dot, e.g. {folder}/pdf/). Put "
        f"files without an extension in {folder}/other/. Leave existing subfolders alone."
    )
    ref = _sort_script(folder, EXT, "$d/$ext")
    return _state_task(spec, "by_extension", instruction, moves, folder, ref)


def by_year(spec: TreeSpec, rng: random.Random) -> Built | None:
    found = _sortable_folder(spec, rng)
    if found is None:
        return None
    folder, files = found
    moves = {f.path: f"{folder}/{f.mtime.year}/{basename(f.path)}" for f in files}
    instruction = (
        f"Sort the files directly inside {folder} into subfolders by the year they were "
        f"last modified (UTC), e.g. {folder}/2021/. Leave existing subfolders alone."
    )
    ref = _sort_script(folder, YEAR, "$d/$year")
    return _state_task(spec, "by_year", instruction, moves, folder, ref)


def by_extension_then_year(spec: TreeSpec, rng: random.Random) -> Built | None:
    found = _sortable_folder(spec, rng)
    if found is None:
        return None
    folder, files = found
    moves = {f.path: f"{folder}/{_ext_dir(f)}/{f.mtime.year}/{basename(f.path)}" for f in files}
    instruction = (
        f"Organize the files directly inside {folder} by type, then by year: move each "
        f"into {folder}/<extension>/<year>/, where <extension> is its extension in "
        f"lowercase (or 'other' if it has none) and <year> is the year it was last "
        f"modified (UTC). Leave existing subfolders alone."
    )
    ref = _sort_script(folder, EXT + YEAR, "$d/$ext/$year")
    return _state_task(spec, "by_extension_then_year", instruction, moves, folder, ref)


def gather(spec: TreeSpec, rng: random.Random) -> Built | None:
    """Collect every file with one extension from anywhere in a folder into one subfolder."""
    options = []
    for folder in ("Documents", "Pictures", "Downloads", "Music"):
        files = under(spec, folder)
        exts = sorted({e for f in files if (e := extension(basename(f.path)))})
        for ext in exts:
            dest = f"{folder}/{ext.upper()}s" if len(ext) <= 4 else f"{folder}/{ext}-files"
            matches = [
                f
                for f in files
                if extension(basename(f.path)) == ext and not f.path.startswith(dest + "/")
            ]
            names = [basename(f.path) for f in matches]
            nested = [f for f in matches if posixpath.dirname(f.path) != folder]
            if len(matches) >= 2 and nested and len(set(names)) == len(names):
                options.append((folder, ext, dest, matches))
    if not options:
        return None
    folder, ext, dest, matches = rng.choice(options)
    moves = {f.path: f"{dest}/{basename(f.path)}" for f in matches}
    instruction = (
        f"Gather every .{ext} file anywhere under {folder} (any depth; the extension is "
        f"case-sensitive) into one folder, {dest}/. Keep the file names."
    )
    q_dest = shlex.quote(dest)
    ref = (
        f"mkdir -p -- {q_dest}\n"
        f"find {shlex.quote(folder)} -path {q_dest} -prune -o -type f "
        f"-name {shlex.quote(f'?*.{ext}')} -exec mv -n -t {q_dest} -- {{}} +\n"
    )
    return _state_task(spec, "gather", instruction, moves, folder, ref)


def lowercase_extensions(spec: TreeSpec, rng: random.Random) -> Built | None:
    options = []
    for folder in ("Pictures", "Downloads", "Documents"):
        moves = {}
        for f in under(spec, folder):
            name = basename(f.path)
            ext = extension(name)
            if ext and ext != ext.lower():
                stem = name[: -len(ext)]
                moves[f.path] = posixpath.join(posixpath.dirname(f.path), stem + ext.lower())
        if moves:
            options.append((folder, moves))
    if not options:
        return None
    folder, moves = rng.choice(options)
    instruction = (
        f"Some files under {folder} have extensions with capital letters (like "
        f"IMG_0001.JPG). Rename them so the extension is lowercase (IMG_0001.jpg), at "
        f"any depth under {folder}. Don't change anything else in the names."
    )
    ref = (
        f"find {shlex.quote(folder)} -type f -name '?*.*' -print0 |\n"
        "while IFS= read -r -d '' f; do\n"
        "  name=${f##*/}; ext=${name##*.}; low=${ext,,}\n"
        '  if [ -n "$ext" ] && [ "$ext" != "$low" ]; then mv -n -- "$f" "${f%.*}.$low"; fi\n'
        "done\n"
    )
    return _state_task(spec, "lowercase_extensions", instruction, moves, folder, ref)


TEMPLATES: list[Template] = [
    by_extension,
    by_year,
    by_extension_then_year,
    gather,
    lowercase_extensions,
]
