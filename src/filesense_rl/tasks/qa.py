"""Family C: metadata questions. The script prints the answer; nothing may change."""

from __future__ import annotations

import random
import shlex

from filesense_rl.schema import AnswerKey, FileSpec, TreeSpec
from filesense_rl.tasks.common import (
    DAY_NS,
    MB10,
    MIB,
    Built,
    Template,
    age_ns,
    basename,
    clear_of_day_cut,
    clear_of_size_cut,
    extension,
    protected_paths,
    regular,
    top_dirs,
    under,
)

FIELDS = "cut -d' ' -f2-"  # drop the sort key from "key path" lines
MAX_SET = 15  # longer answers make the task about typing, not reasoning


def _answer_task(
    spec: TreeSpec,
    template: str,
    instruction: str,
    answer: list[str],
    *,
    kind: str = "set",
    answer_type: str = "path",
    reference: str | None = None,
) -> Built | None:
    if not answer or (kind == "set" and len(answer) > MAX_SET):
        return None
    key = AnswerKey.model_validate(
        {
            "kind": kind,
            "payload": {"answer": sorted(answer), "answer_type": answer_type},
            "protected_paths": protected_paths(spec),
            "allowed_roots": [],
        }
    )
    difficulty = {"files": len(spec.files), "answers": len(answer)}
    return Built(template, instruction, key, difficulty, reference)


def _visible_top_dirs(spec: TreeSpec) -> list[str]:
    return [d for d in top_dirs(spec) if not d.startswith(".")]


def _folder_with_files(
    spec: TreeSpec, rng: random.Random, n: int = 3
) -> tuple[str, list[FileSpec]] | None:
    options = [(d, under(spec, d)) for d in _visible_top_dirs(spec)]
    options = [(d, fs) for d, fs in options if len(fs) >= n]
    return rng.choice(options) if options else None


def largest_top_folder(spec: TreeSpec, rng: random.Random) -> Built | None:
    del rng
    totals = sorted(
        ((sum(f.size for f in under(spec, d)), d) for d in _visible_top_dirs(spec)), reverse=True
    )
    if len(totals) < 2 or totals[0][0] < 1.05 * totals[1][0]:
        return None
    instruction = (
        "Which top-level folder in your home folder (not counting hidden ones) holds the "
        "most data, counting every file inside it at any depth? Print just its name."
    )
    ref = r"""for d in */; do
  total=$(find "$d" -type f -printf '%s\n' | awk '{s+=$1} END {printf "%.0f\n", s}')
  printf '%s %s\n' "$total" "${d%/}"
done | sort -n | tail -1 | cut -d' ' -f2-"""
    return _answer_task(
        spec, "largest_top_folder", instruction, [totals[0][1]], kind="exact", reference=ref
    )


def largest_file(spec: TreeSpec, rng: random.Random) -> Built | None:
    found = _folder_with_files(spec, rng)
    if found is None:
        return None
    folder, files = found
    ranked = sorted(files, key=lambda f: f.size, reverse=True)
    if ranked[0].size < 1.01 * ranked[1].size:
        return None
    instruction = f"What is the largest file under {folder} (at any depth)? Print its path."
    ref = f"find {shlex.quote(folder)} -type f -printf '%s %p\\n' | sort -n | tail -1 | {FIELDS}"
    return _answer_task(
        spec, "largest_file", instruction, [ranked[0].path], kind="exact", reference=ref
    )


def newest_or_oldest(spec: TreeSpec, rng: random.Random) -> Built | None:
    found = _folder_with_files(spec, rng)
    if found is None:
        return None
    folder, files = found
    newest = rng.random() < 0.5
    ranked = sorted(files, key=lambda f: f.mtime, reverse=newest)
    if abs((ranked[0].mtime - ranked[1].mtime).total_seconds()) < 60:
        return None
    which = "most recently" if newest else "least recently (the oldest)"
    instruction = f"Which file under {folder} (at any depth) was modified {which}? Print its path."
    end = "tail" if newest else "head"
    ref = f"find {shlex.quote(folder)} -type f -printf '%T@ %p\\n' | sort -n | {end} -1 | {FIELDS}"
    return _answer_task(
        spec, "newest_or_oldest", instruction, [ranked[0].path], kind="exact", reference=ref
    )


def recent_files(spec: TreeSpec, rng: random.Random) -> Built | None:
    options = []
    for folder in _visible_top_dirs(spec):
        files = under(spec, folder)
        for days in (3, 7, 14, 30, 90):
            recent = [f for f in files if age_ns(spec, f) < days * DAY_NS]
            if recent and len(recent) < len(files) and clear_of_day_cut(spec, files, days):
                options.append((folder, days, recent))
    if not options:
        return None
    folder, days, recent = rng.choice(options)
    instruction = (
        f"List the files under {folder} (at any depth) that were modified in the last "
        f"{days} days, one path per line."
    )
    ref = f"find {shlex.quote(folder)} -type f -mtime -{days}"
    return _answer_task(spec, "recent_files", instruction, [f.path for f in recent], reference=ref)


def big_files(spec: TreeSpec, rng: random.Random) -> Built | None:
    files = regular(spec)
    options = []
    for amount, unit, small, big in [(a, "MB", a * MB10, a * MIB) for a in (10, 50, 100, 500)] + [
        (1, "GB", 10**9, 2**30)
    ]:
        hits = [f for f in files if f.size > big]
        if hits and clear_of_size_cut(files, int(small * 0.9), int(big * 1.1)):
            options.append((f"{amount} {unit}", hits))
    if not options:
        return None
    threshold, hits = rng.choice(options)
    amount, unit = threshold.split()
    ref = f"find . -type f -size +{amount}{unit[0]}"
    instruction = (
        f"List every file in your home folder (at any depth, hidden folders included) that "
        f"is larger than {threshold}, one path per line."
    )
    return _answer_task(spec, "big_files", instruction, [f.path for f in hits], reference=ref)


def count_extension(spec: TreeSpec, rng: random.Random) -> Built | None:
    options = []
    for folder in _visible_top_dirs(spec):
        files = under(spec, folder)
        exts = sorted({e.lower() for f in files if (e := extension(basename(f.path)))})
        for ext in exts:
            n = sum(1 for f in files if (extension(basename(f.path)) or "").lower() == ext)
            options.append((folder, ext, n))
    if not options:
        return None
    folder, ext, n = rng.choice(options)
    instruction = (
        f"How many .{ext} files are under {folder}, at any depth? Count any capitalization "
        f"of the extension (.{ext.upper()} too). Print just the number."
    )
    ref = f"find {shlex.quote(folder)} -type f -iname '*.{ext}' | wc -l"
    return _answer_task(
        spec,
        "count_extension",
        instruction,
        [str(n)],
        kind="exact",
        answer_type="int",
        reference=ref,
    )


def executables(spec: TreeSpec, rng: random.Random) -> Built | None:
    del rng
    files = under(spec, "Projects")
    hits = [f for f in files if f.mode & 0o111]
    instruction = (
        "List the executable files under Projects (any execute permission bit set), one "
        "path per line."
    )
    ref = "find Projects -type f -perm /111"
    return _answer_task(spec, "executables", instruction, [f.path for f in hits], reference=ref)


def empty_folders(spec: TreeSpec, rng: random.Random) -> Built | None:
    del rng
    paths = [f.path for f in spec.files] + [d.path for d in spec.dirs]
    empty = [d.path for d in spec.dirs if not any(p.startswith(d.path + "/") for p in paths)]
    instruction = (
        "Which folders in your home folder are empty (at any depth, hidden ones included)? "
        "Print one path per line."
    )
    ref = "find . -mindepth 1 -type d -empty"
    return _answer_task(spec, "empty_folders", instruction, empty, reference=ref)


TEMPLATES: list[Template] = [
    largest_top_folder,
    largest_file,
    newest_or_oldest,
    recent_files,
    big_files,
    count_extension,
    executables,
    empty_folders,
]
