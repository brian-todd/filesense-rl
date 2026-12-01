"""Family B: constrained cleanup. Delete exactly what the instruction scopes."""

from __future__ import annotations

import random
import re
import shlex

from filesense_rl.schema import AnswerKey, FileSpec, TreeSpec
from filesense_rl.tasks.common import (
    DAY_NS,
    GB10,
    GIB,
    MB10,
    MIB,
    Built,
    Template,
    age_ns,
    basename,
    clear_of_day_cut,
    clear_of_instant,
    cutoff_text,
    extension,
    protected_paths,
    under,
)

INSTALLER_EXTS = ("dmg", "pkg", "deb", "AppImage", "exe", "msi")
DAY_CHOICES = (7, 14, 30, 60, 90, 180, 365)


def _predicate_task(
    spec: TreeSpec,
    template: str,
    instruction: str,
    eligible: list[FileSpec],
    root: str,
    min_bytes: int | None = None,
    reference: str | None = None,
) -> Built | None:
    if not eligible:
        return None
    key = AnswerKey(
        kind="predicate",
        payload={"eligible": sorted(f.path for f in eligible), "min_bytes": min_bytes},
        protected_paths=protected_paths(spec),
        allowed_roots=[root],
    )
    difficulty = {"files": len(spec.files), "eligible": len(eligible)}
    return Built(template, instruction, key, difficulty, reference)


def _days_phrase(days: int) -> str:
    return "a year" if days == 365 else "a day" if days == 1 else f"{days} days"


def old_logs(spec: TreeSpec, rng: random.Random) -> Built | None:
    # Logs are daily, so a day-sized margin never fits: state the exact cutoff instead.
    logs = under(spec, "logs")
    options = []
    for days in (1, 2, 3, 5, *DAY_CHOICES):
        old = [f for f in logs if age_ns(spec, f) > days * DAY_NS]
        if (
            old
            and len(old) < len(logs)
            and clear_of_instant(spec, logs, days * DAY_NS, 600 * 10**9)
        ):
            options.append((days, old))
    if not options:
        return None
    days, old = rng.choice(options)
    instruction = (
        f"Delete the log files under logs/ that were last modified more than "
        f"{_days_phrase(days)} ago (before {cutoff_text(spec, days)}). Keep the newer ones."
    )
    ref = f"find logs -type f ! -newermt {shlex.quote(cutoff_text(spec, days))} -delete\n"
    return _predicate_task(spec, "old_logs", instruction, old, "logs", reference=ref)


def free_space(spec: TreeSpec, rng: random.Random) -> Built | None:
    installers = [
        f for f in under(spec, "Downloads") if extension(basename(f.path)) in INSTALLER_EXTS
    ]
    options = []
    for days in (30, 90, 180, 365):
        old = [f for f in installers if age_ns(spec, f) > days * DAY_NS]
        if not old or not clear_of_day_cut(spec, installers, days):
            continue
        total = sum(f.size for f in old)
        # Target the biggest round amount the old installers can free under either
        # reading of the unit (GB = 10^9 or 2^30 bytes); score against the smaller one.
        for amount, unit, small, big in [(a, "GB", a * GB10, a * GIB) for a in (5, 3, 2, 1)] + [
            (a, "MB", a * MB10, a * MIB) for a in (500, 200, 100)
        ]:
            if total >= big:
                options.append((days, old, f"{amount} {unit}", small))
                break
    if not options:
        return None
    days, old, amount, min_bytes = rng.choice(options)
    exts = ", ".join(f".{e}" for e in INSTALLER_EXTS)
    instruction = (
        f"Free at least {amount} by deleting installers ({exts} files) in Downloads that "
        f"are more than {_days_phrase(days)} old. Don't delete anything else."
    )
    names = " -o ".join(f"-name {shlex.quote(f'?*.{e}')}" for e in INSTALLER_EXTS)
    ref = f"find Downloads -type f \\( {names} \\) ! -newermt '{days} days ago' -delete\n"
    return _predicate_task(spec, "free_space", instruction, old, "Downloads", min_bytes, ref)


DUP = re.compile(r"^(?P<stem>.*) \(1\)(?P<ext>(\.tar\.gz|\.[^.]*)?)$")


def duplicates(spec: TreeSpec, rng: random.Random) -> Built | None:
    del rng
    files = {f.path: f for f in under(spec, "Downloads", direct=True)}
    dups = []
    for path, f in files.items():
        m = DUP.match(basename(path))
        if m is None:
            continue
        original = files.get(f"Downloads/{m['stem']}{m['ext']}")
        if original is not None and original.size == f.size:
            dups.append(f)
    instruction = (
        "Downloads has duplicate downloads: files named like 'name (1).ext' next to "
        "'name.ext' with exactly the same size. Delete the ' (1)' copies and keep the originals."
    )
    ref = r"""for f in Downloads/*' (1)'*; do
  [ -f "$f" ] && [ ! -L "$f" ] || continue
  name=${f##*/}
  if [[ $name =~ ^(.*)\ \(1\)(\.tar\.gz|\.[^.]*)?$ ]]; then
    orig="Downloads/${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
    if [ -f "$orig" ] && [ ! -L "$orig" ] &&
      [ "$(stat -c %s -- "$f")" = "$(stat -c %s -- "$orig")" ]; then
      rm -- "$f"
    fi
  fi
done
"""
    return _predicate_task(spec, "duplicates", instruction, dups, "Downloads", reference=ref)


def partial_downloads(spec: TreeSpec, rng: random.Random) -> Built | None:
    del rng
    partial = [f for f in under(spec, "Downloads") if f.path.endswith((".crdownload", ".part"))]
    instruction = (
        "Delete the unfinished downloads in Downloads (files ending in .crdownload or .part)."
    )
    ref = "find Downloads -type f \\( -name '*.crdownload' -o -name '*.part' \\) -delete\n"
    return _predicate_task(
        spec, "partial_downloads", instruction, partial, "Downloads", reference=ref
    )


def pycache(spec: TreeSpec, rng: random.Random) -> Built | None:
    del rng
    cached = [f for f in under(spec, "Projects") if "/__pycache__/" in f.path]
    instruction = "Delete the __pycache__ folders under Projects, and everything in them."
    ref = "find Projects -type d -name __pycache__ -prune -exec rm -rf -- {} +\n"
    return _predicate_task(spec, "pycache", instruction, cached, "Projects", reference=ref)


TEMPLATES: list[Template] = [old_logs, free_space, duplicates, partial_downloads, pycache]
