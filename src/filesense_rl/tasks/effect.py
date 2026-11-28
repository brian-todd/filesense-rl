"""Family D: effect prediction. Say what a command would do, without running it.

Answer keys come from a Python model of GNU find and bash globbing, restricted to the
predicates generated here. Every task's reference script runs the real thing (the same
find with -print instead of -delete; printf over the same glob), so the tests compare
the model against GNU find and bash on every generated task.

Unlike the plain-language families, these tasks keep boundary cases on purpose, because
knowing them is the skill: `-size -1M` only matches empty files (sizes round up to whole
units), `-mtime +7` means at least 8 days (fractions of a day are dropped), and
`-newer` is strict. The only margin is against the sandbox clock advancing a few seconds
past the tree's `now` while find runs.
"""

from __future__ import annotations

import fnmatch
import posixpath
import random
import re
import shlex
from dataclasses import dataclass

from filesense_rl.fs.times import to_ns
from filesense_rl.schema import AnswerKey, FileSpec, TreeSpec
from filesense_rl.tasks.common import (
    DAY_NS,
    Built,
    Template,
    age_ns,
    basename,
    extension,
    protected_paths,
    regular,
    top_dirs,
    under,
)

UNITS = {"c": 1, "k": 1024, "M": 1024**2, "G": 1024**3}
CLOCK_SLACK_NS = 120 * 10**9
MAX_ANSWER = 15
SAFE_PATTERN = re.compile(r"^[A-Za-z0-9_.*-]+$")


# --------------------------------------------------------------- find model --


@dataclass(frozen=True)
class Pred:
    """One find test. `kind` is name, iname, size, mtime, newer, or empty."""

    kind: str
    arg: str = ""
    negate: bool = False

    def argv(self) -> list[str]:
        test = [] if self.kind == "empty" else [self.arg]
        return (["-not"] if self.negate else []) + [f"-{self.kind}", *test]

    def matches(self, f: FileSpec, spec: TreeSpec) -> bool:
        return self._test(f, spec) != self.negate

    def _test(self, f: FileSpec, spec: TreeSpec) -> bool:
        name = basename(f.path)
        if self.kind == "name":  # GNU find: '*' matches a leading dot
            return fnmatch.fnmatchcase(name, self.arg)
        if self.kind == "iname":
            return fnmatch.fnmatchcase(name.lower(), self.arg.lower())
        if self.kind == "empty":
            return f.size == 0
        sign, num = (self.arg[0], self.arg[1:]) if self.arg[0] in "+-" else ("", self.arg)
        if self.kind == "size":
            unit = UNITS[num[-1]]
            n, value = int(num[:-1]), -(-f.size // unit)  # sizes round up to whole units
        elif self.kind == "mtime":
            n, value = int(num), age_ns(spec, f) // DAY_NS  # whole days, fractions dropped
        elif self.kind == "newer":
            ref = next(g for g in spec.files if g.path == self.arg)
            return to_ns(f.mtime) > to_ns(ref.mtime)
        else:
            raise ValueError(self.kind)
        return value > n if sign == "+" else value < n if sign == "-" else value == n


def find_matches(spec: TreeSpec, start: str, preds: list[Pred]) -> list[FileSpec]:
    """Regular files `find START -type f PREDS` prints."""
    files = regular(spec) if start == "." else under(spec, start)
    return [f for f in files if all(p.matches(f, spec) for p in preds)]


def find_command(start: str, preds: list[Pred], action: str) -> str:
    args = [start, "-type", "f", *(a for p in preds for a in p.argv()), action]
    return "find " + shlex.join(args)


def glob_matches(spec: TreeSpec, folder: str, pattern: str) -> list[str]:
    """Entries bash expands `FOLDER/PATTERN` to (default options: no dotglob)."""
    entries = [f.path for f in spec.files] + [d.path for d in spec.dirs]
    out = []
    for p in entries:
        name = basename(p)
        if posixpath.dirname(p) != folder or name.startswith("."):
            continue
        if fnmatch.fnmatchcase(name, pattern):
            out.append(p)
    return sorted(out)


# ---------------------------------------------------------------- templates --


def _answer_task(
    spec: TreeSpec, template: str, instruction: str, answer: list[str], reference: str
) -> Built | None:
    if not answer or len(answer) > MAX_ANSWER:
        return None
    key = AnswerKey.model_validate(
        {
            "kind": "set",
            "payload": {"answer": sorted(answer), "answer_type": "path"},
            "protected_paths": protected_paths(spec),
            "allowed_roots": [],
        }
    )
    difficulty = {"files": len(spec.files), "answers": len(answer)}
    return Built(template, instruction, key, difficulty, reference)


def _clock_safe(spec: TreeSpec, files: list[FileSpec]) -> bool:
    """find's clock runs a little past `now`; no -mtime answer may hinge on that."""
    return all(age_ns(spec, f) % DAY_NS < DAY_NS - CLOCK_SLACK_NS for f in files)


def _name_pred(rng: random.Random, files: list[FileSpec]) -> Pred | None:
    f = rng.choice(files)
    name = basename(f.path)
    ext = extension(name)
    choices = []
    if ext and SAFE_PATTERN.match(ext):
        choices += [Pred("name", f"*.{ext}"), Pred("iname", f"*.{ext.lower()}")]
    m = re.match(r"^([A-Za-z]+[_-]?)", name)
    if m and len(m.group(1)) >= 3:
        choices.append(Pred("name", f"{m.group(1)}*"))
    return rng.choice(choices) if choices else None


def _size_pred(rng: random.Random, files: list[FileSpec]) -> Pred:
    if rng.random() < 0.15:
        return Pred("size", rng.choice(["-1M", "-1k", "-1G"]))  # the round-up gotcha
    f = rng.choice(files)
    unit = rng.choice(["k", "M", "M", "G"] if f.size > 2**30 else ["k", "M"])
    n = max(1, -(-f.size // UNITS[unit]) + rng.choice([-1, 0, 0, 1]))
    return Pred("size", f"{rng.choice('+-')}{n}{unit}")


def _mtime_pred(rng: random.Random, spec: TreeSpec, files: list[FileSpec]) -> Pred:
    if rng.random() < 0.5:
        n = rng.choice([1, 7, 30, 90, 365])
    else:  # a file's own day count: +n excludes it, -n excludes it, n matches it
        n = age_ns(spec, rng.choice(files)) // DAY_NS
    return Pred("mtime", f"{rng.choice(['+', '-', ''] if n < 3 else ['+', '-'])}{n}")


def find_delete(spec: TreeSpec, rng: random.Random) -> Built | None:
    starts = [d for d in top_dirs(spec) if not d.startswith(".") and len(under(spec, d)) >= 4]
    if rng.random() < 0.2:
        starts.append(".")
    if not starts:
        return None
    start = rng.choice(starts)
    files = regular(spec) if start == "." else under(spec, start)
    if not _clock_safe(spec, files):
        return None
    preds: list[Pred] = []
    for kind in rng.sample(["name", "size", "mtime", "newer", "empty"], rng.choice([1, 2, 2])):
        if kind == "name":
            p = _name_pred(rng, files)
        elif kind == "size":
            p = _size_pred(rng, files)
        elif kind == "mtime":
            p = _mtime_pred(rng, spec, files)
        elif kind == "newer":
            p = Pred("newer", rng.choice(files).path)
        else:
            p = Pred("empty")
        if p is None:
            return None
        preds.append(p)
    if len(preds) == 2 and rng.random() < 0.25:
        preds[1] = Pred(preds[1].kind, preds[1].arg, negate=True)
    hits = find_matches(spec, start, preds)
    if len(hits) == len(files):
        return None  # matches everything: not much of a question
    command = find_command(start, preds, "-delete")
    instruction = (
        f"Which files would this command delete? Don't run it or delete anything; print the "
        f"paths it would delete, one per line.\n\n    {command}"
    )
    reference = find_command(start, preds, "-print")
    return _answer_task(spec, "find_delete", instruction, [f.path for f in hits], reference)


def glob_move(spec: TreeSpec, rng: random.Random) -> Built | None:
    folders = [d for d in top_dirs(spec) if not d.startswith(".")]
    options = []
    for folder in folders:
        names = [
            basename(f.path)
            for f in under(spec, folder, direct=True)
            if not basename(f.path).startswith(".")
        ]
        pats = {f"*.{e}" for n in names if (e := extension(n)) and SAFE_PATTERN.match(e)}
        pats |= {m.group(1) + "*" for n in names if (m := re.match(r"^([A-Za-z]{3,}[_-]?)", n))}
        for pat in sorted(pats):
            hits = glob_matches(spec, folder, pat)
            files = {f.path for f in regular(spec)}
            if hits and all(h in files for h in hits):
                options.append((folder, pat, hits))
    if not options:
        return None
    folder, pattern, hits = rng.choice(options)
    dest = rng.choice([d for d in folders if d != folder] or ["Archive"])
    command = f"mv {shlex.quote(folder)}/{pattern} {shlex.quote(dest)}/"
    instruction = (
        f"Which files would this command move? Don't run it or change anything; print "
        f"their current paths, one per line.\n\n    {command}"
    )
    reference = f"printf '%s\\n' {shlex.quote(folder)}/{pattern}"
    return _answer_task(spec, "glob_move", instruction, hits, reference)


TEMPLATES: list[Template] = [find_delete, glob_move]
