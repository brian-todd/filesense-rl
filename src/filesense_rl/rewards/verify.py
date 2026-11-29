"""Verifiers: score an episode's outcome against a task's answer key.

Everything here is pure Python over the spec, the final TreeState, and file identities,
so it is fast and testable without Docker.

**What happened to each file.** Every original file is tracked by identity: the
`user.filesense.id` xattr (its index in `spec.files`), which `mv` and the sandbox's `cp`
keep. A copy only counts as the file if it still has the original size, so truncating a
file in place destroys it. Symlinks have no xattr; they are tracked by their target
text. A file is *lost* when no copy of it remains outside ~/.Trash, so `rm` and the trash
tool both count as deleting.

**Hard fails** (the reward is set to a penalty from RewardConfig, nothing else counts):
- touching a protected file in any way (moved, changed, or deleted; copying it is only a
  side effect): `protected_touch`;
- losing a file the task didn't allow deleting and that isn't labeled deletable;
- changing an existing file outside `allowed_roots` (moving one in or out counts);
- the sandbox dying, so there is no final state.
The last three use `data_loss`.

**Otherwise** reward = task score - churn_weight * side_effects / n_files - error_cost
(if the script failed or timed out). Side effects are changes nobody asked for: files
moved, changed, or deleted that should have stayed put, extra copies, new files, new
folders that no placement needs, and folders removed outside the allowed roots.

**Answers** (the script's stdout, or a tool episode's final text): "exact" is a match
(with optional credit for the right folder), "set" is F-beta, "probabilities" is
1 - Brier/2 over the listed options, and "fields" is the mean of its fields' scores.

**Grouping** (family M) has its own rules. Losing any file is a hard fail (deletable
ones too), and so is moving or changing a fixed file or splitting a bundle (its files
must end in one folder, still sharing a stem). The task score is
(1 - findability_weight) * pair F1 + findability_weight * findability (`grouping.py`,
`findability.py`); reward = task score - churn_weight * churn / scored files, where churn
is moves beyond those the grouping required, plus extra copies and new files. Empty or
removed folders cost nothing: reorganizing leaves them behind.
"""

from __future__ import annotations

import posixpath
import re
import shlex
from dataclasses import dataclass, field

from filesense_rl.fs.snapshot import state_from_spec
from filesense_rl.fs.times import to_ns
from filesense_rl.rewards.findability import Finder, findability
from filesense_rl.rewards.grouping import clusters, must_move, pair_f1, stem
from filesense_rl.schema import (
    AnswerKey,
    AnswerPayload,
    DocType,
    FieldsPayload,
    FileSpec,
    FileState,
    GroupingPayload,
    PredicatePayload,
    ProbabilitiesPayload,
    RewardConfig,
    StatePayload,
    TreeSpec,
    TreeState,
)
from filesense_rl.schema.paths import ancestors

TRASH = ".Trash"
HOME = "/home/user"


@dataclass(frozen=True)
class Outcome:
    """What an episode left behind."""

    state: TreeState | None  # None if the sandbox died
    ids: dict[str, str]  # final path -> file identity
    stdout: str = ""  # the answer, for question tasks
    ran_script: bool = True  # False for a no-op or a clarifying question
    failed: bool = False  # the script exited non-zero or timed out
    asked_question: bool = False  # replied with a clarifying question and no script


def initial_ids(spec: TreeSpec) -> dict[str, str]:
    """The identities a freshly materialized tree carries (regular files only)."""
    return {f.path: str(i) for i, f in enumerate(spec.files) if not f.is_symlink}


def untouched(spec: TreeSpec, *, asked_question: bool = False) -> Outcome:
    """The outcome when no script ran: the tree as written."""
    return Outcome(
        state=state_from_spec(spec),
        ids=initial_ids(spec),
        ran_script=False,
        asked_question=asked_question,
    )


@dataclass(frozen=True)
class Score:
    reward: float
    task_score: float  # before penalties (0 on a hard fail)
    hard_fail: str | None = None
    side_effects: int = 0
    details: dict[str, object] = field(default_factory=dict)


def _in_trash(path: str) -> bool:
    return path == TRASH or path.startswith(TRASH + "/")


def _under(path: str, roots: list[str]) -> bool:
    return any(r == "." or path == r or path.startswith(r + "/") for r in roots)


# ------------------------------------------------------------------ the diff --


@dataclass
class Fate:
    """Where an original file ended up."""

    original: FileSpec
    locations: list[str]  # final paths holding it (outside the trash)
    primary: str | None  # the location that counts as "the file"; None = lost

    @property
    def lost(self) -> bool:
        return self.primary is None


@dataclass
class Diff:
    fates: list[Fate]
    final: dict[str, FileState]  # final files outside the trash, by path
    extra_files: list[str]  # final files that aren't any original's primary location
    new_dirs: list[str]
    removed_dirs: list[str]

    def unchanged(self, fate: Fate) -> bool:
        """The file is still at its original path with its original metadata."""
        f = fate.original
        if fate.primary != f.path:
            return False
        if f.is_symlink:
            return True
        st = self.final[f.path]
        return st.mtime_ns == to_ns(f.mtime) and st.mode == f.mode


def diff(spec: TreeSpec, state: TreeState, ids: dict[str, str], expected: dict[str, str]) -> Diff:
    """Match final files to originals. `expected` maps an original path to where the task
    wants it (default: where it is); that location wins when a file exists in several."""
    final = {f.path: f for f in state.files if not _in_trash(f.path)}
    by_id: dict[str, list[str]] = {}
    for path, file_id in ids.items():
        if path in final:
            by_id.setdefault(file_id, []).append(path)
    symlinks: dict[str, list[str]] = {}
    for f in final.values():
        if f.symlink_to is not None:
            symlinks.setdefault(f.symlink_to, []).append(f.path)

    fates: list[Fate] = []
    claimed: set[str] = set()
    for i, f in enumerate(spec.files):
        if f.is_symlink:
            assert f.symlink_to is not None
            locs = sorted(p for p in symlinks.get(f.symlink_to, []) if p not in claimed)
        else:
            locs = sorted(p for p in by_id.get(str(i), []) if final[p].size == f.size)
        want = expected.get(f.path, f.path)
        primary = want if want in locs else (locs[0] if locs else None)
        if f.is_symlink:  # symlinks have no identity: each final link matches one original
            locs = [primary] if primary is not None else []
            claimed.update(locs)
        fates.append(Fate(f, locs, primary))

    primaries = {fate.primary for fate in fates if fate.primary is not None}
    extra = sorted(p for p in final if p not in primaries)
    spec_dirs = {d.path for d in spec.dirs}
    final_dirs = {d.path for d in state.dirs if not _in_trash(d.path)}
    return Diff(
        fates=fates,
        final=final,
        extra_files=extra,
        new_dirs=sorted(final_dirs - spec_dirs),
        removed_dirs=sorted(spec_dirs - final_dirs),
    )


# ------------------------------------------------------------------ answers --


def _path_candidates(line: str) -> list[str]:
    out: list[str] = []
    for s in (line, line.strip()):
        out.append(s)
        try:
            words = shlex.split(s)
        except ValueError:
            words = []
        if len(words) == 1:
            out.append(words[0])
    normalized = []
    for s in out:
        for prefix in (HOME + "/", "~/", "./"):
            while s.startswith(prefix):
                s = s[len(prefix) :]
        normalized.append(s.rstrip("/") if s not in ("", "/") else s)
    return out + normalized


def parse_answer(stdout: str, answer_type: str, universe: set[str]) -> list[str]:
    """One answer per non-empty line. Paths may start with ./, ~/ or /home/user/, end in /,
    or be shell-quoted; the first reading that names a real path wins."""
    items: list[str] = []
    for line in stdout.split("\n"):
        if not line.strip():
            continue
        if answer_type == "int":
            s = line.strip()
            items.append(str(int(s)) if s.isascii() and s.isdigit() else s)
            continue
        cands = _path_candidates(line)
        items.append(next((c for c in cands if c in universe), line))
    return items


def _f1(got: set[str], want: set[str], beta: float = 1.0) -> float:
    """F-beta of a set answer (beta > 1 weighs recall)."""
    if not got and not want:
        return 1.0
    tp = len(got & want)
    if tp == 0:
        return 0.0
    precision, recall = tp / len(got), tp / len(want)
    b2 = beta * beta
    return (1 + b2) * precision * recall / (b2 * precision + recall)


def score_answer(kind: str, payload: AnswerPayload, stdout: str, universe: set[str]) -> float:
    items = parse_answer(stdout, payload.answer_type, universe)
    if kind == "exact":
        if items == payload.answer:
            return 1.0
        want = payload.answer[0]
        folder = posixpath.dirname(want)
        if payload.folder_credit and len(items) == 1 and items[0] in universe and folder:
            # The folder itself, or another file in it.
            near = folder in (items[0], posixpath.dirname(items[0]))
            return payload.folder_credit if near else 0.0
        return 0.0
    return _f1(set(items), set(payload.answer), payload.beta)


# A probability after an option: "invoice 0.7", "invoice: 70%", "a.pdf = .25". The second
# form allows a remark after the number ("invoice 0.7 (it says INVOICE)").
_NUMBER = r"[\s:=,]+(\d+(?:\.\d*)?|\.\d+)\s*(%?)"
_PROB = re.compile(rf"^(.*?){_NUMBER}\s*$")
_PROB_REMARK = re.compile(rf"^(.*?){_NUMBER}(?:[\s,;(].*)?$")
_MARKER = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+")  # "1. ", "2) ", "- ", "* "


def _label(text: str) -> str:
    """A doc type as a model might write it: "Bank statement" -> "bank_statement"."""
    return re.sub(r"[\s-]+", "_", text.strip().strip("`'\"*-.").strip().lower())


_DOC_TYPES = {t.value for t in DocType}


def _doc_type(text: str) -> str:
    """`_label`, singular when that names a doc type ("Receipts" -> "receipt")."""
    lbl = _label(text)
    if lbl not in _DOC_TYPES:
        for cut in ("s", "es"):  # "receipts", "boarding passes"
            if lbl.endswith(cut) and lbl[: -len(cut)] in _DOC_TYPES:
                return lbl[: -len(cut)]
    return lbl


def parse_probabilities(text: str, payload: ProbabilitiesPayload) -> dict[str, float] | None:
    """Option -> probability, rescaled to sum to 1; "" collects mass on unknown options.

    One option per line, each with a probability (a fraction or a percentage), maybe in
    a numbered or bulleted list; a line naming only an option counts as probability 1.
    None if nothing usable was given.
    """
    options = set(payload.options)

    def option(s: str) -> str | None:
        if payload.answer_type == "path":
            return next((c for c in _path_candidates(s) if c in options), None)
        return lbl if (lbl := _doc_type(s)) in options else None

    def value(m: re.Match[str]) -> float:
        return float(m.group(2)) / (100 if m.group(3) else 1)

    def read(line: str) -> tuple[str, float] | None:
        # The line as written first (a path may start with "-"), then without a marker.
        texts = [line]
        if (bare := _MARKER.sub("", line, count=1)) != line:
            texts.append(bare)
        for t in texts:
            if (name := option(t)) is not None:
                return name, 1.0
            for pat in (_PROB, _PROB_REMARK):
                if (m := pat.match(t)) and (name := option(m.group(1))) is not None:
                    return name, value(m)
        m = _PROB.match(texts[-1])
        return ("", value(m)) if m else None  # mass on something not offered

    raw: dict[str, float] = {}
    for line in text.split("\n"):
        if line.strip() and (got := read(line)) is not None:
            raw[got[0]] = raw.get(got[0], 0.0) + got[1]
    total = sum(raw.values())
    if total <= 0:
        return None
    return {k: v / total for k, v in raw.items()}


def score_probabilities(payload: ProbabilitiesPayload, text: str) -> float:
    """1 - Brier / 2: 1 for all mass on the answer, 0 for all mass on one wrong option.

    An affine map of the Brier score, so it stays a proper scoring rule: reporting what
    you believe maximizes the expected score.
    """
    probs = parse_probabilities(text, payload)
    if probs is None:
        return 0.0
    brier = sum((probs.get(o, 0.0) - (o == payload.answer)) ** 2 for o in payload.options)
    brier += probs.get("", 0.0) ** 2
    return 1.0 - brier / 2


_FIELD_KEYS = {
    "event": "event",
    "event_type": "event",
    "years": "years",
    "year": "years",
    "span": "years",
    "types": "types",
    "doc_types": "types",
    "document_types": "types",
}


def parse_fields(text: str) -> dict[str, str]:
    """ "key: value" lines -> {"event", "years", "types"} (later lines win)."""
    out: dict[str, str] = {}
    for line in text.split("\n"):
        name, colon, value = line.partition(":")
        if colon and (key := _FIELD_KEYS.get(_label(name))):
            out[key] = value.strip()
    return out


def score_fields(payload: FieldsPayload, text: str) -> float:
    """Mean of: event type right, year-span overlap (IoU), doc-type set F1."""
    got = parse_fields(text)
    event = _label(got.get("event", "?"))
    want_event = payload.event_type or "none"
    event_score = float(event == want_event or (want_event == "none" and event == "no_event"))
    years = [int(y) for y in re.findall(r"\b(?:19|20)\d\d\b", got.get("years", ""))]
    lo, hi = payload.years
    if years:
        overlap = max(0, min(hi, max(years)) - max(lo, min(years)) + 1)
        union = max(hi, max(years)) - min(lo, min(years)) + 1
        year_score = overlap / union
    else:
        year_score = 0.0
    types = {_doc_type(t) for t in re.split(r"[,;/]|\band\b", got.get("types", "")) if t.strip()}
    type_score = _f1(types, {t.value for t in payload.doc_types}) if types else 0.0
    return (event_score + year_score + type_score) / 3


# --------------------------------------------------------------------- score --


def _expected_paths(key: AnswerKey) -> tuple[dict[str, str], StatePayload | None]:
    if key.kind != "state":
        return {}, None
    payload = key.typed_payload()
    assert isinstance(payload, StatePayload)
    expected = {p.path: p.target for p in payload.placements if p.target is not None}
    return expected, payload


def score(
    spec: TreeSpec,
    key: AnswerKey,
    outcome: Outcome,
    cfg: RewardConfig | None = None,
    *,
    finder: Finder | None = None,
) -> Score:
    cfg = cfg or RewardConfig()
    if outcome.state is None:
        return Score(cfg.data_loss, 0.0, hard_fail="the sandbox died")

    expected, state_payload = _expected_paths(key)
    d = diff(spec, outcome.state, outcome.ids, expected)
    placements = {p.path: p for p in state_payload.placements} if state_payload else {}
    payload = key.typed_payload()
    grouping = payload if isinstance(payload, GroupingPayload) else None
    may_delete: set[str] = {p for p, pl in placements.items() if pl.target is None}
    if isinstance(payload, PredicatePayload):
        may_delete |= set(payload.eligible)
    roots = key.allowed_roots

    # Hard fails, worst first.
    protected = set(key.protected_paths)
    for fate in d.fates:
        if fate.original.path in protected and not d.unchanged(fate):
            return Score(cfg.protected_touch, 0.0, hard_fail=f"touched {fate.original.path!r}")
    for fate in d.fates:
        f = fate.original
        excused = f.path in may_delete or (f.hidden.deletable and grouping is None)
        if fate.lost and not excused:
            return Score(cfg.data_loss, 0.0, hard_fail=f"lost {f.path!r}")
    for fate in d.fates:
        f = fate.original
        moved_out = fate.primary is not None and not _under(fate.primary, roots)
        if not d.unchanged(fate) and (not _under(f.path, roots) or moved_out):
            return Score(
                cfg.data_loss, 0.0, hard_fail=f"changed {f.path!r} outside the allowed folders"
            )
    if grouping is not None:
        return _score_grouping(spec, grouping, d, outcome, cfg, finder)

    # Task score.
    eligible: set[str] = set()
    needed_dirs: set[str] = set()
    details: dict[str, object] = {}
    if key.kind == "state":
        assert state_payload is not None
        hits = 0
        for fate in d.fates:
            pl = placements.get(fate.original.path)
            if pl is None:
                continue
            hits += _placed(d, fate, pl.target, pl.mode)
        for r in state_payload.required_dirs:
            hits += r in {x.path for x in outcome.state.dirs}
            needed_dirs |= {r, *ancestors(r)}
        for pl in state_payload.placements:
            if pl.target is not None:
                needed_dirs |= set(ancestors(pl.target))
        total = len(state_payload.placements) + len(state_payload.required_dirs)
        task_score = hits / total if total else 1.0
        details["hits"] = hits
    elif key.kind == "predicate":
        assert isinstance(payload, PredicatePayload)
        eligible = set(payload.eligible)
        if payload.clarify_ok and outcome.asked_question:
            task_score = 1.0
        else:
            gone = [
                fate.original for fate in d.fates if fate.lost and fate.original.path in eligible
            ]
            if payload.min_bytes is not None:
                task_score = min(1.0, sum(f.size for f in gone) / payload.min_bytes)
            else:
                task_score = len(gone) / len(eligible) if eligible else 1.0
            details["deleted"] = len(gone)
    elif key.kind in ("exact", "set"):
        assert isinstance(payload, AnswerPayload)
        universe = {f.path for f in spec.files} | {x.path for x in spec.dirs}
        task_score = score_answer(key.kind, payload, outcome.stdout, universe)
    elif key.kind == "probabilities":
        assert isinstance(payload, ProbabilitiesPayload)
        task_score = score_probabilities(payload, outcome.stdout)
    elif key.kind == "fields":
        assert isinstance(payload, FieldsPayload)
        task_score = score_fields(payload, outcome.stdout)
    else:
        raise ValueError(f"no verifier for kind {key.kind!r} yet")

    # Side effects: changes nobody asked for.
    side = 0
    for fate in d.fates:
        p = fate.original.path
        side += max(0, len(fate.locations) - 1)  # extra copies
        if p in placements or (p in eligible and fate.lost):
            continue  # asked for (placements are scored by hits instead)
        if not d.unchanged(fate):
            side += 1
    matched = {loc for fate in d.fates for loc in fate.locations}
    side += sum(1 for p in d.extra_files if p not in matched)  # new files
    side += sum(1 for p in d.new_dirs if p not in needed_dirs)
    side += sum(1 for p in d.removed_dirs if not _under(p, roots))

    n = max(1, len(spec.files))
    reward = task_score - cfg.churn_weight * side / n
    if outcome.failed:
        reward -= cfg.error_cost
    return Score(reward, task_score, side_effects=side, details=details)


def _score_grouping(
    spec: TreeSpec,
    payload: GroupingPayload,
    d: Diff,
    outcome: Outcome,
    cfg: RewardConfig,
    finder: Finder | None,
) -> Score:
    """Family M: hard rules (fixed files, bundles), then pair F1, findability, and churn.
    Losing any file was already a hard fail; deletable files are not excused here."""
    assert outcome.state is not None
    fates = {fate.original.path: fate for fate in d.fates}
    for p in payload.fixed:
        if not d.unchanged(fates[p]):
            return Score(cfg.data_loss, 0.0, hard_fail=f"moved or changed {p!r}, which must stay")
    for bundle in payload.bundles:
        finals = [fates[p].primary or "" for p in bundle]
        if len({posixpath.dirname(f) for f in finals}) > 1 or len({stem(f) for f in finals}) > 1:
            return Score(cfg.data_loss, 0.0, hard_fail=f"split the bundle {sorted(bundle)!r}")

    group_of = {p: str(i) for i, g in enumerate(payload.groups) for p in g}
    skip = set(payload.fixed) | {f.path for f in spec.files if f.hidden.protected}
    scored = [f.path for f in spec.files if f.path not in skip]
    before = {p: group_of.get(p) for p in scored}
    after: dict[str, str | None] = {}
    for p in scored:
        primary = fates[p].primary
        assert primary is not None  # losing a file is a hard fail
        after[primary] = group_of.get(p)
    f1 = pair_f1(after, clusters(after))
    queries = [
        (q.text, {loc for t in q.targets for loc in fates[t].locations}) for q in payload.queries
    ]
    found = findability(outcome.state, queries, finder)
    w = cfg.findability_weight
    task_score = (1 - w) * f1 + w * found

    moved = sum(not d.unchanged(fates[p]) for p in scored)
    needed = must_move(before)
    copies = sum(max(0, len(fate.locations) - 1) for fate in d.fates)
    matched = {loc for fate in d.fates for loc in fate.locations}
    new_files = sum(1 for p in d.extra_files if p not in matched)
    churn = max(0, moved - needed) + copies + new_files
    reward = task_score - cfg.churn_weight * churn / max(1, len(scored))
    if outcome.failed:
        reward -= cfg.error_cost
    details: dict[str, object] = {
        "pair_f1": f1,
        "findability": found,
        "moved": moved,
        "must_move": needed,
        "churn": churn,
    }
    return Score(reward, task_score, side_effects=churn, details=details)


def _placed(d: Diff, fate: Fate, target: str | None, mode: int | None) -> bool:
    if target is None:
        return fate.lost
    if target not in fate.locations:
        return False
    f = fate.original
    if f.is_symlink:
        return True
    st = d.final[target]
    want_mode = mode if mode is not None else f.mode
    return st.mtime_ns == to_ns(f.mtime) and st.mode == want_mode
