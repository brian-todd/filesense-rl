"""Family M solvers: plans of moves, run as tool episodes or simulated in Python.

A plan maps original paths to new paths (None = delete). `plan_calls` turns it into tool
calls: one `mkdir -p`, then one `mv -t DIR` per destination folder for files that keep
their name, one `mv` per renamed file, and one `rm` for deletions. `simulate` applies a
plan to the spec's state the way those calls would, for fast checks without Docker.

- **oracle:** for each hidden group, keep its largest cluster when that cluster holds no
  other group and its path already names the event (fewest moves), and move the rest in;
  otherwise move the whole group to a new folder named for its event
  (Trips/2021 trip to Tokyo). Files that noise renamed get their title back.
- **flatten:** every movable file into the home folder.
- **one-folder:** every movable file into one new folder.
- **random:** every movable file into one of as many random folders as there are groups.
- **rename-all:** every movable file renamed file_N in place (bundles keep a shared stem).
- **delete-all:** every movable file deleted.
"""

from __future__ import annotations

import posixpath
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping

from filesense_rl.env.agent import Answer, Policy, ToolCall
from filesense_rl.fs.snapshot import state_from_spec
from filesense_rl.rewards.grouping import clusters
from filesense_rl.rewards.verify import Outcome, initial_ids
from filesense_rl.schema import (
    DirState,
    Event,
    FileState,
    GroupingPayload,
    StepResult,
    TreeSpec,
    TreeState,
)
from filesense_rl.schema.paths import ancestors
from filesense_rl.tasks.build import TaskRecord
from filesense_rl.tasks.evidence import contains, describe, event_words, renamed, title

Plan = dict[str, str | None]

CATEGORY = {
    "trip": "Trips",
    "celebration": "Events",
    "freelance_client": "Clients",
    "tax_year": "Taxes",
    "medical": "Health",
    "project": "Projects",
    "move": "Home",
    "job": "Work",
    "school_term": "School",
    "hobby": "Hobbies",
    "purchase": "Purchases",
}


def _payload(r: TaskRecord) -> GroupingPayload:
    p = r.key.typed_payload()
    assert isinstance(p, GroupingPayload)
    return p


def movable(r: TaskRecord) -> list[str]:
    skip = set(_payload(r).fixed) | set(r.key.protected_paths)
    return [f.path for f in r.spec.files if f.path not in skip]


def _units(r: TaskRecord, paths: list[str]) -> list[list[str]]:
    """Paths in move units: a bundle moves (and is renamed) as one."""
    bundle_of = {p: tuple(b) for b in _payload(r).bundles for p in b}
    seen: set[tuple[str, ...]] = set()
    out = []
    for p in paths:
        b = bundle_of.get(p)
        if b is None:
            out.append([p])
        elif b not in seen:
            seen.add(b)
            out.append(list(b))
    return out


class _Placer:
    """Picks free names in destination folders, numbering clashes the same way for every
    file of a unit so a bundle keeps its shared stem. Every original path counts as taken,
    so moves can run in any order with `mv -n`; a unit may stay where it is."""

    def __init__(self, spec: TreeSpec) -> None:
        self.taken = {f.path for f in spec.files} | {d.path for d in spec.dirs}

    def place(self, unit: list[str], folder: str, names: list[str] | None = None) -> Plan:
        names = names or [posixpath.basename(p) for p in unit]
        for k in range(1, 10_000):
            tag = "" if k == 1 else f" ({k})"
            dsts = []
            for n in names:
                stem, ext = posixpath.splitext(n) if "." in n[1:] else (n, "")
                dsts.append(posixpath.join(folder, f"{stem}{tag}{ext}"))
            if dsts == unit:
                return {}  # already there
            if not any(d in self.taken for d in dsts):
                self.taken.update(dsts)
                return dict(zip(unit, dsts, strict=True))
        raise RuntimeError(f"no free name in {folder!r}")


def _move_all(r: TaskRecord, folder_of: Callable[[list[str]], str]) -> Plan:
    placer = _Placer(r.spec)
    out: Plan = {}
    for unit in _units(r, movable(r)):
        out |= placer.place(unit, folder_of(unit))
    return out


def _safe(name: str) -> str:
    return name.replace("/", "-").strip() or "files"


def oracle_plan(r: TaskRecord) -> Plan:
    payload = _payload(r)
    by_path = {f.path: f for f in r.spec.files}
    titles: dict[str, str] = {}
    for group in payload.groups:
        for p in group:
            if renamed(by_path[p]) and (t := title(by_path[p])) is not None:
                titles[p] = t
    return group_plan(r, payload.groups, lambda ev: describe(ev).removeprefix("my "), titles)


def group_plan(
    r: TaskRecord,
    groups: list[list[str]],
    name_for: Callable[[Event], str],
    titles: Mapping[str, str],
) -> Plan:
    """Gather each group's files (`groups[i]`, some or all of the key's group i): into
    its largest cluster when that cluster holds no other group and its path names the
    event, else into a new `CATEGORY/name_for(event)` folder. Files in `titles` get that
    title as their name. Every bundle must be wholly in or out of the groups."""
    payload = _payload(r)
    paths = movable(r)
    group_of = {p: i for i, g in enumerate(payload.groups) for p in g}
    labels = {p: (str(group_of[p]) if p in group_of else None) for p in paths}
    cluster_of = clusters(labels)
    groups_in: dict[str, set[int]] = defaultdict(set)  # groups with files under a cluster
    for p, g in group_of.items():
        for a in [posixpath.dirname(p), *ancestors(posixpath.dirname(p))]:
            groups_in[a].add(g)
    events = {ev.id: ev for ev in r.spec.events}
    by_path = {f.path: f for f in r.spec.files}

    moving: dict[str, str] = {}  # path -> destination folder
    for i, group in enumerate(groups):
        if not group:
            continue
        ev_id = by_path[payload.groups[i][0]].hidden.event_id
        assert ev_id is not None
        ev = events[ev_id]
        counts = Counter(cluster_of[p] for p in group)
        home, _ = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        named = any(contains(home, w) for w in event_words(ev))
        if home and groups_in[home] == {i} and named:
            for p in group:
                if not (p == home or p.startswith(home + "/")):
                    moving[p] = home
        else:
            folder = f"{CATEGORY.get(ev.type, 'Other')}/{_safe(name_for(ev))}"
            for p in group:
                moving[p] = folder
    for p in titles:  # renamed in place unless the group moves it
        moving.setdefault(p, posixpath.dirname(p))
    placer = _Placer(r.spec)
    out: Plan = {}
    for unit in _units(r, sorted(moving)):
        names = None
        if len(unit) == 1 and unit[0] in titles:
            names = [_safe(titles[unit[0]]) + posixpath.splitext(unit[0])[1]]
        out |= placer.place(unit, moving[unit[0]], names)
    return out


def flatten_plan(r: TaskRecord) -> Plan:
    return _move_all(r, lambda unit: "")


def one_folder_plan(r: TaskRecord) -> Plan:
    return _move_all(r, lambda unit: "Everything")


def random_plan(r: TaskRecord) -> Plan:
    rng = random.Random(f"random-organize:{r.task.id}")
    k = max(2, len(_payload(r).groups))
    return _move_all(r, lambda unit: f"Folder {rng.randint(1, k)}")


def rename_plan(r: TaskRecord) -> Plan:
    placer = _Placer(r.spec)
    out: Plan = {}
    for i, unit in enumerate(_units(r, movable(r))):
        names = []
        for p in unit:
            ext = posixpath.splitext(p)[1]
            names.append(f"file_{i}{ext}")
        out |= placer.place(unit, posixpath.dirname(unit[0]), names)
    return out


def delete_plan(r: TaskRecord) -> Plan:
    return dict.fromkeys(movable(r))


PLANS: dict[str, Callable[[TaskRecord], Plan]] = {
    "oracle": oracle_plan,
    "noop": lambda r: {},
    "flatten": flatten_plan,
    "one-folder": one_folder_plan,
    "random": random_plan,
    "rename-all": rename_plan,
    "delete-all": delete_plan,
}


# ------------------------------------------------------------ running plans --


def plan_calls(plan: Plan) -> list[ToolCall]:
    """Tool calls that carry out `plan` (destinations must not exist yet)."""
    calls: list[ToolCall] = []
    dirs = sorted({posixpath.dirname(d) for d in plan.values() if d is not None} - {""})
    if dirs:
        calls.append(ToolCall("mkdir", ["-p", "--", *dirs]))
    keep_name: dict[str, list[str]] = defaultdict(list)
    renamed: list[tuple[str, str]] = []
    for src, dst in sorted(plan.items()):
        if dst is None:
            continue
        if posixpath.basename(src) == posixpath.basename(dst):
            keep_name[posixpath.dirname(dst)].append(src)
        else:
            renamed.append((src, dst))
    for folder, srcs in sorted(keep_name.items()):
        calls.append(ToolCall("mv", ["-n", "-t", folder or ".", "--", *srcs]))
    calls += [ToolCall("mv", ["-n", "--", src, dst]) for src, dst in renamed]
    gone = sorted(p for p, d in plan.items() if d is None)
    if gone:
        calls.append(ToolCall("rm", ["--", *gone]))
    return calls


def plan_policy(plan: Plan) -> Policy:
    """A policy that makes the plan's calls, then answers `done`."""
    calls = plan_calls(plan)

    def policy(steps: list[StepResult]) -> ToolCall | Answer:
        return calls[len(steps)] if len(steps) < len(calls) else Answer("done")

    return policy


def simulate(spec: TreeSpec, plan: Plan) -> Outcome:
    """The outcome the plan's calls would leave (files keep identity and metadata). Every
    destination is computed from the original state, so chained moves (a -> b, b -> c)
    work; two files sent to one path is an error."""
    st = state_from_spec(spec)
    start = initial_ids(spec)
    files: dict[str, FileState] = {}
    ids: dict[str, str] = {}
    for f in st.files:
        dst = plan.get(f.path, f.path)
        if dst is None:
            continue
        if dst in files:
            raise ValueError(f"plan sends two files to {dst!r}")
        files[dst] = f if dst == f.path else f.model_copy(update={"path": dst})
        if f.path in start:
            ids[dst] = start[f.path]
    dirs = {d.path for d in st.dirs}
    for p in files:
        dirs |= set(ancestors(p))
    state = TreeState(
        dirs=tuple(DirState(path=d, mtime_ns=0) for d in sorted(dirs)),
        files=tuple(sorted(files.values(), key=lambda f: f.path)),
    )
    return Outcome(state=state, ids=ids, stdout="done")
