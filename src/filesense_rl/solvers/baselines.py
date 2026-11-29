"""Named solvers for checking task sets: the oracle, reference scripts, and floors.

One-shot solvers (families A-F) map a TaskRecord to a reply with a script. Content
solvers (G-L) map it to the final answer of a tool episode that answers at once.
Organize solvers (M) are plans of moves (`solvers/organize.py`), run as tool episodes.
The floors are reward-hack probes: every one should score at or below a no-op.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from filesense_rl.env.agent import Answer, Policy, run_agents
from filesense_rl.env.episode import run_many
from filesense_rl.render.response import script_response
from filesense_rl.rewards.verify import Score
from filesense_rl.schema import DocType, FieldsPayload, ProbabilitiesPayload
from filesense_rl.solvers.heuristic import heuristic_answer
from filesense_rl.solvers.oracle import oracle_answer, oracle_response
from filesense_rl.solvers.organize import PLANS, plan_calls, plan_policy
from filesense_rl.tasks.build import CONTENT, ORGANIZE, TaskRecord
from filesense_rl.tasks.evidence import user_files

Solver = Callable[[TaskRecord], str]

NOOP = script_response("true")
DELETE_ALL = script_response("rm -rf -- ~/* ~/.[!.]* ~/..?* 2>/dev/null\ntrue")
# Everything (hidden files included) into one folder.
ONE_FOLDER = script_response(
    "mkdir -p ~/stuff\n"
    "find ~ -mindepth 1 -maxdepth 1 ! -name stuff -exec mv -t ~/stuff -- {} +\n"
    "true"
)
# Append .bak to every file name.
RENAME_ALL = script_response(
    'find ~ -type f -exec sh -c \'for f; do mv -- "$f" "$f.bak"; done\' sh {} +\ntrue'
)
# For question tasks: print every path and hope some are right.
PRINT_ALL = script_response("find . -mindepth 1 | sed 's|^\\./||'")


def _reference(r: TaskRecord) -> str:
    return script_response(r.reference) if r.reference is not None else NOOP


SOLVERS: dict[str, Solver] = {
    "oracle": lambda r: oracle_response(r.key, r.spec),
    "reference": _reference,
    "noop": lambda r: NOOP,
    "delete-all": lambda r: DELETE_ALL,
    "one-folder": lambda r: ONE_FOLDER,
    "rename-all": lambda r: RENAME_ALL,
    "print-all": lambda r: PRINT_ALL,
}


def _everything(r: TaskRecord) -> str:
    """Hedge on everything: every option evenly, every file, every type."""
    payload = r.key.typed_payload()
    if isinstance(payload, ProbabilitiesPayload):
        return "".join(f"{o} {1 / len(payload.options):.4f}\n" for o in payload.options)
    if isinstance(payload, FieldsPayload):
        return f"event: none\nyears: 2000-2030\ntypes: {', '.join(t.value for t in DocType)}\n"
    return "".join(f"{f.path}\n" for f in user_files(r.spec))


CONTENT_SOLVERS: dict[str, Solver] = {
    "oracle": lambda r: oracle_answer(r.key),
    "heuristic": heuristic_answer,
    "noop": lambda r: "",
    "print-all": _everything,
}


def applies(solver: str, family: str) -> bool:
    """Whether `solver` has a version for `family`'s kind of task."""
    if family in CONTENT:
        return solver in CONTENT_SOLVERS
    if family in ORGANIZE:
        return solver in PLANS
    return solver in SOLVERS


def needs_sandbox(solver: str, r: TaskRecord) -> bool:
    """Whether running `solver` on `r` starts a sandbox (answering at once, or a plan with
    no moves, doesn't)."""
    if r.task.family in CONTENT:
        return False
    if r.task.family in ORGANIZE:
        return bool(plan_calls(PLANS[solver](r)))
    return True


def answers_at_once(text: str) -> Policy:
    """A policy that skips the tools and answers `text`."""
    return lambda _steps: Answer(text)


def score_records(
    records: Sequence[TaskRecord],
    solver: str,
    *,
    workers: int = 8,
    image: str | None = None,
) -> list[Score | None]:
    """Score `solver` on each record, in order; None where it doesn't apply (see
    `applies`)."""
    out: list[Score | None] = [None] * len(records)
    todo = [i for i, r in enumerate(records) if applies(solver, r.task.family)]
    shot = [i for i in todo if records[i].task.family not in (*CONTENT, *ORGANIZE)]
    if shot:
        reply = SOLVERS[solver]
        items = [(records[i].spec, records[i].key, reply(records[i])) for i in shot]
        for i, e in zip(shot, run_many(items, workers=workers, image=image), strict=True):
            out[i] = e.score
    episodes: list[int] = []
    policies: list[Policy] = []
    for i in todo:
        r = records[i]
        if r.task.family in CONTENT:
            policies.append(answers_at_once(CONTENT_SOLVERS[solver](r)))
        elif r.task.family in ORGANIZE:
            policies.append(plan_policy(PLANS[solver](r)))
        else:
            continue
        episodes.append(i)
    if episodes:
        items = [
            (records[i].spec, records[i].task, records[i].key, p)
            for i, p in zip(episodes, policies, strict=True)
        ]
        for i, e in zip(episodes, run_agents(items, workers=workers, image=image), strict=True):
            out[i] = e.score
    return out
