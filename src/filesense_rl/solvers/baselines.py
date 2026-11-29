"""Named solvers for checking task sets: the oracle, reference scripts, and floors.

One-shot solvers (families A-F) map a TaskRecord to a reply with a script. Content
solvers (G-L) map it to the final answer of a tool episode that answers at once. The
floors are reward-hack probes: every one should score at or below a no-op.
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
from filesense_rl.tasks.build import CONTENT, TaskRecord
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
    """Score `solver` on each record, in order; None where it doesn't apply (a one-shot
    solver on a content task, or the other way round)."""
    out: list[Score | None] = [None] * len(records)
    shot = [i for i, r in enumerate(records) if r.task.family not in CONTENT]
    content = [i for i, r in enumerate(records) if r.task.family in CONTENT]
    if solver in SOLVERS and shot:
        reply = SOLVERS[solver]
        items = [(records[i].spec, records[i].key, reply(records[i])) for i in shot]
        for i, e in zip(shot, run_many(items, workers=workers, image=image), strict=True):
            out[i] = e.score
    if solver in CONTENT_SOLVERS and content:
        answer = CONTENT_SOLVERS[solver]
        items = [
            (records[i].spec, records[i].task, records[i].key, answers_at_once(answer(records[i])))
            for i in content
        ]
        for i, e in zip(content, run_agents(items, workers=workers, image=image), strict=True):
            out[i] = e.score
    return out
