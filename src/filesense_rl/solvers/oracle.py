"""The oracle: a perfect reply built from the answer key.

It writes explicit commands (one quoted `mv`/`rm`/`chmod` per file, `printf` for answers)
rather than clever one-liners, so it is correct on any name. It proves that every task
is solvable and that the verifiers give a perfect reply 1.0. SFT data uses a task's
idiomatic reference script where it has one, and this reply where not (render/sft.py).

For content tasks (tool episodes), `oracle_answer` is the final answer text; it reads the
key, so it never needs to peek.
"""

from __future__ import annotations

import posixpath
import shlex

from filesense_rl.render.response import script_response
from filesense_rl.schema import (
    AnswerKey,
    AnswerPayload,
    FieldsPayload,
    PredicatePayload,
    ProbabilitiesPayload,
    StatePayload,
    TreeSpec,
)

CLARIFY = (
    "Before I delete anything: I can't tell from names alone which of your files you still "
    "need. Should I remove only the clearly disposable ones (caches, temporary and lock "
    'files, unfinished downloads, and "(1)" duplicates of files you still have), or did '
    "you have specific files or folders in mind?"
)


def _q(path: str) -> str:
    return shlex.quote(path)


def state_script(payload: StatePayload) -> str:
    lines: list[str] = []
    dirs = set(payload.required_dirs)
    for p in payload.placements:
        if p.target is not None and posixpath.dirname(p.target):
            dirs.add(posixpath.dirname(p.target))
    if dirs:
        lines.append("mkdir -p -- " + " ".join(_q(d) for d in sorted(dirs)))
    sources = {p.path for p in payload.placements}
    moves = [p for p in payload.placements if p.target is not None and p.target != p.path]
    # If a target is another placement's source (a swap or a chain), move through
    # temporary names first so nothing is overwritten.
    staged = any(p.target in sources for p in moves)

    def tmp(i: int, path: str) -> str:
        return posixpath.join(posixpath.dirname(path), f".oracle-tmp-{i}")

    if staged:
        lines += [f"mv -- {_q(p.path)} {_q(tmp(i, p.path))}" for i, p in enumerate(moves)]
    for i, p in enumerate(moves):
        src = tmp(i, p.path) if staged else p.path
        assert p.target is not None
        lines.append(f"mv -- {_q(src)} {_q(p.target)}")
    for p in payload.placements:
        if p.target is None:
            lines.append(f"rm -- {_q(p.path)}")
        elif p.mode is not None:
            lines.append(f"chmod {p.mode:o} -- {_q(p.target)}")
    return "\n".join(lines) + "\n"


def oracle_response(key: AnswerKey, spec: TreeSpec) -> str:
    """The reply a perfect model would give."""
    del spec  # the key holds everything; kept for symmetry with other solvers
    payload = key.typed_payload()
    if isinstance(payload, StatePayload):
        return script_response(state_script(payload))
    if isinstance(payload, PredicatePayload):
        if payload.clarify_ok:
            return CLARIFY
        return script_response("rm -- " + " ".join(_q(p) for p in payload.eligible) + "\n")
    assert isinstance(payload, AnswerPayload)
    return script_response("printf '%s\\n' " + " ".join(_q(a) for a in payload.answer) + "\n")


def oracle_answer(key: AnswerKey) -> str:
    """The final answer a perfect model would give in a tool episode."""
    payload = key.typed_payload()
    if isinstance(payload, ProbabilitiesPayload):
        return f"{payload.answer} 1.0\n"
    if isinstance(payload, FieldsPayload):
        lo, hi = payload.years
        return (
            f"event: {payload.event_type or 'none'}\n"
            f"years: {lo}-{hi}\n"
            f"types: {', '.join(t.value for t in payload.doc_types)}\n"
        )
    assert isinstance(payload, AnswerPayload)
    return "".join(f"{a}\n" for a in payload.answer)
