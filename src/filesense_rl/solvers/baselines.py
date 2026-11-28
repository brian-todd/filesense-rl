"""Named solvers for checking task sets: the oracle, reference scripts, and floors.

Each maps a TaskRecord to a reply. The floors are reward-hack probes: every one should
score at or below a no-op.
"""

from __future__ import annotations

from collections.abc import Callable

from filesense_rl.render.response import script_response
from filesense_rl.solvers.oracle import oracle_response
from filesense_rl.tasks.build import TaskRecord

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
