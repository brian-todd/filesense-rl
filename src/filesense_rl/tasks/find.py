"""Family K: where is this document? One path; half credit for the right folder.

The request comes from what the file is, not what it's called: the words its name was
made from (its title fact), or for a statement its account and month. A description is
used only if no other file in the tree matches it, so files with a "(1)" copy are left
out. Half the time a file whose name noise has hidden is preferred, so finding it takes
a peek.
"""

from __future__ import annotations

import random
from datetime import date

from filesense_rl.schema import AnswerKey, DocType, FileSpec, TreeSpec
from filesense_rl.tasks.common import Built, Template, protected_paths
from filesense_rl.tasks.evidence import renamed, user_files, words

FOLDER_CREDIT = 0.5
_STATEMENTS = {DocType.BANK_STATEMENT, DocType.CREDIT_CARD_STATEMENT}


def wanted(f: FileSpec) -> str | None:
    """How a user would ask for `f`, or None if it has nothing to ask by."""
    if f.content is None:
        return None
    facts = f.content.facts
    if f.hidden.doc_type in _STATEMENTS and "account" in facts and "closing" in facts:
        month = date.fromisoformat(facts["closing"]).strftime("%B %Y")
        return f"{facts['account']} statement for {month}"
    return facts.get("title")


def find(spec: TreeSpec, rng: random.Random) -> Built | None:
    asks: dict[str, list[FileSpec]] = {}
    for f in user_files(spec):
        if (ask := wanted(f)) is not None:
            asks.setdefault(words(ask), []).append(f)
    # Copies share their original's pointer, and so its description: both drop out here.
    unique = [fs[0] for fs in asks.values() if len(fs) == 1 and not fs[0].hidden.deletable]
    if not unique:
        return None
    hidden = [f for f in unique if renamed(f)]
    f = rng.choice(hidden if hidden and rng.random() < 0.5 else unique)
    ask = wanted(f)
    assert ask is not None
    instruction = (
        f'Where is my file: "{ask}"? Give its path. If you can only narrow it down to '
        "a folder, give the folder for half credit."
    )
    key = AnswerKey.model_validate(
        {
            "kind": "exact",
            "payload": {
                "answer": [f.path],
                "answer_type": "path",
                "folder_credit": FOLDER_CREDIT,
            },
            "protected_paths": protected_paths(spec),
            "allowed_roots": [],
        }
    )
    difficulty = {"files": len(spec.files), "renamed": float(renamed(f))}
    return Built("find", instruction, key, difficulty)


TEMPLATES: list[Template] = [find]
