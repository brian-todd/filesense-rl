"""Family H: which files are from this event? A set of paths, scored with F1.

The event is named the way its owner would ("my 2023 trip to Lima"), and only when no
other event in the tree reads the same. The answer is every user file the generator made
for it (duplicates included: a copy of a trip photo is still from the trip). If noise
left some answer file with no visible link (see evidence.tied), the key is flagged
ambiguous.
"""

from __future__ import annotations

import random

from filesense_rl.schema import AnswerKey, TreeSpec
from filesense_rl.tasks.common import Built, Template, protected_paths
from filesense_rl.tasks.evidence import describe, tied, user_files

MIN_FILES, MAX_FILES = 2, 30


def link(spec: TreeSpec, rng: random.Random) -> Built | None:
    files = user_files(spec)
    names = [describe(ev) for ev in spec.events]
    events = []
    for ev, name in zip(spec.events, names, strict=True):
        members = [f for f in files if f.hidden.event_id == ev.id]
        if names.count(name) == 1 and MIN_FILES <= len(members) <= MAX_FILES:
            events.append((ev, name, members))
    if not events:
        return None
    ev, name, members = rng.choice(events)
    instruction = (
        f"Which files are from {name}? List their paths, one per line (include any copies)."
    )
    untied = sum(not tied(spec, f, ev) for f in members)
    key = AnswerKey.model_validate(
        {
            "kind": "set",
            "payload": {"answer": sorted(f.path for f in members), "answer_type": "path"},
            "protected_paths": protected_paths(spec),
            "allowed_roots": [],
            "ambiguous": untied > 0,
        }
    )
    difficulty = {"files": len(spec.files), "answers": len(members), "untied": untied}
    return Built("link", instruction, key, difficulty)


TEMPLATES: list[Template] = [link]
