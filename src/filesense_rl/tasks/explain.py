"""Family L: what is this folder for? Three fields: event type, years, main doc types.

- event: the event type most of the folder's files come from ("none" when most come
  from no event). If no type, or "none", covers 60% of the files, the folder is a
  real mix and the key is flagged ambiguous (its field holds the most common one).
- years: the first and last year its files are from: for a file of a short event its
  event's years (noise can reset mtimes), otherwise its mtime year (a hobby or a job
  spans years; its files are from when they were made).
- types: the doc types that make up at least 20% of its files (or the most common one).
"""

from __future__ import annotations

import random
from collections import Counter

from filesense_rl.render.listing import shell_escape
from filesense_rl.schema import AnswerKey, EventType, TreeSpec
from filesense_rl.tasks.common import Built, Template, protected_paths
from filesense_rl.tasks.evidence import DATE_SPAN, user_files

MIN_FILES, MAX_FILES = 4, 60
MAJORITY = 0.6
MAIN_TYPE = 0.2
EVENT_TYPES = (
    "trip, tax_year, job, freelance_client, project, move, hobby, school_term, purchase, "
    "medical, celebration, or none"
)


def explain(spec: TreeSpec, rng: random.Random) -> Built | None:
    files = user_files(spec)
    folders = []
    for d in sorted(x.path for x in spec.dirs):
        if any(part.startswith(".") for part in d.split("/")):
            continue
        inside = [f for f in files if f.path.startswith(d + "/")]
        if MIN_FILES <= len(inside) <= MAX_FILES:
            folders.append((d, inside))
    if not folders:
        return None
    d, inside = rng.choice(folders)
    events = {ev.id: ev for ev in spec.events}

    kinds: Counter[EventType | None] = Counter(
        events[f.hidden.event_id].type if f.hidden.event_id in events else None for f in inside
    )
    (event_type, top), *_ = sorted(kinds.items(), key=lambda kv: (-kv[1], kv[0] or ""))
    ambiguous = top < MAJORITY * len(inside)

    years: list[int] = []
    for f in inside:
        ev = events.get(f.hidden.event_id or "")
        short = ev is not None and ev.end - ev.start <= DATE_SPAN
        years += [ev.start.year, ev.end.year] if ev and short else [f.mtime.year]

    types = Counter(f.hidden.doc_type for f in inside)
    main = sorted(t for t, n in types.items() if n >= MAIN_TYPE * len(inside))
    if not main:
        main = [min(types, key=lambda t: (-types[t], t))]

    instruction = (
        f"What is the folder {shell_escape(d + '/')} for? Answer in three lines:\n"
        f"event: the kind of life event most of its files come from ({EVENT_TYPES})\n"
        "years: the first and last year its files are from (like 2022-2023)\n"
        "types: its main document types, comma-separated"
    )
    key = AnswerKey.model_validate(
        {
            "kind": "fields",
            "payload": {
                "event_type": event_type,
                "years": [min(years), max(years)],
                "doc_types": main,
            },
            "protected_paths": protected_paths(spec),
            "allowed_roots": [],
            "ambiguous": ambiguous,
        }
    )
    difficulty = {"files": len(spec.files), "in_folder": len(inside), "types": len(types)}
    return Built("explain", instruction, key, difficulty)


TEMPLATES: list[Template] = [explain]
