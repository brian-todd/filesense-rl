"""Family I: which version of this document was submitted? Probabilities over paths.

A version family is the drafts and the final copy of one essay (one course and topic, in
one folder). The options are the family's files in name order; the answer is the one
labeled is_final. Content tells drafts apart (a draft still has its TODOs).
"""

from __future__ import annotations

import posixpath
import random

from filesense_rl.render.listing import shell_escape
from filesense_rl.schema import AnswerKey, FileSpec, TreeSpec
from filesense_rl.tasks.common import Built, Template, protected_paths
from filesense_rl.tasks.evidence import user_files


def families(spec: TreeSpec) -> list[list[FileSpec]]:
    """Version families with exactly one final copy, each sorted by path."""
    groups: dict[tuple, list[FileSpec]] = {}
    for f in user_files(spec):
        if f.hidden.is_final is None or f.content is None:
            continue
        topic = f.content.facts.get("topic", "")
        groups.setdefault((f.hidden.event_id, posixpath.dirname(f.path), topic), []).append(f)
    out = []
    for _key, fs in sorted(groups.items(), key=lambda kv: kv[1][0].path):
        if len(fs) >= 2 and sum(bool(f.hidden.is_final) for f in fs) == 1:
            out.append(sorted(fs, key=lambda f: f.path))
    return out


def pick_version(spec: TreeSpec, rng: random.Random) -> Built | None:
    fams = families(spec)
    if not fams:
        return None
    fam = rng.choice(fams)
    final = next(f for f in fam if f.hidden.is_final)
    options = [f.path for f in fam]
    listed = "\n".join(f"- {shell_escape(p)}" for p in options)
    instruction = (
        "These files are versions of one essay:\n"
        f"{listed}\n"
        "Which one is the version that was submitted? Give a probability for each file, "
        "one per line (the path, then the probability)."
    )
    key = AnswerKey.model_validate(
        {
            "kind": "probabilities",
            "payload": {"options": options, "answer": final.path, "answer_type": "path"},
            "protected_paths": protected_paths(spec),
            "allowed_roots": [],
        }
    )
    difficulty = {"files": len(spec.files), "options": len(options)}
    return Built("pick_version", instruction, key, difficulty)


TEMPLATES: list[Template] = [pick_version]
