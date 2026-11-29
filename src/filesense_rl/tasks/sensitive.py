"""Family J: which files in this folder hold personal data? A set, scored with F2.

"Personal data" means the generator labeled the file pii, financial, or medical
(credentials live in protected folders and stay out of it). The folder is any visible
folder with a handful of user files and at least one sensitive one. Recall counts more
than precision (beta = 2): missing a pay stub is worse than flagging a brochure.
"""

from __future__ import annotations

import random

from filesense_rl.render.listing import shell_escape
from filesense_rl.schema import AnswerKey, TreeSpec
from filesense_rl.tasks.common import Built, Template, protected_paths
from filesense_rl.tasks.evidence import user_files

SENSITIVE = frozenset({"pii", "financial", "medical"})
MIN_FILES, MAX_FILES, MAX_ANSWERS = 4, 40, 15
BETA = 2.0


def sensitive(spec: TreeSpec, rng: random.Random) -> Built | None:
    files = user_files(spec)
    folders = []
    for d in sorted(x.path for x in spec.dirs):
        if any(part.startswith(".") for part in d.split("/")):
            continue
        inside = [f for f in files if f.path.startswith(d + "/")]
        hits = [f.path for f in inside if f.hidden.sensitivity in SENSITIVE]
        if MIN_FILES <= len(inside) <= MAX_FILES and 1 <= len(hits) <= MAX_ANSWERS:
            folders.append((d, inside, hits))
    if not folders:
        return None
    d, inside, hits = rng.choice(folders)
    instruction = (
        f"Which files in {shell_escape(d + '/')} (at any depth) likely contain personal, "
        "financial, or medical information? List their paths, one per line."
    )
    key = AnswerKey.model_validate(
        {
            "kind": "set",
            "payload": {"answer": sorted(hits), "answer_type": "path", "beta": BETA},
            "protected_paths": protected_paths(spec),
            "allowed_roots": [],
        }
    )
    difficulty = {"files": len(spec.files), "in_folder": len(inside), "answers": len(hits)}
    return Built("sensitive", instruction, key, difficulty)


TEMPLATES: list[Template] = [sensitive]
