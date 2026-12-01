"""Build tasks: a fresh tree per task, a family, and the first task template that fits.

Trees come from the Phase 3 template generator ("template", the default) or the life
simulator's small preset ("life-small"), which fits the one-shot listing prompt.

Families A-F are one-shot metadata tasks. Families G-L ask about content and family M
reorganizes the tree by its hidden events: they need life trees (template trees have no
events) and run as tool episodes with peeks (read_mode: sample, READ_BUDGET peeks).

Task i of a run depends only on (seed, i), so runs are reproducible and any slice of a
run can be regenerated on its own.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass

from filesense_rl.emit.life import PRESETS, life_tree
from filesense_rl.emit.template import template_tree
from filesense_rl.schema import AnswerKey, Task, TreeSpec, check_key, spec_hash
from filesense_rl.tasks import (
    classify,
    cleanup,
    effect,
    explain,
    find,
    inverse,
    link,
    organize,
    qa,
    reorganize,
    safety,
    sensitive,
    version,
)
from filesense_rl.tasks.common import Template
from filesense_rl.tasks.evidence import READ_BUDGET

FAMILIES: dict[str, list[Template]] = {
    "A": organize.TEMPLATES,
    "B": cleanup.TEMPLATES,
    "C": qa.TEMPLATES,
    "D": effect.TEMPLATES,
    "E": inverse.TEMPLATES,
    "F": safety.TEMPLATES,
    "G": classify.TEMPLATES,
    "H": link.TEMPLATES,
    "I": version.TEMPLATES,
    "J": sensitive.TEMPLATES,
    "K": find.TEMPLATES,
    "L": explain.TEMPLATES,
    "M": reorganize.TEMPLATES,
}
METADATA = ("A", "B", "C", "D", "E", "F")
CONTENT = ("G", "H", "I", "J", "K", "L")
ORGANIZE = ("M",)
EPISODES = (*CONTENT, *ORGANIZE)  # tool episodes on life trees, with peeks

TREES: dict[str, Callable[[int], TreeSpec]] = {
    "template": template_tree,
    "life-small": lambda seed: life_tree(seed, PRESETS["small"]),
}

MAX_ATTEMPTS = 50  # fresh trees to try before giving up on a task
MAX_SKIPS = 20  # trees drawn per attempt at most, skipping other naming styles
TRIES_PER_TEMPLATE = 5


@dataclass(frozen=True)
class TaskRecord:
    spec: TreeSpec
    task: Task
    key: AnswerKey
    reference: str | None = None  # see Built.reference


def derive_seed(*parts: object) -> int:
    digest = hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()
    return int(digest[:12], 16)


def build_on(spec: TreeSpec, family: str, rng: random.Random) -> TaskRecord | None:
    """A task of `family` on `spec`, or None if no template fits this tree."""
    templates = list(FAMILIES[family])
    rng.shuffle(templates)
    for template in templates:
        # Templates with random parameters may miss on one draw but fit on another.
        built = next(
            (b for _ in range(TRIES_PER_TEMPLATE) if (b := template(spec, rng)) is not None),
            None,
        )
        if built is None:
            continue
        check_key(spec, built.key)
        tree_ref = spec_hash(spec)
        content = json.dumps(
            {"tree": tree_ref, "instruction": built.instruction, "key": built.key.model_dump()},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        digest = hashlib.sha256(content.encode()).hexdigest()[:10]
        reads = family in EPISODES
        task = Task(
            id=f"{family}.{built.template}.{digest}",
            family=family,
            instruction=built.instruction,
            observation="listing",
            read_mode="sample" if reads else "none",
            read_budget=READ_BUDGET if reads else 0,
            tree_ref=tree_ref,
            difficulty=built.difficulty,
        )
        return TaskRecord(spec, task, built.key, built.reference)
    return None


def build_task(
    seed: int,
    index: int,
    family: str,
    trees: str = "template",
    styles: Collection[str] | None = None,
) -> TaskRecord:
    """Task `index` of a run. With `styles`, only trees whose persona uses one of those
    naming styles count (tasks/splits.py)."""
    if family in EPISODES and trees == "template":
        raise ValueError(f"family {family} needs life trees (template trees have no events)")
    make_tree = TREES[trees]
    # Only trees in an allowed style count as attempts (one style in four would otherwise
    # leave a held-out task ~12 tries). The trees come in the same order either way, so
    # a task that fits is the same task.
    tried = 0
    for attempt in range(MAX_ATTEMPTS * MAX_SKIPS):
        tree_seed = derive_seed(seed, index, attempt)
        spec = make_tree(tree_seed)
        if styles is not None and spec.persona.naming_style not in styles:
            continue
        rng = random.Random(f"task:{tree_seed}:{family}")
        record = build_on(spec, family, rng)
        if record is not None:
            return record
        tried += 1
        if tried == MAX_ATTEMPTS:
            break
    raise RuntimeError(f"no {family} task fits {MAX_ATTEMPTS} trees (seed {seed}, task {index})")


def generate(
    seed: int,
    n: int,
    families: Sequence[str] | None = None,
    trees: str = "template",
    styles: Collection[str] | None = None,
) -> Iterator[TaskRecord]:
    """n tasks, cycling through `families` for an even mix (default: every family the
    trees support), on trees in `styles` (default: any naming style)."""
    fams = list(families or (METADATA if trees == "template" else FAMILIES))
    for i in range(n):
        yield build_task(seed, i, fams[i % len(fams)], trees, styles)
