"""Task sets on disk.

    DIR/manifest.json      how the set was made (seed, count, families, generator)
    DIR/tasks.jsonl        one {"task", "key", "reference"} object per line
    DIR/trees/<hash>.json  each TreeSpec, named by its spec_hash (Task.tree_ref)

Lines are canonical JSON, so the same seed and options give byte-identical files.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from filesense_rl.schema import AnswerKey, Task, TreeSpec, load_spec, save_spec
from filesense_rl.tasks.build import TaskRecord

DEFAULT_ROOT = Path("/data/projects/filesense-rl/tasks")


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def save_task_set(records: Iterable[TaskRecord], out: Path, meta: dict[str, Any]) -> int:
    """Write a task set into `out`, which must be missing or empty. Returns the count."""
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory is not empty: {out}")
    (out / "trees").mkdir(parents=True, exist_ok=True)
    count = 0
    versions: set[str] = set()
    with (out / "tasks.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            tree = out / "trees" / f"{r.task.tree_ref}.json"
            if not tree.exists():
                save_spec(r.spec, tree)
            line = {
                "task": r.task.model_dump(mode="json"),
                "key": r.key.model_dump(mode="json"),
                "reference": r.reference,
            }
            fh.write(_canonical(line) + "\n")
            count += 1
            versions.add(r.spec.generator_version)
    # The generator(s) that made the trees, e.g. "template-3" or "life-2".
    manifest = {**meta, "generator_version": ",".join(sorted(versions)), "count": count}
    (out / "manifest.json").write_text(_canonical(manifest) + "\n", encoding="utf-8")
    return count


def load_task_set(path: Path) -> list[TaskRecord]:
    trees: dict[str, TreeSpec] = {}
    records = []
    for line in (path / "tasks.jsonl").read_text(encoding="utf-8").splitlines():
        data = json.loads(line)
        task = Task.model_validate(data["task"])
        if task.tree_ref not in trees:
            trees[task.tree_ref] = load_spec(path / "trees" / f"{task.tree_ref}.json")
        key = AnswerKey.model_validate(data["key"])
        records.append(TaskRecord(trees[task.tree_ref], task, key, data.get("reference")))
    return records
