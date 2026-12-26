"""A run's eval results, compared across stages on the tasks every stage finished.

Stages can differ in what they cover: an eval can stop early (its directory then holds
PARTIAL.json) or leave out families (`--families`). Means over different tasks aren't
comparable, so the tables use only tasks present in every stage, and the notes list the
rest. No torch here: `train.push` uses it in CI.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

STAGES = {"base": "eval-base", "sft": "eval-sft", "grpo": "eval-grpo"}  # stage: eval dir
Key = tuple[str, str]  # (eval set, task id)


def evals(run: Path) -> dict[str, Path]:
    """The run's finished eval directories (those with results.jsonl), by stage."""
    found = {stage: run / name for stage, name in STAGES.items()}
    return {stage: d for stage, d in found.items() if (d / "results.jsonl").exists()}


def load(d: Path) -> dict[Key, dict]:
    rows = (json.loads(ln) for ln in (d / "results.jsonl").read_text("utf-8").splitlines())
    return {(r["set"], r["task_id"]): r for r in rows}


def common(stages: dict[str, Path]) -> set[Key]:
    """Tasks every stage finished."""
    keys = [set(load(d)) for d in stages.values()]
    return set.intersection(*keys) if keys else set()


def _left_out(rows: dict[Key, dict], kept: set[Key]) -> str:
    by = Counter((k[0], r["family"]) for k, r in rows.items() if k not in kept)
    sets: dict[str, list[str]] = defaultdict(list)
    for (s, fam), n in sorted(by.items()):
        sets[s].append(f"{fam} {n}")
    return "; ".join(f"{s}: {', '.join(fams)}" for s, fams in sets.items())


def summary(stages: dict[str, Path]) -> str:
    loaded = {name: load(d) for name, d in stages.items()}
    kept = common(stages)
    names = list(stages)
    lines = ["# Small config: accuracy (mean task score) by stage", ""]
    lines += [f"Compared on the {len(kept)} tasks every stage finished.", ""]
    for s in sorted({k[0] for k in kept}):
        mine = sorted(k for k in kept if k[0] == s)
        lines += [f"## {s} ({len(mine)} tasks)", "",
                  "| family | " + " | ".join(names) + " |",
                  "| --- |" + " ---: |" * len(names)]  # fmt: skip
        fams = sorted({loaded[names[0]][k]["family"] for k in mine})
        for f in [*fams, "all"]:
            ks = [k for k in mine if f == "all" or loaded[names[0]][k]["family"] == f]
            cells = [f"{sum(loaded[n][k]['task_score'] for k in ks) / len(ks):.3f}" for n in names]
            lines.append(f"| {f} | " + " | ".join(cells) + " |")
        lines.append("")
    notes = []
    for name, d in stages.items():
        partial = d / "PARTIAL.json"
        if partial.exists():
            p = json.loads(partial.read_text("utf-8"))
            notes.append(
                f"- {name}: eval stopped early, {p['tasks_done']} of {p['tasks_total']} tasks."
            )
        if left := _left_out(loaded[name], kept):
            notes.append(f"- {name}: not compared (not in every stage): {left}.")
    if notes:
        lines += ["## Notes", "", *notes, ""]
    return "\n".join(lines)
