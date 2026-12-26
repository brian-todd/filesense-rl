"""train.results: stages compared only on the tasks every stage finished."""

import json
from pathlib import Path

from train.results import common, evals, summary


def write(d: Path, scores: dict[str, float], partial: tuple[int, int] | None = None) -> None:
    """An eval dir: task id -> score (the id's first letter is the family)."""
    d.mkdir(parents=True)
    rows = [{"set": "eval-x", "task_id": t, "family": t[0], "task_score": v}
            for t, v in scores.items()]  # fmt: skip
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if partial:
        done, total = partial
        (d / "PARTIAL.json").write_text(json.dumps({"tasks_done": done, "tasks_total": total}))


def test_compares_only_tasks_every_stage_finished(tmp_path: Path) -> None:
    write(tmp_path / "eval-sft", {"A.1": 0.0, "A.2": 1.0, "M.1": 0.5, "K.1": 1.0}, partial=(4, 5))
    write(tmp_path / "eval-grpo", {"A.1": 1.0, "A.2": 1.0, "K.2": 0.0})
    stages = evals(tmp_path)
    assert list(stages) == ["sft", "grpo"]
    assert common(stages) == {("eval-x", "A.1"), ("eval-x", "A.2")}
    text = summary(stages)
    assert "Compared on the 2 tasks every stage finished." in text
    assert "## eval-x (2 tasks)" in text
    assert "| A | 0.500 | 1.000 |" in text
    assert "| all | 0.500 | 1.000 |" in text
    assert "| M |" not in text  # in one stage only: not compared
    assert "| K |" not in text
    assert "- sft: eval stopped early, 4 of 5 tasks." in text
    assert "- sft: not compared (not in every stage): eval-x: K 1, M 1." in text
    assert "- grpo: not compared (not in every stage): eval-x: K 1." in text


def test_no_notes_when_stages_match(tmp_path: Path) -> None:
    for stage in ("eval-base", "eval-sft"):
        write(tmp_path / stage, {"A.1": 1.0})
    (tmp_path / "eval-grpo").mkdir()  # no results.jsonl: not a finished eval
    stages = evals(tmp_path)
    assert list(stages) == ["base", "sft"]
    assert "## Notes" not in summary(stages)
