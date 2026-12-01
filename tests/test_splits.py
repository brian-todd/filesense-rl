"""Train / held-out splits by naming style."""

import json
from pathlib import Path

from filesense_rl.cli import main
from filesense_rl.emit import template
from filesense_rl.tasks.build import build_task, generate
from filesense_rl.tasks.splits import HELD_OUT_NAMING, SPLITS
from filesense_rl.tasks.store import load_task_set
from filesense_rl.world.persona import NAMING_STYLES


def test_splits_partition_the_styles() -> None:
    assert template.NAMING_STYLES == NAMING_STYLES  # both generators draw from one list
    assert set(SPLITS["train"]) | set(SPLITS["held-out"]) == set(NAMING_STYLES)
    assert not set(SPLITS["train"]) & set(SPLITS["held-out"])
    assert SPLITS["held-out"] == HELD_OUT_NAMING == ("kebab",)


def test_generate_keeps_to_the_split() -> None:
    for trees in ("template", "life-small"):
        train = list(generate(7, 26, trees=trees, styles=SPLITS["train"]))
        held = list(generate(7, 26, trees=trees, styles=SPLITS["held-out"]))
        assert all(r.spec.persona.naming_style != "kebab" for r in train)
        assert all(r.spec.persona.naming_style == "kebab" for r in held)
        again = list(generate(7, 26, trees=trees, styles=SPLITS["train"]))
        assert [r.task.id for r in again] == [r.task.id for r in train]


def test_no_split_is_unchanged() -> None:
    for i, fam in enumerate("ACGM"):
        a = build_task(11, i, fam, "life-small")
        b = build_task(11, i, fam, "life-small", styles=SPLITS["all"])
        assert a.task.id == b.task.id


def test_cli_tasks_gen_split(tmp_path: Path) -> None:
    out = tmp_path / "eval"
    args = ["tasks", "gen", "--n", "13", "--trees", "life-small", "--split", "held-out"]
    assert main([*args, "--seed", "9000", "--out", str(out)]) == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["split"] == "held-out"
    assert manifest["naming_styles"] == ["kebab"]
    assert all(r.spec.persona.naming_style == "kebab" for r in load_task_set(out))


def test_only_allowed_style_trees_count_as_attempts() -> None:
    # Held-out E task 43 of seed 9002 fits on its 5th kebab tree, the 54th tree drawn: when
    # skipped styles counted as attempts, it failed after 50.
    r = build_task(9002, 43, "E", "life-small", SPLITS["held-out"])
    assert r.spec.persona.naming_style == "kebab"
    assert r.task.family == "E"
