"""GRPO's periodic checkpoints, that restarting an unfinished stage never deletes them, and
that stale eval sets are refused. Skipped where the train group isn't installed (CI)."""

from pathlib import Path

import pytest

pytest.importorskip("torch")
trl = pytest.importorskip("trl")

from train.grpo import parse_args, save_args  # noqa: E402
from train.small import clear_stage  # noqa: E402


def test_grpo_saves_every_25_steps_by_default(tmp_path: Path) -> None:
    every = parse_args([]).save_every
    assert every == 25
    cfg = trl.GRPOConfig(output_dir=str(tmp_path), report_to="none", **save_args(every))
    assert cfg.save_strategy == "steps"
    assert (cfg.save_steps, cfg.save_total_limit) == (25, 2)


def test_save_every_0_saves_only_at_the_end(tmp_path: Path) -> None:
    cfg = trl.GRPOConfig(output_dir=str(tmp_path), report_to="none", **save_args(0))
    assert cfg.save_strategy == "no"


def test_restarting_a_stage_keeps_its_checkpoints(tmp_path: Path) -> None:
    d = tmp_path / "grpo"
    (d / "checkpoint-50").mkdir(parents=True)
    with pytest.raises(SystemExit, match="checkpoint-50"):
        clear_stage(d)
    assert (d / "checkpoint-50").is_dir()


def test_restarting_a_stage_without_checkpoints_starts_it_over(tmp_path: Path) -> None:
    d = tmp_path / "eval-sft"
    d.mkdir()
    (d / "results.jsonl").write_text("{}\n")
    clear_stage(d)
    assert not d.exists()
    clear_stage(d)  # nothing there: fine


def test_eval_sets_made_by_an_older_generator_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task IDs and trees change with the generator: a stale set would score other tasks."""
    import json

    import train.small as small

    monkeypatch.setattr(small, "TASKS", tmp_path)
    for name, args in small.EVAL_SETS.items():
        version = small.LIFE_VERSION if "--trees" in args else small.TEMPLATE_VERSION
        (tmp_path / name).mkdir()
        (tmp_path / name / "manifest.json").write_text(json.dumps({"generator_version": version}))
    assert small.eval_sets() == [tmp_path / n for n in small.EVAL_SETS]
    stale = tmp_path / "eval-id-template-36" / "manifest.json"
    stale.write_text(json.dumps({"generator_version": "template-4"}))
    with pytest.raises(SystemExit, match="made by template-4"):
        small.eval_sets()
