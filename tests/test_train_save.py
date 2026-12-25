"""GRPO's periodic checkpoints, and that restarting an unfinished stage never deletes them.
Skipped where the train group isn't installed (CI)."""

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
