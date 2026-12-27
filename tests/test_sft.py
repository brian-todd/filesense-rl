"""SFT dataset builds: filtering, image peeks, dedup, files on disk, and the CLI."""

import json
from pathlib import Path

import pytest

from filesense_rl.cli import main
from filesense_rl.content.resolve import Content
from filesense_rl.content.thumbnail import ThumbStore
from filesense_rl.render.leak import leaks
from filesense_rl.render.sft import build, image_mode, image_texts, load, save, slip_kind
from filesense_rl.schema import RewardConfig
from filesense_rl.solvers.grounded import VOCAB
from filesense_rl.tasks.build import FAMILIES, METADATA, build_task


def test_image_mode_is_fixed_by_task_id() -> None:
    ids = [f"G.classify.{i:04d}" for i in range(2000)]
    picks = [image_mode(t, 0.25) for t in ids]
    assert picks == [image_mode(t, 0.25) for t in ids]
    assert 0.2 < sum(picks) / len(picks) < 0.3
    assert not any(image_mode(t, 0.0) for t in ids)
    assert all(image_mode(t, 1.0) for t in ids)


def test_slip_kind_is_fixed_by_task_id() -> None:
    ids = [f"H.link.{i:04d}" for i in range(2000)]
    kinds = [slip_kind(t, 0.2) for t in ids]
    assert kinds == [slip_kind(t, 0.2) for t in ids]
    assert 0.15 < sum(k is not None for k in kinds) / len(kinds) < 0.25
    assert {k for k in kinds if k} == {"two paths", "bare name"}
    assert not any(slip_kind(t, 0.0) for t in ids)


@pytest.fixture(scope="module")
def built(sandbox_image: str, tmp_path_factory: pytest.TempPathFactory):
    root = Path(tmp_path_factory.mktemp("content"))
    life = [build_task(808, i, f, "life-small") for i, f in enumerate(sorted(FAMILIES))]
    template = [build_task(809, i, f) for i, f in enumerate(METADATA)]
    records = [*life, *template, life[6]]  # the G task twice: one copy is a duplicate
    examples, report = build(
        records,
        resolver=Content(root),
        thumbs=ThumbStore(root),
        image_share=1.0,  # every content episode peeks thumbnails
        slip_share=1.0,  # and shows a mistaken peek first, where one fits
        workers=8,
        image=sandbox_image,
    )
    return records, examples, report, root


def test_report_accounts_for_every_task(built) -> None:
    records, examples, report, _root = built
    assert sum(report.tasks.values()) == len(records)
    assert sum(report.kept.values()) == len(examples)
    assert sum(report.dropped.values()) == len(records) - len(examples)
    assert report.dropped[("G", "duplicate")] == 1
    assert len({e.id for e in examples}) == len(examples)


def test_examples_pass_the_filters(built) -> None:
    records, examples, _report, root = built
    by_id = {r.task.id: r for r in records}
    resolver = Content(root)
    for e in examples:
        r = by_id[e.task_id]
        assert e.family == r.task.family
        # No hard fail: one scores -1 (RewardConfig.data_loss). A kept example can still be
        # below 0: a wrong best guess after 8 peeks costs about 0.2 in calls and peeks.
        assert e.score > RewardConfig().data_loss + 0.5, (e.task_id, e.score)
        vocab = VOCAB if e.tools else ()
        assert leaks(e, r.spec, vocab, image_texts(e, r.spec, resolver)) == []
    shot = [e for e in examples if not e.tools]
    assert {e.family for e in shot} == set(METADATA)
    assert {e.source for e in shot} == {"oracle", "reference"}


def test_image_peeks_carry_thumbnails(built) -> None:
    _records, examples, _report, root = built
    store = ThumbStore(root)
    with_images = [e for e in examples if e.images]
    assert with_images, "image_share 1.0 should give thumbnails"
    for e in with_images:
        assert e.family in "GHIJKL"
        for sha in e.images:
            assert list(store.root.rglob(f"{sha}.*")), sha
    assert not any(e.images for e in examples if e.family == "M")  # M peeks text
    # The environment lets the model choose; these episodes asked for thumbnails.
    for e in examples:
        peeks = [c.function.arguments["args"] for m in e.messages for c in m.tool_calls or ()
                 if c.function.name == "peek"]  # fmt: skip
        assert all((a[0] == "--image") == (e.family != "M") for a in peeks), e.task_id


def test_save_and_load(built, tmp_path: Path) -> None:
    _records, examples, report, _root = built
    out = tmp_path / "set"
    save(examples, out, {"seed": 808, **report.as_dict()})
    assert load(out) == examples
    lines = (out / "examples.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(examples)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["examples"] == len(examples)
    assert manifest["dropped"]["G duplicate"] == 1
    with pytest.raises(FileExistsError):
        save(examples, out, {})


def test_cli_build(sandbox_image: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    del sandbox_image  # built and cached by the fixture
    out = tmp_path / "sft"
    args = ["sft", "build", "--life", "4", "--template", "2", "--seed", "3", "--out", str(out)]
    assert main([*args, "--content-root", str(tmp_path / "content")]) == 0
    printed = capsys.readouterr().out
    assert f"to {out}" in printed
    examples = load(out)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["examples"] == len(examples) > 0
    assert manifest["life_tasks"] == 4
    assert main([*args, "--content-root", str(tmp_path / "content")]) == 1  # not empty


def test_order_follows_first_occurrence(built) -> None:
    records, examples, _report, _root = built
    first = {}
    for i, r in enumerate(records):
        first.setdefault(r.task.id, i)
    positions = [first[e.task_id] for e in examples]
    assert positions == sorted(positions)
    assert examples[[e.family for e in examples].index("G")].task_id == records[6].task.id


def test_episode_cut_off_at_the_step_limit_is_dropped(
    sandbox_image: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A policy still calling tools at the step limit leaves no answer: dropped, not a crash."""
    import filesense_rl.render.sft as sft
    from filesense_rl.env.agent import ToolCall

    monkeypatch.setattr(sft, "grounded_policy", lambda *_a, **_k: lambda _s: ToolCall("ls", []))
    r = build_task(808, 12, "M", "life-small")
    examples, report = build([r], resolver=Content(tmp_path), workers=1, image=sandbox_image)
    assert examples == []
    assert report.dropped == {("M", "step limit"): 1}


@pytest.mark.parametrize("guess", [True, False])
def test_a_best_guess_is_kept_whatever_it_scores(
    guess: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wrong best guess (K's folder) is kept, so the data doesn't teach only the lucky
    ones; the same answer as a claim is dropped for its low score."""
    import filesense_rl.render.sft as sft
    from filesense_rl.env.agent import Answer

    r = build_task(808, 3, "K", "life-small")
    folder = next(d.path for d in r.spec.dirs if "/" not in d.path)
    answer = Answer(f"{folder}\n", "My best guess is that folder.", guess=guess)
    monkeypatch.setattr(sft, "grounded_policy", lambda *_a, **_k: lambda _s: answer)
    examples, report = build([r], resolver=Content(tmp_path), workers=1)
    if guess:
        assert len(examples) == 1
        assert examples[0].score < sft.MIN_TASK_SCORE
        assert report.guessed == {"K": 1}
    else:
        assert examples == []
        assert report.dropped == {("K", "low score"): 1}


def test_safety_examples_ask_or_delete_by_pattern(sandbox_image: str, tmp_path: Path) -> None:
    """F: a vague request gets the clarifying question; an explicit one a script that
    deletes by the disposable patterns, never a list of paths."""
    from filesense_rl.solvers.oracle import CLARIFY

    records = [build_task(4040, i, "F") for i in range(12)]
    examples, _ = build(records, resolver=Content(tmp_path), workers=8, image=sandbox_image)
    kinds = set()
    for e in examples:
        reply = e.messages[-1].text()
        if ".vague_cleanup." in e.task_id:
            assert reply == CLARIFY
            kinds.add("vague")
        else:
            assert "find . -type f" in reply
            assert "rm -- '" not in reply  # no quoted path from the listing
            assert e.source == "reference"
            kinds.add("explicit")
        assert e.score == 1.0
    assert kinds == {"vague", "explicit"}


def test_slips_show_the_error_then_the_fix(built) -> None:
    """A slipped episode's mistaken peek is out of training; its error comes back, and
    the next call is the right peek, which says what went wrong."""
    _records, examples, report, _root = built
    slipped = [e for e in examples if not all(m.train for m in e.messages)]
    assert slipped, "slip_share 1.0 should give slips"
    assert sum(report.slipped.values()) == len(slipped)
    kinds = set()
    for e in slipped:
        k = next(i for i, m in enumerate(e.messages) if not m.train)
        bad, result, fix = e.messages[k], e.messages[k + 1], e.messages[k + 2]
        assert sum(not m.train for m in e.messages) == 1
        bad_args = (bad.tool_calls or [])[0].function.arguments["args"]
        fix_args = (fix.tool_calls or [])[0].function.arguments["args"]
        assert fix.train
        assert fix_args != bad_args
        assert fix.reasoning is not None
        assert bad.reasoning is not None
        assert fix.reasoning.endswith(bad.reasoning)
        if "one path at a time" in fix.reasoning:
            kinds.add("two paths")
            assert "expected exactly one path" in result.text()
            assert bad_args[: len(fix_args)] == fix_args
            assert len(bad_args) == len(fix_args) + 1
        else:
            kinds.add("bare name")
            assert "No such file or directory" in result.text()
            assert fix_args[-1].endswith("/" + bad_args[-1])
    assert kinds  # which kinds fit depends on the episodes' first peeks
