"""The leak checker catches planted leaks and passes clean trajectories."""

from collections.abc import Iterator

import pytest

from filesense_rl.env.agent import Answer, ToolCall
from filesense_rl.render.chat import episode_example, one_shot_example
from filesense_rl.render.leak import hidden_facts, leaks
from filesense_rl.render.prompt import episode_messages, one_shot_messages
from filesense_rl.schema import StepResult
from filesense_rl.solvers.grounded import VOCAB
from filesense_rl.tasks.build import TaskRecord, build_task
from filesense_rl.tasks.evidence import contains


def records(family: str) -> Iterator[TaskRecord]:
    for i in range(200):
        yield build_task(4242, i, family, "life-small")


def prompt_text(r: TaskRecord) -> str:
    return "\n".join(m["content"] for m in episode_messages(r.task, r.spec))


def unseen_fact(r: TaskRecord) -> str | None:
    """An event attribute value that appears nowhere in the prompt."""
    text = prompt_text(r)
    for ev in r.spec.events:
        for v in ev.attrs.values():
            if len(v) >= 4 and "|" not in v and not contains(text, v):
                return v
    return None


@pytest.fixture(scope="module")
def case() -> tuple[TaskRecord, str]:
    """An M task whose tree has an event no visible name mentions."""
    for r in records("M"):
        if (fact := unseen_fact(r)) is not None:
            return r, fact
    raise AssertionError("no tree with an unseen event fact")


def peek_step(path: str, stdout: str) -> StepResult:
    return StepResult(
        index=0, tool="peek", argv=[path], stdout=stdout, stderr="", exit_code=0, peeked=True
    )


def example(r: TaskRecord, actions, steps):
    return episode_example(
        task_id=r.task.id,
        family=r.task.family,
        prompt=episode_messages(r.task, r.spec),
        actions=actions,
        steps=steps,
        score=1.0,
    )


def kinds(found) -> set[str]:
    return {leak.kind for leak in found}


def test_clean_trajectory_passes(case: tuple[TaskRecord, str]) -> None:
    r, _fact = case
    f = r.spec.files[-1].path
    ex = example(r, [ToolCall("peek", [f], "I'll peek at it."), Answer("done")], [peek_step(f, "")])
    assert leaks(ex, r.spec, VOCAB) == []


def test_unseen_event_name_is_caught(case: tuple[TaskRecord, str]) -> None:
    """PLAN.md's example: an event name that appears nowhere in the metadata."""
    r, fact = case
    ex = example(r, [Answer("done", f"These files are from {fact}.")], [])
    found = leaks(ex, r.spec, VOCAB)
    assert any(x.kind == "hidden" and x.detail == fact for x in found), found
    # The same name in a folder it makes leaks too, though no rationale says it.
    call = ToolCall("mkdir", ["-p", "--", f"Trips/{fact}"])
    step = StepResult(index=0, tool="mkdir", argv=call.args, stdout="", stderr="", exit_code=0)
    found = leaks(example(r, [call, Answer("done")], [step]), r.spec, VOCAB)
    assert "hidden" in kinds(found)


def test_fact_counts_once_a_peek_shows_it(case: tuple[TaskRecord, str]) -> None:
    r, fact = case
    f = r.spec.files[-1].path
    said_late = [ToolCall("peek", [f], "Peek."), Answer("done", f"It's from {fact}.")]
    assert leaks(example(r, said_late, [peek_step(f, f"Trip to {fact}\n")]), r.spec, VOCAB) == []
    said_early = [ToolCall("peek", [f], f"Is it from {fact}?"), Answer("done")]
    found = leaks(example(r, said_early, [peek_step(f, f"Trip to {fact}\n")]), r.spec, VOCAB)
    assert "hidden" in kinds(found)  # said before the peek showed it


def test_image_peek_shows_its_text(case: tuple[TaskRecord, str]) -> None:
    r, fact = case
    f = r.spec.files[-1].path
    step = peek_step(f, "").model_copy(update={"image": "ab" * 32})
    ex = example(r, [ToolCall("peek", [f], "Peek."), Answer("done", f"From {fact}.")], [step])
    assert leaks(ex, r.spec, VOCAB) != []
    assert leaks(ex, r.spec, VOCAB, shown={3: f"Trip to {fact}"}) == []


def test_label_description_is_caught(case: tuple[TaskRecord, str]) -> None:
    r, _fact = case
    f = next(f for f in r.spec.files if f.hidden.event_id is not None)
    assert f.hidden.description in hidden_facts(r.spec)
    ex = example(r, [Answer("done", f"It's the {f.hidden.description}.")], [])
    assert "hidden" in kinds(leaks(ex, r.spec, VOCAB))


@pytest.mark.parametrize(
    "why",
    [
        "Its doc_type says invoice.",
        "The answer key puts it here.",
        "By the ground truth, it's final.",
        "The hidden labels group these.",
    ],
)
def test_internal_words_are_caught(case: tuple[TaskRecord, str], why: str) -> None:
    r, _fact = case
    assert "internal" in kinds(leaks(example(r, [Answer("done", why)], []), r.spec, VOCAB))


def test_event_id_is_caught(case: tuple[TaskRecord, str]) -> None:
    r, _fact = case
    ev = r.spec.events[0].id
    assert "hidden" in kinds(leaks(example(r, [Answer("done", f"Group {ev}.")], []), r.spec))


def test_words_nothing_showed_are_caught(case: tuple[TaskRecord, str]) -> None:
    r, _fact = case
    ex = example(r, [Answer("done", "These are zanzibarian quokka files.")], [])
    found = leaks(ex, r.spec, VOCAB)
    assert {x.detail for x in found if x.kind == "unseen"} >= {"zanzibarian", "quokka"}


def test_vocab_words_pass(case: tuple[TaskRecord, str]) -> None:
    r, _fact = case
    why = "Everything that belongs together now shares a folder, and the rest stays put."
    assert leaks(example(r, [Answer("done", why)], []), r.spec, VOCAB) == []
    assert "unseen" in kinds(leaks(example(r, [Answer("done", why)], []), r.spec))


def test_one_shot_checks_hidden_facts_only(case: tuple[TaskRecord, str]) -> None:
    r, fact = case
    prompt = one_shot_messages(r.task, r.spec)
    clean = one_shot_example(
        task_id="A.x", family="A", prompt=prompt, reply="```bash\nmkdir -p zz\n```\n", score=1
    )
    assert leaks(clean, r.spec) == []  # bash words aren't claims
    leaky = one_shot_example(
        task_id="A.x",
        family="A",
        prompt=prompt,
        reply=f"```bash\nmkdir -p '{fact}'\n```\n",
        score=1,
    )
    assert "hidden" in kinds(leaks(leaky, r.spec))


def test_fact_in_template_words_is_not_a_leak(case: tuple[TaskRecord, str]) -> None:
    """An event whose purpose is just "event" doesn't make the template's "an event" leak."""
    r, _fact = case
    ev = r.spec.events[0]
    spec = r.spec.model_copy(
        update={"events": [ev.model_copy(update={"attrs": {**ev.attrs, "purpose": "event"}})]}
    )
    why = "It has no clear tie to an event in its name or date; I'll peek at it."
    assert leaks(example(r, [Answer("done", why)], []), spec, VOCAB) == []
    assert "hidden" in kinds(leaks(example(r, [Answer("done", why)], []), spec))
