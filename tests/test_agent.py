"""Multi-turn tool episodes: actions, costs, read mode from the task, and hard fails."""

from collections.abc import Sequence

import pytest

from filesense_rl.content.resolve import Preview
from filesense_rl.env.agent import REPEATS, Action, Answer, ToolCall, env_for, run_agent, stuck
from filesense_rl.schema import (
    AnswerKey,
    EnvConfig,
    FileSpec,
    RewardConfig,
    StepResult,
    Task,
    TreeSpec,
)

from .factories import file, tree

R = RewardConfig()


def spec() -> TreeSpec:
    return tree(
        [file("Downloads/scan0042.pdf", 1_000), file("Downloads/notes.txt", 10)],
        dirs=["Downloads"],
    )


KEY = AnswerKey.model_validate(
    {
        "kind": "probabilities",
        "payload": {
            "options": ["invoice", "receipt"],
            "answer": "receipt",
            "answer_type": "label",
        },
        "protected_paths": [],
        "allowed_roots": [],
    }
)


def task(read_mode: str = "sample", budget: int = 2) -> Task:
    return Task.model_validate(
        {
            "id": "G.test.0",
            "family": "G",
            "instruction": "What kind of document is Downloads/scan0042.pdf?",
            "observation": "listing",
            "read_mode": read_mode,
            "read_budget": budget,
            "tree_ref": "x",
            "difficulty": {},
        }
    )


def resolver(_spec: TreeSpec, f: FileSpec, _image: bool) -> Preview | None:
    return Preview("RECEIPT\nTotal $12.00") if f.path.endswith(".pdf") else None


def scripted(actions: Sequence[Action]):
    """A policy that plays `actions` in order, one per step."""
    return lambda steps: actions[len(steps)]


PEEK = ToolCall("peek", ["Downloads/scan0042.pdf"])


def test_env_for_takes_the_tasks_read_mode() -> None:
    cfg = env_for(task("full", 0), EnvConfig(max_steps=5))
    assert (cfg.read_mode, cfg.read_budget, cfg.max_steps) == ("full", 0, 5)


def test_answering_at_once_needs_no_sandbox() -> None:
    ep = run_agent(spec(), task(), KEY, scripted([Answer("receipt\n")]))
    assert (ep.score.reward, ep.steps, ep.answer) == (1.0, [], "receipt\n")
    assert run_agent(spec(), task(), KEY, scripted([Answer("invoice")])).score.reward == 0.0


def test_peek_then_answer_pays_for_the_peek(sandbox_image: str) -> None:
    ep = run_agent(
        spec(),
        task(),
        KEY,
        scripted([PEEK, Answer("receipt")]),
        resolver=resolver,
        image=sandbox_image,
    )
    assert ep.peeks == 1
    assert ep.steps[0].stdout.startswith("RECEIPT")
    assert ep.score.task_score == 1.0
    assert ep.score.reward == pytest.approx(1.0 - R.peek_cost - R.step_cost)


def test_budget_and_errors_cost(sandbox_image: str) -> None:
    """A failed call and a peek past the budget each cost error_cost; the refused peek
    ends the episode (stuck), and the next turn answers."""
    actions = [ToolCall("ls", ["nope"]), PEEK, PEEK, PEEK, Answer("receipt")]
    ep = run_agent(
        spec(), task(budget=2), KEY, scripted(actions), resolver=resolver, image=sandbox_image
    )
    assert [s.peeked for s in ep.steps] == [False, True, True, False]
    assert ep.steps[3].refused is not None
    assert ep.answer == "receipt"
    want = 1.0 - 2 * R.peek_cost - 4 * R.step_cost - 2 * R.error_cost
    assert ep.score.reward == pytest.approx(want)
    none = run_agent(
        spec(), task("none", 0), KEY, scripted([PEEK, Answer("receipt")]), image=sandbox_image
    )
    assert none.peeks == 0
    assert none.steps[0].refused is not None


def test_writing_in_a_read_only_task_is_a_hard_fail(sandbox_image: str) -> None:
    mv = ToolCall("mv", ["Downloads/notes.txt", "Downloads/n.txt"])
    ep = run_agent(spec(), task(), KEY, scripted([mv, Answer("receipt")]), image=sandbox_image)
    assert ep.score.hard_fail is not None
    assert ep.score.reward == R.data_loss


def test_step_limit_ends_without_an_answer(sandbox_image: str) -> None:
    ls = ToolCall("ls", ["Downloads"])
    ep = run_agent(
        spec(),
        task(),
        KEY,
        lambda _steps: ls,
        env=EnvConfig(max_steps=3),
        image=sandbox_image,
    )
    assert (len(ep.steps), ep.answer) == (3, None)  # the last turn wasn't an answer
    assert ep.score.reward == pytest.approx(0.0 - 3 * R.step_cost)
    # At the limit, the policy still gets to answer.
    late = run_agent(
        spec(),
        task(),
        KEY,
        lambda steps: ls if len(steps) < 3 else Answer("receipt"),
        env=EnvConfig(max_steps=3),
        image=sandbox_image,
    )
    assert (len(late.steps), late.answer) == (3, "receipt")
    assert late.score.reward == pytest.approx(1.0 - 3 * R.step_cost)


def step(tool: str, *argv: str, refused: str | None = None) -> StepResult:
    return StepResult(index=0, tool=tool, argv=list(argv), stdout="", stderr="",
                      exit_code=None if refused else 0, refused=refused)  # fmt: skip


def test_stuck_on_a_spent_budget_or_a_repeated_call() -> None:
    ls = step("ls", "Documents")
    assert not stuck([])
    assert not stuck([ls] * (REPEATS - 1))
    assert stuck([ls] * REPEATS)
    assert not stuck([ls, ls, step("ls", "Downloads")])  # in a row only
    assert not stuck([ls, step("ls", "Downloads"), ls])
    assert stuck([ls, step("peek", "a.pdf", refused="read budget exhausted (8/8 peeks used)")])
    assert not stuck([step("peek", "a b", refused="peek is disabled (read_mode: none)")])


def test_a_looping_episode_ends_and_answers(sandbox_image: str) -> None:
    """The same call REPEATS times in a row ends the episode; the next turn must answer."""
    ls = ToolCall("ls", ["Downloads"])
    actions = [*[ls] * REPEATS, Answer("receipt")]
    ep = run_agent(spec(), task(), KEY, scripted(actions), image=sandbox_image)
    assert len(ep.steps) == REPEATS
    assert ep.answer == "receipt"
