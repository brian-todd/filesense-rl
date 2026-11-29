"""Chat rendering: tool definitions, tool results, and episodes as SFT messages.

The rendered episode is pinned by tests/golden/chat_episode.json (regenerate after an
intentional change with `pytest tests/test_chat.py --update-goldens`).
"""

import json
from pathlib import Path

import pytest

from filesense_rl.env.agent import Answer, ToolCall
from filesense_rl.render.chat import (
    NO_OUTPUT,
    episode_example,
    one_shot_example,
    result_text,
    tools_for,
)
from filesense_rl.schema import StepResult

GOLDEN = Path(__file__).parent / "golden" / "chat_episode.json"
PROMPT = [
    {"role": "system", "content": "You organize files."},
    {"role": "user", "content": "Tidy up."},
]


def step(i: int, tool: str, argv: list[str], **kw) -> StepResult:
    return StepResult.model_validate(
        {"index": i, "tool": tool, "argv": argv, "stdout": "", "stderr": "", "exit_code": 0, **kw}
    )


def test_tools_per_family() -> None:
    names = lambda fam: [t["function"]["name"] for t in tools_for(fam)]  # noqa: E731
    assert names("G") == ["ls", "find", "stat", "du", "peek"]
    assert names("M") == ["ls", "find", "stat", "du", "mkdir", "mv", "peek"]
    args = tools_for("M")[0]["function"]["parameters"]
    assert args["required"] == ["args"]
    assert args["properties"]["args"]["items"] == {"type": "string"}


def test_result_text() -> None:
    assert result_text(step(0, "mv", ["a", "b"])) == NO_OUTPUT
    assert result_text(step(0, "ls", [], stdout="a\nb\n")) == "a\nb\n"
    missing = step(0, "ls", ["x"], stderr="ls: cannot access 'x'\n", exit_code=2)
    assert result_text(missing) == "ls: cannot access 'x'\n[exit 2]\n"
    refused = step(0, "peek", ["a"], stderr="read budget exhausted\n", exit_code=None, refused="r")
    assert result_text(refused) == "read budget exhausted\n[refused]\n"
    slow = step(0, "find", ["."], exit_code=None, timed_out=True)
    assert result_text(slow) == "[timed out]\n"


def golden_episode():
    actions = [
        ToolCall("peek", ["Downloads/scan0042.pdf"], "I'll peek at it."),
        ToolCall("mkdir", ["-p", "--", "Taxes/2023 taxes"]),
        ToolCall("mv", ["-n", "-t", "Taxes/2023 taxes", "--", "Downloads/scan0042.pdf"], "Move."),
        Answer("done", "All set."),
    ]
    steps = [
        step(0, "peek", ["Downloads/scan0042.pdf"], stdout="Form W-2 2023\n", peeked=True),
        step(1, "mkdir", ["-p", "--", "Taxes/2023 taxes"]),
        step(2, "mv", ["-n", "-t", "Taxes/2023 taxes", "--", "Downloads/scan0042.pdf"]),
    ]
    return actions, steps


def test_episode_golden(request: pytest.FixtureRequest) -> None:
    actions, steps = golden_episode()
    ex = episode_example(
        task_id="M.reorganize.x", family="M", prompt=PROMPT, actions=actions, steps=steps, score=0.9
    )
    got = json.dumps(ex.model_dump(mode="json"), indent=1, sort_keys=True, ensure_ascii=False)
    if request.config.getoption("--update-goldens"):
        GOLDEN.write_text(got + "\n", encoding="utf-8")
        pytest.skip(f"rewrote {GOLDEN.name}")
    assert got + "\n" == GOLDEN.read_text(encoding="utf-8")


def test_episode_shape_and_images() -> None:
    actions, steps = golden_episode()
    steps[0] = steps[0].model_copy(update={"stdout": "", "image": "ab" * 32})
    ex = episode_example(
        task_id="M.x", family="M", prompt=PROMPT, actions=actions, steps=steps, score=0.9
    )
    assert [m.role for m in ex.messages] == [
        "system",
        "user",
        *["assistant", "tool"] * 3,
        "assistant",
    ]
    assert ex.messages[2].reasoning == "I'll peek at it."
    assert ex.messages[4].reasoning is None  # no rationale given
    assert [p.type for p in ex.messages[3].content] == ["text", "image"]
    assert ex.messages[3].text() == NO_OUTPUT
    assert ex.images == ["ab" * 32]
    assert ex.messages[-1].text() == "done"


def test_actions_must_match_steps() -> None:
    actions, steps = golden_episode()
    with pytest.raises(ValueError, match="one action per step"):
        episode_example(
            task_id="x", family="M", prompt=PROMPT, actions=actions[:-1], steps=steps, score=0
        )
    wrong = [ToolCall("ls", []), *actions[1:]]
    with pytest.raises(ValueError, match="doesn't match step 0"):
        episode_example(task_id="x", family="M", prompt=PROMPT, actions=wrong, steps=steps, score=0)


def test_one_shot() -> None:
    ex = one_shot_example(
        task_id="C.x", family="C", prompt=PROMPT, reply="```bash\nls\n```\n", score=1.0
    )
    assert [m.role for m in ex.messages] == ["system", "user", "assistant"]
    assert ex.tools == []
    assert ex.messages[-1].text() == "```bash\nls\n```\n"
