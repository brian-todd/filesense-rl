"""Eval transcripts: each tool call with its reasoning, and the episode's last turn."""

from types import SimpleNamespace
from typing import Any, cast

import pytest

pytest.importorskip("torch")

from filesense_rl.env.agent import Answer, ToolCall
from filesense_rl.schema import StepResult

report = pytest.importorskip("eval.report")


def step(k: int, tool: str, argv: list[str]) -> StepResult:
    return StepResult(index=k, tool=tool, argv=argv, stdout="x" * 5000, stderr="",
                      exit_code=0, peeked=tool == "peek")  # fmt: skip


def test_transcript_keeps_reasoning_and_the_answer() -> None:
    steps = [step(0, "ls", ["Documents"]), step(1, "peek", ["--image", "a.pdf"])]
    actions: list[ToolCall | Answer] = [
        ToolCall("ls", ["Documents"], "Look around."),
        ToolCall("peek", ["--image", "a.pdf"], "Check the scan."),
        Answer("a.pdf\n", "It's the invoice."),
    ]
    e = cast(Any, SimpleNamespace(steps=steps, answer="a.pdf\n"))
    t = report._transcript(e, actions)
    assert [s["why"] for s in t["steps"]] == ["Look around.", "Check the scan."]
    assert [s["argv"] for s in t["steps"]] == [["Documents"], ["--image", "a.pdf"]]
    assert len(t["steps"][0]["stdout"]) == report.TRANSCRIPT_CHARS
    assert t["answer"] == "a.pdf\n"
    assert t["last_why"] == "It's the invoice."
    assert not t["last_was_call"]


def test_transcript_of_an_episode_that_ran_out_of_steps() -> None:
    """Past the step limit the policy gets one more turn; a tool call there is no answer."""
    steps = [step(0, "ls", ["."])]
    actions: list[ToolCall | Answer] = [ToolCall("ls", ["."], "Look."),
                                        ToolCall("ls", ["."], "Again.")]  # fmt: skip
    e = cast(Any, SimpleNamespace(steps=steps, answer=None))
    t = report._transcript(e, actions)
    assert [s["why"] for s in t["steps"]] == ["Look."]
    assert t["answer"] is None
    assert t["last_why"] == "Again."
    assert t["last_was_call"]
