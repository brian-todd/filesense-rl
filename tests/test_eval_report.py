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


def test_cost_of_a_task_and_the_reports_line() -> None:
    gen = cast(Any, SimpleNamespace(counts=lambda: (12, 9000, 3)))
    cost = report._cost(gen, (2, 1000, 1), 0.0)
    assert (cost["replies"], cost["new_tokens"], cost["capped"]) == (10, 8000, 2)
    rows = [{"set": "s", "task_id": "t1", "family": "G", "task_score": 1.0, "reward": 1.0,
             "hard_fail": False, "peeks": 1, "steps": 3, "seconds": 120.0, "replies": 4,
             "new_tokens": 400, "capped": 0},
            {"set": "s", "task_id": "t2", "family": "G", "task_score": 0.0, "reward": 0.0,
             "hard_fail": False, "peeks": 0, "steps": 40, "seconds": 1800.0, "replies": 41,
             "new_tokens": 41000, "capped": 41}]  # fmt: skip
    text = report.report(rows, "x")
    assert "Time: 32 GPU-minutes; slowest: t2 (G, 30.0 min, 41 replies)" in text
    assert "Replies cut off at the token limit: 41 of 45." in text
    assert report._cost_lines([]) == []
    old = {k: v for k, v in rows[0].items() if k not in ("seconds", "replies", "capped")}
    assert "Time:" not in report.report([old], "x")  # rows from before costs were kept
