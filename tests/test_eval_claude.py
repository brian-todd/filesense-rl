"""The Claude eval's policy, against a stand-in client (no network): what each request
sends, how a response becomes an action, and what it costs. Skipped where the train group
isn't installed (CI): eval/report.py needs torch."""

from collections import Counter
from types import SimpleNamespace as NS
from typing import Any

import pytest

pytest.importorskip("torch")

from filesense_rl.env.agent import Answer, ToolCall
from filesense_rl.render.chat import OUT_OF_CALLS, tools_for
from filesense_rl.schema import StepResult

claude = pytest.importorskip("eval.claude")

PROMPT = [{"role": "system", "content": "You help."}, {"role": "user", "content": "Which?"}]


def usage(out: int = 10) -> NS:
    return NS(input_tokens=100, output_tokens=out, cache_creation_input_tokens=50,
              cache_read_input_tokens=0)  # fmt: skip


def thought(text: str) -> NS:
    return NS(type="thinking", thinking=text)


def call(tool: str, args: Any, use_id: str = "toolu_1") -> NS:
    return NS(content=[thought("Look first."), NS(type="tool_use", id=use_id, name=tool,
                                                  input={"args": args})],
              stop_reason="tool_use", usage=usage())  # fmt: skip


def answer(text: str, stop: str = "end_turn") -> NS:
    return NS(content=[thought("Got it."), NS(type="text", text=text)], stop_reason=stop,
              usage=usage(20))  # fmt: skip


class Client:
    """Plays back `responses` and keeps each request."""

    def __init__(self, *responses: NS) -> None:
        self.responses, self.requests = list(responses), []
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **kw: Any) -> NS:
        self.requests.append(kw)
        return self.responses.pop(0)


def step(k: int, tool: str, argv: list[str], stdout: str = "", **kw: Any) -> StepResult:
    return StepResult(index=k, tool=tool, argv=argv, stdout=stdout, stderr="", exit_code=0,
                      **kw)  # fmt: skip


def test_one_shot_sends_the_prompt_and_returns_the_text() -> None:
    client = Client(answer("```bash\nls\n```"))
    gen = claude.Claude(client)
    assert gen.one_shot(PROMPT) == "```bash\nls\n```\n"
    req = client.requests[0]
    assert req["model"] == "claude-sonnet-5-6"
    assert req["system"] == "You help."
    assert req["messages"] == [{"role": "user", "content": "Which?"}]
    assert req["output_config"] == {"effort": "medium"}
    assert req["thinking"]["type"] == "adaptive"
    assert req["fallbacks"] == "default"
    assert claude.FALLBACK_BETA in req["betas"]
    assert "tools" not in req
    assert gen.counts() == (1, 20, 0)


def test_an_episode_sends_each_turn_back_with_its_result() -> None:
    first = call("ls", ["Downloads"])
    client = Client(first, answer("Downloads/a.pdf"))
    act = claude.Claude(client).policy(PROMPT, tools_for("K"), max_steps=40)
    assert act([]) == ToolCall("ls", ["Downloads"], "Look first.")
    steps = [step(0, "ls", ["Downloads"], "a.pdf\n")]
    assert act(steps) == Answer("Downloads/a.pdf\n", "Got it.")
    req = client.requests[1]
    assert {t["name"] for t in req["tools"]} == {t["function"]["name"] for t in tools_for("K")}
    assert req["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert req["messages"][1] == {"role": "assistant", "content": first.content}  # unchanged
    assert req["messages"][2] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "a.pdf\n"}]}  # fmt: skip


def test_the_last_call_says_answer_now_as_for_our_model() -> None:
    client = Client(call("ls", ["."]), answer("x"))
    act = claude.Claude(client).policy(PROMPT, tools_for("G"), max_steps=1)
    act([])
    act([step(0, "ls", ["."], "a\n")])
    result = client.requests[1]["messages"][2]["content"][0]["content"]
    assert result == "a\n" + OUT_OF_CALLS


def test_refusals_and_bad_calls_are_answers() -> None:
    refused = NS(content=[], stop_reason="refusal", usage=usage(0))
    bad = call("ls", "Downloads")  # args not a list
    gen = claude.Claude(Client(refused, bad))
    act = gen.policy(PROMPT, tools_for("G"))
    assert act([]) == Answer("", None)
    assert gen.refusals == 1
    assert isinstance(act([]), Answer)


def test_cost_at_list_prices() -> None:
    used = Counter(input_tokens=1_000_000, output_tokens=100_000,
                   cache_creation_input_tokens=0, cache_read_input_tokens=1_000_000)  # fmt: skip
    assert claude.cost(used, "claude-sonnet-5-6") == pytest.approx(2.0 + 1.0 + 0.1)
    assert claude.cost(used, "some-other-model") is None


def test_threads_share_a_queue() -> None:
    q = claude.SharedQueue()
    assert [q.take() for _ in range(3)] == [0, 1, 2]
