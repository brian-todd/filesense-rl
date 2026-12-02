"""Training chat code (pure Python): messages per template, spans, and parsing replies."""

import json
from typing import Any

import pytest

from filesense_rl.env.agent import Answer, ToolCall
from filesense_rl.render.chat import OUT_OF_CALLS, episode_example
from filesense_rl.schema import StepResult
from train.chat import (
    THINK_CLOSE,
    THINK_OPEN,
    assistant_spans,
    history,
    model_messages,
    open_thought,
    parse_reply,
    reasoning_field,
)

PROMPT = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "TASK"}]


def episode():
    actions: list[Any] = [
        ToolCall("peek", ["Downloads/scan 1.pdf"], "The name doesn't say; I'll peek."),
        Answer("invoice 1\n", "Its content reads like an invoice."),
    ]
    steps = [
        StepResult(
            index=0,
            tool="peek",
            argv=["Downloads/scan 1.pdf"],
            stdout="INVOICE\n",
            stderr="",
            exit_code=0,
            peeked=True,
        )
    ]
    ex = episode_example(
        task_id="G.x", family="G", prompt=PROMPT, actions=actions, steps=steps, score=1.0
    )
    return ex, actions, steps


def test_reasoning_goes_where_the_template_puts_it() -> None:
    ex, _a, _s = episode()
    gemma, _ = model_messages(ex, thinking=True, field="reasoning")
    assert gemma[2]["reasoning"] == "The name doesn't say; I'll peek."
    assert gemma[2]["content"] == ""
    qwen, tools = model_messages(ex, thinking=True, field=None)
    assert "reasoning" not in qwen[2]
    assert qwen[2]["content"] == f"{THINK_OPEN}The name doesn't say; I'll peek.{THINK_CLOSE}"
    assert qwen[2]["tool_calls"][0]["function"] == {
        "name": "peek",
        "arguments": {"args": ["Downloads/scan 1.pdf"]},
    }
    assert qwen[3] == {"role": "tool", "content": "INVOICE\n"}
    assert qwen[4]["content"].endswith("invoice 1\n")
    assert tools is not None
    assert [t["function"]["name"] for t in tools][-1] == "peek"
    plain, _ = model_messages(ex, thinking=False, field=None)
    assert all("reasoning" not in m and "<think>" not in m["content"] for m in plain)
    assert reasoning_field("{{ message.get('reasoning') }}") == "reasoning"
    assert reasoning_field("{{ m.get('reasoning') or m.get('reasoning_content') }}") == (
        "reasoning_content"
    )
    assert reasoning_field("{{ message.content }}") is None
    qwen35, _ = model_messages(ex, thinking=True, field="reasoning_content")
    assert qwen35[2]["reasoning_content"] == "The name doesn't say; I'll peek."


def test_history_matches_training_messages() -> None:
    """At eval, an episode so far is rendered exactly as SFT examples were."""
    ex, actions, steps = episode()
    for field in ("reasoning", None):
        trained, _ = model_messages(ex, thinking=True, field=field)
        assert history(PROMPT, actions[:1], steps, thinking=True, field=field) == trained[:4]


def test_history_with_thumbnails_matches_training_messages() -> None:
    from tests.vision import image_episode

    ex = image_episode(["ab" * 32, "cd" * 32])
    actions = [ToolCall(c.function.name, c.function.arguments["args"], m.reasoning)
               for m in ex.messages if m.tool_calls for c in m.tool_calls]  # fmt: skip
    steps = [StepResult(index=k, tool="peek", argv=a.args, stdout=out, stderr="", exit_code=0,
                        peeked=True, image=img)
             for k, (a, out, img) in enumerate(zip(actions, ["NOTES\n", "", ""],
                                                   [None, *ex.images], strict=True))]  # fmt: skip
    trained, _ = model_messages(ex, thinking=True, field="reasoning", images=True)
    got = history(PROMPT, actions, steps, thinking=True, field="reasoning", images=True)
    assert got == trained[:-1]  # all but the answer
    text_only, _ = model_messages(ex, thinking=True, field="reasoning")
    assert history(PROMPT, actions, steps, thinking=True, field="reasoning") == text_only[:-1]


def render(msgs: list[dict[str, Any]], tools, gen: bool) -> str:
    """A toy template: <role>content</role>, and an open <assistant> to generate."""
    del tools
    out = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in msgs)
    return out + ("<assistant>" if gen else "")


def test_assistant_spans() -> None:
    msgs = [*PROMPT, {"role": "assistant", "content": "A1"}, {"role": "tool", "content": "R"},
            {"role": "assistant", "content": "A2"}]  # fmt: skip
    full, spans = assistant_spans(render, msgs, None)
    assert [full[a:b] for a, b in spans] == ["A1</assistant>", "A2</assistant>"]

    def broken(m, t, gen):
        return render(m, t, gen) + ("X" if not gen else "")

    with pytest.raises(ValueError, match="don't nest"):
        assistant_spans(broken, msgs, None)


def test_parse_qwen_tool_call() -> None:
    call = {"name": "mv", "arguments": {"args": ["-t", "Trips", "--", "a b.jpg"]}}
    text = (
        f"{THINK_OPEN}Gather.{THINK_CLOSE}<tool_call>\n{json.dumps(call)}\n</tool_call><|im_end|>"
    )
    assert parse_reply(text) == ToolCall("mv", ["-t", "Trips", "--", "a b.jpg"], "Gather.")
    stringly = {"name": "ls", "arguments": json.dumps({"args": ["Documents"]})}
    assert parse_reply(f"<tool_call>{json.dumps(stringly)}</tool_call>") == ToolCall(
        "ls", ["Documents"], None
    )


def test_parse_gemma_tool_call() -> None:
    text = (
        "<|channel>thought\nPeek it.\n<channel|>"
        '<|tool_call>call:peek{args:[<|"|>Downloads/a.pdf<|"|>]}<tool_call|>'
    )
    assert parse_reply(text) == ToolCall("peek", ["Downloads/a.pdf"], "Peek it.")


def test_parse_answers() -> None:
    a = parse_reply(
        f"{THINK_OPEN}Its content reads like an invoice.{THINK_CLOSE}invoice 1<|im_end|>\n"
    )
    assert a == Answer("invoice 1\n", "Its content reads like an invoice.")
    assert parse_reply("done<turn|>") == Answer("done\n", None)
    assert parse_reply("<tool_call>{not json}</tool_call>") == Answer(
        "<tool_call>{not json}</tool_call>\n", None
    )
    assert parse_reply("") == Answer("", None)


def test_parse_reply_that_starts_inside_an_open_thought() -> None:
    """Gemma's thinking mode opens the thought channel in the prompt after a tool result,
    so the reply begins mid-thought."""
    text = 'Peek it.\n<channel|><|tool_call>call:peek{args:[<|"|>Downloads/a.pdf<|"|>]}<tool_call|>'
    assert parse_reply(text) == ToolCall("peek", ["Downloads/a.pdf"], "Peek it.")
    assert parse_reply("It's an invoice.\n<channel|>invoice 1<turn|>") == Answer(
        "invoice 1\n", "It's an invoice."
    )


def test_parse_reply_cut_off_while_thinking_has_no_answer() -> None:
    text = "<|channel>thought\n1. Analyze the request: the user wants"
    assert parse_reply(text) == Answer("", "1. Analyze the request: the user wants")


def test_thumbnails_become_image_parts_only_for_a_vision_model() -> None:
    actions: list[Any] = [ToolCall("peek", ["a.pdf"], "Peek."), Answer("invoice 1\n", "Done.")]
    steps = [StepResult(index=0, tool="peek", argv=["a.pdf"], stdout="", stderr="",
                        exit_code=0, peeked=True, image="ab" * 32)]  # fmt: skip
    ex = episode_example(
        task_id="G.x", family="G", prompt=PROMPT, actions=actions, steps=steps, score=1.0
    )
    assert ex.images == ["ab" * 32]
    with_images, _ = model_messages(ex, thinking=True, field="reasoning", images=True)
    assert with_images[3] == {
        "role": "tool",
        "content": [{"type": "text", "text": "(no output)"}, {"type": "image"}],
    }
    text_only, _ = model_messages(ex, thinking=True, field="reasoning")
    assert text_only[3] == {"role": "tool", "content": "(no output)"}
    assert with_images[:3] == text_only[:3]
    assert with_images[4:] == text_only[4:]


def test_history_says_when_the_calls_run_out() -> None:
    """At the step limit, the last result tells the model to answer; before it, nothing."""
    _ex, actions, steps = episode()
    calls = actions[:1]
    at_limit = history(PROMPT, calls, steps, thinking=True, field="reasoning", limit=1)
    assert at_limit[-1]["content"] == "INVOICE\n" + OUT_OF_CALLS
    before = history(PROMPT, calls, steps, thinking=True, field="reasoning", limit=2)
    assert before == history(PROMPT, calls, steps, thinking=True, field="reasoning")
    assert before[-1]["content"] == "INVOICE\n"


QWEN35_CALL = (
    "Peek it.\n</think>\n\n<tool_call>\n<function=peek>\n<parameter=args>\n"
    '["--image", "Downloads/a b.pdf"]\n</parameter>\n</function>\n</tool_call><|im_end|>'
)


def test_parse_qwen35_tool_call() -> None:
    """Qwen3.5 writes a call as XML, the argv as a JSON list; its thinking prompt opened
    the thought, so the reply starts inside it."""
    want = ToolCall("peek", ["--image", "Downloads/a b.pdf"], "Peek it.")
    assert parse_reply(QWEN35_CALL, "<think>\n") == want
    assert parse_reply(QWEN35_CALL) == want  # a lone closing tag still ends the thought
    bad = QWEN35_CALL.replace('["--image", "Downloads/a b.pdf"]', "Downloads/a.pdf")
    assert isinstance(parse_reply(bad, "<think>\n"), Answer)


def test_parse_qwen35_answers() -> None:
    assert parse_reply("It's an invoice.\n</think>\n\ninvoice 1<|im_end|>", "<think>\n") == (
        Answer("invoice 1\n", "It's an invoice.")
    )
    # Cut off while thinking: the prompt's open thought never closed, so no answer.
    assert parse_reply("1. The user wants", "<think>\n") == Answer("", "1. The user wants")
    # A thought that starts with "thought" keeps it (only Gemma's channel is labeled).
    assert parse_reply("thoughtful</think>done") == Answer("done\n", "thoughtful")


def test_open_thought() -> None:
    assert open_thought("<|im_start|>assistant\n<think>\n") == "<think>\n"
    assert open_thought("<|im_start|>assistant\n<think>\n\n</think>\n\n") == ""
    assert open_thought("<|turn>model\n<|channel>thought\n") == "<|channel>thought\n"
    assert open_thought("<|turn>model\n<|channel>thought\nx<channel|>") == ""
    assert open_thought("<|im_start|>assistant\n") == ""
