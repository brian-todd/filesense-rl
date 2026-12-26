"""Training chat code (pure Python): messages, spans, and parsing Qwen3.5 replies."""

from typing import Any

import pytest

from filesense_rl.env.agent import Answer, ToolCall
from filesense_rl.render.chat import OUT_OF_CALLS, episode_example
from filesense_rl.schema import StepResult
from train.chat import (
    REASONING,
    assistant_spans,
    history,
    model_messages,
    open_thought,
    parse_reply,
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


def test_reasoning_goes_in_the_reasoning_field() -> None:
    ex, _a, _s = episode()
    msgs, tools = model_messages(ex, thinking=True)
    assert msgs[2][REASONING] == "The name doesn't say; I'll peek."
    assert msgs[2]["content"] == ""
    assert msgs[2]["tool_calls"][0]["function"] == {
        "name": "peek",
        "arguments": {"args": ["Downloads/scan 1.pdf"]},
    }
    assert msgs[3] == {"role": "tool", "content": "INVOICE\n"}
    assert msgs[4] == {"role": "assistant", "content": "invoice 1\n",
                       REASONING: "Its content reads like an invoice."}  # fmt: skip
    assert tools is not None
    assert [t["function"]["name"] for t in tools][-1] == "peek"
    plain, _ = model_messages(ex, thinking=False)
    assert all(REASONING not in m for m in plain)


def test_history_matches_training_messages() -> None:
    """At eval, an episode so far is rendered exactly as SFT examples were."""
    ex, actions, steps = episode()
    for thinking in (True, False):
        trained, _ = model_messages(ex, thinking=thinking)
        assert history(PROMPT, actions[:1], steps, thinking=thinking) == trained[:4]


def test_history_with_thumbnails_matches_training_messages() -> None:
    from tests.vision import image_episode

    ex = image_episode(["ab" * 32, "cd" * 32])
    actions = [ToolCall(c.function.name, c.function.arguments["args"], m.reasoning)
               for m in ex.messages if m.tool_calls for c in m.tool_calls]  # fmt: skip
    steps = [StepResult(index=k, tool="peek", argv=a.args, stdout=out, stderr="", exit_code=0,
                        peeked=True, image=img)
             for k, (a, out, img) in enumerate(zip(actions, ["NOTES\n", "", ""],
                                                   [None, *ex.images], strict=True))]  # fmt: skip
    trained, _ = model_messages(ex, thinking=True, images=True)
    got = history(PROMPT, actions, steps, thinking=True, images=True)
    assert got == trained[:-1]  # all but the answer
    text_only, _ = model_messages(ex, thinking=True)
    assert history(PROMPT, actions, steps, thinking=True) == text_only[:-1]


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


def test_parse_answers() -> None:
    a = parse_reply(
        "<think>\nIts content reads like an invoice.\n</think>\n\ninvoice 1<|im_end|>\n"
    )
    assert a == Answer("invoice 1\n", "Its content reads like an invoice.")
    assert parse_reply("done<|endoftext|>") == Answer("done\n", None)
    assert parse_reply("<tool_call>{not xml}</tool_call>") == Answer(
        "<tool_call>{not xml}</tool_call>\n", None
    )
    assert parse_reply("") == Answer("", None)


def test_thumbnails_become_image_parts_only_for_a_vision_model() -> None:
    actions: list[Any] = [ToolCall("peek", ["a.pdf"], "Peek."), Answer("invoice 1\n", "Done.")]
    steps = [StepResult(index=0, tool="peek", argv=["a.pdf"], stdout="", stderr="",
                        exit_code=0, peeked=True, image="ab" * 32)]  # fmt: skip
    ex = episode_example(
        task_id="G.x", family="G", prompt=PROMPT, actions=actions, steps=steps, score=1.0
    )
    assert ex.images == ["ab" * 32]
    with_images, _ = model_messages(ex, thinking=True, images=True)
    assert with_images[3] == {
        "role": "tool",
        "content": [{"type": "text", "text": "(no output)"}, {"type": "image"}],
    }
    text_only, _ = model_messages(ex, thinking=True)
    assert text_only[3] == {"role": "tool", "content": "(no output)"}
    assert with_images[:3] == text_only[:3]
    assert with_images[4:] == text_only[4:]


def test_history_says_when_the_calls_run_out() -> None:
    """At the step limit, the last result tells the model to answer; before it, nothing."""
    _ex, actions, steps = episode()
    calls = actions[:1]
    at_limit = history(PROMPT, calls, steps, thinking=True, limit=1)
    assert at_limit[-1]["content"] == "INVOICE\n" + OUT_OF_CALLS
    before = history(PROMPT, calls, steps, thinking=True, limit=2)
    assert before == history(PROMPT, calls, steps, thinking=True)
    assert before[-1]["content"] == "INVOICE\n"


def test_a_stuck_episode_says_answer_now_in_training_and_at_eval() -> None:
    """A peek refused for the spent budget ends the episode: the SFT example's last result
    and eval's history both end with OUT_OF_CALLS (whatever the step limit), so the model
    trains on what it will see. The refused peek is context, not a label."""
    refused = "read budget exhausted (1/1 peeks used)"
    actions: list[Any] = [
        ToolCall("peek", ["a.pdf"], "Peek a."),
        ToolCall("peek", ["b.pdf"], "Not a.pdf; I'll try the next one.", mistake=True),
        Answer("b.pdf\n", "Out of peeks; my best guess."),
    ]
    steps = [
        StepResult(index=0, tool="peek", argv=["a.pdf"], stdout="A\n", stderr="",
                   exit_code=0, peeked=True),
        StepResult(index=1, tool="peek", argv=["b.pdf"], stdout="", stderr=refused + "\n",
                   exit_code=None, refused=refused),
    ]  # fmt: skip
    ex = episode_example(
        task_id="K.x", family="K", prompt=PROMPT, actions=actions, steps=steps, score=0.0
    )
    trained, _ = model_messages(ex, thinking=True)
    want = refused + "\n[refused]\n" + OUT_OF_CALLS
    assert trained[-2] == {"role": "tool", "content": want}
    assert [m.train for m in ex.messages if m.role == "assistant"] == [True, False, True]
    seen = history(PROMPT, actions[:2], steps, thinking=True, limit=40)
    assert seen[-1] == trained[-2]
    assert seen == trained[:-1]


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
    assert parse_reply("thoughtful</think>done") == Answer("done\n", "thoughtful")


def test_open_thought() -> None:
    assert open_thought("<|im_start|>assistant\n<think>\n") == "<think>\n"
    assert open_thought("<|im_start|>assistant\n<think>\n\n</think>\n\n") == ""
    assert open_thought("<|im_start|>assistant\n") == ""
