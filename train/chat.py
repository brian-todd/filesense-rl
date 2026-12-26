"""SFT examples in Qwen3.5's chat format, assistant-token spans, and parsing replies.

Pure Python (no torch), so it is tested in the default suite.

- **Messages:** an SFTExample's messages as the chat template takes them, content as
  plain strings (or parts, for thumbnails). With `thinking`, a step's rationale goes in
  `reasoning_content`, which the template renders as the turn's `<think>` block, and
  `parse_reply` strips it, so a rationale never mixes into an answer the verifier
  reads. Without `thinking`, rationales are dropped.
- **Spans:** the character spans of the text the model must produce (each assistant
  turn, through its end-of-turn marker), found by rendering each prefix of the
  conversation and checking it is a prefix of the whole.
- **Replies:** a generated turn parsed back into a tool call
  (`<tool_call><function=NAME><parameter=args>[json]</parameter>...`) or an answer.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from filesense_rl.env.agent import Answer, ToolCall, stuck
from filesense_rl.render.chat import OUT_OF_CALLS, result_text
from filesense_rl.schema import Message, SFTExample, StepResult

Render = Callable[[list[dict[str, Any]], list[dict[str, Any]] | None, bool], str]
REASONING = "reasoning_content"  # the message field the template renders as <think>


def assistant_turn(
    content: str, why: str | None, call: ToolCall | None, *, thinking: bool
) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if thinking and why:
        msg[REASONING] = why
    if call is not None:
        msg["tool_calls"] = [
            {"type": "function", "function": {"name": call.tool, "arguments": {"args": call.args}}}
        ]
    return msg


def _parts(m: Message) -> list[dict[str, Any]]:
    return [{"type": "text", "text": p.text} if p.type == "text" else {"type": "image"}
            for p in m.content]  # fmt: skip


def model_messages(
    example: SFTExample, *, thinking: bool, images: bool = False
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    """The example's messages and tools for a chat template. With `images`, a message
    holding a thumbnail keeps its parts (the template writes an image placeholder after
    the text); without, only the text."""
    out: list[dict[str, Any]] = []
    for m in example.messages:
        text = m.text()
        if images and m.role != "assistant" and any(p.type == "image" for p in m.content):
            out.append({"role": m.role, "content": _parts(m)})
            continue
        if m.role == "assistant":
            call = None
            if m.tool_calls:
                c = m.tool_calls[0].function
                call = ToolCall(c.name, list(c.arguments.get("args", [])))
            out.append(assistant_turn(text, m.reasoning, call, thinking=thinking))
        elif m.role == "tool":
            out.append({"role": "tool", "content": text})
        else:
            out.append({"role": m.role, "content": text})
    return out, (example.tools or None)


def assistant_spans(
    render: Render, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
) -> tuple[str, list[tuple[int, int]]]:
    """The rendered conversation and the character spans of every assistant turn.
    `render(messages, tools, add_generation_prompt)` is the chat template."""
    full = render(messages, tools, False)
    spans = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        start = render(messages[:i], tools, True)
        end = render(messages[: i + 1], tools, False)
        if not (full.startswith(start) and full.startswith(end) and len(end) > len(start)):
            raise ValueError(f"template prefixes don't nest at message {i}")
        spans.append((len(start), len(end)))
    return full, spans


# ------------------------------------------------------------------ replies --

_XML_CALL = re.compile(r"<tool_call>\s*<function=([\w.-]+)>(.*?)</function>\s*</tool_call>", re.S)
_XML_PARAM = re.compile(r"<parameter=([\w.-]+)>\n?(.*?)\n?</parameter>", re.S)
_THINK = re.compile(r"<think>.*?</think>\s*", re.S)
_ENDS = ("<|im_end|>", "<|endoftext|>")
OPEN, CLOSE = "<think>", "</think>"


def open_thought(prompt: str) -> str:
    """The thought a rendered prompt leaves open, from its opening tag on ("<think>\\n"
    in thinking mode), which the reply continues; "" if none.
    `parse_reply(reply, opened=...)` puts it back."""
    k = prompt.rfind(OPEN)
    return prompt[k:] if k >= 0 and CLOSE not in prompt[k:] else ""


def _thought(text: str) -> str:
    return text.replace(OPEN, "").replace(CLOSE, "").strip()


def strip_thought(text: str) -> tuple[str, str | None]:
    """(the text without its thinking block, the thought or None). A reply may start
    inside the block when the prompt opened it, so a closing tag with no opening one
    ends a thought that began the text; an opening tag with no closing one is a reply
    cut off while thinking, with no answer."""
    c = text.find(CLOSE)
    if c >= 0 and OPEN not in text[:c]:
        return text[c + len(CLOSE) :], _thought(text[:c])
    o = text.find(OPEN)
    if o >= 0 and CLOSE not in text[o:]:
        return text[:o], _thought(text[o:])
    m = _THINK.search(text)
    if m is None:
        return text, None
    return text[: m.start()] + text[m.end() :], _thought(m.group(0))


def _xml_call(m: re.Match[str], why: str | None) -> ToolCall | None:
    """A call: `args` holds the argv as a JSON list."""
    params = dict(_XML_PARAM.findall(m.group(2)))
    try:
        argv = json.loads(params.get("args", "[]"))
    except json.JSONDecodeError:
        return None
    if isinstance(argv, list) and all(isinstance(a, str) for a in argv):
        return ToolCall(m.group(1), argv, why)
    return None


def parse_reply(text: str, opened: str = "") -> ToolCall | Answer:
    """A generated assistant turn as the action it takes: its first tool call, or else
    its text (thinking removed) as the answer. `opened`: the thought the prompt left
    open (`open_thought`), which the reply continues."""
    text = opened + text
    for end in _ENDS:
        text = text.split(end, 1)[0]
    body, why = strip_thought(text)
    if (m := _XML_CALL.search(body)) is not None and (call := _xml_call(m, why)) is not None:
        return call
    return Answer(body.strip() + "\n" if body.strip() else "", why)


def history(
    prompt: list[dict[str, str]],
    actions: list[ToolCall],
    steps: list[StepResult],
    *,
    thinking: bool,
    images: bool = False,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """An episode so far in chat-template form: the prompt, then each call and its result,
    rendered as in training (with `images`, a thumbnail's result as text and image parts;
    its SHA-256 is the step's `image`). Once the episode has made `limit` calls, or is
    stuck (`stuck`), the last result says so (OUT_OF_CALLS): the next turn must answer."""
    out: list[dict[str, Any]] = [dict(m) for m in prompt]
    for k, (action, step) in enumerate(zip(actions, steps, strict=True)):
        out.append(assistant_turn("", action.why, action, thinking=thinking))
        text = result_text(step)
        if k + 1 == len(steps) and ((limit is not None and k + 1 >= limit) or stuck(steps)):
            text = (text if text.endswith("\n") else text + "\n") + OUT_OF_CALLS
        if images and step.image is not None:
            out.append({"role": "tool", "content": [{"type": "text", "text": text},
                                                    {"type": "image"}]})  # fmt: skip
        else:
            out.append({"role": "tool", "content": text})
    return out
