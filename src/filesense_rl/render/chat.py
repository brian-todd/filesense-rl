"""Episodes as chat messages: tool definitions, tool results, and SFT examples.

Every tool takes one argument, `args`: its argv, as on a command line, with paths
relative to the home folder (the tools never go through a shell, so no quoting). A tool
result reads like a terminal: stdout, then stderr, then a status line when the call
didn't succeed (`[exit 1]`, `[timed out]`, `[refused]`; a refusal's reason is in
stderr). A call that succeeds silently (mkdir, mv) reads `(no output)`. An image peek
adds an image part after its text.

This is what the model trains on and what GRPO rollouts will show it, so
tests/golden/chat_*.json pin it.
"""

from __future__ import annotations

from typing import Any, Literal

from filesense_rl.env.agent import Answer, ToolCall, stuck
from filesense_rl.schema import ContentPart, Message, SFTExample, StepResult

READ_TOOLS = ("ls", "find", "stat", "du", "peek")
ORGANIZE_TOOLS = (*READ_TOOLS[:4], "mkdir", "mv", "peek")

TOOL_HELP = {
    "ls": "List folders (GNU ls).",
    "find": "Search for files by name, type, size, or date (GNU find; read-only: no -exec "
    "or -delete).",
    "stat": "Show a file's size, permissions, and timestamps (GNU stat).",
    "du": "Show disk usage (GNU du).",
    "mkdir": "Make folders (GNU mkdir; -p makes parents).",
    "mv": "Move or rename files and folders (GNU mv; -t DIR moves several into DIR).",
    "peek": "Show what one file contains: a short text rendering, or with --image first a "
    "thumbnail picture of it. Takes exactly one path, and counts against the peek budget.",
}

NO_OUTPUT = "(no output)"
# After the last tool call a step limit allows, or once an episode is stuck
# (`env.agent.stuck`): the model's next turn must answer.
OUT_OF_CALLS = "[That was your last tool call. Answer now, with no tool call.]\n"


def tool_def(name: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": TOOL_HELP[name],
            "parameters": {
                "type": "object",
                "properties": {
                    "args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "The arguments, as on a command line, with paths "
                        "relative to the home folder.",
                    }
                },
                "required": ["args"],
            },
        },
    }


def tools_for(family: str) -> list[dict[str, Any]]:
    """The tool definitions a tool-episode family gets (M may change the tree)."""
    return [tool_def(n) for n in (ORGANIZE_TOOLS if family == "M" else READ_TOOLS)]


def result_text(step: StepResult) -> str:
    out = step.stdout + step.stderr
    if step.refused is not None:
        out += "[refused]\n"
    elif step.timed_out:
        out += "[timed out]\n"
    elif step.exit_code != 0:
        out += f"[exit {step.exit_code}]\n"
    return out or NO_OUTPUT


def _text(s: str) -> list[ContentPart]:
    return [ContentPart(type="text", text=s)]


def opening(messages: list[dict[str, str]]) -> list[Message]:
    """render/prompt.py's role/content dicts as Messages."""
    return [
        Message.model_validate({"role": m["role"], "content": _text(m["content"])})
        for m in messages
    ]


def trajectory_messages(
    prompt: list[dict[str, str]],
    actions: list[ToolCall | Answer],
    steps: list[StepResult],
) -> tuple[list[Message], list[str]]:
    """A tool episode's messages and images: the prompt, then one assistant turn per
    action (its rationale as reasoning), each tool call followed by its result. An episode
    that ended stuck says so after its last result (OUT_OF_CALLS), as the model sees it."""
    if len(actions) != len(steps) + 1 or not isinstance(actions[-1], Answer):
        raise ValueError("an episode is one action per step, then an answer")
    msgs = opening(prompt)
    images: list[str] = []
    for i, (action, step) in enumerate(zip(actions, steps, strict=False)):
        if not isinstance(action, ToolCall) or [action.tool, *action.args] != [
            step.tool,
            *step.argv,
        ]:
            raise ValueError(f"action {i} doesn't match step {i}")
        cid = f"call_{i}"
        call = {"id": cid, "function": {"name": action.tool, "arguments": {"args": action.args}}}
        msgs.append(
            Message.model_validate(
                {"role": "assistant", "reasoning": action.why, "tool_calls": [call],
                 "train": not action.mistake}
            )
        )  # fmt: skip
        text = result_text(step)
        if i + 1 == len(steps) and stuck(steps):
            text = (text if text.endswith("\n") else text + "\n") + OUT_OF_CALLS
        content = _text(text)
        if step.image is not None:
            content.append(ContentPart(type="image"))
            images.append(step.image)
        msgs.append(Message(role="tool", tool_call_id=cid, content=content))
    final = actions[-1]
    msgs.append(Message(role="assistant", reasoning=final.why, content=_text(final.text)))
    return msgs, images


def episode_example(
    *,
    task_id: str,
    family: str,
    prompt: list[dict[str, str]],
    actions: list[ToolCall | Answer],
    steps: list[StepResult],
    score: float,
    source: Literal["oracle", "reference"] = "oracle",
) -> SFTExample:
    msgs, images = trajectory_messages(prompt, actions, steps)
    return SFTExample.make(
        task_id=task_id,
        family=family,
        source=source,
        messages=msgs,
        tools=tools_for(family),
        images=images,
        score=score,
    )


def one_shot_example(
    *,
    task_id: str,
    family: str,
    prompt: list[dict[str, str]],
    reply: str,
    score: float,
    source: Literal["oracle", "reference"] = "oracle",
) -> SFTExample:
    msgs = [*opening(prompt), Message(role="assistant", content=_text(reply))]
    return SFTExample.make(
        task_id=task_id,
        family=family,
        source=source,
        messages=msgs,
        tools=[],
        images=[],
        score=score,
    )
