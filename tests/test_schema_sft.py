"""SFT examples: message shape, call/result pairing, images, and content ids."""

from typing import Any

import pytest
from pydantic import ValidationError

from filesense_rl.schema import ContentPart, Message, SFTExample, example_id

TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {"name": "peek", "description": "x", "parameters": {}}}
]


def text(s: str) -> list[ContentPart]:
    return [ContentPart(type="text", text=s)]


def call(i: str, name: str = "peek", args: list[str] | None = None) -> dict[str, Any]:
    return {"id": i, "function": {"name": name, "arguments": {"args": args or ["a.pdf"]}}}


def episode(*, image: bool = False) -> list[Message]:
    result = text("Invoice #12") + ([ContentPart(type="image")] if image else [])
    return [
        Message(role="system", content=text("sys")),
        Message(role="user", content=text("task")),
        Message.model_validate(
            {"role": "assistant", "reasoning": "I'll peek.", "tool_calls": [call("c0")]}
        ),
        Message(role="tool", tool_call_id="c0", content=result),
        Message(role="assistant", content=text("invoice 1.0\n")),
    ]


def make(messages: list[Message], images: list[str] | None = None, **kw: Any) -> SFTExample:
    return SFTExample.make(
        task_id="G.classify.x",
        family="G",
        source="oracle",
        messages=messages,
        tools=kw.get("tools", TOOLS),
        images=images or [],
        score=1.0,
    )


def test_valid_episode_round_trips() -> None:
    ex = make(episode(image=True), ["ab" * 32])
    again = SFTExample.model_validate_json(ex.model_dump_json())
    assert again == ex
    assert ex.id == example_id(ex.messages, ex.tools, ex.images)


def test_id_follows_content() -> None:
    a, b = make(episode()), make(episode())
    assert a.id == b.id
    changed = episode()
    changed[-1] = Message(role="assistant", content=text("receipt 1.0\n"))
    assert make(changed).id != a.id
    with pytest.raises(ValidationError, match="id doesn't match"):
        SFTExample.model_validate({**a.model_dump(), "id": "0" * 16})


def test_role_fields() -> None:
    with pytest.raises(ValidationError, match="no reasoning or tool calls"):
        Message(role="user", content=text("x"), reasoning="why")
    with pytest.raises(ValidationError, match="tool_call_id"):
        Message(role="tool", content=text("x"))
    with pytest.raises(ValidationError, match="tool_call_id"):
        Message(role="assistant", content=text("x"), tool_call_id="c0")
    with pytest.raises(ValidationError, match="needs content or tool calls"):
        Message(role="assistant", reasoning="hmm")
    with pytest.raises(ValidationError, match="text part needs text"):
        ContentPart(type="text")
    with pytest.raises(ValidationError, match="text part needs text"):
        ContentPart(type="image", text="x")


def test_episode_shape() -> None:
    msgs = episode()
    with pytest.raises(ValidationError, match="final answer"):
        make(msgs[:3])  # ends on a tool call
    with pytest.raises(ValidationError, match="system message, a user message"):
        make([msgs[1], msgs[0], *msgs[2:]])
    with pytest.raises(ValidationError, match="system message, a user message"):
        make([*msgs[:4], Message(role="user", content=text("more")), msgs[4]])


def test_calls_and_results_pair_up() -> None:
    msgs = episode()
    with pytest.raises(ValidationError, match="answers no pending call"):
        make([*msgs[:3], msgs[3].model_copy(update={"tool_call_id": "c9"}), msgs[4]])
    with pytest.raises(ValidationError, match="without results"):
        make([*msgs[:3], msgs[4]])
    undefined = Message.model_validate({"role": "assistant", "tool_calls": [call("c0", "rm")]})
    with pytest.raises(ValidationError, match="tools don't define"):
        make([*msgs[:2], undefined, *msgs[3:]])


def test_images_match_parts() -> None:
    with pytest.raises(ValidationError, match="1 image parts but 0 images"):
        make(episode(image=True))
    with pytest.raises(ValidationError, match="0 image parts but 1 images"):
        make(episode(), ["ab" * 32])


def test_only_an_assistant_tool_call_can_be_left_out_of_training() -> None:
    msgs = episode()
    msgs[2] = msgs[2].model_copy(update={"train": False})
    Message.model_validate(msgs[2].model_dump())  # a mistaken call: fine
    assert not make(msgs).messages[2].train
    with pytest.raises(ValidationError, match="left out of training"):
        Message.model_validate({**msgs[4].model_dump(), "train": False})  # the answer
    with pytest.raises(ValidationError, match="left out of training"):
        Message.model_validate({**msgs[3].model_dump(), "train": False})  # a tool result
