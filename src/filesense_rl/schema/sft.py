"""SFT examples: one task's trajectory in Hugging Face chat format.

Messages follow the format chat templates take (Gemma 4's included): an assistant turn
holds `tool_calls` (arguments as an object) and an optional `reasoning`, which Gemma
renders in its thinking channel before the calls; each call's result is a `tool` message
naming its `tool_call_id`. Content is always a list of parts, so every row has the same
shape in an Arrow table; an image part stands for the next entry of `images` (thumbnail
SHA-256s in the content cache's ThumbStore). An assistant turn with `train: false` is a
mistaken tool call kept for context (its error, then the fix, are what's learned).

`id` hashes the messages, tools, and images, so two identical trajectories share an id
and deduplicate.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal, Self

from pydantic import Field, model_validator

from filesense_rl.schema.base import SpecModel


class ContentPart(SpecModel):
    type: Literal["text", "image"]
    text: str | None = None  # set for text parts, None for image parts

    @model_validator(mode="after")
    def _text_iff_text(self) -> Self:
        if (self.type == "text") != (self.text is not None):
            raise ValueError("a text part needs text; an image part has none")
        return self


class FunctionCall(SpecModel):
    name: str
    arguments: dict[str, list[str]]  # {"args": [...]}: the tool's argv


class MessageToolCall(SpecModel):
    id: str
    type: Literal["function"] = "function"
    function: FunctionCall


class Message(SpecModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: list[ContentPart] = Field(default_factory=list)
    reasoning: str | None = None  # assistant only: the step's rationale
    tool_calls: list[MessageToolCall] | None = None  # assistant only
    tool_call_id: str | None = None  # tool only
    # assistant only: False for a turn shown in context but left out of the loss (a
    # demonstrated mistaken tool call, which the next turn fixes)
    train: bool = True

    @model_validator(mode="after")
    def _fields_fit_role(self) -> Self:
        if self.role != "assistant" and (self.reasoning is not None or self.tool_calls):
            raise ValueError(f"a {self.role} message has no reasoning or tool calls")
        if not self.train and (self.role != "assistant" or not self.tool_calls):
            raise ValueError("only an assistant's tool call can be left out of training")
        if (self.role == "tool") != (self.tool_call_id is not None):
            raise ValueError("tool messages, and only they, name a tool_call_id")
        if self.role == "assistant" and not self.content and not self.tool_calls:
            raise ValueError("an assistant message needs content or tool calls")
        return self

    def text(self) -> str:
        return "".join(p.text or "" for p in self.content)


def example_id(messages: list[Message], tools: list[dict[str, Any]], images: list[str]) -> str:
    body = json.dumps(
        {
            "messages": [m.model_dump(mode="json") for m in messages],
            "tools": tools,
            "images": images,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(body.encode()).hexdigest()[:16]


class SFTExample(SpecModel):
    id: str
    task_id: str
    family: str
    source: Literal["oracle", "reference"]
    messages: list[Message] = Field(min_length=3)
    # JSON-schema function definitions (empty for one-shot tasks)
    tools: list[dict[str, Any]] = Field(default_factory=list)
    images: list[str] = Field(default_factory=list)
    score: float  # the verifier's reward for this trajectory

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        roles = [m.role for m in self.messages]
        if roles[:2] != ["system", "user"] or "user" in roles[2:] or "system" in roles[2:]:
            raise ValueError("messages are a system message, a user message, then the episode")
        if roles[-1] != "assistant" or self.messages[-1].tool_calls:
            raise ValueError("an example ends with the assistant's final answer")
        pending: list[str] = []
        for m in self.messages[2:]:
            if m.role == "assistant":
                if pending:
                    raise ValueError(f"tool calls without results: {pending}")
                pending = [c.id for c in m.tool_calls or []]
            elif not pending or m.tool_call_id != pending.pop(0):
                raise ValueError(f"tool result {m.tool_call_id!r} answers no pending call")
        names = {t["function"]["name"] for t in self.tools}
        for m in self.messages:
            for c in m.tool_calls or []:
                if c.function.name not in names:
                    raise ValueError(f"call to {c.function.name!r}, which tools don't define")
        parts = sum(p.type == "image" for m in self.messages for p in m.content)
        if parts != len(self.images):
            raise ValueError(f"{parts} image parts but {len(self.images)} images")
        if self.id != example_id(self.messages, self.tools, self.images):
            raise ValueError("id doesn't match the example's content")
        return self

    @classmethod
    def make(
        cls,
        *,
        task_id: str,
        family: str,
        source: Literal["oracle", "reference"],
        messages: list[Message],
        tools: list[dict[str, Any]],
        images: list[str],
        score: float,
    ) -> SFTExample:
        return cls(
            id=example_id(messages, tools, images),
            task_id=task_id,
            family=family,
            source=source,
            messages=messages,
            tools=tools,
            images=images,
            score=score,
        )
