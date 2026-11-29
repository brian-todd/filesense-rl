"""Leak check: an SFT trajectory may say only what its context has shown.

A trajectory comes from an oracle that knows the answer key, so it can let slip what no
model could see: an event's name when only its dates show, a file's type before anyone
peeked, an internal label. Training on that teaches a model to make facts up. Every
assistant turn (its reasoning, its tool calls' arguments, and its answer) is checked
against what came before it: the system prompt, the listing and task, and the tool
results so far (an image peek counts as showing its file's text rendering, which the
thumbnail draws).

- **hidden:** a hidden fact appears in the turn but not in its context: an event's id or
  attribute value (place, employer, client ...), or a file's label description. A fact
  made only of `vocab` words is skipped: the templates say those anyway.
- **internal:** label field names and words for the key ("doc_type", "answer key",
  "ground truth"), which no context explains.
- **unseen:** a word (lowercased and singular, with no stop list, so "trip" or "project"
  counts like any other) that is neither in the context nor in `vocab`, the words the
  templates themselves use. Short tokens (under 3 characters: flags, probabilities) are
  skipped.

One-shot replies (bash scripts for A-F, which are metadata tasks) get the hidden and
internal checks only: a script's words are bash, not claims.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Literal

from filesense_rl.rewards.findability import YEAR, singular
from filesense_rl.schema import Message, SFTExample, TreeSpec
from filesense_rl.tasks.evidence import contains

MIN_TOKEN = 3
INTERNAL = re.compile(
    r"\b(event_id|doc_type|is_final|duplicate_of|bundle_id|hidden labels?|answer key|"
    r"ground truth|the oracle)\b",
    re.I,
)


def terms(text: str) -> set[str]:
    """Every word, lowercased and singular, plus any year inside a date or a run of
    digits. Unlike `findability.terms` it keeps every word: a claimed "trip" counts."""
    low = text.lower()
    return {singular(w) for w in re.split(r"[\W_]+", low) if w} | set(YEAR.findall(low))


@dataclass(frozen=True)
class Leak:
    message: int  # index into the example's messages
    kind: Literal["hidden", "internal", "unseen"]
    detail: str


def hidden_facts(spec: TreeSpec) -> list[str]:
    """Strings only the labels know: event ids and attribute values, file descriptions."""
    facts: set[str] = set()
    for ev in spec.events:
        facts.add(ev.id)
        for value in ev.attrs.values():
            for part in re.split(r"[;|]", value):
                if len(part.strip()) >= MIN_TOKEN:
                    facts.add(part.strip())
    facts |= {f.hidden.description for f in spec.files}
    return sorted(facts)


def said(m: Message) -> str:
    """Everything an assistant turn says: reasoning, call arguments, content."""
    out = [m.reasoning or ""]
    for c in m.tool_calls or []:
        out.append(" ".join([c.function.name, *c.function.arguments.get("args", [])]))
    out.append(m.text())
    return "\n".join(out)


def leaks(
    example: SFTExample,
    spec: TreeSpec,
    vocab: Collection[str] = (),
    shown: Mapping[int, str] | None = None,
) -> list[Leak]:
    """Every leak in `example`. `shown` maps a tool message's index to the text its
    image part shows; `vocab` is raw template text (its terms are allowed)."""
    shown = shown or {}
    allowed = set().union(*(terms(v) for v in vocab)) if vocab else set()
    # A fact made only of template words ("event", say, as an event's purpose) can't be
    # told apart from the template saying it.
    facts = [f for f in hidden_facts(spec) if not (allowed and terms(f) and terms(f) <= allowed)]
    one_shot = not example.tools
    seen: list[str] = []
    out: list[Leak] = []
    for i, m in enumerate(example.messages):
        if m.role != "assistant":
            seen.append(m.text())
            if i in shown:
                seen.append(shown[i])
            continue
        context = "\n".join(seen)
        text = said(m)
        for fact in facts:
            if contains(text, fact) and not contains(context, fact):
                out.append(Leak(i, "hidden", fact))
        out += [Leak(i, "internal", hit.group(0)) for hit in INTERNAL.finditer(text)]
        if not one_shot:
            known = terms(context) | allowed
            for t in sorted(terms(text) - known):
                if len(t) >= MIN_TOKEN:
                    out.append(Leak(i, "unseen", t))
        seen.append(text)
    return out
