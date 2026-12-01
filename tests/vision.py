"""Test helpers for thumbnails in training: a Gemma image processor at a small token
budget, page thumbnails in a tmp ThumbStore, and an episode that peeks one."""

from pathlib import Path
from typing import Any

from filesense_rl.content.thumbnail import ThumbStore, page_png
from filesense_rl.env.agent import Answer, ToolCall
from filesense_rl.render.chat import episode_example
from filesense_rl.schema import SFTExample, StepResult

GEMMA = "google/gemma-4-E2B-it"
BUDGET = 70  # soft tokens per image (the real default is 280)
PROMPT = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "TASK"}]


def processor() -> Any:
    from transformers.models.gemma4 import Gemma4ImageProcessorPil

    return Gemma4ImageProcessorPil(max_soft_tokens=BUDGET)


def vision(tok: Any, store: ThumbStore) -> Any:
    """A Vision with the tokenizer's image tokens and the small processor."""
    from train.vision import Vision

    image, boi, eoi = (int(tok.convert_tokens_to_ids(t))
                       for t in (tok.image_token, tok.boi_token, tok.eoi_token))  # fmt: skip
    return Vision(processor(), image, boi, eoi, thumbs=store)


def thumbs(root: Path, *texts: str) -> tuple[ThumbStore, list[str]]:
    store = ThumbStore(root)
    return store, [store.put(page_png(t)) for t in texts]


def image_episode(shas: list[str], task: str = "G.x") -> SFTExample:
    """Peek a file as text, then two as thumbnails, then answer."""
    paths = ["a.txt", "b.pdf", "c.pdf"]
    actions: list[Any] = [ToolCall("peek", [p], f"Peek {p}.") for p in paths]
    actions.append(Answer("invoice 1\n", "An invoice."))
    steps = [
        StepResult(index=0, tool="peek", argv=["a.txt"], stdout="NOTES\n", stderr="",
                   exit_code=0, peeked=True),
        StepResult(index=1, tool="peek", argv=["b.pdf"], stdout="", stderr="", exit_code=0,
                   peeked=True, image=shas[0]),
        StepResult(index=2, tool="peek", argv=["c.pdf"], stdout="", stderr="", exit_code=0,
                   peeked=True, image=shas[1]),
    ]  # fmt: skip
    return episode_example(
        task_id=task, family="G", prompt=PROMPT, actions=actions, steps=steps, score=1.0
    )
