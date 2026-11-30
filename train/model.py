"""Models for training and eval: loading with LoRA, tokenizing with assistant masks, a
loss over assistant tokens only, and generating replies as environment policies.

Prompts here are long (a home folder listing: a median of 6-8k tokens) and replies
short, so the loss applies the LM head only at labeled positions: full-sequence logits
over a 150k vocabulary would need gigabytes on their own.

Weights are cached in the data root (`HF_CACHE`), never in the repository.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from filesense_rl.env.agent import Action, Answer, ToolCall
from filesense_rl.schema import SFTExample, StepResult

from .chat import (
    assistant_spans,
    history,
    model_messages,
    parse_reply,
    uses_reasoning_field,
)

HF_CACHE = Path("/data/projects/filesense-rl/cache/hf")
IGNORE = -100


def load_tokenizer(name: str) -> PreTrainedTokenizerBase:
    tok: Any = AutoTokenizer.from_pretrained(name, cache_dir=HF_CACHE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def chat_template(tok: PreTrainedTokenizerBase) -> str:
    return str(tok.chat_template or "")


def load_model(
    name: str,
    *,
    adapter: str | Path | None = None,
    lora_r: int = 0,
    four_bit: bool = False,
    gradient_checkpointing: bool = False,
    device: str = "cuda",
) -> Any:
    """A causal LM in bf16 (or 4-bit), optionally with a trained adapter or fresh LoRA
    layers (rank `lora_r`) on every linear projection."""
    kw: dict[str, Any] = {"dtype": torch.bfloat16, "cache_dir": HF_CACHE}
    if four_bit:
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kw["device_map"] = {"": device}
    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    if not four_bit:
        model.to(device)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=lora_r > 0)
    elif lora_r > 0:
        from peft import LoraConfig, get_peft_model

        if four_bit:
            from peft import prepare_model_for_kbit_training

            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        cfg = LoraConfig(
            r=lora_r,
            lora_alpha=2 * lora_r,
            lora_dropout=0.0,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, cfg)
    return model


def renderer(tok: PreTrainedTokenizerBase):
    def render(msgs: list[dict[str, Any]], tools: list[dict[str, Any]] | None, gen: bool) -> str:
        out = tok.apply_chat_template(
            cast(Any, msgs), tools=cast(Any, tools), tokenize=False, add_generation_prompt=gen
        )
        assert isinstance(out, str)
        return out

    return render


@dataclass(frozen=True)
class Tokenized:
    input_ids: list[int]
    labels: list[int]  # IGNORE outside assistant turns

    @property
    def trained(self) -> int:
        return sum(t != IGNORE for t in self.labels)


def tokenize(example: SFTExample, tok: PreTrainedTokenizerBase, *, thinking: bool) -> Tokenized:
    """The example's tokens, labeled only inside assistant turns."""
    field = uses_reasoning_field(chat_template(tok))
    msgs, tools = model_messages(example, thinking=thinking, field=field)
    text, spans = assistant_spans(renderer(tok), msgs, tools)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids: list[int] = enc["input_ids"]
    labels = [IGNORE] * len(ids)
    for k, (a, b) in enumerate(enc["offset_mapping"]):
        if any(s <= a and b <= e and b > a for s, e in spans):
            labels[k] = ids[k]
    return Tokenized(ids, labels)


def causal_lm(model: Any) -> Any:
    """The underlying *ForCausalLM (inside a PEFT wrapper, if any)."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


LOSS_CHUNK = 512  # labeled positions whose logits exist at once


def _chunk_ce(hidden: torch.Tensor, targets: torch.Tensor, head: torch.nn.Module) -> torch.Tensor:
    return torch.nn.functional.cross_entropy(head(hidden).float(), targets, reduction="sum")


def assistant_loss(model: Any, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean next-token cross-entropy over labeled positions, applying the LM head only
    there, LOSS_CHUNK positions at a time (recomputed in backward). Equal to the usual
    causal LM loss, without full-sequence logits."""
    from torch.utils.checkpoint import checkpoint

    lm = causal_lm(model)
    hidden = lm.model(input_ids=input_ids).last_hidden_state  # (B, T, H)
    targets = labels[:, 1:]
    keep = targets != IGNORE
    h, y = hidden[:, :-1][keep], targets[keep]  # (N, H), (N,): N = labeled tokens
    total = sum(
        checkpoint(_chunk_ce, h[i : i + LOSS_CHUNK], y[i : i + LOSS_CHUNK], lm.lm_head,
                   use_reentrant=False)
        for i in range(0, len(y), LOSS_CHUNK)
    )  # fmt: skip
    return cast(torch.Tensor, total) / max(1, len(y))


# ---------------------------------------------------------------- generation --


@dataclass
class Generator:
    """Greedy replies from a model, for eval (and as GRPO's reference format)."""

    model: Any
    tok: PreTrainedTokenizerBase
    thinking: bool = True
    max_new_tokens: int = 1024
    max_prompt_tokens: int = 16384
    reasoning_field: bool = field(init=False)

    def __post_init__(self) -> None:
        self.reasoning_field = uses_reasoning_field(chat_template(self.tok))

    @torch.no_grad()
    def reply(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> str:
        text = renderer(self.tok)(messages, tools, True)
        ids = self.tok(text, add_special_tokens=False, return_tensors="pt").input_ids
        if ids.shape[1] > self.max_prompt_tokens:
            return ""  # too long for this config: an empty reply (scored as such)
        ids = ids.to(self.model.device)
        out = self.model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.pad_token_id,
        )
        return str(self.tok.decode(out[0, ids.shape[1] :], skip_special_tokens=False))

    def policy(self, prompt: list[dict[str, str]], tools: Sequence[dict[str, Any]]):
        """A tool-episode policy: the prompt and the episode so far, rendered as in
        training, then the model's next turn parsed into an action."""
        actions: list[ToolCall] = []

        def act(steps: list[StepResult]) -> Action:
            del actions[len(steps) :]
            msgs = history(
                prompt, actions, steps, thinking=self.thinking, field=self.reasoning_field
            )
            action = parse_reply(self.reply(msgs, list(tools)))
            if isinstance(action, ToolCall):
                actions.append(action)
            return action

        return act

    def one_shot(self, prompt: list[dict[str, str]]) -> str:
        """A one-shot reply (a bash script or a question), thinking removed."""
        action = parse_reply(self.reply([dict(m) for m in prompt], None))
        return action.text if isinstance(action, Answer) else ""
