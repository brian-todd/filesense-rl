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
from typing import TYPE_CHECKING, Any, cast

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)

from filesense_rl.env.agent import Action, Answer, ToolCall
from filesense_rl.schema import EnvConfig, SFTExample, StepResult

from .chat import (
    assistant_spans,
    history,
    model_messages,
    open_thought,
    parse_reply,
    reasoning_field,
)

if TYPE_CHECKING:
    from .vision import Vision

HF_CACHE = Path("/data/projects/filesense-rl/cache/hf")
IGNORE = -100


def load_tokenizer(name: str) -> PreTrainedTokenizerBase:
    tok: Any = AutoTokenizer.from_pretrained(name, cache_dir=HF_CACHE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def chat_template(tok: PreTrainedTokenizerBase) -> str:
    return str(tok.chat_template or "")


def use_reference_kernels() -> None:
    """Run Qwen3.5's linear-attention layers with transformers' plain-PyTorch functions,
    for the CPU: with flash-linear-attention installed, transformers binds its Triton
    kernels at import, and those need a GPU."""
    import inspect

    from transformers.models.qwen3_5 import modeling_qwen3_5 as q

    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
        setattr(q, name, inspect.unwrap(getattr(q, name)))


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
    layers (rank `lora_r`) on every linear projection. A vision model loads whole, with
    its vision encoder (as AutoModelForImageTextToText: for Qwen3.5,
    AutoModelForCausalLM would load only the language model)."""
    kw: dict[str, Any] = {"dtype": torch.bfloat16, "cache_dir": HF_CACHE}
    if four_bit:
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kw["device_map"] = {"": device}
    if str(device).startswith("cpu"):
        use_reference_kernels()
    cfg = AutoConfig.from_pretrained(name, cache_dir=HF_CACHE)
    vision = getattr(cfg, "vision_config", None) is not None
    auto = AutoModelForImageTextToText if vision else AutoModelForCausalLM
    model = auto.from_pretrained(name, **kw)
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

            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=gradient_checkpointing
            )
        cfg = LoraConfig(
            r=lora_r,
            lora_alpha=2 * lora_r,
            lora_dropout=0.0,
            target_modules=lora_targets(model),
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, cfg)
    return model


# A multimodal model's language-model projections (Gemma 4: model.language_model.*);
# its vision and audio encoders stay frozen without adapters.
# The language model's attention and MLP projections; for Qwen3.5's linear-attention
# layers, their input and output projections (in_proj_b and _a make one number per head).
LM_PROJECTIONS = (
    r".*language_model.*\."
    r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|out_proj)"
)


def lora_targets(model: Any) -> str:
    """Where LoRA goes: every linear layer of a text-only model, or only the language
    model's projections in a multimodal one."""
    multimodal = any(".language_model" in f".{n}" for n, _ in model.named_modules())
    return LM_PROJECTIONS if multimodal else "all-linear"


def renderer(tok: PreTrainedTokenizerBase, *, thinking: bool = False):
    """Render messages with the tokenizer's chat template. `thinking` turns on a
    template's thinking mode (Gemma 4's `enable_thinking`; templates without one ignore
    it), so rationales sit where the model's own thinking goes."""

    def render(msgs: list[dict[str, Any]], tools: list[dict[str, Any]] | None, gen: bool) -> str:
        out = tok.apply_chat_template(
            cast(Any, msgs),
            tools=cast(Any, tools),
            tokenize=False,
            add_generation_prompt=gen,
            enable_thinking=thinking,
        )
        assert isinstance(out, str)
        return out

    return render


@dataclass(frozen=True)
class Tokenized:
    input_ids: list[int]
    labels: list[int]  # IGNORE outside assistant turns
    images: tuple[str, ...] = ()  # thumbnail SHA-256s, in the order their tokens appear

    @property
    def trained(self) -> int:
        return sum(t != IGNORE for t in self.labels)


def tokenize(
    example: SFTExample,
    tok: PreTrainedTokenizerBase,
    *,
    thinking: bool,
    vision: Vision | None = None,
) -> Tokenized:
    """The example's tokens, labeled only inside assistant turns it trains on (not a
    demonstrated mistake: `train: false`). With `vision`, its thumbnails become image
    tokens (unlabeled); without, only their tool results' text."""
    field = reasoning_field(chat_template(tok))
    images = vision is not None and bool(example.images)
    msgs, tools = model_messages(example, thinking=thinking, field=field, images=images)
    text, spans = assistant_spans(renderer(tok, thinking=thinking), msgs, tools)
    trained = [m.train for m in example.messages if m.role == "assistant"]
    spans = [s for s, keep in zip(spans, trained, strict=True) if keep]
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids: list[int] = enc["input_ids"]
    labels = [IGNORE] * len(ids)
    for k, (a, b) in enumerate(enc["offset_mapping"]):
        if any(s <= a and b <= e and b > a for s, e in spans):
            labels[k] = ids[k]
    if vision is None or not images:
        return Tokenized(ids, labels)
    ids, labels = vision.expand(ids, labels, example.images)
    return Tokenized(ids, labels, tuple(example.images))


def causal_lm(model: Any) -> Any:
    """The underlying *ForCausalLM (inside a PEFT wrapper, if any)."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


LOSS_CHUNK = 512  # labeled positions whose logits exist at once


def softcap(model: Any) -> float | None:
    """The final-logit soft-cap (Gemma's 30 * tanh(logits / 30)), or None."""
    cfg = causal_lm(model).config
    text = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    return getattr(text, "final_logit_softcapping", None)


def _chunk_ce(
    hidden: torch.Tensor, targets: torch.Tensor, head: torch.nn.Module, cap: float | None
) -> torch.Tensor:
    logits = head(hidden).float()
    if cap:
        logits = torch.tanh(logits / cap) * cap
    return torch.nn.functional.cross_entropy(logits, targets, reduction="none")


def assistant_loss(
    model: Any,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    images: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Next-token cross-entropy over labeled positions, applying the LM head only there,
    LOSS_CHUNK positions at a time (recomputed in backward): each row's mean, averaged
    over rows. For one row, the usual causal LM loss, without full-sequence logits.

    Rows are separate examples, right-padded (`pad_batch`): a causal model's real
    tokens never see the padding after them, so no attention mask is needed. `images`:
    the pixel inputs of the thumbnails whose tokens `input_ids` holds, in row order
    (Vision.inputs)."""
    from torch.utils.checkpoint import checkpoint

    from .vision import mm_token_types

    lm = causal_lm(model)
    kw: dict[str, Any] = {}
    if images:
        kw = {**images, "mm_token_type_ids": mm_token_types(input_ids, lm.config.image_token_id)}
    hidden = lm.model(input_ids=input_ids, **kw).last_hidden_state  # (B, T, H)
    targets = labels[:, 1:]
    keep = targets != IGNORE
    rows = torch.arange(len(targets), device=targets.device)[:, None].expand_as(targets)[keep]
    h, y = hidden[:, :-1][keep], targets[keep]  # (N, H), (N,): N = labeled tokens
    cap = softcap(model)
    per_token = [
        checkpoint(_chunk_ce, h[i : i + LOSS_CHUNK], y[i : i + LOSS_CHUNK], lm.lm_head, cap,
                   use_reentrant=False)
        for i in range(0, len(y), LOSS_CHUNK)
    ]  # fmt: skip
    if not per_token:
        return hidden.sum() * 0.0  # nothing labeled: zero, still connected to the graph
    sums = torch.zeros(len(targets), device=h.device).index_add(0, rows, torch.cat(per_token))
    return (sums / keep.sum(1).clamp(min=1)).mean()


def pad_batch(
    items: Sequence[Tokenized], device: Any, pad_id: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Examples as one right-padded batch: (input_ids, labels), padding unlabeled."""
    width = max(len(t.input_ids) for t in items)
    ids = torch.full((len(items), width), pad_id, dtype=torch.long)
    labels = torch.full((len(items), width), IGNORE, dtype=torch.long)
    for r, t in enumerate(items):
        ids[r, : len(t.input_ids)] = torch.tensor(t.input_ids)
        labels[r, : len(t.labels)] = torch.tensor(t.labels)
    return ids.to(device), labels.to(device)


def set_checkpointing(model: Any, on: bool) -> None:
    """Turn activation checkpointing on or off in a model that was loaded with it (each
    decoder layer checks its flag on every call)."""
    for m in model.modules():
        if hasattr(m, "gradient_checkpointing") and hasattr(m, "_gradient_checkpointing_func"):
            m.gradient_checkpointing = on


# ---------------------------------------------------------------- generation --


@dataclass
class Generator:
    """Greedy replies from a model, for eval (and as GRPO's reference format)."""

    model: Any
    tok: PreTrainedTokenizerBase
    thinking: bool = True
    max_new_tokens: int = 1024
    max_prompt_tokens: int = 16384
    vision: Vision | None = None  # a vision model's thumbnails (None: peeks stay text)
    reasoning_key: str | None = field(init=False)
    # Totals so far, for eval's per-task cost: replies, tokens generated, and replies
    # that stopped at max_new_tokens (cut off rather than finished).
    replies: int = field(default=0, init=False)
    new_tokens: int = field(default=0, init=False)
    capped: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.reasoning_key = reasoning_field(chat_template(self.tok))

    @torch.no_grad()
    def reply(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        images: Sequence[str] = (),
    ) -> str:
        """The model's next turn. `images`: the thumbnails `messages` hold, in order."""
        from .vision import mm_token_types

        text = renderer(self.tok, thinking=self.thinking)(messages, tools, True)
        opened = open_thought(text)  # the reply continues a thought the prompt opened
        tokens: list[int] = self.tok(text, add_special_tokens=False).input_ids
        kw: dict[str, Any] = {}
        if images:
            if self.vision is None:
                raise ValueError("thumbnails, and no vision model")
            tokens, _ = self.vision.expand(tokens, [IGNORE] * len(tokens), images)
        if len(tokens) > self.max_prompt_tokens:
            return ""  # too long for this config: an empty reply (scored as such)
        ids = torch.tensor([tokens], device=self.model.device)
        if images and self.vision is not None:
            kw = {k: v.to(self.model.device) for k, v in self.vision.inputs(images).items()}
            kw["mm_token_type_ids"] = mm_token_types(ids, self.vision.image)
        out = self.model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.pad_token_id,
            **kw,
        )
        n = out.shape[1] - ids.shape[1]
        self.replies, self.new_tokens = self.replies + 1, self.new_tokens + n
        self.capped += n >= self.max_new_tokens
        return opened + str(self.tok.decode(out[0, ids.shape[1] :], skip_special_tokens=False))

    def counts(self) -> tuple[int, int, int]:
        """(replies, tokens generated, replies cut off at max_new_tokens) so far."""
        return self.replies, self.new_tokens, self.capped

    def policy(
        self,
        prompt: list[dict[str, str]],
        tools: Sequence[dict[str, Any]],
        max_steps: int = EnvConfig().max_steps,
    ):
        """A tool-episode policy: the prompt and the episode so far, rendered as in
        training, then the model's next turn parsed into an action. After `max_steps`
        calls (the environment's limit), the last result tells the model to answer."""
        actions: list[ToolCall] = []

        def act(steps: list[StepResult]) -> Action:
            del actions[len(steps) :]
            see = self.vision is not None
            msgs = history(prompt, actions, steps, thinking=self.thinking,
                           field=self.reasoning_key, images=see,
                           limit=max_steps)  # fmt: skip
            shown = [s.image for s in steps if see and s.image is not None]
            action = parse_reply(self.reply(msgs, list(tools), shown))
            if isinstance(action, ToolCall):
                actions.append(action)
            return action

        return act

    def one_shot(self, prompt: list[dict[str, str]]) -> str:
        """A one-shot reply (a bash script or a question), thinking removed."""
        action = parse_reply(self.reply([dict(m) for m in prompt], None))
        return action.text if isinstance(action, Answer) else ""
