"""Test helpers for thumbnails in training: a Gemma image processor at a small token
budget, Qwen3.5's image processor and a tiny random Qwen3.5, page thumbnails in a tmp
ThumbStore, and an episode that peeks one."""

from pathlib import Path
from typing import Any

from filesense_rl.content.thumbnail import ThumbStore, page_png
from filesense_rl.env.agent import Answer, ToolCall
from filesense_rl.render.chat import episode_example
from filesense_rl.schema import SFTExample, StepResult

GEMMA = "google/gemma-4-E2B-it"
QWEN35 = "Qwen/Qwen3.5-0.8B"
# A tiny Qwen3.5's vision tokens (the real ones are past the tiny vocabulary).
QWEN_START, QWEN_END, QWEN_PAD = 88, 89, 90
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


def qwen_processor() -> Any:
    """Qwen3.5-0.8B's image processor settings (its preprocessor_config.json)."""
    from transformers.models.qwen2_vl import Qwen2VLImageProcessorPil

    return Qwen2VLImageProcessorPil(
        patch_size=16, temporal_patch_size=2, merge_size=2, image_mean=[0.5] * 3,
        image_std=[0.5] * 3, size={"shortest_edge": 65536, "longest_edge": 16777216},
    )  # fmt: skip


def tiny_qwen35(vocab: int = 97) -> Any:
    """A tiny random Qwen3.5 (one linear-attention layer, one full; a small vision
    encoder), on the CPU's reference kernels."""
    import torch
    import transformers

    from train.model import use_reference_kernels

    use_reference_kernels()
    tc = transformers.Qwen3_5TextConfig(
        vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_conv_kernel_dim=4,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
        linear_num_value_heads=2, layer_types=["linear_attention", "full_attention"],
        max_position_embeddings=4096, tie_word_embeddings=True,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1],
                         "mrope_interleaved": True},
    )  # fmt: skip
    vc = transformers.Qwen3_5VisionConfig(
        depth=1, hidden_size=16, intermediate_size=32, num_heads=2, patch_size=16,
        spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=32,
    )  # fmt: skip
    cfg = transformers.Qwen3_5Config(
        text_config=tc.to_dict(), vision_config=vc.to_dict(), image_token_id=QWEN_PAD,
        video_token_id=91, vision_start_token_id=QWEN_START, vision_end_token_id=QWEN_END,
    )  # fmt: skip
    torch.manual_seed(0)
    return transformers.Qwen3_5ForConditionalGeneration(cfg).eval()
