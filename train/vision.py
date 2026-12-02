"""Thumbnails for a vision model: soft-token counts, placeholder expansion, pixel inputs.

A chat template writes one image placeholder per thumbnail, after the tool result's
text. The model needs each placeholder expanded to the image's N soft tokens, as the
model's processor does, and the thumbnails as pixel inputs, in the same order:

- Gemma 4 writes `<|image|>`, which becomes `<|image>` + N x `<|image|>` + `<image|>`
  (the begin and end markers are the config's boi/eoi tokens); the pixel inputs are
  pixel_values and image_position_ids.
- Qwen3.5 writes `<|vision_start|><|image_pad|><|vision_end|>` itself, so only
  `<|image_pad|>` repeats N times (N = the image's patch grid / merge_size^2); the
  pixel inputs are pixel_values (patches) and image_grid_thw.

Only the image processor is loaded (its PIL version): the full processors also build a
video processor, which needs torchvision. Thumbnails come from the content cache's
ThumbStore.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from PIL import Image

from filesense_rl.content.thumbnail import ThumbStore

from .model import HF_CACHE, IGNORE

INPUTS = ("pixel_values", "image_position_ids", "image_grid_thw")  # what models take
SETTINGS = ("max_soft_tokens", "patch_size", "pooling_kernel_size", "merge_size",
            "temporal_patch_size", "size")  # fmt: skip


def _plain(v: Any) -> Any:
    """A processor setting as JSON (a size is a dict-like object)."""
    if v is None or isinstance(v, int | float | str | bool):
        return v
    return {k: _plain(x) for k, x in dict(v).items()} if hasattr(v, "keys") else str(v)


@dataclass
class Vision:
    processor: Any  # an image processor (Gemma4ImageProcessorPil, Qwen2VLImageProcessorPil)
    image: int  # the placeholder token, which is also each soft token
    boi: int | None  # markers around the soft tokens, when the template doesn't write
    eoi: int | None  # them (Gemma 4); None when it does (Qwen3.5)
    thumbs: ThumbStore = field(default_factory=ThumbStore)
    _counts: dict[str, int] = field(default_factory=dict, repr=False)

    def settings(self) -> dict[str, Any]:
        """What changes the tokens (for the token cache's key)."""
        p = self.processor
        return {"image": [self.image, self.boi, self.eoi],
                **{k: _plain(getattr(p, k, None)) for k in SETTINGS}}  # fmt: skip

    def picture(self, sha: str) -> Image.Image:
        return Image.open(io.BytesIO(self.thumbs.get(sha))).convert("RGB")

    def inputs(self, shas: Sequence[str]) -> dict[str, torch.Tensor]:
        """Pixel inputs for thumbnails, in order (the model's INPUTS)."""
        out = self.processor(images=[self.picture(s) for s in shas], return_tensors="pt")
        return {k: out[k] for k in INPUTS if k in out}

    def soft_tokens(self, sha: str) -> int:
        if sha not in self._counts:
            out = self.processor(images=[self.picture(sha)], return_tensors="pt")
            if "num_soft_tokens_per_image" in out:  # Gemma
                n = int(out["num_soft_tokens_per_image"][0])
            else:  # Qwen: the patch grid, merged merge_size x merge_size
                n = int(out["image_grid_thw"][0].prod()) // self.processor.merge_size**2
            self._counts[sha] = n
        return self._counts[sha]

    def expand(
        self, ids: list[int], labels: list[int], shas: Sequence[str]
    ) -> tuple[list[int], list[int]]:
        """Each placeholder in `ids` (one per thumbnail, in order) expanded to its soft
        tokens (between markers, if the template doesn't write them), none labeled."""
        if ids.count(self.image) != len(shas):
            raise ValueError(f"{ids.count(self.image)} image placeholders for {len(shas)} images")
        out_ids: list[int] = []
        out_labels: list[int] = []
        k = 0
        for t, y in zip(ids, labels, strict=True):
            if t != self.image:
                out_ids.append(t)
                out_labels.append(y)
                continue
            if y != IGNORE:
                raise ValueError("an image placeholder inside an assistant turn")
            block = [self.image] * self.soft_tokens(shas[k])
            if self.boi is not None and self.eoi is not None:
                block = [self.boi, *block, self.eoi]
            out_ids += block
            out_labels += [IGNORE] * len(block)
            k += 1
        return out_ids, out_labels


def vision_for(model: str, thumbs: ThumbStore | None = None) -> Vision | None:
    """The model's Vision, or None for a text-only model."""
    from transformers import AutoConfig, AutoImageProcessor

    cfg = AutoConfig.from_pretrained(model, cache_dir=HF_CACHE)
    if getattr(cfg, "vision_config", None) is None:
        return None
    processor = AutoImageProcessor.from_pretrained(model, cache_dir=HF_CACHE)
    # Gemma's template writes only the placeholder, so its markers come from the config;
    # Qwen's writes its own (and its config has no boi/eoi).
    boi, eoi = getattr(cfg, "boi_token_id", None), getattr(cfg, "eoi_token_id", None)
    return Vision(processor, cfg.image_token_id, boi, eoi, thumbs or ThumbStore())


def mm_token_types(ids: torch.Tensor, image: int) -> torch.Tensor:
    """1 at image soft tokens, 0 elsewhere (models with bidirectional attention over an
    image use it to find the image's span)."""
    return (ids == image).long()
