"""Thumbnails for a vision model: soft-token counts, placeholder expansion, pixel inputs.

A chat template writes one image placeholder per thumbnail (Gemma 4: `<|image|>`, after
the tool result's text). The model needs each placeholder expanded to the image's soft
tokens between begin and end markers (`<|image>` + N x `<|image|>` + `<image|>`, as
Gemma's processor does), and the thumbnails as pixel inputs, in the same order.

Only the image processor is loaded: Gemma's full processor also builds a video
processor, which needs torchvision. Thumbnails come from the content cache's ThumbStore.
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


@dataclass
class Vision:
    processor: Any  # an image processor (Gemma4ImageProcessorPil)
    image: int  # token ids: the placeholder (and soft token), begin, end
    boi: int
    eoi: int
    thumbs: ThumbStore = field(default_factory=ThumbStore)
    _counts: dict[str, int] = field(default_factory=dict, repr=False)

    def settings(self) -> dict[str, Any]:
        """What changes the tokens (for the token cache's key)."""
        p = self.processor
        keys = ("max_soft_tokens", "patch_size", "pooling_kernel_size")
        return {"image": [self.image, self.boi, self.eoi], **{k: getattr(p, k, None) for k in keys}}

    def picture(self, sha: str) -> Image.Image:
        return Image.open(io.BytesIO(self.thumbs.get(sha))).convert("RGB")

    def inputs(self, shas: Sequence[str]) -> dict[str, torch.Tensor]:
        """Pixel inputs for thumbnails, in order: pixel_values, image_position_ids."""
        out = self.processor(images=[self.picture(s) for s in shas], return_tensors="pt")
        return {k: out[k] for k in ("pixel_values", "image_position_ids")}

    def soft_tokens(self, sha: str) -> int:
        if sha not in self._counts:
            out = self.processor(images=[self.picture(sha)], return_tensors="pt")
            self._counts[sha] = int(out["num_soft_tokens_per_image"][0])
        return self._counts[sha]

    def expand(
        self, ids: list[int], labels: list[int], shas: Sequence[str]
    ) -> tuple[list[int], list[int]]:
        """Each placeholder in `ids` (one per thumbnail, in order) expanded to its soft
        tokens between markers, none of them labeled."""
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
            block = [self.boi, *[self.image] * self.soft_tokens(shas[k]), self.eoi]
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
    return Vision(processor, cfg.image_token_id, cfg.boi_token_id, cfg.eoi_token_id,
                  thumbs or ThumbStore())  # fmt: skip


def mm_token_types(ids: torch.Tensor, image: int) -> torch.Tensor:
    """1 at image soft tokens, 0 elsewhere (models with bidirectional attention over an
    image use it to find the image's span)."""
    return (ids == image).long()
