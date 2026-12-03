"""Thumbnails for Qwen3.5: soft-token counts, placeholder expansion, pixel inputs.

The chat template writes `<|vision_start|><|image_pad|><|vision_end|>` per thumbnail,
after the tool result's text. The model needs each `<|image_pad|>` repeated N times
(N = the image's patch grid / merge_size^2), as its processor does, and the thumbnails
as pixel inputs (pixel_values, as patches, and image_grid_thw), in the same order.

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

INPUTS = ("pixel_values", "image_grid_thw")  # what the model takes
SETTINGS = ("patch_size", "merge_size", "temporal_patch_size", "size")


def _plain(v: Any) -> Any:
    """A processor setting as JSON (a size is a dict-like object)."""
    if v is None or isinstance(v, int | float | str | bool):
        return v
    return {k: _plain(x) for k, x in dict(v).items()} if hasattr(v, "keys") else str(v)


@dataclass
class Vision:
    processor: Any  # the image processor (Qwen2VLImageProcessorPil)
    image: int  # the placeholder token, which is also each soft token
    thumbs: ThumbStore = field(default_factory=ThumbStore)
    _counts: dict[str, int] = field(default_factory=dict, repr=False)

    def settings(self) -> dict[str, Any]:
        """What changes the tokens (for the token cache's key)."""
        p = self.processor
        return {"image": self.image, **{k: _plain(getattr(p, k, None)) for k in SETTINGS}}

    def picture(self, sha: str) -> Image.Image:
        return Image.open(io.BytesIO(self.thumbs.get(sha))).convert("RGB")

    def inputs(self, shas: Sequence[str]) -> dict[str, torch.Tensor]:
        """Pixel inputs for thumbnails, in order (the model's INPUTS)."""
        out = self.processor(images=[self.picture(s) for s in shas], return_tensors="pt")
        return {k: out[k] for k in INPUTS if k in out}

    def soft_tokens(self, sha: str) -> int:
        if sha not in self._counts:
            out = self.processor(images=[self.picture(sha)], return_tensors="pt")
            # the patch grid, merged merge_size x merge_size
            self._counts[sha] = int(out["image_grid_thw"][0].prod()) // self.processor.merge_size**2
        return self._counts[sha]

    def expand(
        self, ids: list[int], labels: list[int], shas: Sequence[str]
    ) -> tuple[list[int], list[int]]:
        """Each placeholder in `ids` (one per thumbnail, in order) expanded to its soft
        tokens, none labeled."""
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
    return Vision(processor, cfg.image_token_id, thumbs or ThumbStore())


def mm_token_types(ids: torch.Tensor, image: int) -> torch.Tensor:
    """1 at image soft tokens, 0 elsewhere (Qwen3.5 needs it for its multimodal RoPE)."""
    return (ids == image).long()
