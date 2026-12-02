"""SFT: LoRA fine-tuning on an `sft build` dataset, loss on assistant turns only.

Run from the repository root (needs `uv sync --group train` and a GPU):

    uv run python -m train.sft --data /data/projects/filesense-rl/sft/<set> --max-steps 200
    uv run torchrun --nproc-per-node 8 -m train.sft --out <dir> ...   # one process per GPU

Examples with image peeks are left out for text-only models (a vision model sees their
thumbnails, from the content cache), and examples longer than --max-length tokens are
skipped (both counted in train_meta.json). Tokens are cached in
the data root (train/tokcache.py), so only the first run on a dataset tokenizes. A step
covers grad-accum x processes examples: each process sums gradients over its
grad-accum examples, one per forward pass, or with --batch-tokens grouped by length
into right-padded batches of at most that many tokens (fewer, larger passes). With
--checkpoint-above, activation checkpointing (on by default) applies only to passes
longer than that many tokens: shorter ones keep their activations, which is faster.
The adapter and train_meta.json are written to --out (in the data root by default;
required with several processes).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from filesense_rl.render.sft import load

from .dist import Dist, require_out, setup, teardown
from .model import Tokenized, assistant_loss, load_model, pad_batch, set_checkpointing
from .tokcache import tokenized
from .vision import Vision, vision_for

DEFAULT_DATA = Path("/data/projects/filesense-rl/sft/seed0-life9100-template1800-v4")
CHECKPOINTS = Path("/data/projects/filesense-rl/checkpoints")
SMALL_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="train.sft", description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--model", default=SMALL_MODEL)
    p.add_argument("--out", type=Path, help="adapter dir (default: checkpoints/sft-<time>)")
    p.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="train on the step rationales (default) or drop them",
    )
    p.add_argument("--max-length", type=int, default=12288, help="skip longer examples")
    p.add_argument("--max-steps", type=int, help="optimizer steps (default: one epoch)")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=10, help="warmup steps")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--four-bit", action="store_true", help="QLoRA (4-bit base weights)")
    p.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="recompute activations in backward (default): less memory, typically ~30%% slower",
    )
    p.add_argument(
        "--checkpoint-above",
        type=int,
        default=0,
        help="with checkpointing, apply it only to passes over this many tokens (0: all)",
    )
    p.add_argument(
        "--batch-tokens",
        type=int,
        default=0,
        help="group a step's examples into padded batches of at most this many tokens "
        "(0: one example per pass)",
    )
    p.add_argument("--families", help="comma-separated letters (default: all)")
    p.add_argument("--limit", type=int, help="use only the first N examples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10)
    return p.parse_args(argv)


class _Loss(torch.nn.Module):
    """The model with assistant_loss as its forward, so DDP sees the forward pass."""

    def __init__(self, model: Any) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, input_ids: torch.Tensor, labels: torch.Tensor, images: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        return assistant_loss(self.model, input_ids, labels, images or None)


def micro_batches(items: Sequence[Tokenized], budget: int) -> list[list[Tokenized]]:
    """A step's examples grouped for one forward pass each. With a `budget`, longest
    first, as many to a group as fit in `budget` padded tokens (rows x the longest); an
    example longer than the budget goes alone. Without, one each, in order."""
    if budget <= 0:
        return [[t] for t in items]
    groups: list[list[Tokenized]] = []
    for t in sorted(items, key=lambda t: -len(t.input_ids)):
        if groups and (len(groups[-1]) + 1) * len(groups[-1][0].input_ids) <= budget:
            groups[-1].append(t)
        else:
            groups.append([t])
    return groups


def train_loop(
    model: Any,
    data: Sequence[Tokenized],
    d: Dist,
    *,
    steps: int,
    grad_accum: int,
    lr: float,
    warmup: int,
    seed: int,
    log_every: int,
    vision: Vision | None = None,
    batch_tokens: int = 0,
    checkpoint_above: int = 0,
) -> list[float]:
    """AdamW with warmup and cosine decay; returns the loss per optimizer step.

    Every process walks the same shuffled order (one seed) and takes grad_accum
    examples per step, so a step covers d.world * grad_accum examples, and DDP
    averages the gradients: the same update one process makes with grad_accum
    multiplied by d.world. The loss is the mean of the examples' losses (each the mean
    over its labeled tokens), however they're grouped into passes (`batch_tokens`).
    With `checkpoint_above`, a model loaded with activation checkpointing uses it only
    for passes over that many padded tokens. An example's thumbnails go in as pixel
    inputs (`vision`).
    """
    from torch.nn.parallel import DistributedDataParallel

    net: torch.nn.Module = _Loss(model)
    ddp = None
    if d.world > 1:
        ddp = DistributedDataParallel(net, device_ids=[d.local_rank] if d.cuda else None)
        net = ddp
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    def lr_at(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    rng = random.Random(seed)
    order: list[int] = []

    def draw() -> int:
        """This process's example for the next micro-step (all processes draw alike)."""
        mine = -1
        for r in range(d.world):
            if not order:
                order.extend(range(len(data)))
                rng.shuffle(order)
            i = order.pop()
            mine = i if r == d.rank else mine
        return mine

    losses: list[float] = []
    t0 = time.time()
    tokens = padded = 0
    for step in range(steps):
        total = 0.0
        groups = micro_batches([data[draw()] for _ in range(grad_accum)], batch_tokens)
        for j, group in enumerate(groups):
            ids, labels = pad_batch(group, d.device)
            shas = [sha for t in group for sha in t.images]
            images = {}
            if shas:
                if vision is None:
                    raise ValueError("an example with thumbnails, and no vision model")
                images = {k: v.to(d.device) for k, v in vision.inputs(shas).items()}
            if checkpoint_above:
                set_checkpointing(model, ids.numel() > checkpoint_above)
            last = j == len(groups) - 1
            # Gradients are averaged across processes on the last pass only (processes
            # may make different numbers of passes).
            with contextlib.nullcontext() if ddp is None or last else ddp.no_sync():
                with torch.autocast(d.device.type, dtype=torch.bfloat16):
                    loss = net(ids, labels, images) * len(group) / grad_accum
                loss.backward()
            total += loss.item()
            tokens += sum(len(t.input_ids) for t in group)
            padded += ids.numel()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        losses.append(d.mean(total))
        if (step + 1) % log_every == 0 or step + 1 == steps:
            recent = losses[-log_every:]
            seen = d.total(tokens)
            mem = torch.cuda.max_memory_allocated() / 2**30 if d.cuda else 0
            if d.main:
                print(
                    f"step {step + 1}/{steps}  loss {sum(recent) / len(recent):.4f}  "
                    f"lr {sched.get_last_lr()[0]:.2e}  {seen / (time.time() - t0):.0f} tok/s  "
                    f"padding {1 - tokens / max(1, padded):.0%}  peak {mem:.1f} GiB (rank 0)",
                    flush=True,
                )
    return losses


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    d = setup()
    try:
        return _main(args, d)
    finally:
        teardown(d)


def _main(args: argparse.Namespace, d: Dist) -> int:
    require_out(args.out, d)
    out = args.out or CHECKPOINTS / f"sft-{time.strftime('%Y%m%d-%H%M%S')}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output directory is not empty: {out}")
    say = print if d.main else (lambda *_a, **_k: None)
    examples = load(args.data)
    if args.families:
        keep = set(args.families.split(","))
        examples = [e for e in examples if e.family in keep]
    skipped: Counter[str] = Counter()
    vision = vision_for(args.model)
    if vision is None:
        text_only = [e for e in examples if not e.images]
        skipped["images"] = len(examples) - len(text_only)
        examples = text_only
    examples = examples[: args.limit] if args.limit else examples

    t0 = time.time()
    store, cached = tokenized(examples, args.model, thinking=args.thinking, vision=vision, d=d)
    keep = [i for i in range(len(store)) if store.length(i) <= args.max_length]
    skipped["too long"] = len(store) - len(keep)
    data = store.subset(keep)
    families = Counter(examples[i].family for i in keep)
    how = "loaded from the cache" if cached else "tokenized"
    say(f"{how}: {len(data)} examples in {time.time() - t0:.0f}s; skipped {dict(skipped)}")
    if not data:
        raise SystemExit("no examples to train on")

    torch.manual_seed(args.seed)
    model = load_model(
        args.model,
        lora_r=args.lora_r,
        four_bit=args.four_bit,
        gradient_checkpointing=args.gradient_checkpointing,
        device=str(d.device),
    )
    model.train()
    steps = args.max_steps or math.ceil(len(data) / (args.grad_accum * d.world))
    say(f"{steps} steps of {args.grad_accum * d.world} examples on {d.world} process(es)")
    t0 = time.time()
    losses = train_loop(
        model,
        data,
        d,
        steps=steps,
        grad_accum=args.grad_accum,
        lr=args.lr,
        warmup=args.warmup,
        seed=args.seed,
        log_every=args.log_every,
        vision=vision,
        batch_tokens=args.batch_tokens,
        checkpoint_above=args.checkpoint_above if args.gradient_checkpointing else 0,
    )
    if d.main:
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out)
        meta = {
            "model": args.model,
            "data": str(args.data),
            "thinking": args.thinking,
            "examples": len(data),
            "families": dict(sorted(families.items())),
            "with_images": sum(bool(examples[i].images) for i in keep) if vision else 0,
            "skipped": dict(skipped),
            "steps": steps,
            "grad_accum": args.grad_accum,
            "processes": d.world,
            "examples_per_step": args.grad_accum * d.world,
            "lr": args.lr,
            "lora_r": args.lora_r,
            "four_bit": args.four_bit,
            "gradient_checkpointing": args.gradient_checkpointing,
            "checkpoint_above": args.checkpoint_above,
            "batch_tokens": args.batch_tokens,
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1) if d.cuda else None,
            "max_length": args.max_length,
            "first_loss": losses[0],
            "final_loss": sum(losses[-args.log_every :]) / len(losses[-args.log_every :]),
            "seconds": round(time.time() - t0),
        }
        (out / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"saved adapter to {out}")
    d.barrier()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
