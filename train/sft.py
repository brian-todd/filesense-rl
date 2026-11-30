"""SFT: LoRA fine-tuning on an `sft build` dataset, loss on assistant turns only.

Run from the repository root (needs `uv sync --group train` and a GPU):

    uv run python -m train.sft --data /data/projects/filesense-rl/sft/<set> --max-steps 200

Examples with image peeks are left out for text-only models, and examples longer than
--max-length tokens are skipped (both counted in train_meta.json). Batches are one
example (prompts are long); --grad-accum sums gradients over several. The adapter and
train_meta.json are written to --out, in the data root by default.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch

from filesense_rl.render.sft import load

from .model import assistant_loss, load_model, load_tokenizer, tokenize

DEFAULT_DATA = Path("/data/projects/filesense-rl/sft/seed0-life9100-template1800")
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
    p.add_argument("--families", help="comma-separated letters (default: all)")
    p.add_argument("--limit", type=int, help="use only the first N examples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = args.out or CHECKPOINTS / f"sft-{time.strftime('%Y%m%d-%H%M%S')}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output directory is not empty: {out}")
    examples = load(args.data)
    if args.families:
        keep = set(args.families.split(","))
        examples = [e for e in examples if e.family in keep]
    skipped: Counter[str] = Counter()
    text_only = [e for e in examples if not e.images]
    skipped["images"] = len(examples) - len(text_only)
    examples = text_only[: args.limit] if args.limit else text_only

    tok = load_tokenizer(args.model)
    t0 = time.time()
    data = []
    for e in examples:
        t = tokenize(e, tok, thinking=args.thinking)
        if len(t.input_ids) > args.max_length:
            skipped["too long"] += 1
            continue
        data.append((e.family, t))
    print(f"tokenized {len(data)} examples in {time.time() - t0:.0f}s; skipped {dict(skipped)}")
    if not data:
        raise SystemExit("no examples to train on")

    torch.manual_seed(args.seed)
    model = load_model(
        args.model, lora_r=args.lora_r, four_bit=args.four_bit, gradient_checkpointing=True
    )
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = args.max_steps or math.ceil(len(data) / args.grad_accum)

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, steps - args.warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    rng = random.Random(args.seed)
    order: list[int] = []
    device = next(model.parameters()).device
    losses: list[float] = []
    t0 = time.time()
    tokens = 0
    for step in range(steps):
        total = 0.0
        for _ in range(args.grad_accum):
            if not order:
                order = list(range(len(data)))
                rng.shuffle(order)
            _fam, t = data[order.pop()]
            ids = torch.tensor([t.input_ids], device=device)
            labels = torch.tensor([t.labels], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = assistant_loss(model, ids, labels) / args.grad_accum
            loss.backward()
            total += loss.item()
            tokens += len(t.input_ids)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        losses.append(total)
        if (step + 1) % args.log_every == 0 or step + 1 == steps:
            recent = losses[-args.log_every :]
            mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
            print(
                f"step {step + 1}/{steps}  loss {sum(recent) / len(recent):.4f}  "
                f"lr {sched.get_last_lr()[0]:.2e}  {tokens / (time.time() - t0):.0f} tok/s  "
                f"peak {mem:.1f} GiB",
                flush=True,
            )
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    meta = {
        "model": args.model,
        "data": str(args.data),
        "thinking": args.thinking,
        "examples": len(data),
        "families": dict(sorted(Counter(f for f, _ in data).items())),
        "skipped": dict(skipped),
        "steps": steps,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "four_bit": args.four_bit,
        "max_length": args.max_length,
        "first_loss": losses[0],
        "final_loss": sum(losses[-args.log_every :]) / len(losses[-args.log_every :]),
        "seconds": round(time.time() - t0),
    }
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"saved adapter to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
