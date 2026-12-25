"""GRPO on one-shot bash tasks (A-F), rewarded by the sandbox verifiers.

The model writes one bash script per task; each script runs in its own sandbox and the
verifier's reward is the RL reward (hard fails at -1). Run from the repository root,
usually from an SFT adapter:

    uv run python -m train.grpo --adapter /data/projects/filesense-rl/checkpoints/<sft> \\
        --max-steps 20
    uv run torchrun --nproc-per-node 8 -m train.grpo --out <dir> ...   # one process per GPU

Tasks are generated on template trees, on the train split, with their own seed (not the
SFT or eval seeds). Prompts longer than --max-prompt-tokens are left out, to fit small
GPUs. The adapter, the reward per step, and grpo_meta.json are written to --out (required
with several processes), and an adapter every --save-every steps to <out>/checkpoint-<step>
(the last 2 kept; training doesn't resume from them). On several GPUs, TRL spreads each
step's prompt groups over the processes, and each process runs its own completions'
sandboxes (--workers each).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from filesense_rl.env.episode import run_many
from filesense_rl.env.image import ensure_image
from filesense_rl.render.prompt import one_shot_messages
from filesense_rl.tasks.build import METADATA, generate
from filesense_rl.tasks.splits import SPLITS

from .chat import open_thought, parse_reply
from .dist import from_env, local_device, require_out
from .model import load_model, load_tokenizer
from .sft import BASE_MODEL, CHECKPOINTS


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="train.grpo", description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="the chat template's thinking mode, as in SFT and eval",
    )
    p.add_argument("--adapter", type=Path, help="start from this (SFT) LoRA adapter")
    p.add_argument("--out", type=Path, help="adapter dir (default: checkpoints/grpo-<time>)")
    p.add_argument("--tasks", type=int, default=512, help="tasks generated (before filtering)")
    p.add_argument("--seed", type=int, default=7000, help="task seed (not SFT's or eval's)")
    p.add_argument("--families", default=",".join(METADATA))
    p.add_argument("--max-prompt-tokens", type=int, default=4096)
    p.add_argument("--max-completion", type=int, default=512)
    p.add_argument("--num-generations", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2, help="prompt groups per step")
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--beta", type=float, default=0.0, help="KL weight (0: no reference model)")
    p.add_argument("--lora-r", type=int, default=16, help="LoRA rank when no --adapter")
    p.add_argument("--workers", type=int, default=8, help="parallel sandboxes")
    p.add_argument(
        "--save-every",
        type=int,
        default=25,
        help="also save the adapter every N steps, keeping the last 2 (0: only at the end)",
    )
    return p.parse_args(argv)


def save_args(every: int) -> dict[str, Any]:
    """GRPOConfig's saving: <out>/checkpoint-<step> every `every` steps, the last 2 kept,
    so a run that dies late still leaves an adapter. The final one goes to <out> itself."""
    if every <= 0:
        return {"save_strategy": "no"}
    return {"save_strategy": "steps", "save_steps": every, "save_total_limit": 2}


def completion_text(completion: Any, opened: str = "") -> str:
    """A completion's reply text (conversational or plain), thinking removed. `opened`:
    the thought the prompt left open, which the completion continues (`open_thought`)."""
    text = completion[-1]["content"] if isinstance(completion, list) else str(completion)
    action = parse_reply(text, opened)
    return getattr(action, "text", "")


def main(argv: list[str] | None = None) -> int:
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    args = parse_args(argv)
    d = from_env()  # TRL (through accelerate) joins the process group itself
    require_out(args.out, d)
    out = args.out or CHECKPOINTS / f"grpo-{time.strftime('%Y%m%d-%H%M%S')}"
    tok = load_tokenizer(args.model)
    records, rows = [], []
    opened = ""  # the thought every prompt leaves open (the same template for all)
    families = args.families.split(",")
    for r in generate(args.seed, args.tasks, families, "template", SPLITS["train"]):
        prompt = one_shot_messages(r.task, r.spec)
        text = str(
            tok.apply_chat_template(
                prompt, tokenize=False, add_generation_prompt=True, enable_thinking=args.thinking
            )
        )
        opened = open_thought(text)
        if len(tok(text, add_special_tokens=False).input_ids) > args.max_prompt_tokens:
            continue
        rows.append({"prompt": prompt, "task": len(records)})
        records.append(r)
    if d.main:
        print(f"{len(records)} of {args.tasks} tasks fit in {args.max_prompt_tokens} prompt tokens")
    image = ensure_image()

    def sandbox_reward(prompts, completions, task, **_kw) -> list[float | None]:
        items = [
            (records[i].spec, records[i].key, completion_text(c, opened))
            for i, c in zip(task, completions, strict=True)
        ]
        return [e.score.reward for e in run_many(items, workers=args.workers, image=image)]

    model = load_model(
        args.model,
        adapter=args.adapter,
        lora_r=args.lora_r,
        gradient_checkpointing=True,
        device=local_device(),
    )
    if args.adapter is None and d.main:
        model.print_trainable_parameters()
    cfg = GRPOConfig(
        output_dir=str(out),
        # One sequence per forward pass (prompts are long); a step accumulates over
        # grad_accum groups of num_generations completions.
        per_device_train_batch_size=1,
        num_generations=args.num_generations,
        gradient_accumulation_steps=args.num_generations * args.grad_accum,
        steps_per_generation=args.num_generations,  # generate one group at a time
        max_completion_length=args.max_completion,
        chat_template_kwargs={"enable_thinking": args.thinking},
        learning_rate=args.lr,
        max_steps=args.max_steps,
        beta=args.beta,
        bf16=True,
        gradient_checkpointing=True,
        # Every LoRA weight is used in every forward pass (DDP confirmed it on 2 GPUs),
        # so skip DDP's per-step search for unused ones.
        ddp_find_unused_parameters=False,
        logging_steps=1,
        **save_args(args.save_every),
        report_to="none",
        seed=args.seed,
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=sandbox_reward,
        args=cfg,
        train_dataset=Dataset.from_list(rows),
        processing_class=tok,
    )
    t0 = time.time()
    trainer.train()
    trainer.save_model(str(out))
    if not trainer.is_world_process_zero():
        return 0
    curve = [
        {"step": h["step"], "reward": h["reward"]}
        for h in trainer.state.log_history
        if "reward" in h
    ]
    meta = {
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "tasks": len(records),
        "families": families,
        "trees": "template",
        "max_steps": args.max_steps,
        "num_generations": args.num_generations,
        "processes": d.world,
        "lr": args.lr,
        "beta": args.beta,
        "save_every": args.save_every,
        "reward_curve": curve,
        "seconds": round(time.time() - t0),
    }
    (out / "grpo_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    first = sum(c["reward"] for c in curve[:5]) / max(1, len(curve[:5]))
    last = sum(c["reward"] for c in curve[-5:]) / max(1, len(curve[-5:]))
    print(f"reward {first:.3f} (first 5 steps) -> {last:.3f} (last 5); saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
