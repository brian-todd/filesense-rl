"""The small end-to-end config (PLAN.md Phase 9): base eval, SFT, eval, GRPO, eval.

    uv run python -m train.small [--sft-steps 60] [--grpo-steps 10] [--eval-limit N]

On the 0.5B stand-in (Qwen2.5-0.5B-Instruct) and one small GPU. Eval sets are made
with seeds of their own if they don't exist yet (`tasks gen`): in-distribution life and
template trees, and life trees in the held-out naming style. Writes each stage's
outputs and a summary.md comparing the three models to --out.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

from filesense_rl.cli import main as filesense

from .sft import CHECKPOINTS, DEFAULT_DATA

TASKS = Path("/data/projects/filesense-rl/tasks")
EVAL_SETS = {  # name: tasks gen arguments
    "eval-id-life": ["--n", "26", "--seed", "9000", "--trees", "life-small", "--split", "train"],
    "eval-id-template": ["--n", "12", "--seed", "9001", "--split", "train"],
    "eval-kebab-life": ["--n", "26", "--seed", "9002", "--trees", "life-small",
                        "--split", "held-out"],
}  # fmt: skip


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="train.small", description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--out", type=Path)
    p.add_argument("--sft-steps", type=int, default=60)
    p.add_argument("--sft-grad-accum", type=int, default=4)
    p.add_argument("--grpo-steps", type=int, default=10)
    p.add_argument("--eval-limit", type=int, help="first N tasks of each eval set")
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", action="store_true", help="skip stages already done in --out")
    return p.parse_args(argv)


DONE = {  # a stage is done once this file exists in its directory
    "eval-base": "results.jsonl",
    "sft": "train_meta.json",
    "eval-sft": "results.jsonl",
    "grpo": "grpo_meta.json",
    "eval-grpo": "results.jsonl",
}


def eval_sets() -> list[Path]:
    dirs = []
    for name, gen_args in EVAL_SETS.items():
        d = TASKS / name
        if not (d / "tasks.jsonl").exists():
            assert filesense(["tasks", "gen", *gen_args, "--out", str(d)]) == 0
        dirs.append(d)
    return dirs


def summary(stages: dict[str, Path]) -> str:
    acc: dict[tuple[str, str, str], list[float]] = defaultdict(list)  # (stage, set, family)
    for stage, d in stages.items():
        for line in (d / "results.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            acc[(stage, r["set"], r["family"])].append(r["task_score"])
            acc[(stage, r["set"], "all")].append(r["task_score"])
    names = list(stages)
    lines = ["# Small config: accuracy (mean task score) by stage", ""]
    for s in sorted({k[1] for k in acc}):
        lines += [f"## {s}", "", "| family | " + " | ".join(names) + " |",
                  "| --- |" + " ---: |" * len(names)]  # fmt: skip
        fams = [*sorted({k[2] for k in acc if k[1] == s} - {"all"}), "all"]
        for f in fams:
            cells = []
            for n in names:
                xs = acc.get((n, s, f), [])
                cells.append(f"{sum(xs) / len(xs):.3f}" if xs else "-")
            lines.append(f"| {f} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from eval.report import main as report

    from .grpo import main as grpo
    from .sft import main as sft

    args = parse_args(argv)
    out = args.out or CHECKPOINTS / f"small-{time.strftime('%Y%m%d-%H%M%S')}"
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise SystemExit(f"output directory is not empty: {out} (use --resume)")
    out.mkdir(parents=True, exist_ok=True)
    sets = [str(d) for d in eval_sets()]
    limit = ["--limit", str(args.eval_limit)] if args.eval_limit else []
    think = ["--thinking" if args.thinking else "--no-thinking"]
    t0 = time.time()

    def stage(name: str) -> bool:
        """Whether to run stage `name` (with --resume, a finished one is skipped; an
        unfinished one starts over)."""
        d = out / name
        if args.resume and (d / DONE[name]).exists():
            print(f"== {name}: done already", flush=True)
            return False
        if d.exists():
            shutil.rmtree(d)
        print(f"== {name} ({time.time() - t0:.0f}s)", flush=True)
        return True

    if stage("eval-base"):
        report(["--tasks", *sets, *limit, *think, "--out", str(out / "eval-base")])
    if stage("sft"):
        steps = ["--max-steps", str(args.sft_steps), "--grad-accum", str(args.sft_grad_accum)]
        sft(["--data", str(args.data), *steps, *think, "--out", str(out / "sft")])
    if stage("eval-sft"):
        report(["--tasks", *sets, *limit, *think, "--adapter", str(out / "sft"),
                "--out", str(out / "eval-sft")])  # fmt: skip
    if stage("grpo"):
        grpo(["--adapter", str(out / "sft"), "--max-steps", str(args.grpo_steps),
              "--out", str(out / "grpo")])  # fmt: skip
    if stage("eval-grpo"):
        report(["--tasks", *sets, *limit, *think, "--adapter", str(out / "grpo"),
                "--out", str(out / "eval-grpo")])  # fmt: skip
    text = summary({"base": out / "eval-base", "sft": out / "eval-sft", "grpo": out / "eval-grpo"})
    (out / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"done in {time.time() - t0:.0f}s: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
