"""The small end-to-end config: base eval, SFT, eval, GRPO, eval.

    uv run python -m train.small [--sft-steps 60] [--grpo-steps 10] [--eval-limit N]
    uv run python -m train.small --gpus 8 --out <dir> ...   # each stage under torchrun

On Qwen3.5-0.8B, on one small GPU or several. Eval sets are made
with seeds of their own if they don't exist yet (`tasks gen`): in-distribution life and
template trees, and life trees in the held-out naming style. Writes each stage's
outputs and a summary.md comparing the three models to --out.
"""

from __future__ import annotations

import argparse
import importlib
import json
import shlex
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from filesense_rl.cli import main as filesense

from .sft import BASE_MODEL, CHECKPOINTS, DEFAULT_DATA

TASKS = Path("/data/projects/filesense-rl/tasks")
# name: tasks gen arguments. 6 tasks per family (the first 2 per family were the sets of
# the first runs, "eval-id-life" and so on: tasks are generated per index). Deterministic,
# so each machine makes its own.
EVAL_SETS = {
    "eval-id-life-78": ["--n", "78", "--seed", "9000", "--trees", "life-small",
                        "--split", "train"],
    "eval-id-template-36": ["--n", "36", "--seed", "9001", "--split", "train"],
    "eval-kebab-life-78": ["--n", "78", "--seed", "9002", "--trees", "life-small",
                           "--split", "held-out"],
}  # fmt: skip


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="train.small", description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--model", default=BASE_MODEL, help="e.g. Qwen/Qwen3.5-2B")
    p.add_argument("--out", type=Path)
    p.add_argument("--sft-steps", type=int, default=60)
    p.add_argument("--sft-grad-accum", type=int, default=4)
    p.add_argument("--grpo-steps", type=int, default=10)
    p.add_argument("--eval-limit", type=int, help="first N tasks of each eval set")
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", action="store_true", help="skip stages already done in --out")
    p.add_argument(
        "--gpus",
        type=int,
        default=0,
        help="run each stage with torchrun on N GPUs (default: in this process)",
    )
    p.add_argument("--sft-extra", default="", help='more train.sft args, e.g. "--max-length 16384"')
    p.add_argument("--grpo-extra", default="", help='more train.grpo args, e.g. "--tasks 2048"')
    p.add_argument(
        "--base-eval",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="evaluate the untrained model too (slow for a model that thinks at length)",
    )
    p.add_argument(
        "--eval-extra",
        default="",
        help='more eval.report args, e.g. "--families A,G --max-new-tokens 256"',
    )
    return p.parse_args(argv)


DONE = {  # a stage is done once this file exists in its directory
    "eval-base": "results.jsonl",
    "sft": "train_meta.json",
    "eval-sft": "results.jsonl",
    "grpo": "grpo_meta.json",
    "eval-grpo": "results.jsonl",
}


def clear_stage(d: Path) -> None:
    """Delete an unfinished stage's directory, so it starts over, but never one holding
    checkpoints (GRPO's checkpoint-<step>): those may be all that's left of a long run."""
    if not d.exists():
        return
    kept = sorted(p.name for p in d.glob("checkpoint-*"))
    if kept:
        raise SystemExit(
            f"{d} is unfinished but holds {', '.join(kept)}: copy them somewhere safe and "
            "delete the directory to run the stage again"
        )
    shutil.rmtree(d)


def eval_sets() -> list[Path]:
    dirs = []
    for name, gen_args in EVAL_SETS.items():
        d = TASKS / name
        if not (d / "manifest.json").exists():  # written last: the set is complete
            if d.exists():
                raise SystemExit(f"{d} is an incomplete task set (a failed run?); delete it")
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


def launch(module: str, argv: list[str], gpus: int) -> None:
    """Run `module`'s main: in this process, or with torchrun on `gpus` GPUs."""
    if not gpus:
        if importlib.import_module(module).main(argv) != 0:
            raise SystemExit(f"{module} failed")
        return
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           f"--nproc-per-node={gpus}", "-m", module, *argv]  # fmt: skip
    print("$ " + shlex.join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = args.out or CHECKPOINTS / f"small-{time.strftime('%Y%m%d-%H%M%S')}"
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise SystemExit(f"output directory is not empty: {out} (use --resume)")
    out.mkdir(parents=True, exist_ok=True)
    sets = [str(d) for d in eval_sets()]
    limit = ["--limit", str(args.eval_limit)] if args.eval_limit else []
    think = ["--thinking" if args.thinking else "--no-thinking"]
    model = ["--model", args.model]
    t0 = time.time()

    def stage(name: str) -> bool:
        """Whether to run stage `name` (with --resume, a finished one is skipped; an
        unfinished one starts over)."""
        d = out / name
        if args.resume and (d / DONE[name]).exists():
            print(f"== {name}: done already", flush=True)
            return False
        clear_stage(d)
        print(f"== {name} ({time.time() - t0:.0f}s)", flush=True)
        return True

    def report(*a: str) -> None:
        launch("eval.report", ["--tasks", *sets, *limit, *think, *model, *a,
                               *shlex.split(args.eval_extra)], args.gpus)  # fmt: skip

    if args.base_eval and stage("eval-base"):
        report("--out", str(out / "eval-base"))
    if stage("sft"):
        steps = ["--max-steps", str(args.sft_steps), "--grad-accum", str(args.sft_grad_accum)]
        launch("train.sft", ["--data", str(args.data), *steps, *think, *model,
                             "--out", str(out / "sft"), *shlex.split(args.sft_extra)],
               args.gpus)  # fmt: skip
    if stage("eval-sft"):
        report("--adapter", str(out / "sft"), "--out", str(out / "eval-sft"))
    if stage("grpo"):
        launch("train.grpo", ["--adapter", str(out / "sft"), "--max-steps", str(args.grpo_steps),
                              *think, *model, "--out", str(out / "grpo"),
                              *shlex.split(args.grpo_extra)], args.gpus)  # fmt: skip
    if stage("eval-grpo"):
        report("--adapter", str(out / "grpo"), "--out", str(out / "eval-grpo"))
    evals = {"base": out / "eval-base", "sft": out / "eval-sft", "grpo": out / "eval-grpo"}
    text = summary({k: d for k, d in evals.items() if (d / "results.jsonl").exists()})
    (out / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"done in {time.time() - t0:.0f}s: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
