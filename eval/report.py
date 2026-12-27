"""Eval: run a model (with an optional adapter) on saved task sets and report.

Run from the repository root (needs `uv sync --group train`, a GPU, and Docker):

    uv run python -m eval.report --tasks /data/projects/filesense-rl/tasks/<eval-set> ... \\
        --adapter /data/projects/filesense-rl/checkpoints/<run>

One-shot tasks (A-F) get one greedy reply, run once in the sandbox; tool episodes (G-M)
run turn by turn through the environment, each reply parsed into a tool call or the
answer. The report gives, per task set (in-distribution, held-out naming style ...), the
mean task score ("accuracy"), what doing nothing would score, and reward per family,
and for tool episodes the task score by how many files were peeked. A vision model
chooses each peek's view (`peek_render: choice`: text, or a thumbnail with `peek --image`)
and the report counts the thumbnails it asked for; a text-only model's peeks show text.
Results go to --out as results.jsonl and report.md.

On several GPUs, start it with torchrun (one process per GPU, --out required): the
processes take tasks from a shared queue, and the first writes the merged report.
Each process also appends its rows to rank-<n>.jsonl in --out as it goes (removed once
merged), so a run that dies keeps what it finished.

    uv run torchrun --nproc-per-node 8 -m eval.report --tasks ... --out <dir>
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any, Protocol

from filesense_rl.content.resolve import Content
from filesense_rl.env.agent import AgentEpisode, Answer, Recorder, ToolCall, run_agent
from filesense_rl.env.episode import run_many
from filesense_rl.env.image import ensure_image
from filesense_rl.env.tools import IMAGE_FLAG
from filesense_rl.render.chat import tools_for
from filesense_rl.render.prompt import episode_messages, one_shot_messages
from filesense_rl.rewards.verify import score as verify_score
from filesense_rl.rewards.verify import untouched
from filesense_rl.schema import EnvConfig
from filesense_rl.tasks.build import EPISODES, TaskRecord
from filesense_rl.tasks.store import load_task_set
from train.dist import Dist, Queue, require_out, setup, teardown
from train.model import Generator, load_model, load_tokenizer
from train.sft import BASE_MODEL
from train.vision import vision_for

EVAL_ROOT = Path("/data/projects/filesense-rl/eval")
PEEK_BUCKETS = ((0, 0), (1, 1), (2, 2), (3, 4), (5, 8))
TRANSCRIPT_CHARS = 2000  # of each tool result kept in a transcript
# How long a finished process waits for the others at the end. Tasks are shared as
# processes free up, but one long episode (40 steps of full-length replies: half an
# hour) can still finish well after the rest; torch's default timeout is too short.
GATHER_TIMEOUT = timedelta(hours=6)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="eval.report", description=__doc__.split("\n\n")[0])
    p.add_argument("--tasks", type=Path, nargs="+", required=True, help="task set dirs")
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--limit", type=int, help="first N tasks of each set")
    p.add_argument("--families", help="comma-separated letters (default: all)")
    p.add_argument(
        "--transcripts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep each reply (one-shot), or each tool call with its reasoning and the "
        "answer (episodes)",
    )
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--max-prompt-tokens", type=int, default=16384)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, help="default: eval/<adapter or model>-<time>")
    return p.parse_args(argv)


def bucket(peeks: int) -> str:
    for lo, hi in PEEK_BUCKETS:
        if lo <= peeks <= hi:
            return str(lo) if lo == hi else f"{lo}-{hi}"
    return f">{PEEK_BUCKETS[-1][1]}"


class Model(Protocol):
    """What `evaluate` needs from a model: our Generator, or eval/claude.py's Claude."""

    vision: Any  # a vision model's thumbnails, or None (peeks show text)

    def counts(self) -> tuple[int, int, int]: ...
    def one_shot(self, prompt: list[dict[str, str]]) -> str: ...
    def policy(self, prompt: list[dict[str, str]], tools: Any, max_steps: int) -> Any: ...


def evaluate(
    gen: Model,
    task_dir: Path,
    limit: int | None,
    workers: int,
    d: Dist | None = None,
    *,
    families: set[str] | None = None,
    transcripts: bool = False,
    sink: Callable[[dict], None] | None = None,
    queue: Any = None,
) -> list[dict]:
    """This process's part of a task set. Processes take tasks from a shared queue as
    they free up, tool episodes (the long ones) first; `queue` (anything with `take()`)
    replaces the processes' queue, e.g. to share a set among threads. `sink` gets each
    row as it is scored. Each row has its cost: seconds, replies, tokens generated, and
    replies cut off at the token limit."""
    d = d or Dist()
    records = load_task_set(task_dir)
    if families:
        records = [r for r in records if r.task.family in families]
    records = records[:limit]
    order = sorted(range(len(records)), key=lambda i: records[i].task.family not in EPISODES)
    queue = queue or Queue(d, f"eval/{task_dir}")
    image = ensure_image()
    resolver = Content()
    vision = gen.vision  # a vision model chooses text or a thumbnail per peek
    env = EnvConfig(peek_render="choice") if vision else EnvConfig()
    thumbs = vision.thumbs if vision else None
    rows: list[dict] = []
    # One-shot replies (with their cost), run together at the end.
    shot: list[tuple[TaskRecord, str, dict]] = []

    def done(row: dict) -> None:
        rows.append(row)
        if sink is not None:
            sink(row)

    while (k := queue.take()) < len(order):
        r = records[order[k]]
        t, before = time.time(), gen.counts()
        if r.task.family not in EPISODES:
            reply = gen.one_shot(one_shot_messages(r.task, r.spec))
            shot.append((r, reply, _cost(gen, before, t)))
            continue
        prompt = episode_messages(r.task, r.spec, env.max_steps)
        policy = Recorder(gen.policy(prompt, tools_for(r.task.family), env.max_steps))
        e = run_agent(r.spec, r.task, r.key, policy, env=env, resolver=resolver,
                      thumbs=thumbs, image=image)  # fmt: skip
        row = _row(task_dir, r, e.score, peeks=e.peeks, steps=len(e.steps))
        row["image_peeks"] = sum(st.peeked and st.argv[:1] == [IMAGE_FLAG] for st in e.steps)
        row |= _cost(gen, before, t)
        if transcripts:
            row["transcript"] = _transcript(e, policy.actions)
        done(row)
    items = [(r.spec, r.key, reply) for r, reply, _ in shot]
    runs = run_many(items, workers=workers, image=image)
    for (r, reply, cost), e in zip(shot, runs, strict=True):
        row = _row(task_dir, r, e.score, peeks=0, steps=0) | cost
        if transcripts:
            row["transcript"] = {"reply": reply}
        done(row)
    return rows


def _cost(gen: Model, before: tuple[int, int, int], t: float) -> dict:
    """What a task cost since `before` (gen.counts()) and time `t`: generation time
    (and, for episodes, the tool calls)."""
    replies, tokens, capped = (a - b for a, b in zip(gen.counts(), before, strict=True))
    return {"seconds": round(time.time() - t, 1), "replies": replies,
            "new_tokens": tokens, "capped": capped}  # fmt: skip


def _transcript(e: AgentEpisode, actions: list[ToolCall | Answer]) -> dict:
    """An episode's tool calls (each with its reasoning and the start of its result),
    and its last turn: the answer, or a tool call past the step limit."""
    calls = [a for a in actions if isinstance(a, ToolCall)]
    last = actions[-1] if len(actions) > len(e.steps) else None
    return {
        "steps": [{"why": a.why, "tool": st.tool, "argv": st.argv, "exit": st.exit_code,
                   "stdout": st.stdout[:TRANSCRIPT_CHARS], "stderr": st.stderr[:200],
                   "image": st.image}
                  for a, st in zip(calls, e.steps, strict=False)],
        "answer": e.answer,
        "last_why": last.why if last is not None else None,
        "last_was_call": isinstance(last, ToolCall),
    }  # fmt: skip


def _row(task_dir: Path, r, score, *, peeks: int, steps: int) -> dict:
    return {
        "set": task_dir.name,
        "task_id": r.task.id,
        "family": r.task.family,
        "ambiguous": r.key.ambiguous,
        "task_score": score.task_score,
        # What leaving the tree untouched scores: M's composite starts well above 0, so
        # accuracy alone can't show whether a model did anything.
        "do_nothing": verify_score(r.spec, r.key, untouched(r.spec)).task_score,
        "reward": score.reward,
        "hard_fail": score.hard_fail,
        "side_effects": score.side_effects,
        "details": score.details,
        "peeks": peeks,
        "steps": steps,
    }


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _line(name: str, xs: list[dict]) -> str:
    acc = _mean([x["task_score"] for x in xs])
    noop = _mean([x.get("do_nothing", float("nan")) for x in xs])
    reward = _mean([x["reward"] for x in xs])
    fails = sum(bool(x["hard_fail"]) for x in xs)
    return f"| {name} | {len(xs)} | {acc:.3f} | {noop:.3f} | {reward:.3f} | {fails} |"


def report(rows: list[dict], title: str) -> str:
    lines = [f"# {title}", ""]
    for name in sorted({r["set"] for r in rows}):
        mine = [r for r in rows if r["set"] == name]
        lines += [
            f"## {name} ({len(mine)} tasks)",
            "",
            "| family | tasks | accuracy | do nothing | reward | hard fails |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        by: dict[str, list[dict]] = defaultdict(list)
        for r in mine:
            by[r["family"]].append(r)
        for fam in sorted(by):
            xs = by[fam]
            lines.append(_line(fam, xs))
        lines.append(_line("all", mine))
        tool = [r for r in mine if r["family"] in EPISODES]
        if tool:
            lines += ["", "Tool episodes by files peeked:", "", "| peeks | tasks | accuracy |",
                      "| --- | ---: | ---: |"]  # fmt: skip
            peeked: dict[str, list[float]] = defaultdict(list)
            for r in tool:
                peeked[bucket(r["peeks"])].append(r["task_score"])
            order = [bucket(lo) for lo, _ in PEEK_BUCKETS] + [f">{PEEK_BUCKETS[-1][1]}"]
            for b in order:
                if b in peeked:
                    lines.append(f"| {b} | {len(peeked[b])} | {_mean(peeked[b]):.3f} |")
            asked = sum(r.get("image_peeks", 0) for r in tool)
            lines += ["", f"Peeks that asked for a thumbnail: {asked} of "
                      f"{sum(r['peeks'] for r in tool)}."]  # fmt: skip
        lines += _cost_lines(mine)
        lines.append("")
    return "\n".join(lines)


def _cost_lines(rows: list[dict]) -> list[str]:
    """Time, and replies cut off at the token limit (rows from before costs were kept
    have none)."""
    rows = [r for r in rows if "seconds" in r]
    if not rows:
        return []
    slow = max(rows, key=lambda r: r["seconds"])
    return ["", f"Time: {sum(r['seconds'] for r in rows) / 60:.0f} GPU-minutes; slowest: "
            f"{slow['task_id']} ({slow['family']}, {slow['seconds'] / 60:.1f} min, "
            f"{slow['replies']} replies). Replies cut off at the token limit: "
            f"{sum(r['capped'] for r in rows)} of {sum(r['replies'] for r in rows)}."]  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    d = setup(timeout=GATHER_TIMEOUT)
    try:
        return _main(args, d)
    finally:
        teardown(d)


def _main(args: argparse.Namespace, d: Dist) -> int:
    require_out(args.out, d)
    label = args.adapter.name if args.adapter else args.model.split("/")[-1]
    out = args.out or EVAL_ROOT / f"{label}-{time.strftime('%Y%m%d-%H%M%S')}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output directory is not empty: {out}")
    d.barrier()  # every process has checked before any writes its rows
    out.mkdir(parents=True, exist_ok=True)
    part = out / f"rank-{d.rank}.jsonl"
    tok = load_tokenizer(args.model)
    model = load_model(args.model, adapter=args.adapter, device=str(d.device))
    model.eval()
    gen = Generator(
        model,
        tok,
        thinking=args.thinking,
        max_new_tokens=args.max_new_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
        vision=vision_for(args.model),
    )
    t0 = time.time()
    rows: list[dict] = []
    with part.open("a", encoding="utf-8") as fh:

        def sink(row: dict) -> None:
            fh.write(json.dumps(row, sort_keys=True, default=str) + "\n")
            fh.flush()

        for task_dir in args.tasks:
            fams = set(args.families.split(",")) if args.families else None
            rows += evaluate(gen, task_dir, args.limit, args.workers, d, families=fams,
                             transcripts=args.transcripts, sink=sink)  # fmt: skip
            print(f"[rank {d.rank}] {task_dir.name}: {len(rows)} tasks so far "
                  f"({time.time() - t0:.0f}s)", flush=True)  # fmt: skip
    rows = [r for p in d.gather(rows) for r in p]
    if not d.main:
        return 0
    order = {t.name: k for k, t in enumerate(args.tasks)}
    rows.sort(key=lambda r: (order[r["set"]], r["task_id"]))
    with (out / "results.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True, default=str) + "\n")
    title = f"Eval: {args.model}" + (f" + {args.adapter.name}" if args.adapter else "")
    text = report(rows, title)
    (out / "report.md").write_text(text + "\n", encoding="utf-8")
    for p in out.glob("rank-*.jsonl"):  # merged into results.jsonl
        p.unlink()
    print(text)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
