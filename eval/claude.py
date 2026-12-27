"""Eval a Claude model on the same task sets, prompts, sandbox, and verifier as our model.

Run from the repository root (needs `uv sync --inexact --group claude`, Docker, and
`ANTHROPIC_API_KEY`; this is the one script that calls the network):

    uv run python -m eval.claude --tasks /data/projects/filesense-rl/tasks/<eval-set> ... \\
        [--model claude-sonnet-5-6] [--effort medium] [--limit 26]

Only the policy changes: `evaluate` (eval/report.py) runs every task as for our model,
with `Claude` in place of its Generator. Claude gets the same system prompt, task prompt,
and tool-result text (`history`: "read budget exhausted", the stuck rule's "answer now").
Tool calls go through the API's own tool use (one call per turn, the tools a family
gets), not Qwen's text format, so formatting isn't what's measured; a reply with no tool
call is the answer, as for our model. Peeks show text, as in our model's eval. Thinking
is always on for these models; `--effort` sets how much. The API has no temperature, so
runs vary a little. A refusal (rare) is an empty answer, counted in usage.json; the
server-side fallback (`fallbacks: "default"`) usually answers instead.

Episodes run in parallel threads (`--parallel`), each with its own sandboxes. Results go
to --out as results.jsonl and report.md, as from eval/report.py, plus usage.json: tokens
by kind and their cost at list prices. Rows are appended to rows.jsonl as they are
scored (removed once merged), so an interrupted run keeps what it finished.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from filesense_rl.env.agent import Action, Answer, ToolCall
from filesense_rl.schema import EnvConfig, StepResult
from train.chat import history

from .report import EVAL_ROOT, evaluate, report

DEFAULT_MODEL = "claude-sonnet-5-6"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# List prices, $ per million tokens: input, output, cache write (5 minutes), cache read.
PRICES = {"claude-sonnet-5-6": (2.00, 10.00, 2.50, 0.10)}


def claude_tool(spec: dict[str, Any]) -> dict[str, Any]:
    """One of our tool definitions (chat-template form) as the API takes it."""
    f = spec["function"]
    return {"name": f["name"], "description": f["description"], "input_schema": f["parameters"]}


def _split(prompt: Sequence[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """A prompt's system text (the API's top-level `system`) and its other messages."""
    system = "\n\n".join(m["content"] for m in prompt if m["role"] == "system")
    return system, [dict(m) for m in prompt if m["role"] != "system"]


class SharedQueue:
    """0, 1, 2, ... handed out across threads, each number once (`evaluate`'s queue)."""

    def __init__(self) -> None:
        self._next, self._lock = 0, threading.Lock()

    def take(self) -> int:
        with self._lock:
            self._next += 1
            return self._next - 1


@dataclass
class Claude:
    """A Claude model behind the Generator interface `evaluate` uses: `one_shot`,
    `policy`, `counts`, and `vision` (None: peeks show text). One per thread."""

    client: Any  # anthropic.Anthropic, or a stand-in in tests
    model: str = DEFAULT_MODEL
    effort: str = "medium"
    max_tokens: int = 16000
    vision: None = None
    replies: int = field(default=0, init=False)
    new_tokens: int = field(default=0, init=False)
    capped: int = field(default=0, init=False)  # stopped at max_tokens
    refusals: int = field(default=0, init=False)
    usage: Counter[str] = field(default_factory=Counter, init=False)

    def _create(self, system: str, messages: list[dict[str, Any]], tools: list | None) -> Any:
        kw: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": messages,
            "thinking": {"type": "adaptive", "display": "summarized"},  # for transcripts
            "output_config": {"effort": self.effort},
            "cache_control": {"type": "ephemeral"},  # an episode resends its history
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }
        if tools:
            kw["tools"] = tools
            kw["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
        r = self.client.beta.messages.create(**kw)
        u = r.usage
        for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                  "cache_read_input_tokens"):  # fmt: skip
            self.usage[k] += getattr(u, k, 0) or 0
        self.replies += 1
        self.new_tokens += u.output_tokens or 0
        self.capped += r.stop_reason == "max_tokens"
        self.refusals += r.stop_reason == "refusal"
        return r

    def counts(self) -> tuple[int, int, int]:
        """(replies, tokens generated, replies cut off at max_tokens) so far."""
        return self.replies, self.new_tokens, self.capped

    def one_shot(self, prompt: list[dict[str, Any]]) -> str:
        """A one-shot reply (a bash script or a question): its text, thinking left out."""
        system, messages = _split(prompt)
        text = _text(self._create(system, messages, None)).strip()
        return text + "\n" if text else ""

    def policy(
        self,
        prompt: list[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
        max_steps: int = EnvConfig().max_steps,
    ):
        """A tool-episode policy: the prompt, then each turn as the API returned it
        (thinking included, unchanged) with its call's result as our model sees it."""
        system, opening = _split(prompt)
        specs = [claude_tool(t) for t in tools]
        turns: list[tuple[Any, str]] = []  # each call's response content and tool_use id
        calls: list[ToolCall] = []

        def act(steps: list[StepResult]) -> Action:
            del turns[len(steps) :], calls[len(steps) :]
            msgs = history(prompt, calls, steps, thinking=False, limit=max_steps)
            results = [m["content"] for m in msgs if m["role"] == "tool"]
            messages = list(opening)
            for (content, use_id), result in zip(turns, results, strict=True):
                messages.append({"role": "assistant", "content": content})
                block = {"type": "tool_result", "tool_use_id": use_id, "content": result}
                messages.append({"role": "user", "content": [block]})
            r = self._create(system, messages, specs)
            action, use_id = _action(r)
            if isinstance(action, ToolCall) and use_id is not None:
                turns.append((r.content, use_id))
                calls.append(action)
            return action

        return act


def _text(r: Any) -> str:
    return "".join(b.text for b in r.content if b.type == "text")


def _action(r: Any) -> tuple[Action, str | None]:
    """A response as the action it takes (its tool call, or its text as the answer) and
    the call's tool_use id. A refused or cut-off reply is its text, maybe none."""
    why = "\n".join(b.thinking for b in r.content if b.type == "thinking" and b.thinking)
    text = _text(r).strip()
    use = next((b for b in r.content if b.type == "tool_use"), None)
    if use is not None and r.stop_reason == "tool_use":
        args = use.input.get("args") if isinstance(use.input, dict) else None
        if isinstance(args, list) and all(isinstance(a, str) for a in args):
            return ToolCall(use.name, args, why or text or None), use.id
    return Answer(text + "\n" if text else "", why or None), None


def cost(usage: Counter[str], model: str) -> float | None:
    """Dollars at list prices, or None for a model without prices here."""
    if model not in PRICES:
        return None
    p_in, p_out, p_write, p_read = PRICES[model]
    return (usage["input_tokens"] * p_in + usage["output_tokens"] * p_out
            + usage["cache_creation_input_tokens"] * p_write
            + usage["cache_read_input_tokens"] * p_read) / 1e6  # fmt: skip


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="eval.claude", description=__doc__.split("\n\n")[0])
    p.add_argument("--tasks", type=Path, nargs="+", required=True, help="task set dirs")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--limit", type=int, help="first N tasks of each set")
    p.add_argument("--families", help="comma-separated letters (default: all)")
    p.add_argument("--parallel", type=int, default=8, help="episodes at once")
    p.add_argument("--workers", type=int, default=2, help="sandboxes per thread, one-shot")
    p.add_argument("--max-tokens", type=int, default=16000)
    p.add_argument("--out", type=Path, help="default: eval/<model>-<effort>-<time>")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import anthropic  # the optional claude group

    args = parse_args(argv)
    out = args.out or EVAL_ROOT / f"{args.model}-{args.effort}-{time.strftime('%Y%m%d-%H%M%S')}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    client = anthropic.Anthropic(max_retries=8)
    gens = [Claude(client, args.model, args.effort, args.max_tokens) for _ in range(args.parallel)]
    fams = set(args.families.split(",")) if args.families else None
    lock, rows, t0 = threading.Lock(), [], time.time()
    with (out / "rows.jsonl").open("a", encoding="utf-8") as fh:

        def sink(row: dict) -> None:
            with lock:
                fh.write(json.dumps(row, sort_keys=True, default=str) + "\n")
                fh.flush()

        for task_dir in args.tasks:
            queue = SharedQueue()
            with ThreadPoolExecutor(args.parallel) as pool:
                futures = [pool.submit(evaluate, g, task_dir, args.limit, args.workers,
                                       families=fams, transcripts=True, sink=sink,
                                       queue=queue) for g in gens]  # fmt: skip
                for f in futures:
                    rows += f.result()
            print(f"{task_dir.name}: {len(rows)} tasks so far ({time.time() - t0:.0f}s)",
                  flush=True)  # fmt: skip
    order = {t.name: k for k, t in enumerate(args.tasks)}
    rows.sort(key=lambda r: (order[r["set"]], r["task_id"]))
    with (out / "results.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True, default=str) + "\n")
    usage: Counter[str] = sum((g.usage for g in gens), Counter())
    spent = cost(usage, args.model)
    meta = {"model": args.model, "effort": args.effort, "max_tokens": args.max_tokens,
            "tasks": len(rows), "replies": sum(g.replies for g in gens),
            "capped": sum(g.capped for g in gens), "refusals": sum(g.refusals for g in gens),
            "usage": dict(usage), "dollars": None if spent is None else round(spent, 2),
            "seconds": round(time.time() - t0)}  # fmt: skip
    (out / "usage.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    text = report(rows, f"Eval: {args.model} (effort {args.effort})")
    (out / "report.md").write_text(text + "\n", encoding="utf-8")
    (out / "rows.jsonl").unlink()  # merged into results.jsonl
    print(text)
    print(json.dumps(meta, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
