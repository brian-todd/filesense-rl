"""Build an SFT dataset: run solvers on tasks, keep what the verifiers and leak check pass.

- **One-shot (A-F):** the task's idiomatic reference script where it has one (C, D, F),
  else the oracle's explicit script; run once in the sandbox.
- **Tool episodes (G-M):** the evidence-backed policies (`solvers/grounded.py`), run in
  the sandbox. A share of content episodes (G-L) peek in image mode, so tool results
  carry thumbnails; which ones is fixed by the task id.

An example is kept only if it doesn't hard-fail, its task score is at least
MIN_TASK_SCORE, and the leak check finds nothing. Examples are deduplicated by id.

    DIR/examples.jsonl   one SFTExample per line, canonical JSON, in task order
    DIR/manifest.json    how the set was made, and what was dropped and why
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from filesense_rl.content.resolve import Resolver
from filesense_rl.content.thumbnail import ThumbStore
from filesense_rl.env.agent import Recorder, run_agents
from filesense_rl.env.episode import run_many
from filesense_rl.render.chat import episode_example, one_shot_example
from filesense_rl.render.leak import leaks
from filesense_rl.render.prompt import episode_messages, one_shot_messages
from filesense_rl.render.response import script_response
from filesense_rl.schema import EnvConfig, SFTExample, TreeSpec
from filesense_rl.solvers.grounded import VOCAB, grounded_policy
from filesense_rl.solvers.oracle import oracle_response
from filesense_rl.tasks.build import CONTENT, EPISODES, TaskRecord

DEFAULT_ROOT = Path("/data/projects/filesense-rl/sft")
MIN_TASK_SCORE = 0.7
IMAGE_SHARE = 0.25  # of content episodes (G-L) that peek in image mode


@dataclass
class Report:
    tasks: Counter[str] = field(default_factory=Counter)
    kept: Counter[str] = field(default_factory=Counter)
    dropped: Counter[tuple[str, str]] = field(default_factory=Counter)  # (family, why)

    def drop(self, family: str, why: str) -> None:
        self.dropped[(family, why)] += 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "tasks": dict(sorted(self.tasks.items())),
            "kept": dict(sorted(self.kept.items())),
            "dropped": {f"{f} {why}": n for (f, why), n in sorted(self.dropped.items())},
        }


def image_mode(task_id: str, share: float) -> bool:
    """Whether a content task's episode peeks in image mode (fixed by its id)."""
    h = int(hashlib.sha256(f"image:{task_id}".encode()).hexdigest()[:8], 16)
    return h < share * 0x1_0000_0000


def image_texts(example: SFTExample, spec: TreeSpec, resolver: Resolver) -> dict[int, str]:
    """What each image peek in `example` shows, as text (for the leak check): tool
    message index -> the peeked file's text rendering."""
    by_path = {f.path: f for f in spec.files}
    out: dict[int, str] = {}
    for i, m in enumerate(example.messages):
        if m.role != "tool" or not any(p.type == "image" for p in m.content):
            continue
        call = example.messages[i - 1].tool_calls or []
        args = call[0].function.arguments["args"] if call else []
        f = by_path.get(args[0]) if args else None
        preview = resolver(spec, f, False) if f is not None else None
        if preview is not None:
            out[i] = preview.text
    return out


def _one_shot(
    records: Sequence[TaskRecord], workers: int, image: str | None
) -> list[tuple[TaskRecord, SFTExample | None, str]]:
    replies = []
    for r in records:
        if r.reference is not None:
            replies.append(("reference", script_response(r.reference)))
        else:
            replies.append(("oracle", oracle_response(r.key, r.spec)))
    items = [(r.spec, r.key, reply) for r, (_src, reply) in zip(records, replies, strict=True)]
    out: list[tuple[TaskRecord, SFTExample | None, str]] = []
    eps = run_many(items, workers=workers, image=image)
    for r, (src, reply), e in zip(records, replies, eps, strict=True):
        if e.score.hard_fail is not None or e.score.task_score < MIN_TASK_SCORE:
            out.append((r, None, "low score"))
            continue
        ex = one_shot_example(
            task_id=r.task.id,
            family=r.task.family,
            prompt=one_shot_messages(r.task, r.spec),
            reply=reply,
            score=e.score.reward,
            source="reference" if src == "reference" else "oracle",
        )
        out.append((r, ex, ""))
    return out


def _episodes(
    records: Sequence[TaskRecord],
    *,
    workers: int,
    image: str | None,
    resolver: Resolver,
    thumbs: ThumbStore | None,
    image_share: float,
) -> list[tuple[TaskRecord, SFTExample | None, str]]:
    out: list[tuple[TaskRecord, SFTExample | None, str]] = []
    runs: dict[bool, list[tuple[TaskRecord, Recorder]]] = {False: [], True: []}
    for r in records:
        policy = grounded_policy(r)
        if policy is None:
            out.append((r, None, "no evidence"))
            continue
        images = thumbs is not None and r.task.family in CONTENT
        runs[images and image_mode(r.task.id, image_share)].append((r, Recorder(policy)))
    for images, batch in runs.items():
        if not batch:
            continue
        env = EnvConfig(peek_render="image" if images else "text")
        items = [(r.spec, r.task, r.key, rec) for r, rec in batch]
        eps = run_agents(
            items, workers=workers, image=image, env=env, resolver=resolver, thumbs=thumbs
        )
        for (r, rec), e in zip(batch, eps, strict=True):
            if e.score.hard_fail is not None or e.score.task_score < MIN_TASK_SCORE:
                out.append((r, None, "low score"))
                continue
            ex = episode_example(
                task_id=r.task.id,
                family=r.task.family,
                prompt=episode_messages(r.task, r.spec),
                actions=rec.actions,
                steps=e.steps,
                score=e.score.reward,
            )
            if leaks(ex, r.spec, VOCAB, image_texts(ex, r.spec, resolver)):
                out.append((r, None, "leak"))
                continue
            out.append((r, ex, ""))
    return out


def build(
    records: Sequence[TaskRecord],
    *,
    resolver: Resolver,
    thumbs: ThumbStore | None = None,
    image_share: float = IMAGE_SHARE,
    workers: int = 8,
    image: str | None = None,
) -> tuple[list[SFTExample], Report]:
    """Examples for `records`, in task order, deduplicated; and what happened to each."""
    report = Report()
    shot = [r for r in records if r.task.family not in EPISODES]
    tool = [r for r in records if r.task.family in EPISODES]
    results = [  # one-shot replies: hidden and internal checks only
        (r, None, "leak") if ex is not None and leaks(ex, r.spec) else (r, ex, why)
        for r, ex, why in (_one_shot(shot, workers, image) if shot else [])
    ]
    if tool:
        results += _episodes(
            tool,
            workers=workers,
            image=image,
            resolver=resolver,
            thumbs=thumbs,
            image_share=image_share,
        )
    order = {r.task.id: i for i, r in enumerate(records)}
    results.sort(key=lambda t: order[t[0].task.id])
    seen: set[str] = set()
    examples: list[SFTExample] = []
    for r, ex, why in results:
        fam = r.task.family
        report.tasks[fam] += 1
        if ex is None:
            report.drop(fam, why)
        elif ex.id in seen:
            report.drop(fam, "duplicate")
        else:
            seen.add(ex.id)
            examples.append(ex)
            report.kept[fam] += 1
    return examples, report


def save(examples: Sequence[SFTExample], out: Path, meta: dict[str, Any]) -> None:
    """Write a dataset into `out`, which must be missing or empty."""
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "examples.jsonl").open("w", encoding="utf-8") as fh:
        for ex in examples:
            line = json.dumps(
                ex.model_dump(mode="json"), sort_keys=True, separators=(",", ":"),
                ensure_ascii=False,
            )  # fmt: skip
            fh.write(line + "\n")
    manifest = {**meta, "examples": len(examples)}
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def load(path: Path) -> list[SFTExample]:
    """Read examples.jsonl (in `path`, or `path` itself)."""
    f = path / "examples.jsonl" if path.is_dir() else path
    with f.open(encoding="utf-8") as fh:
        return [SFTExample.model_validate_json(line) for line in fh if line.strip()]
