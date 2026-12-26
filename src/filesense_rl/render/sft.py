"""Build an SFT dataset: run solvers on tasks, keep what the verifiers and leak check pass.

- **One-shot (A-F):** the task's idiomatic reference script where it has one (A-D, and
  F's explicit requests) and it scores a clean 1.0, else the oracle's reply; run once in
  the sandbox.
- **Tool episodes (G-M):** the evidence-backed policies (`solvers/grounded.py`), run in
  the sandbox with `peek_render: choice`. In a share of content episodes (G-L), fixed by
  the task id, the policy asks for thumbnails (`peek --image`), so tool results carry
  them; the rest peek text. In another share, also fixed by the task id, the episode's
  first peek is first made wrongly (`grounded.with_slip`): the error comes back, and the
  next call fixes it. The mistaken turn is kept for context with `train: false`, so
  training learns the recovery, not the mistake.

An example is kept only if it doesn't hard-fail, its task score is at least
MIN_TASK_SCORE, its episode reached an answer within the step limit, and the leak check
finds nothing. A best guess (`Answer.guess`: K's folder, when no file's content was it)
is kept whatever it scores: filtering guesses by score would keep only the lucky ones,
and teach where the key is, not the habit of answering. Examples are deduplicated by id.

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

from filesense_rl.content.resolve import Resolver, peek_shows
from filesense_rl.content.thumbnail import ThumbStore
from filesense_rl.env.agent import Answer, Recorder, run_agents
from filesense_rl.env.episode import run_many
from filesense_rl.render.chat import episode_example, one_shot_example
from filesense_rl.render.leak import leaks
from filesense_rl.render.prompt import episode_messages, one_shot_messages
from filesense_rl.render.response import script_response
from filesense_rl.schema import EnvConfig, SFTExample, TreeSpec
from filesense_rl.solvers.grounded import SLIPS, VOCAB, grounded_policy, with_slip
from filesense_rl.solvers.oracle import oracle_response
from filesense_rl.tasks.build import CONTENT, EPISODES, TaskRecord

DEFAULT_ROOT = Path("/data/projects/filesense-rl/sft")
MIN_TASK_SCORE = 0.7
IMAGE_SHARE = 0.5  # of content episodes (G-L) whose peeks ask for thumbnails
SLIP_SHARE = 0.2  # of tool episodes (G-M) that show a mistaken peek, then its fix


@dataclass
class Report:
    tasks: Counter[str] = field(default_factory=Counter)
    kept: Counter[str] = field(default_factory=Counter)
    dropped: Counter[tuple[str, str]] = field(default_factory=Counter)  # (family, why)
    slipped: Counter[str] = field(default_factory=Counter)  # kept, with a mistaken call
    guessed: Counter[str] = field(default_factory=Counter)  # kept, ending in a best guess

    def drop(self, family: str, why: str) -> None:
        self.dropped[(family, why)] += 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "tasks": dict(sorted(self.tasks.items())),
            "kept": dict(sorted(self.kept.items())),
            "dropped": {f"{f} {why}": n for (f, why), n in sorted(self.dropped.items())},
            "slipped": dict(sorted(self.slipped.items())),
            "guessed": dict(sorted(self.guessed.items())),
        }


def _hash32(tag: str, task_id: str) -> int:
    return int(hashlib.sha256(f"{tag}:{task_id}".encode()).hexdigest()[:8], 16)


def image_mode(task_id: str, share: float) -> bool:
    """Whether a content task's episode peeks in image mode (fixed by its id)."""
    return _hash32("image", task_id) < share * 0x1_0000_0000


def slip_kind(task_id: str, share: float) -> str | None:
    """The kind of slip (one of grounded.SLIPS) a task's episode shows, if any (fixed by
    its id)."""
    h = _hash32("slip", task_id)
    return SLIPS[h % len(SLIPS)] if h < share * 0x1_0000_0000 else None


def image_texts(example: SFTExample, spec: TreeSpec, resolver: Resolver) -> dict[int, str]:
    """What each image peek in `example` shows as text, for the leak check: tool message
    index -> the lines a page thumbnail draws ("" for a photo, whose thumbnail shows no
    text)."""
    by_path = {f.path: f for f in spec.files}
    out: dict[int, str] = {}
    for i, m in enumerate(example.messages):
        if m.role != "tool" or not any(p.type == "image" for p in m.content):
            continue
        call = example.messages[i - 1].tool_calls or []
        args = call[0].function.arguments["args"] if call else []
        f = by_path.get(args[-1]) if args else None  # after --image
        text = peek_shows(resolver, spec, f, True) if f is not None else None
        if text:
            out[i] = text
    return out


Result = tuple[
    int, TaskRecord, SFTExample | None, str
]  # (record index, record, example, why dropped)


def _one_shot(
    records: Sequence[tuple[int, TaskRecord]], workers: int, image: str | None
) -> list[Result]:
    """Replies with the task's reference script (idiomatic shell) where it scores a clean
    1.0, else the oracle's explicit one."""
    refs = [(i, r) for i, r in records if r.reference is not None]
    ref_eps = run_many(
        [(r.spec, r.key, script_response(r.reference or "")) for _i, r in refs],
        workers=workers,
        image=image,
    )
    # A clean reference's run is its result; the rest run once, with the oracle's reply.
    done = {i: e for (i, _r), e in zip(refs, ref_eps, strict=True) if e.score.reward == 1.0}
    rest = [(i, r) for i, r in records if i not in done]
    rest_replies = {i: oracle_response(r.key, r.spec) for i, r in rest}
    rest_eps = run_many(
        [(r.spec, r.key, rest_replies[i]) for i, r in rest], workers=workers, image=image
    )
    episodes = {**done, **{i: e for (i, _r), e in zip(rest, rest_eps, strict=True)}}
    out: list[Result] = []
    for i, r in records:
        e = episodes[i]
        if i in done:
            src, reply = "reference", script_response(r.reference or "")
        else:
            src, reply = "oracle", rest_replies[i]
        if e.score.hard_fail is not None or e.score.task_score < MIN_TASK_SCORE:
            out.append((i, r, None, "low score"))
            continue
        ex = one_shot_example(
            task_id=r.task.id,
            family=r.task.family,
            prompt=one_shot_messages(r.task, r.spec),
            reply=reply,
            score=e.score.reward,
            source="reference" if src == "reference" else "oracle",
        )
        # One-shot replies get the hidden and internal checks only.
        out.append((i, r, None, "leak") if leaks(ex, r.spec) else (i, r, ex, ""))
    return out


def _episodes(
    records: Sequence[tuple[int, TaskRecord]],
    *,
    workers: int,
    image: str | None,
    resolver: Resolver,
    thumbs: ThumbStore | None,
    image_share: float,
    slip_share: float,
) -> list[Result]:
    out: list[Result] = []
    batch: list[tuple[int, TaskRecord, Recorder]] = []
    for i, r in records:
        images = thumbs is not None and r.task.family in CONTENT
        images = images and image_mode(r.task.id, image_share)
        # The policy must know what this episode's peeks will show.
        policy = grounded_policy(r, resolver, image=images)
        if policy is None:
            out.append((i, r, None, "no evidence"))
            continue
        if (kind := slip_kind(r.task.id, slip_share)) is not None:
            policy = with_slip(policy, r, kind)
        batch.append((i, r, Recorder(policy)))
    # The model chooses: a peek shows text unless it asks for a thumbnail.
    env = EnvConfig(peek_render="choice" if thumbs is not None else "text")
    items = [(r.spec, r.task, r.key, rec) for _i, r, rec in batch]
    if items:
        eps = run_agents(
            items, workers=workers, image=image, env=env, resolver=resolver, thumbs=thumbs
        )
        for (i, r, rec), e in zip(batch, eps, strict=True):
            done = bool(rec.actions) and isinstance(rec.actions[-1], Answer)
            if not done or len(rec.actions) != len(e.steps) + 1:
                out.append((i, r, None, "step limit"))  # cut off before its answer
                continue
            final = rec.actions[-1]
            guess = isinstance(final, Answer) and final.guess
            low = e.score.task_score < MIN_TASK_SCORE and not guess
            if e.score.hard_fail is not None or low:
                out.append((i, r, None, "low score"))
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
                out.append((i, r, None, "leak"))
                continue
            out.append((i, r, ex, "guess" if guess else ""))
    return out


def build(
    records: Sequence[TaskRecord],
    *,
    resolver: Resolver,
    thumbs: ThumbStore | None = None,
    image_share: float = IMAGE_SHARE,
    slip_share: float = SLIP_SHARE,
    workers: int = 8,
    image: str | None = None,
) -> tuple[list[SFTExample], Report]:
    """Examples for `records`, in task order, deduplicated; and what happened to each."""
    report = Report()
    indexed = list(enumerate(records))
    shot = [(i, r) for i, r in indexed if r.task.family not in EPISODES]
    tool = [(i, r) for i, r in indexed if r.task.family in EPISODES]
    results = _one_shot(shot, workers, image) if shot else []
    if tool:
        results += _episodes(
            tool,
            workers=workers,
            image=image,
            resolver=resolver,
            thumbs=thumbs,
            image_share=image_share,
            slip_share=slip_share,
        )
    results.sort(key=lambda t: t[0])
    seen: set[str] = set()
    examples: list[SFTExample] = []
    for _i, r, ex, why in results:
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
            if not all(m.train for m in ex.messages):
                report.slipped[fam] += 1
            if why == "guess":
                report.guessed[fam] += 1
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
