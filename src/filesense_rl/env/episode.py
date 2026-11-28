"""One-shot episodes: a response in, a score out.

The reply is parsed; a script runs in a fresh sandbox of the task's tree; the verifier
scores what's left. Replies without a script (no-ops and clarifying questions) never
start a sandbox. `run_many` scores a batch on a thread pool, one sandbox per episode:
the same call a GRPO reward function makes.
"""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from filesense_rl.env.tools import run_script
from filesense_rl.render.response import parse_response
from filesense_rl.rewards.verify import Outcome, Score, score, untouched
from filesense_rl.schema import AnswerKey, EnvConfig, RewardConfig, StepResult, TreeSpec


@dataclass(frozen=True)
class Episode:
    score: Score
    outcome: Outcome
    step: StepResult | None  # None when no script ran


def run_one_shot(
    spec: TreeSpec,
    key: AnswerKey,
    response: str,
    *,
    env: EnvConfig | None = None,
    rewards: RewardConfig | None = None,
    image: str | None = None,
) -> Episode:
    reply = parse_response(response)
    if reply.script is None:
        outcome = untouched(spec, asked_question=reply.asks_question)
        return Episode(score(spec, key, outcome, rewards), outcome, None)
    res = run_script(spec, reply.script, env, image=image)
    outcome = Outcome(
        state=res.state,
        ids=res.ids,
        stdout=res.step.stdout,
        ran_script=True,
        failed=res.step.timed_out or res.step.exit_code != 0,
    )
    return Episode(score(spec, key, outcome, rewards), outcome, res.step)


def run_many(
    items: Iterable[tuple[TreeSpec, AnswerKey, str]],
    *,
    workers: int = 8,
    env: EnvConfig | None = None,
    rewards: RewardConfig | None = None,
    image: str | None = None,
) -> list[Episode]:
    """Run episodes concurrently (each in its own sandbox); results keep input order."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(run_one_shot, s, k, r, env=env, rewards=rewards, image=image)
            for s, k, r in items
        ]
        return [f.result() for f in futures]
