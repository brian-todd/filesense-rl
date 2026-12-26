"""Multi-turn tool episodes: a policy calls tools, then answers in text.

A policy sees the steps so far and returns the next action: a `ToolCall` (run through
`ToolEnv`, so read_mode, the read budget, and the step limit apply) or an `Answer`, which
ends the episode. At the step limit, or once the episode is stuck (`stuck`: a peek
refused for the spent budget, or one call made REPEATS times in a row), the policy gets one
last turn, in which only an answer counts; an episode that loses its sandbox ends with no
answer. The sandbox starts
on the first tool call, so a policy that answers at once (the oracle, a metadata
baseline) needs no Docker.

How a model writes a tool call is the chat template's business (train/chat.py); here actions
are plain values. The reward is the verifier's score of the final tree and answer, minus
`peek_cost` per peek, `step_cost` per tool call, and `error_cost` per call that failed or
was refused (hard fails stay at their penalty).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, replace

from filesense_rl.content.resolve import Resolver, no_content
from filesense_rl.content.thumbnail import ThumbStore
from filesense_rl.env.docker import DockerSandbox
from filesense_rl.env.tools import BUDGET_EXHAUSTED, ToolEnv
from filesense_rl.rewards.verify import Outcome, Score, score, untouched
from filesense_rl.schema import AnswerKey, EnvConfig, RewardConfig, StepResult, Task, TreeSpec


@dataclass(frozen=True)
class ToolCall:
    tool: str
    args: list[str]
    why: str | None = None  # the rationale an SFT trajectory shows (not run)
    mistake: bool = False  # a demonstrated slip: shown in SFT, left out of the loss


@dataclass(frozen=True)
class Answer:
    text: str
    why: str | None = None
    guess: bool = False  # a best guess on too little evidence: SFT keeps it whatever it scores


Action = ToolCall | Answer
Policy = Callable[[list[StepResult]], Action]


class Recorder:
    """Wraps a policy and keeps every action it returns, in order (for rendering the
    episode: one action per step, then the answer)."""

    def __init__(self, policy: Policy) -> None:
        self.policy = policy
        self.actions: list[Action] = []

    def __call__(self, steps: list[StepResult]) -> Action:
        action = self.policy(steps)
        self.actions.append(action)
        return action


@dataclass(frozen=True)
class AgentEpisode:
    score: Score
    outcome: Outcome
    steps: list[StepResult]
    answer: str | None  # None if the episode ended without one

    @property
    def peeks(self) -> int:
        return sum(s.peeked for s in self.steps)


REPEATS = 3  # the same call this many times in a row ends an episode


def stuck(steps: list[StepResult]) -> bool:
    """Whether an episode is going nowhere, so its next turn must answer: its last call was
    a peek refused for the spent budget, or the last REPEATS calls were the same call.
    (Small models loop: a peek of one file 39 times, or past the budget, never answering.)"""
    if not steps:
        return False
    last = steps[-1]
    if last.refused is not None and last.refused.startswith(BUDGET_EXHAUSTED):
        return True
    tail = steps[-REPEATS:]
    return len(tail) == REPEATS and all((s.tool, s.argv) == (last.tool, last.argv) for s in tail)


def env_for(task: Task, base: EnvConfig | None = None) -> EnvConfig:
    """The environment a task runs in: `base` with the task's read mode and budget."""
    return (base or EnvConfig()).model_copy(
        update={"read_mode": task.read_mode, "read_budget": task.read_budget}
    )


def costs(steps: list[StepResult], cfg: RewardConfig) -> float:
    peeks = sum(s.peeked for s in steps)
    errors = sum(not s.ok for s in steps)
    return cfg.peek_cost * peeks + cfg.step_cost * len(steps) + cfg.error_cost * errors


def run_agent(
    spec: TreeSpec,
    task: Task,
    key: AnswerKey,
    policy: Policy,
    *,
    env: EnvConfig | None = None,
    rewards: RewardConfig | None = None,
    resolver: Resolver = no_content,
    thumbs: ThumbStore | None = None,
    image: str | None = None,
) -> AgentEpisode:
    cfg = env_for(task, env)
    rewards = rewards or RewardConfig()
    steps: list[StepResult] = []
    answer: str | None = None
    with ExitStack() as stack:
        tools: ToolEnv | None = None
        while len(steps) < cfg.max_steps:
            action = policy(list(steps))
            if isinstance(action, Answer):
                answer = action.text
                break
            if tools is None:
                sandbox = stack.enter_context(DockerSandbox(spec, cfg, image=image))
                tools = ToolEnv(sandbox, resolver, thumbs)
            steps.append(tools.call(action.tool, list(action.args)))
            if tools.done or stuck(steps):
                break
        if answer is None and (tools is None or tools.sandbox.alive):
            last = policy(list(steps))  # out of steps, or stuck: time to answer
            answer = last.text if isinstance(last, Answer) else None
        if tools is None:
            outcome = untouched(spec)
        elif not tools.sandbox.alive:
            outcome = Outcome(state=None, ids={}, ran_script=True)
        else:
            state, ids = tools.sandbox.snapshot_with_ids()
            outcome = Outcome(state=state, ids=ids, ran_script=True)
    outcome = replace(outcome, stdout=answer or "")
    s = score(spec, key, outcome, rewards)
    if s.hard_fail is None:
        s = replace(s, reward=s.reward - costs(steps, rewards))
    return AgentEpisode(s, outcome, steps, answer)


def run_agents(
    items: Iterable[tuple[TreeSpec, Task, AnswerKey, Policy]],
    *,
    workers: int = 8,
    **kw,
) -> list[AgentEpisode]:
    """Run episodes concurrently (each in its own sandbox); results keep input order."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_agent, s, t, k, p, **kw) for s, t, k, p in items]
        return [f.result() for f in futures]
