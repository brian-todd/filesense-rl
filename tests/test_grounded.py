"""Evidence-backed oracle policies (families G-M): they score well, stay in budget, claim
nothing they haven't shown, and never leak."""

from pathlib import Path

import pytest

from filesense_rl.content.resolve import Content
from filesense_rl.env.agent import Answer, Recorder, ToolCall, run_agents
from filesense_rl.render.chat import episode_example
from filesense_rl.render.leak import leaks
from filesense_rl.render.prompt import episode_messages
from filesense_rl.schema import EnvConfig, GroupingPayload, StepResult
from filesense_rl.solvers.grounded import VOCAB, _a, _probs, grounded_policy, staged
from filesense_rl.tasks.build import EPISODES, TaskRecord, build_task
from filesense_rl.tasks.evidence import READ_BUDGET, link

PER_FAMILY = 6
MIN_TASK_SCORE = 0.7


def test_probabilities_sum_to_one() -> None:
    for n in (2, 3, 4, 7):
        opts = [f"o{i}" for i in range(n)]
        lines = _probs(opts, "o1", 0.9).splitlines()
        ps = {line.split()[0]: float(line.split()[1]) for line in lines}
        assert abs(sum(ps.values()) - 1) < 1e-9
        assert max(ps, key=ps.__getitem__) == "o1"


def test_article() -> None:
    assert _a("invoice") == "an invoice"
    assert _a("tax_form") == "a tax_form"


def test_staged_plans_after_its_first_calls() -> None:
    seen: list[int] = []

    def rest(steps: list[StepResult]):
        seen.append(len(steps))
        return [ToolCall("ls", []), Answer("done")]

    policy = staged([ToolCall("peek", ["a"])], rest)
    step = StepResult(index=0, tool="peek", argv=["a"], stdout="", stderr="", exit_code=0)
    assert policy([]) == ToolCall("peek", ["a"])
    assert policy([step]) == ToolCall("ls", [])
    assert policy([step, step]) == Answer("done")
    assert seen == [1]  # planned once, from the first calls' results


@pytest.fixture(scope="module")
def episodes(sandbox_image: str, tmp_path_factory: pytest.TempPathFactory):
    records: list[TaskRecord] = []
    for fam in EPISODES:
        i = 0
        while sum(r.task.family == fam for r in records) < PER_FAMILY:
            r = build_task(5150, i, fam, "life-small")
            i += 1
            if grounded_policy(r) is not None:
                records.append(r)
    recorders = [Recorder(p) for r in records if (p := grounded_policy(r)) is not None]
    resolver = Content(Path(tmp_path_factory.mktemp("content")))  # synthetic text only
    items = [(r.spec, r.task, r.key, rec) for r, rec in zip(records, recorders, strict=True)]
    eps = run_agents(items, resolver=resolver, image=sandbox_image)
    return list(zip(records, recorders, eps, strict=True))


def test_scores_budget_and_no_leaks(episodes) -> None:
    limit = EnvConfig().max_steps
    for r, rec, e in episodes:
        assert e.score.hard_fail is None, r.task.id
        assert e.score.task_score >= MIN_TASK_SCORE, (r.task.id, e.score)
        assert e.peeks <= READ_BUDGET
        assert len(e.steps) < limit
        assert all(s.ok for s in e.steps), (r.task.id, [s for s in e.steps if not s.ok])
        assert isinstance(rec.actions[-1], Answer)
        assert all(a.why for a in rec.actions if a is not rec.actions[-1] or r.task.family != "M")
        ex = episode_example(
            task_id=r.task.id,
            family=r.task.family,
            prompt=episode_messages(r.task, r.spec),
            actions=rec.actions,
            steps=e.steps,
            score=e.score.reward,
        )
        assert leaks(ex, r.spec, VOCAB) == [], r.task.id


def test_organize_moves_only_tied_files(episodes) -> None:
    for r, _rec, e in episodes:
        if r.task.family != "M":
            continue
        payload = r.key.typed_payload()
        assert isinstance(payload, GroupingPayload)
        by_path = {f.path: f for f in r.spec.files}
        events = {ev.id: ev for ev in r.spec.events}
        peeked = {s.argv[0] for s in e.steps if s.peeked}
        moved = {a for s in e.steps if s.tool == "mv" for a in s.argv if a in by_path}
        bundled = {p for b in payload.bundles for p in b}
        for p in moved - bundled:
            k = link(r.spec, by_path[p], events[by_path[p].hidden.event_id or ""])
            assert k in ("path", "date") or (k == "content" and p in peeked), (r.task.id, p, k)


def test_answers_claim_only_shown_files(episodes) -> None:
    """H and J name a file only if its name says so or the episode peeked it."""
    for r, rec, e in episodes:
        if r.task.family not in ("H", "J"):
            continue
        final = rec.actions[-1]
        assert isinstance(final, Answer)
        peeked = {s.argv[0] for s in e.steps if s.peeked}
        by_path = {f.path: f for f in r.spec.files}
        events = {ev.id: ev for ev in r.spec.events}
        for p in final.text.splitlines():
            if r.task.family == "H":
                k = link(r.spec, by_path[p], events[by_path[p].hidden.event_id or ""])
                assert k in ("path", "date") or p in peeked, (r.task.id, p)
            else:
                from filesense_rl.solvers.heuristic import PERSONAL, guess_type

                assert guess_type(p) in PERSONAL or p in peeked, (r.task.id, p)
