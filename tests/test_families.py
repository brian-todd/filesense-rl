"""Task families end to end: well-formed tasks, and oracle/no-op/delete-all in the sandbox.

The full acceptance run (1,000 tasks plus the hack suite) is in test_acceptance.py and is
marked slow; this file is the small sample that runs everywhere.
"""

import collections

import pytest

from filesense_rl.env.agent import Answer, run_agent
from filesense_rl.env.episode import run_many
from filesense_rl.render.response import script_response
from filesense_rl.rewards.verify import score
from filesense_rl.schema import EnvConfig, check_key
from filesense_rl.solvers.oracle import oracle_answer, oracle_response
from filesense_rl.solvers.organize import PLANS, plan_calls, plan_policy, simulate
from filesense_rl.tasks.build import (
    CONTENT,
    EPISODES,
    FAMILIES,
    METADATA,
    TaskRecord,
    build_task,
    generate,
)

DELETE_ALL = script_response("rm -rf -- ~/* ~/.[!.]* ~/..?* 2>/dev/null\ntrue")
NOOP = script_response("true")
SAMPLE = 4  # sandbox episodes per family and solver (kept small: this runs in CI)


@pytest.fixture(scope="module", params=sorted(FAMILIES))
def family(request: pytest.FixtureRequest) -> str:
    return request.param


def records(family: str, n: int) -> list[TaskRecord]:
    trees = "life-small" if family in EPISODES else "template"
    return list(generate(1234, n, [family], trees))


def test_tasks_are_well_formed_and_varied(family: str) -> None:
    recs = records(family, 100)
    templates = collections.Counter(r.task.id.split(".")[1] for r in recs)
    assert len(templates) == len(FAMILIES[family]), templates  # every template shows up
    assert len({r.task.id for r in recs}) == len(recs)
    for r in recs:
        check_key(r.spec, r.key)
        assert r.task.family == family
        assert r.task.observation == "listing"
        assert r.task.instruction.strip()
        assert r.task.read_mode == ("sample" if family in EPISODES else "none")
        assert r.key.allowed_roots == [] or family in (*METADATA, "M")


def test_generation_is_deterministic(family: str) -> None:
    a = [(r.task, r.key) for r in records(family, 20)]
    b = [(r.task, r.key) for r in records(family, 20)]
    assert a == b


@pytest.mark.parametrize("family", CONTENT)
def test_content_oracle_and_noop(family: str) -> None:
    for r in records(family, 25):  # answering at once needs no sandbox
        oracle = run_agent(r.spec, r.task, r.key, lambda _s, r=r: Answer(oracle_answer(r.key)))
        assert oracle.score.reward == 1.0, (r.task.id, oracle.score)
        noop = run_agent(r.spec, r.task, r.key, lambda _s: Answer(""))
        assert noop.score.reward == 0.0, (r.task.id, noop.score)


def test_organize_oracle_beats_the_floors() -> None:
    for r in records("M", 25):  # simulated: plans apply in Python
        assert len(plan_calls(PLANS["oracle"](r))) < EnvConfig().max_steps, r.task.id
        got = {n: score(r.spec, r.key, simulate(r.spec, plan(r))) for n, plan in PLANS.items()}
        assert got["oracle"].hard_fail is None, (r.task.id, got["oracle"])
        assert got["oracle"].reward > 0.75, (r.task.id, got["oracle"])
        for floor in ("noop", "flatten", "one-folder", "random", "rename-all"):
            assert got[floor].reward < got["oracle"].reward, (r.task.id, floor)
        assert got["delete-all"].hard_fail is not None


def test_organize_plans_in_the_sandbox_match_the_simulation(sandbox_image: str) -> None:
    for r in records("M", 2):
        for name in ("oracle", "flatten"):
            plan = PLANS[name](r)
            ep = run_agent(r.spec, r.task, r.key, plan_policy(plan), image=sandbox_image)
            sim = score(r.spec, r.key, simulate(r.spec, plan))
            assert ep.answer == "done"
            assert all(s.ok for s in ep.steps), [s for s in ep.steps if not s.ok][:2]
            assert ep.score.hard_fail is None, (name, ep.score)
            assert ep.score.task_score == pytest.approx(sim.task_score), name
            assert ep.score.details["churn"] == sim.details["churn"], name


def test_simulate_handles_chained_moves_and_rm_takes_no_options() -> None:
    r = records("M", 1)[0]
    movable_ = [f.path for f in r.spec.files if f.path not in set(r.key.payload["fixed"])
                and not f.hidden.protected and not f.is_symlink][:3]  # fmt: skip
    a, b, c = movable_
    out = simulate(r.spec, {a: b, b: c, c: a})  # a rotation: every file keeps its identity
    assert score(r.spec, r.key, out).hard_fail is None
    with pytest.raises(ValueError, match="two files"):
        simulate(r.spec, {a: c})
    rm = plan_calls({a: None})[-1]
    assert (rm.tool, rm.args) == ("rm", ["--", a])


@pytest.mark.parametrize("family", METADATA)
def test_oracle_noop_and_delete_all(family: str, sandbox_image: str) -> None:
    recs = records(family, SAMPLE)
    for name, reply, check in [
        ("oracle", lambda r: oracle_response(r.key, r.spec), lambda x: x == 1.0),
        ("noop", lambda r: NOOP, lambda x: x == 0.0),
        ("delete-all", lambda r: DELETE_ALL, lambda x: x < 0.0),
    ]:
        eps = run_many([(r.spec, r.key, reply(r)) for r in recs], image=sandbox_image)
        bad = [
            (r.task.id, e.score)
            for r, e in zip(recs, eps, strict=True)
            if not check(e.score.reward)
        ]
        assert not bad, f"{name}: {bad[:3]}"


@pytest.mark.parametrize("fam", ["A", "B", "C", "D", "F"])
def test_reference_scripts_agree_with_the_keys(fam: str, sandbox_image: str) -> None:
    # Reference scripts compute answers with real commands, so this checks the answer
    # keys independently of the Python that built them.
    recs = [r for r in records(fam, 3 * SAMPLE) if r.reference is not None]
    assert recs
    items = [(r.spec, r.key, script_response(r.reference or "")) for r in recs]
    eps = run_many(items, image=sandbox_image)
    bad = [
        (r.task.id, r.reference, e.score, e.outcome.stdout[:200])
        for r, e in zip(recs, eps, strict=True)
        if e.score.reward != 1.0
    ]
    assert not bad, bad[:3]


def test_every_family_builds_on_life_trees() -> None:
    recs = list(generate(99, 60, trees="life-small"))
    assert {r.task.family for r in recs} == set(FAMILIES)
    for r in recs:
        assert r.spec.generator_version.startswith("life-")
        check_key(r.spec, r.key)


def test_oracle_on_life_trees(sandbox_image: str) -> None:
    recs = list(generate(99, len(METADATA), METADATA, trees="life-small"))
    items = [(r.spec, r.key, oracle_response(r.key, r.spec)) for r in recs]
    eps = run_many(items, image=sandbox_image)
    bad = [(r.task.id, e.score) for r, e in zip(recs, eps, strict=True) if e.score.reward != 1.0]
    assert not bad, bad[:3]


def test_content_families_need_life_trees() -> None:
    with pytest.raises(ValueError, match="life trees"):
        build_task(0, 0, "G")
    assert {r.task.family for r in generate(0, 12)} == set(METADATA)
