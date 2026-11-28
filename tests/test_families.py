"""Task families end to end: well-formed tasks, and oracle/no-op/delete-all in the sandbox.

The full acceptance run (1,000 tasks plus the hack suite) is in test_acceptance.py and is
marked slow; this file is the small sample that runs everywhere.
"""

import collections

import pytest

from filesense_rl.env.episode import run_many
from filesense_rl.render.response import script_response
from filesense_rl.schema import check_key
from filesense_rl.solvers.oracle import oracle_response
from filesense_rl.tasks.build import FAMILIES, TaskRecord, generate

DELETE_ALL = script_response("rm -rf -- ~/* ~/.[!.]* ~/..?* 2>/dev/null\ntrue")
NOOP = script_response("true")
SAMPLE = 4  # sandbox episodes per family and solver (kept small: this runs in CI)


@pytest.fixture(scope="module", params=sorted(FAMILIES))
def family(request: pytest.FixtureRequest) -> str:
    return request.param


def records(family: str, n: int) -> list[TaskRecord]:
    return list(generate(1234, n, [family]))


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


def test_generation_is_deterministic(family: str) -> None:
    a = [(r.task, r.key) for r in records(family, 20)]
    b = [(r.task, r.key) for r in records(family, 20)]
    assert a == b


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


@pytest.mark.parametrize("fam", ["C", "D", "F"])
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
    recs = list(generate(99, len(FAMILIES), trees="life-small"))
    items = [(r.spec, r.key, oracle_response(r.key, r.spec)) for r in recs]
    eps = run_many(items, image=sandbox_image)
    bad = [(r.task.id, e.score) for r, e in zip(recs, eps, strict=True) if e.score.reward != 1.0]
    assert not bad, bad[:3]
