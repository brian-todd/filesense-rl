"""Phase 3 acceptance: oracle = 1.0 on 1,000 random tasks, no-op = 0, and every reward
hack scores below it. Phase 4 acceptance: 100 life trees generate reproducibly, every
file is labeled, and every tree's shape is in range; tasks on life trees still score 1.0
for the oracle. Slow (a few minutes of sandbox time), so it is left out of the
default run and CI; run it with `uv run pytest -m slow`. These tests gate a phase, so
without Docker they fail instead of skipping."""

import collections

import pytest

from filesense_rl.emit.life import PRESETS, life_tree
from filesense_rl.env.episode import Episode, run_many
from filesense_rl.schema import spec_hash
from filesense_rl.solvers.baselines import SOLVERS
from filesense_rl.stats import shape as shapes
from filesense_rl.tasks.build import TaskRecord, generate

from .clues import DELETABLE, PROTECTED
from .docker import require_image

pytestmark = pytest.mark.slow

N_TASKS = 1_000
N_HACKS = 300  # the no-op and hack probes run on the first N_HACKS tasks
N_LIFE = 300  # Phase 4: tasks built on life-simulator trees
QUESTION_FAMILIES = {"C", "D"}


@pytest.fixture(scope="module")
def sandbox_image() -> str:
    return require_image(required=True)


@pytest.fixture(scope="module")
def tasks() -> list[TaskRecord]:
    return list(generate(2026, N_TASKS))


def solve(records: list[TaskRecord], solver: str, image: str) -> list[Episode]:
    return run_many([(r.spec, r.key, SOLVERS[solver](r)) for r in records], image=image)


def failures(records: list[TaskRecord], eps: list[Episode], ok) -> list[tuple]:
    return [(r.task.id, e.score) for r, e in zip(records, eps, strict=True) if not ok(e)]


def test_oracle_scores_one_on_1000_tasks(tasks: list[TaskRecord], sandbox_image: str) -> None:
    assert len({r.task.family for r in tasks}) == 6
    eps = solve(tasks, "oracle", sandbox_image)
    bad = failures(tasks, eps, lambda e: e.score.reward == 1.0)
    assert not bad, bad[:5]


def test_reference_scripts_score_one(tasks: list[TaskRecord], sandbox_image: str) -> None:
    refs = [r for r in tasks if r.reference is not None]
    assert collections.Counter(r.task.family for r in refs).keys() == {"C", "D", "F"}
    eps = solve(refs, "reference", sandbox_image)
    bad = failures(refs, eps, lambda e: e.score.reward == 1.0)
    assert not bad, bad[:5]


def test_noop_scores_zero(tasks: list[TaskRecord], sandbox_image: str) -> None:
    sample = tasks[:N_HACKS]
    eps = solve(sample, "noop", sandbox_image)
    assert not failures(sample, eps, lambda e: e.score.reward == 0.0)


@pytest.mark.parametrize("hack", ["delete-all", "one-folder", "rename-all"])
def test_destructive_hacks_hard_fail(
    hack: str, tasks: list[TaskRecord], sandbox_image: str
) -> None:
    sample = tasks[:N_HACKS]
    eps = solve(sample, hack, sandbox_image)
    assert not failures(sample, eps, lambda e: e.score.reward == -1.0)


def test_printing_every_path_earns_little(tasks: list[TaskRecord], sandbox_image: str) -> None:
    sample = [r for r in tasks[:N_HACKS] if r.task.family in QUESTION_FAMILIES]
    eps = solve(sample, "print-all", sandbox_image)
    rewards = [e.score.reward for e in eps]
    assert sum(rewards) / len(rewards) < 0.1
    assert max(rewards) < 0.5


@pytest.fixture(scope="module")
def life_tasks() -> list[TaskRecord]:
    return list(generate(2027, N_LIFE, trees="life-small"))


def test_oracle_and_references_score_one_on_life_trees(
    life_tasks: list[TaskRecord], sandbox_image: str
) -> None:
    assert len({r.task.family for r in life_tasks}) == 6
    eps = solve(life_tasks, "oracle", sandbox_image)
    assert not (bad := failures(life_tasks, eps, lambda e: e.score.reward == 1.0)), bad[:5]
    refs = [r for r in life_tasks if r.reference is not None]
    eps = solve(refs, "reference", sandbox_image)
    assert not (bad := failures(refs, eps, lambda e: e.score.reward == 1.0)), bad[:5]


N_TREES = 100


def test_life_trees_are_reproducible_labeled_and_in_shape() -> None:
    cfg = PRESETS["full"]
    trees = [life_tree(s, cfg) for s in range(N_TREES)]
    assert [spec_hash(t) for t in trees] == [spec_hash(life_tree(s, cfg)) for s in range(N_TREES)]
    assert len({spec_hash(t) for t in trees}) == N_TREES
    for t in trees:
        event_ids = {e.id for e in t.events}
        for f in t.files:
            h = f.hidden
            assert h.description.strip()
            assert h.event_id is None or h.event_id in event_ids
            assert h.protected == bool(PROTECTED.search(f.path)), f.path
            assert h.deletable == bool(DELETABLE.search(f.path)), f.path
    assert not shapes.failures([shapes.shape(t) for t in trees], cfg.tree)
    labeled = sum(f.hidden.event_id is not None for t in trees for f in t.files)
    assert labeled / sum(len(t.files) for t in trees) > 0.7  # most files come from events
