"""Phase 3 acceptance: oracle = 1.0 on 1,000 random tasks, no-op = 0, and every reward
hack scores below it. Phase 4 acceptance: 100 life trees generate reproducibly, every
file is labeled, and every tree's shape is in range; tasks on life trees still score 1.0
for the oracle. Phase 5 acceptance: peeked content matches each file's type for every
content source in use, photo scenes fit their events, `peek` honors read_mode and the
budget, and nothing is written until a peek. Slow (a few minutes of sandbox time), so
it is left out of the default run and CI; run it with `uv run pytest -m slow`. These
tests gate a phase, so without Docker they fail instead of skipping."""

import collections
import re
from pathlib import Path
from typing import Literal

import pytest

from filesense_rl.content.adapters.open_images import photo, scene_of
from filesense_rl.content.resolve import Content
from filesense_rl.content.thumbnail import DEFAULT_CACHE, ThumbStore
from filesense_rl.emit.life import PRESETS, SHOOT_SCENES, life_tree
from filesense_rl.emit.template import template_tree
from filesense_rl.env.docker import DockerSandbox
from filesense_rl.env.episode import Episode, run_many
from filesense_rl.env.tools import ToolEnv
from filesense_rl.schema import EnvConfig, spec_hash
from filesense_rl.solvers.baselines import SOLVERS
from filesense_rl.stats import shape as shapes
from filesense_rl.tasks.build import TaskRecord, generate

from .clues import DELETABLE, PROTECTED
from .content_checks import LEAKS, TELLTALE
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


# ------------------------------------------------------------------ Phase 5 --

# Scenes a photo may show, by the event it was taken during (emit/life.py).
EVENT_SCENES = {
    "trip": {"city", "beach", "food", "mountain", "group", "wedding"},
    "celebration": {"wedding", "party", "group"},
    "move": {"room"},
    "hobby": {"food", "mountain"},
    "freelance_client": set(SHOOT_SCENES.values()),
}


@pytest.fixture(scope="module")
def photo_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The real photo cache if `filesense content fetch photos` has run, else fake photos."""
    if (DEFAULT_CACHE / "open_images" / "index.json").exists():
        return DEFAULT_CACHE
    from .photos import fake_fetch

    return fake_fetch(tmp_path_factory.mktemp("photos"))


def test_content_matches_type_for_every_source(photo_root: Path) -> None:
    trees = [life_tree(s, PRESETS["full"]) for s in range(20)] + [
        template_tree(s) for s in range(20)
    ]
    content = Content(photo_root)
    sources: collections.Counter[str] = collections.Counter()
    real = 0
    for t in trees:
        events = {e.id: e for e in t.events}
        for f in t.files:
            shown = content(t, f, False)
            if f.content is None:
                assert shown is None
                continue
            assert shown is not None
            assert re.search(TELLTALE[f.hidden.doc_type], shown.text, re.MULTILINE), f.path
            assert not LEAKS.search(shown.text), (f.path, shown.text)
            sources[f.content.source] += 1
            if f.content.source != "open_images":
                continue
            scene = f.content.key.split(":")[0]
            ev = events[f.hidden.event_id or ""]
            assert scene in EVENT_SCENES[ev.type], (ev.type, scene)
            pic = photo(photo_root, f.content.key)
            if pic is not None:  # a fetched photo: its caption is of the scene asked for
                assert scene_of(pic.caption) == scene
                assert f"Scene: {pic.caption}" in shown.text
                real += 1
    assert sources["synthetic"] > 10_000
    assert sources["open_images"] > 1_000
    assert real > 1_000


@pytest.mark.parametrize("render", ["text", "image"])
@pytest.mark.parametrize("mode", ["none", "sample", "full"])
def test_peek_honors_read_mode_budget_and_writes_lazily(
    mode: Literal["none", "sample", "full"],
    render: Literal["text", "image"],
    photo_root: Path,
    sandbox_image: str,
    tmp_path: Path,
) -> None:
    spec = life_tree(11, PRESETS["small"])
    docs = [f for f in spec.files if f.content and f.content.source == "synthetic"][:4]
    pics = [f for f in spec.files if f.content and f.content.source == "open_images"][:2]
    assert pics
    store = ThumbStore(tmp_path)
    cfg = EnvConfig(read_mode=mode, read_budget=3, peek_render=render)
    with DockerSandbox(spec, cfg, image=sandbox_image) as sb:
        env = ToolEnv(sb, resolver=Content(photo_root), thumbs=store)
        steps = [env.call("peek", [f.path]) for f in docs + pics]
    peeked = [s for s in steps if s.peeked]
    if mode == "none":
        assert all(s.refused == "peek is disabled (read_mode: none)" for s in steps)
    elif mode == "sample":
        assert len(peeked) == 3
        assert all("read budget exhausted" in (s.refused or "") for s in steps[3:])
    else:
        assert len(peeked) == len(steps)
    if render == "text" or mode == "none":
        assert not store.root.exists()  # nothing drawn or stored without an image peek
        assert all(s.image is None for s in steps)
    else:
        assert all(s.image is not None for s in peeked)
        assert len(list(store.root.rglob("*.*"))) == len({s.image for s in peeked})
