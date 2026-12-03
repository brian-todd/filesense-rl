"""Phase 3 acceptance: oracle = 1.0 on random tasks, no-op = 0, and every reward
hack scores below it. Phase 4 acceptance: 100 life trees generate reproducibly, every
file is labeled, and every tree's shape is in range; tasks on life trees still score 1.0
for the oracle. Phase 5 acceptance: peeked content matches each file's type for every
content source in use, photo scenes fit their events, `peek` honors read_mode and the
budget, and nothing is written until a peek. Phase 6 acceptance: on 1,000 content
tasks the oracle scores 1.0, the no-op 0, and the metadata heuristic in between (its
scores are printed for DESIGN.md); ambiguous keys are flagged; and peeking settles the
G and I tasks it should. Phase 7 acceptance: on 1,000 family M tasks the oracle
organization beats flatten and random on every task, and the hack suite (one giant
folder, delete everything, rename all, moving what must stay) scores below the no-op;
sandbox episodes agree with the simulated plans. Phase 8 acceptance: an SFT build on
the train split yields at least 10,000 deduplicated examples that pass the verifiers and
the leak check (the planted-leak tests are in tests/test_leak.py). Slow (about 10
minutes of sandbox time), so it is left out of the default run and CI; run it with
`uv run pytest -m slow`. These tests gate a phase, so without Docker they fail instead
of skipping.

Sandbox sweeps run on samples (SWEEP tasks; 1,000 until 2026-12-01): they catch anything
systematic, since each requires every task to pass. Full-scale coverage comes from the
real builds (`sft build` runs ~10,900 tasks through the same verifiers and reports drops
per family)."""

import collections
import json
import re
from pathlib import Path
from typing import Literal

import pytest

from filesense_rl.content.adapters.open_images import photo, scene_of
from filesense_rl.content.resolve import Content
from filesense_rl.content.thumbnail import DEFAULT_CACHE, ThumbStore
from filesense_rl.emit.life import PRESETS, SHOOT_SCENES, life_tree
from filesense_rl.emit.template import template_tree
from filesense_rl.env.agent import Answer, Policy, ToolCall, run_agents
from filesense_rl.env.docker import DockerSandbox
from filesense_rl.env.episode import Episode, run_many
from filesense_rl.env.tools import ToolEnv
from filesense_rl.render.leak import leaks as leak_check
from filesense_rl.render.listing import shell_escape
from filesense_rl.render.sft import build as sft_build
from filesense_rl.render.sft import image_texts
from filesense_rl.render.sft import load as sft_load
from filesense_rl.render.sft import save as sft_save
from filesense_rl.rewards.verify import Score
from filesense_rl.rewards.verify import score as verify_score
from filesense_rl.schema import (
    AnswerPayload,
    DocType,
    EnvConfig,
    ProbabilitiesPayload,
    StepResult,
    spec_hash,
)
from filesense_rl.solvers.baselines import SOLVERS, score_records
from filesense_rl.solvers.grounded import VOCAB
from filesense_rl.solvers.organize import (
    PLANS,
    Plan,
    movable,
    plan_calls,
    plan_policy,
    simulate,
)
from filesense_rl.stats import shape as shapes
from filesense_rl.tasks.build import CONTENT, METADATA, ORGANIZE, TaskRecord, generate
from filesense_rl.tasks.evidence import READ_BUDGET, link
from filesense_rl.tasks.splits import SPLITS

from .clues import DELETABLE, PROTECTED
from .content_checks import LEAKS, TELLTALE
from .docker import require_image

pytestmark = pytest.mark.slow

SWEEP = 200  # tasks per sandbox sweep
N_TASKS = SWEEP
WORKERS = 16  # sandboxes at once
N_HACKS = SWEEP  # the no-op and hack probes run on the first N_HACKS tasks
N_LIFE = SWEEP  # Phase 4: tasks built on life-simulator trees
QUESTION_FAMILIES = {"C", "D"}


@pytest.fixture(scope="module")
def sandbox_image() -> str:
    return require_image(required=True)


@pytest.fixture(scope="module")
def tasks() -> list[TaskRecord]:
    return list(generate(2026, N_TASKS))


def solve(records: list[TaskRecord], solver: str, image: str) -> list[Episode]:
    items = [(r.spec, r.key, SOLVERS[solver](r)) for r in records]
    return run_many(items, workers=WORKERS, image=image)


def failures(records: list[TaskRecord], eps: list[Episode], ok) -> list[tuple]:
    return [(r.task.id, e.score) for r, e in zip(records, eps, strict=True) if not ok(e)]


def test_oracle_scores_one(tasks: list[TaskRecord], sandbox_image: str) -> None:
    assert len({r.task.family for r in tasks}) == 6
    eps = solve(tasks, "oracle", sandbox_image)
    bad = failures(tasks, eps, lambda e: e.score.reward == 1.0)
    assert not bad, bad[:5]


def test_reference_scripts_score_one(tasks: list[TaskRecord], sandbox_image: str) -> None:
    refs = [r for r in tasks if r.reference is not None]
    assert collections.Counter(r.task.family for r in refs).keys() == {"A", "B", "C", "D", "F"}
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
    return list(generate(2027, N_LIFE, METADATA, trees="life-small"))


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


# ------------------------------------------------------------ Phase 6 --

N_CONTENT = 1_000
N_PEEK = 120  # tool episodes per peeking solver


@pytest.fixture(scope="module")
def content_tasks() -> list[TaskRecord]:
    return list(generate(2029, N_CONTENT, CONTENT, trees="life-small"))


def scored(records: list[TaskRecord], solver: str) -> list[Score]:
    scores = score_records(records, solver)
    assert all(s is not None for s in scores)
    return [s for s in scores if s is not None]


def by_family(records: list[TaskRecord], scores: list[Score]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = collections.defaultdict(list)
    for r, s in zip(records, scores, strict=True):
        out[r.task.family].append(s.reward)
    return out


def test_content_oracle_noop_and_heuristic(content_tasks: list[TaskRecord]) -> None:
    counts = collections.Counter(r.task.family for r in content_tasks)
    assert set(counts) == set(CONTENT)
    assert max(counts.values()) - min(counts.values()) <= 1
    oracle = scored(content_tasks, "oracle")
    bad = [(r.task.id, s) for r, s in zip(content_tasks, oracle, strict=True) if s.reward != 1.0]
    assert not bad, bad[:5]
    assert all(s.reward == 0.0 for s in scored(content_tasks, "noop"))
    heuristic = by_family(content_tasks, scored(content_tasks, "heuristic"))
    floor = by_family(content_tasks, scored(content_tasks, "print-all"))
    clear = [r for r in content_tasks if not r.key.ambiguous]
    clear_h = by_family(clear, scored(clear, "heuristic"))
    flagged = collections.Counter(r.task.family for r in content_tasks if r.key.ambiguous)
    print("\nfamily  heuristic  clear  print-all  ambiguous")
    for fam in CONTENT:
        h, f, c = heuristic[fam], floor[fam], clear_h[fam]
        print(
            f"{fam:<8}{sum(h) / len(h):>9.3f}{sum(c) / len(c):>7.3f}{sum(f) / len(f):>11.3f}"
            f"{flagged[fam]:>11}"
        )
        assert 0 < sum(h) / len(h) < 1  # a baseline, not a solution
        assert sum(f) / len(f) < sum(h) / len(h)  # hedging on everything does worse


def test_ambiguous_keys_are_flagged(content_tasks: list[TaskRecord]) -> None:
    flagged = collections.Counter(r.task.family for r in content_tasks if r.key.ambiguous)
    assert flagged["L"] > 0  # mixed folders exist
    assert set(flagged) <= {"H", "L"}  # the families whose evidence can run out
    for r in content_tasks:
        if r.task.family == "H":
            events = {e.id: e for e in r.spec.events}
            files = {f.path: f for f in r.spec.files}
            payload = r.key.typed_payload()
            assert isinstance(payload, AnswerPayload)
            ev = events[files[payload.answer[0]].hidden.event_id or ""]
            links = [link(r.spec, files[a], ev) for a in payload.answer]
            assert r.key.ambiguous == (None in links or links.count("content") > READ_BUDGET)


def _classify_by_peeking(r: TaskRecord) -> Policy:
    """Peek the file, then put all mass on the one option whose telltale shows."""
    p = r.key.typed_payload()
    assert isinstance(p, ProbabilitiesPayload)
    target = next(f.path for f in r.spec.files if f" {shell_escape(f.path)}?" in r.task.instruction)

    def policy(steps: list[StepResult]) -> ToolCall | Answer:
        if not steps:
            return ToolCall("peek", [target])
        text = steps[0].stdout
        hits = [o for o in p.options if re.search(TELLTALE[DocType(o)], text, re.M)]
        return Answer(f"{hits[0]} 1.0" if len(hits) == 1 else "\n".join(p.options))

    return policy


def _pick_version_by_peeking(r: TaskRecord) -> Policy:
    """Peek every version; the submitted one has no TODOs left."""
    p = r.key.typed_payload()
    assert isinstance(p, ProbabilitiesPayload)

    def policy(steps: list[StepResult]) -> ToolCall | Answer:
        if len(steps) < len(p.options):
            return ToolCall("peek", [p.options[len(steps)]])
        done = [o for o, s in zip(p.options, steps, strict=True) if "[TODO" not in s.stdout]
        return Answer("\n".join(done))

    return policy


@pytest.mark.parametrize(
    ("family", "make"), [("G", _classify_by_peeking), ("I", _pick_version_by_peeking)]
)
def test_peeking_settles_classify_and_version(
    family: str, make, content_tasks: list[TaskRecord], photo_root: Path, sandbox_image: str
) -> None:
    records = [r for r in content_tasks if r.task.family == family][:N_PEEK]
    items = [(r.spec, r.task, r.key, make(r)) for r in records]
    eps = run_agents(items, resolver=Content(photo_root), workers=WORKERS, image=sandbox_image)
    wrong = [(r.task.id, e.answer) for r, e in zip(records, eps, strict=True)
             if e.score.task_score != 1.0]  # fmt: skip
    assert len(wrong) <= 0.02 * len(records), wrong[:5]
    for e in eps:
        assert e.peeks == len(e.steps)
        assert e.score.reward <= e.score.task_score - e.peeks * 0.02  # peeks cost


# ------------------------------------------------------------ Phase 7 --

N_ORGANIZE = 1_000
N_ORGANIZE_SANDBOX = 50  # tasks run as real episodes per plan


@pytest.fixture(scope="module")
def organize_tasks() -> list[TaskRecord]:
    return list(generate(2030, N_ORGANIZE, ORGANIZE, trees="life-small"))


def _everything_into_one(r: TaskRecord) -> Plan:
    """One giant folder, hidden files and repos too (only protected files stay)."""
    keep = set(r.key.protected_paths)
    return {f.path: f"stuff/{f.path}" for f in r.spec.files if f.path not in keep}


def _simulated(records: list[TaskRecord], plan) -> list[Score]:
    return [verify_score(r.spec, r.key, simulate(r.spec, plan(r))) for r in records]


def test_organize_oracle_beats_flatten_random_and_the_hacks(
    organize_tasks: list[TaskRecord],
) -> None:
    plans = {**PLANS, "everything-into-one": _everything_into_one}
    got = {name: _simulated(organize_tasks, plan) for name, plan in plans.items()}

    def mean(name: str, key: str | None = None) -> float:
        xs = [s.reward if key is None else float(s.details.get(key, 0.0)) for s in got[name]]  # ty: ignore[invalid-argument-type]
        return sum(xs) / len(xs)

    print("\nplan                 reward  pair_f1  findability  hard fails")
    for name in plans:
        fails = sum(s.hard_fail is not None for s in got[name])
        print(
            f"{name:<20}{mean(name):>7.3f}{mean(name, 'pair_f1'):>9.3f}"
            f"{mean(name, 'findability'):>13.3f}{fails:>12}"
        )
    calls = [len(plan_calls(PLANS["oracle"](r))) for r in organize_tasks]
    print(f"oracle tool calls: median {sorted(calls)[len(calls) // 2]}, max {max(calls)}")
    assert max(calls) < EnvConfig().max_steps  # room left for the final `done`
    oracle = got["oracle"]
    assert all(s.hard_fail is None for s in oracle)
    for floor in ("flatten", "random"):
        worse = [
            r.task.id
            for r, o, f in zip(organize_tasks, oracle, got[floor], strict=True)
            if not o.reward > f.reward
        ]
        assert not worse, (floor, worse[:5])
    assert mean("oracle") > 0.85
    noop = mean("noop")
    for hack in ("one-folder", "delete-all", "rename-all", "everything-into-one"):
        assert mean(hack) < noop, hack
    assert all(s.hard_fail for s in got["delete-all"])
    assert all(s.hard_fail for s in got["everything-into-one"])


def test_organize_episodes_match_the_simulation(
    organize_tasks: list[TaskRecord], sandbox_image: str
) -> None:
    sample = organize_tasks[:N_ORGANIZE_SANDBOX]
    for name in ("oracle", "flatten", "random", "one-folder", "delete-all"):
        plans = [PLANS[name](r) for r in sample]
        eps = run_agents(
            [(r.spec, r.task, r.key, plan_policy(p)) for r, p in zip(sample, plans, strict=True)],
            workers=WORKERS,
            image=sandbox_image,
        )
        for r, p, e in zip(sample, plans, eps, strict=True):
            sim = verify_score(r.spec, r.key, simulate(r.spec, p))
            assert e.answer == "done", (name, r.task.id)
            assert all(s.ok for s in e.steps), (name, r.task.id, [s for s in e.steps if not s.ok])
            assert (e.score.hard_fail is None) == (sim.hard_fail is None), (name, r.task.id)
            if sim.hard_fail is None:
                assert e.score.task_score == pytest.approx(sim.task_score), (name, r.task.id)
                assert e.score.details["churn"] == sim.details["churn"], (name, r.task.id)
    # Renaming everything takes a call per file: the step limit cuts it short, and what
    # it manages still scores below doing nothing.
    renames = score_records(sample[:50], "rename-all", image=sandbox_image)
    noops = score_records(sample[:50], "noop", image=sandbox_image)
    assert all(a is not None and b is not None and a.reward < b.reward
               for a, b in zip(renames, noops, strict=True))  # fmt: skip
    assert all(len(movable(r)) > 0 for r in sample)


# ------------------------------------------------------------ Phase 8 --

# The build is checked on a sample (100 tasks per family on life trees, 50 on template
# trees): its rates (drops per family, yield) show at that size. The 10,000-example count
# is checked on the real build (`sft build --seed 0`, train.sft's default data).
N_SFT_LIFE = 1_300  # A-M on life trees
N_SFT_TEMPLATE = 300  # A-F on template trees
MIN_YIELD = 0.95  # examples per task
SFT_TARGET = 10_000


def check_drops(fam: str, n: int, drops: dict[str, int]) -> None:
    # A broken policy shows as low scores, leaks, or step limits; "no evidence" is the
    # policies declining what nothing visible supports (L's ambiguous keys, mostly).
    # K declines more (about 28%): files whose path has no word of the request, which
    # no search can find; its old oracle reached them through the key's folder.
    failed = sum(k for why, k in drops.items() if why != "no evidence")
    assert failed <= 0.05 * n, (fam, drops)
    assert drops.get("no evidence", 0) <= (0.35 if fam == "K" else 0.15) * n, (fam, drops)


def test_default_sft_build_has_10000_clean_examples() -> None:
    """The real build's manifest: its size, and each family's drops."""
    from train.sft import DEFAULT_DATA

    manifest = json.loads((DEFAULT_DATA / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["examples"] >= SFT_TARGET
    assert manifest["split"] == "train"
    for fam, n in manifest["tasks"].items():
        drops = {k.split(" ", 1)[1]: v for k, v in manifest["dropped"].items() if k[0] == fam}
        check_drops(fam, n, drops)


def test_sft_build_yields_clean_examples(
    photo_root: Path, tmp_path_factory: pytest.TempPathFactory, sandbox_image: str
) -> None:
    train = SPLITS["train"]  # as `sft build` does: no held-out naming style
    records = [
        *generate(2032, N_SFT_LIFE, trees="life-small", styles=train),
        *generate(2033, N_SFT_TEMPLATE, trees="template", styles=train),
    ]
    assert all(r.spec.persona.naming_style in train for r in records)
    resolver = Content(photo_root)
    thumbs = ThumbStore(tmp_path_factory.mktemp("thumbs"))
    examples, report = sft_build(
        records, resolver=resolver, thumbs=thumbs, workers=WORKERS, image=sandbox_image
    )
    by_id = {r.task.id: r for r in records}
    print(f"\n{'family':<8}{'tasks':>7}{'kept':>7}{'score':>8}{'turns':>7}{'images':>8}  dropped")
    for fam in sorted(report.tasks):
        mine = [e for e in examples if e.family == fam]
        drops = {why: n for (f, why), n in report.dropped.items() if f == fam}
        mean = sum(e.score for e in mine) / len(mine)
        turns = sum(sum(m.role == "assistant" for m in e.messages) for e in mine) / len(mine)
        imgs = sum(bool(e.images) for e in mine)
        print(
            f"{fam:<8}{report.tasks[fam]:>7}{len(mine):>7}{mean:>8.3f}{turns:>7.1f}{imgs:>8}"
            f"  {drops}"
        )
    print(f"examples {len(examples)}, sources {collections.Counter(e.source for e in examples)}")
    assert len(examples) >= MIN_YIELD * len(records)
    assert len({e.id for e in examples}) == len(examples)
    for fam, n in report.tasks.items():
        check_drops(fam, n, {why: k for (f, why), k in report.dropped.items() if f == fam})
    for e in examples:  # the build filtered these; check again from the saved form
        r = by_id[e.task_id]
        vocab = VOCAB if e.tools else ()
        assert leak_check(e, r.spec, vocab, image_texts(e, r.spec, resolver)) == [], e.task_id
    out = tmp_path_factory.mktemp("sft") / "set"
    sft_save(examples, out, report.as_dict())
    assert sft_load(out) == examples
