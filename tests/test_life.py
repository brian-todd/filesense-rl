"""The life generator: deterministic, sized and shaped by config, labeled at creation."""

import collections
import re

import pytest

from filesense_rl.emit.life import GENERATOR_VERSION, PRESETS, life_tree
from filesense_rl.env.docker import DockerSandbox
from filesense_rl.fs import state_from_spec
from filesense_rl.schema import DocType, TreeSpec, spec_hash

from .clues import DELETABLE, PROTECTED

SMALL = PRESETS["small"]
FULL = PRESETS["full"]


@pytest.fixture(scope="module")
def small() -> list[TreeSpec]:
    return [life_tree(s, SMALL) for s in range(150)]


@pytest.fixture(scope="module")
def full() -> list[TreeSpec]:
    return [life_tree(s, FULL) for s in range(6)]


def test_pinned_output() -> None:
    # Bump GENERATOR_VERSION and update these whenever generator output changes on purpose.
    # Faker upgrades can change names too; uv.lock pins it.
    assert GENERATOR_VERSION == "life-4"
    assert spec_hash(life_tree(0, SMALL)) == (
        "d87212456f11b69a967cd60f39e9bc3951bdbb2b371e8846526ca449a17322bc"
    )
    assert spec_hash(life_tree(0, FULL)) == (
        "9c14b71aa35e1e090d1488f25699087ff08eb95747ce71ce092246374d6baf2f"
    )


def test_same_seed_same_tree() -> None:
    assert life_tree(5, SMALL) == life_tree(5, SMALL)
    assert life_tree(5, SMALL) != life_tree(6, SMALL)


def test_sizes_and_depth_follow_the_config(small: list[TreeSpec], full: list[TreeSpec]) -> None:
    for trees, cfg in ((small, SMALL), (full, FULL)):
        lo, hi = cfg.tree.target_files
        for t in trees:
            assert lo <= len(t.files) <= hi
            assert max(f.path.count("/") + 1 for f in t.files) <= cfg.tree.max_depth


def test_all_training_archetypes_show_up(small: list[TreeSpec]) -> None:
    assert {t.persona.archetype for t in small} == {"student", "developer", "photographer"}


def test_labels_follow_visible_clues(small: list[TreeSpec], full: list[TreeSpec]) -> None:
    for t in small + full:
        for f in t.files:
            assert f.hidden.protected == bool(PROTECTED.search(f.path)), f.path
            assert f.hidden.deletable == bool(DELETABLE.search(f.path)), f.path


def test_events_and_files_point_at_each_other(small: list[TreeSpec], full: list[TreeSpec]) -> None:
    for t in small + full:
        ids = {e.id for e in t.events}
        used = {f.hidden.event_id for f in t.files} - {None}
        assert used == ids  # every listed event produced a file, and only those
        assert t.now is not None
        for e in t.events:
            assert e.end <= t.now.date()


def test_every_tree_has_files_that_must_survive(small: list[TreeSpec]) -> None:
    for t in small:
        assert any(f.hidden.protected for f in t.files)
        assert any(f.hidden.event_id and not f.hidden.deletable for f in t.files)


def test_version_families_have_one_final(full: list[TreeSpec]) -> None:
    families = 0
    for t in full:
        groups: dict[tuple[str, str | None], list[bool]] = collections.defaultdict(list)
        for f in t.files:
            if f.hidden.is_final is not None:
                # One essay per course per term; the description names the course.
                course = f.hidden.description.partition(": ")[2].split(" essay ")[0]
                groups[(course, f.hidden.event_id)].append(f.hidden.is_final)
        for finals in groups.values():
            assert finals.count(True) == 1
            families += 1
    assert families > 0


def test_specific_types_show_up(small: list[TreeSpec]) -> None:
    seen = collections.Counter(f.hidden.doc_type for t in small for f in t.files)
    for dt in (
        DocType.ESSAY,
        DocType.CONTRACT,
        DocType.MEDICAL_RECORD,
        DocType.BANK_STATEMENT,
        DocType.CREDIT_CARD_STATEMENT,
    ):
        assert seen[dt] > 0, dt
    for t in small:
        for f in t.files:
            if f.hidden.is_final is not None:
                assert f.hidden.doc_type == DocType.ESSAY
            if f.hidden.doc_type == DocType.MEDICAL_RECORD:
                assert f.hidden.sensitivity == "medical"


MONTHLY = re.compile(r"^(bank_statement|credit_card_statement|invoice): (.+) (\d{4})-(\d{2})$")


def test_monthly_paperwork_is_background_and_dated(full: list[TreeSpec]) -> None:
    tidy = messy = 0
    for t in full:
        for f in t.files:
            m = MONTHLY.match(f.hidden.description)
            if not m:
                continue
            account, year, month = m[2], int(m[3]), int(m[4])
            assert f.hidden.event_id is None
            assert f.hidden.sensitivity == "financial"
            assert (f.mtime.year, f.mtime.month) >= (year, month)  # downloaded after closing
            if f.path.startswith("Documents/Finance/"):
                assert f.path.split("/")[2:4] == [account, str(year)]
                tidy += 1
            else:
                assert f.path.startswith("Downloads/")
                messy += 1
    assert tidy > 0
    assert messy > 0


def test_bundles_stay_together(full: list[TreeSpec]) -> None:
    bundles: dict[str, list[str]] = collections.defaultdict(list)
    for t in full:
        for f in t.files:
            if f.hidden.bundle_id:
                bundles[f"{t.seed}:{f.hidden.bundle_id}"].append(f.path)
    assert bundles
    for paths in bundles.values():
        assert 1 <= len(paths) <= 2
        assert len({p.rpartition(".")[0] for p in paths}) == 1  # same folder and stem


def test_times_are_whole_seconds_and_not_after_now(small: list[TreeSpec]) -> None:
    for t in small:
        for f in t.files:
            assert f.mtime.microsecond == 0
            assert t.now is not None
            assert f.mtime <= t.now


def test_materializes_in_the_sandbox(sandbox_image: str) -> None:
    spec = life_tree(0, SMALL)
    with DockerSandbox(spec, image=sandbox_image) as sb:
        assert sb.snapshot() == state_from_spec(spec)
