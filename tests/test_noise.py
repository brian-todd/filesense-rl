"""Noise keeps the truth: renamed and re-dated files keep their labels, duplicates are
marked, and protected, bundled, and versioned files are never touched."""

import posixpath
import random

import pytest

from filesense_rl.emit.life import PRESETS, life_tree
from filesense_rl.emit.template import TreeBuilder
from filesense_rl.noise.apply import apply_noise
from filesense_rl.schema import DocType, GenConfig, NoiseConfig, TreeConfig, TreeSpec

from .factories import T0

NOTES = ("(hashed name)", "(misleading name)", "(mtime reset by a copy)")
QUIET = GenConfig(
    tree=TreeConfig(
        target_files=(30, 150),
        max_depth=6,
        noise=NoiseConfig(
            duplicate_rate=0, hashed_name_rate=0, mtime_damage_rate=0, misleading_name_rate=0
        ),
    )
)


@pytest.fixture(scope="module")
def trees() -> list[TreeSpec]:
    return [life_tree(s, PRESETS["small"]) for s in range(120)]


def noted(t: TreeSpec, note: str) -> list:
    return [f for f in t.files if f.hidden.description.endswith(note)]


def test_every_kind_of_noise_shows_up(trees: list[TreeSpec]) -> None:
    for note in NOTES:
        assert sum(len(noted(t, note)) for t in trees) > 20, note
    assert sum(f.hidden.duplicate_of is not None for t in trees for f in t.files) > 20


def test_zero_rates_mean_no_noise() -> None:
    for seed in range(30):
        t = life_tree(seed, QUIET)
        assert not any(f.hidden.description.endswith(NOTES) for f in t.files)
        # Background re-downloads in Downloads/ have no event; noise copies event files.
        assert not any(f.hidden.duplicate_of and f.hidden.event_id for f in t.files)


def test_noise_never_touches_files_that_carry_their_own_signal(trees: list[TreeSpec]) -> None:
    for t in trees:
        for f in t.files:
            if f.hidden.description.endswith(NOTES):
                h = f.hidden
                assert not h.protected
                assert not h.deletable
                assert h.bundle_id is None
                assert not f.is_symlink
                assert h.is_final is None
                assert h.event_id is not None
                assert h.doc_type not in (DocType.SOURCE_CODE, DocType.CONFIG)


def test_duplicates_sit_beside_their_original(trees: list[TreeSpec]) -> None:
    for t in trees:
        files = {f.path: f for f in t.files}
        for f in t.files:
            if f.hidden.duplicate_of:
                orig = files[f.hidden.duplicate_of]
                assert f.path.replace(" (1)", "", 1) == orig.path
                assert f.size == orig.size
                assert f.mtime >= orig.mtime
                assert f.hidden.deletable
                assert f.hidden.event_id == orig.hidden.event_id


def test_symlinks_never_dangle(trees: list[TreeSpec]) -> None:
    for t in trees:
        paths = {f.path for f in t.files}
        for f in t.files:
            if f.symlink_to is not None:
                target = posixpath.normpath(posixpath.join(posixpath.dirname(f.path), f.symlink_to))
                assert target in paths, f.path


def test_a_tidy_persona_gets_no_noise() -> None:
    rng = random.Random(0)
    b = TreeBuilder(rng, T0, "spaces", 0.0)
    for i in range(50):
        b.add(f"Documents/doc {i}.pdf", 1000, T0, DocType.LETTER, event_id="ev000")
    before = dict(b.files)
    apply_noise(
        random.Random(1),
        b,
        1.0,
        NoiseConfig(
            duplicate_rate=1, hashed_name_rate=1, mtime_damage_rate=1, misleading_name_rate=1
        ),
    )
    assert b.files == before
