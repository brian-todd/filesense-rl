"""The template tree generator: deterministic, valid, and labeled from visible clues."""

import re

import pytest

from filesense_rl.emit.template import GENERATOR_VERSION, TemplateConfig, template_tree
from filesense_rl.env.docker import DockerSandbox
from filesense_rl.fs import state_from_spec
from filesense_rl.schema import TreeSpec, spec_hash

SEEDS = range(200)

PROTECTED = re.compile(r"(^|/)\.(ssh|git)/")
DELETABLE = re.compile(
    r"(^\.cache/|\.tmp$|\.crdownload$|\.part$|/__pycache__/|/~\$|/\.~lock\..*#$| \(1\)(\.|$))"
)


@pytest.fixture(scope="module")
def trees() -> list[TreeSpec]:
    return [template_tree(s) for s in SEEDS]


def test_same_seed_same_tree() -> None:
    assert template_tree(5) == template_tree(5)
    assert spec_hash(template_tree(5)) == spec_hash(template_tree(5))
    assert spec_hash(template_tree(5)) != spec_hash(template_tree(6))


def test_pinned_output() -> None:
    # Bump GENERATOR_VERSION and update this hash whenever generator output changes on
    # purpose: published task sets name trees by hash.
    assert GENERATOR_VERSION == "template-2"
    assert spec_hash(template_tree(0)) == (
        "59d2368e81e0619d8f2fbd435df165d9e0f0ad7d7fd105998def036d98119703"
    )


def test_sizes_and_shape(trees: list[TreeSpec]) -> None:
    counts = [len(t.files) for t in trees]
    assert min(counts) >= TemplateConfig().min_files
    assert max(counts) <= TemplateConfig().max_files
    assert 50 <= sum(counts) / len(counts) <= 90
    assert TemplateConfig(min_files=200, max_files=220).min_files == 200
    big = template_tree(1, TemplateConfig(min_files=200, max_files=220))
    assert 200 <= len(big.files) <= 220


@pytest.mark.parametrize("seed", [538, 974])  # first draws of 14 and 132 files
def test_redraws_land_in_range(seed: int) -> None:
    cfg = TemplateConfig()
    assert cfg.min_files <= len(template_tree(seed).files) <= cfg.max_files


def test_labels_follow_visible_clues(trees: list[TreeSpec]) -> None:
    for t in trees:
        for f in t.files:
            assert f.hidden.protected == bool(PROTECTED.search(f.path)), f.path
            assert f.hidden.deletable == bool(DELETABLE.search(f.path)), f.path
            assert not (f.hidden.protected and f.hidden.deletable)


def test_every_tree_has_files_that_must_survive(trees: list[TreeSpec]) -> None:
    for t in trees:
        assert any(f.hidden.protected for f in t.files)
        assert any(not f.hidden.protected and not f.hidden.deletable for f in t.files)


def test_duplicates_match_their_originals(trees: list[TreeSpec]) -> None:
    seen = 0
    for t in trees:
        files = {f.path: f for f in t.files}
        for f in t.files:
            if f.hidden.duplicate_of is not None:
                orig = files[f.hidden.duplicate_of]
                assert f.size == orig.size
                assert f.path.replace(" (1)", "", 1) == orig.path
                seen += 1
    assert seen > 10


def test_names_are_one_line_and_variety_shows_up(trees: list[TreeSpec]) -> None:
    paths = [f.path for t in trees for f in t.files]
    assert not any("\n" in p for p in paths)
    assert any("'" in p for p in paths)
    assert any("/-" in p for p in paths)
    assert any(not p.isascii() for p in paths)
    assert any(f.is_symlink for t in trees for f in t.files)
    assert any(d.path.endswith("untitled folder") for t in trees for d in t.dirs)
    styles = {t.persona.naming_style for t in trees}
    assert styles == {"snake", "spaces", "dated_prefix", "kebab"}


def test_times_are_whole_seconds(trees: list[TreeSpec]) -> None:
    for t in trees:
        for f in t.files:
            assert f.mtime.microsecond == 0, f.path


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_materializes_in_the_sandbox(seed: int, sandbox_image: str) -> None:
    spec = template_tree(seed)
    with DockerSandbox(spec, image=sandbox_image) as sb:
        assert sb.snapshot() == state_from_spec(spec)
