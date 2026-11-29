"""Content pointers: set at creation, shared by duplicates, absent where there's no preview."""

import collections

import pytest

from filesense_rl.content.bind import NO_PREVIEW, TEXT_ONLY
from filesense_rl.emit.life import PRESETS, life_tree
from filesense_rl.emit.template import template_tree
from filesense_rl.schema import TreeSpec


@pytest.fixture(scope="module")
def trees() -> list[TreeSpec]:
    return [template_tree(s) for s in range(20)] + [
        life_tree(s, PRESETS["small"]) for s in range(40)
    ]


def test_pointers_follow_type_and_labels(trees: list[TreeSpec]) -> None:
    for t in trees:
        for f in t.files:
            h = f.hidden
            if f.content is None:
                assert (
                    h.doc_type in NO_PREVIEW
                    or f.symlink_to is not None
                    or h.protected
                    or (h.deletable and h.duplicate_of is None)
                ), f.path
                continue
            assert h.doc_type not in NO_PREVIEW
            assert f.symlink_to is None
            assert not h.protected
            assert f.content.source == "synthetic"
            assert f.content.render == ("text" if h.doc_type in TEXT_ONLY else "both")


def test_duplicates_share_content_and_keys_are_otherwise_unique(trees: list[TreeSpec]) -> None:
    shared = 0
    for t in trees:
        files = {f.path: f for f in t.files}
        keys = collections.Counter()
        for f in t.files:
            if f.content is None:
                continue
            if f.hidden.duplicate_of is not None:
                assert f.content == files[f.hidden.duplicate_of].content
                shared += 1
            else:
                keys[f.content.key] += 1
        assert all(n == 1 for n in keys.values())
    assert shared > 0


def test_life_facts_agree_with_names(trees: list[TreeSpec]) -> None:
    owners = 0
    for t in trees:
        for f in t.files:
            facts = f.content.facts if f.content else {}
            if t.generator_version.startswith("life-") and f.content:
                assert facts["owner"]
                assert facts["phone"]
            if "account" in facts and f.path.startswith("Documents/Finance/"):
                assert f.path.split("/")[2] == facts["account"]
            if "artist" in facts and f.path.count("/") == 3:  # Music/<artist>/<album>/<track>
                assert f.path.split("/")[1:3] == [facts["artist"], facts["album"]]
            if "resume" in facts.get("title", "") and "owner" in facts:
                assert facts["owner"] in facts["title"]
                owners += 1
    assert owners > 0
