"""Content pointers: set at creation, shared by duplicates, absent where there's no preview."""

import collections
import posixpath
import re

import pytest

from filesense_rl.content.adapters.open_images import SCENE_NAMES
from filesense_rl.content.bind import NO_PREVIEW, TEXT_ONLY
from filesense_rl.content.resolve import Content
from filesense_rl.content.synthetic import RENDER, render_text
from filesense_rl.content.thumbnail import ThumbStore, page_png
from filesense_rl.emit.life import PRESETS, life_tree
from filesense_rl.emit.template import template_tree
from filesense_rl.env.docker import DockerSandbox
from filesense_rl.env.tools import ToolEnv
from filesense_rl.schema import DocType, EnvConfig, TreeSpec

from .factories import T0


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
            if f.content.source == "open_images":  # a photo the generator gave a scene
                assert h.doc_type == DocType.PHOTO
                assert f.content.key.split(":")[0] in SCENE_NAMES
                assert f.content.render == "both"
                continue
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


# What each type's synthetic content must say, so a peek tells the types apart.
TELLTALE: dict[DocType, str] = {
    DocType.LETTER: r"Dear |invited|Sincerely",
    DocType.FORM: r"^FORM: ",
    DocType.EMAIL: r"^From: .*\nTo: ",
    DocType.HANDWRITTEN: r"handwritten",
    DocType.ADVERTISEMENT: r"SALE",
    DocType.SCIENTIFIC_REPORT: r"LAB REPORT|TEST RESULTS",
    DocType.SCIENTIFIC_PUBLICATION: r"^Abstract$",
    DocType.SPECIFICATION: r"SYLLABUS|MANUAL|SPECIFICATION",
    DocType.FILE_FOLDER: r"file folder",
    DocType.NEWS_ARTICLE: r"Newsletter",
    DocType.BUDGET: r"^BUDGET",
    DocType.INVOICE: r"^INVOICE$",
    DocType.PRESENTATION: r"^Slide 1: ",
    DocType.QUESTIONNAIRE: r"^QUESTIONNAIRE$",
    DocType.RESUME: r"^EXPERIENCE$",
    DocType.MEMO: r"^MEMORANDUM$",
    DocType.RECEIPT: r"RECEIPT",
    DocType.TAX_FORM: r"^Form (W-2|1099-NEC|1040) ",
    DocType.LEASE: r"LEASE AGREEMENT",
    DocType.ID_SCAN: r"^PASSPORT$",
    DocType.BANK_STATEMENT: r"STATEMENT OF ACCOUNT",
    DocType.CREDIT_CARD_STATEMENT: r"CREDIT CARD STATEMENT",
    DocType.PAY_STUB: r"EARNINGS STATEMENT",
    DocType.BOARDING_PASS: r"^BOARDING PASS$",
    DocType.PHOTO: r"^Photo, \d+ x \d+",
    DocType.SCREENSHOT: r"^Screenshot, ",
    DocType.VIDEO: r"^Video, ",
    DocType.AUDIO_TRACK: r"^Title: .*\nArtist: ",
    DocType.DATASET: r"<gpx|^[a-z]+,[a-z]+",
    DocType.NOTES: r"(?i)notes|itinerary|problem set|ingredients|^# ",
    DocType.ESSAY: r"This essay examines",
    DocType.CONTRACT: r"AGREEMENT|INSURANCE POLICY",
    DocType.MEDICAL_RECORD: r"VISIT SUMMARY|TEST RESULTS",
}
LEAKS = re.compile(r"\bev\d{3}\b|deletable|protected|duplicate|is_final|bundle", re.IGNORECASE)


def test_every_previewable_type_has_a_renderer() -> None:
    assert set(RENDER) == set(DocType) - NO_PREVIEW
    assert set(TELLTALE) == set(RENDER)


def test_synthetic_content_matches_type_and_leaks_nothing(trees: list[TreeSpec]) -> None:
    seen = collections.Counter()
    for t in trees:
        for f in t.files:
            text = render_text(t, f)
            if f.content is None:
                assert text is None
                continue
            assert text
            assert len(text.encode()) < 2_000
            assert re.search(TELLTALE[f.hidden.doc_type], text, re.MULTILINE), (f.path, text)
            assert not LEAKS.search(text), (f.path, text)
            assert f.hidden.description not in text
            seen[f.hidden.doc_type] += 1
    assert len(seen) > 25


def test_content_ignores_path_and_timestamps(trees: list[TreeSpec]) -> None:
    t = trees[-1]
    for f in t.files[:200]:
        moved = f.model_copy(update={"path": f"Elsewhere/{f.path}", "mtime": T0, "size": 1})
        assert render_text(t, moved) == render_text(t, f)


def test_content_agrees_with_facts(trees: list[TreeSpec]) -> None:
    checked = 0
    for t in trees:
        for f in t.files:
            facts = f.content.facts if f.content else {}
            text = render_text(t, f) or ""
            for key in ("account", "artist", "album"):
                if key in facts:
                    assert facts[key] in text, (f.path, key)
                    checked += 1
            if "owner" in facts and f.hidden.doc_type in (DocType.RESUME, DocType.PAY_STUB):
                assert facts["owner"] in text
                checked += 1
    assert checked > 50


def test_drafts_and_finals_read_differently(trees: list[TreeSpec]) -> None:
    for t in trees:
        for f in t.files:
            if f.hidden.doc_type == DocType.ESSAY:
                text = render_text(t, f) or ""
                assert ("[TODO" in text) == (not f.hidden.is_final)


def test_peek_shows_synthetic_content_in_the_sandbox(sandbox_image: str, tmp_path) -> None:
    spec = life_tree(7, PRESETS["small"])
    cfg = EnvConfig(read_mode="full", peek_render="image")
    store = ThumbStore(tmp_path)
    with DockerSandbox(spec, cfg, image=sandbox_image) as sb:
        env = ToolEnv(sb, resolver=Content(tmp_path / "nothing-fetched"), thumbs=store)
        docs = [f for f in spec.files if f.content and f.content.source == "synthetic"]
        docs = [f for f in docs if f.content and f.content.render == "both"][:3]
        media = [f for f in spec.files if f.content and f.content.render == "text"][:1]
        media += [f for f in spec.files if f.content and f.content.source == "open_images"][:1]
        assert docs
        assert media
        for i, f in enumerate(docs + media):
            moved = f"peeked-{i}{posixpath.splitext(f.path)[1]}"
            assert env.call("mv", [f.path, moved]).ok
            step = env.call("peek", [moved])
            assert step.peeked
            want = render_text(spec, f)
            if f in docs:
                assert step.image is not None
                assert store.get(step.image) == page_png(want or "")
            else:
                assert step.stdout == want
