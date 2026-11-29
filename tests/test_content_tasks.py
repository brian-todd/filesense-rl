"""Content inference families (G-L): each key agrees with the labels it was built from."""

import collections
from datetime import UTC, date, datetime, timedelta

import pytest

from filesense_rl.render.listing import shell_escape
from filesense_rl.schema import (
    AnswerPayload,
    DocType,
    Event,
    FieldsPayload,
    ProbabilitiesPayload,
    TreeSpec,
)
from filesense_rl.solvers.baselines import score_records
from filesense_rl.solvers.heuristic import guess_type
from filesense_rl.tasks.build import CONTENT, TaskRecord, generate
from filesense_rl.tasks.classify import BY_EXTENSION, N_OPTIONS
from filesense_rl.tasks.common import basename, extension
from filesense_rl.tasks.evidence import (
    DATE_SPAN,
    READ_BUDGET,
    contains,
    describe,
    link,
    renamed,
    tied,
    user_files,
    words,
)
from filesense_rl.tasks.find import wanted
from filesense_rl.tasks.sensitive import SENSITIVE

from .factories import file, tree

N = 60


def recs(family: str) -> list[TaskRecord]:
    return list(generate(42, N, [family], trees="life-small"))


def by_path(spec: TreeSpec):
    return {f.path: f for f in spec.files}


def test_words_and_contains() -> None:
    assert words("Hotel_confirmation-Lima (1).pdf") == "hotel confirmation lima 1 pdf"
    assert contains("Documents/2024-03-02 boarding pass Lisbon.pdf", "boarding pass lisbon")
    assert not contains("Documents/boarding-passes.pdf", "boarding pass")
    assert not contains("anything", "")


def test_classify_options() -> None:
    renamed_share = 0
    for r in recs("G"):
        p = r.key.typed_payload()
        assert isinstance(p, ProbabilitiesPayload)
        (path,) = [f.path for f in r.spec.files if f.path in r.task.instruction]
        f = by_path(r.spec)[path]
        assert p.answer == f.hidden.doc_type.value
        assert len(p.options) == N_OPTIONS
        assert f.content is not None
        fits = {t.value for t in BY_EXTENSION.get((extension(basename(path)) or "").lower(), ())}
        assert len(set(p.options) & fits) >= min(len(fits), N_OPTIONS)
        renamed_share += renamed(f)
    assert renamed_share > 0  # some targets need a peek


def test_link_answers_are_the_events_files() -> None:
    for r in recs("H"):
        p = r.key.typed_payload()
        assert isinstance(p, AnswerPayload)
        (ev,) = [e for e in r.spec.events if describe(e) in r.task.instruction]
        want = sorted(f.path for f in user_files(r.spec) if f.hidden.event_id == ev.id)
        assert p.answer == want
        links = [link(r.spec, by_path(r.spec)[a], ev) for a in p.answer]
        assert r.key.ambiguous == (None in links or links.count("content") > READ_BUDGET)


def test_tied_sees_paths_dates_and_content() -> None:
    ev = Event(
        id="ev1",
        type="trip",
        start=date(2022, 3, 1),
        end=date(2022, 3, 8),
        attrs={"location": "Lima", "purpose": "vacation"},
    )
    far = datetime(2024, 6, 1, tzinfo=UTC)
    during = datetime(2022, 3, 5, tzinfo=UTC)
    spec = tree([file("x", 1, mtime=far)], now=far)
    assert tied(spec, file("Downloads/lima-notes.txt", 1, mtime=far), ev)
    assert tied(spec, file("Downloads/a1b2c3.bin", 1, mtime=during), ev)
    assert not tied(spec, file("Downloads/a1b2c3.bin", 1, mtime=far), ev)
    # A date inside a years-long event says nothing.
    hobby = Event(id="ev2", type="hobby", start=date(2021, 1, 1), end=date(2024, 5, 1),
                  attrs={"hobby": "running"})  # fmt: skip
    assert not tied(spec, file("Downloads/a1b2c3.bin", 1, mtime=during), hobby)
    assert link(spec, file("Downloads/morning running.gpx", 1, mtime=during), hobby) == "path"
    # A trip photo renamed and re-dated still shows when it was taken.
    for r in recs("H"):
        events = {e.id: e for e in r.spec.events}
        for f in r.spec.files:
            trip = events.get(f.hidden.event_id or "")
            if f.hidden.doc_type == DocType.PHOTO and f.content is not None and trip:
                moved = f.model_copy(update={"path": "Downloads/a1b2c3.jpg", "mtime": r.spec.now})
                if r.spec.now and r.spec.now.date() > trip.end + timedelta(days=2):
                    assert tied(r.spec, moved, trip)
                    return
    pytest.fail("no event photo found")


def test_versions() -> None:
    for r in recs("I"):
        p = r.key.typed_payload()
        assert isinstance(p, ProbabilitiesPayload)
        files = by_path(r.spec)
        assert [files[o].hidden.is_final for o in p.options].count(True) == 1
        assert files[p.answer].hidden.is_final
        assert all(o in r.task.instruction for o in p.options)


def test_sensitive_sets() -> None:
    for r in recs("J"):
        p = r.key.typed_payload()
        assert isinstance(p, AnswerPayload)
        assert p.beta == 2.0
        for a in p.answer:
            assert by_path(r.spec)[a].hidden.sensitivity in SENSITIVE


def test_find_descriptions_are_unique() -> None:
    renamed_share = 0
    for r in recs("K"):
        p = r.key.typed_payload()
        assert isinstance(p, AnswerPayload)
        (path,) = p.answer
        f = by_path(r.spec)[path]
        ask = wanted(f)
        assert ask is not None
        assert ask in r.task.instruction
        same = [g for g in user_files(r.spec) if (w := wanted(g)) and words(w) == words(ask)]
        assert same == [f]
        assert not any(g.hidden.duplicate_of == path for g in r.spec.files)  # no copies
        assert p.folder_credit == 0.5
        renamed_share += renamed(f)
    assert renamed_share > 0


def test_explain_fields() -> None:
    flagged = 0
    for r in recs("L"):
        p = r.key.typed_payload()
        assert isinstance(p, FieldsPayload)
        (folder,) = [
            d.path for d in r.spec.dirs if f" {shell_escape(d.path + '/')} " in r.task.instruction
        ]
        inside = [f for f in user_files(r.spec) if f.path.startswith(folder + "/")]
        assert inside
        counts = collections.Counter(f.hidden.doc_type for f in inside)
        assert all(counts[t] >= 0.2 * len(inside) for t in p.doc_types) or len(p.doc_types) == 1
        flagged += r.key.ambiguous
        events = {e.id: e for e in r.spec.events}
        long_events = all(
            (e := events.get(f.hidden.event_id or "")) is None or e.end - e.start > DATE_SPAN
            for f in inside
        )
        if long_events:  # years come straight from the files' dates
            assert p.years == [min(f.mtime.year for f in inside), max(f.mtime.year for f in inside)]
    assert 0 < flagged < N  # some folders are real mixes, most are not


@pytest.mark.parametrize("doc_type", [DocType.PHOTO, DocType.INVOICE])
def test_by_extension_offers_distractors(doc_type: DocType) -> None:
    ext = "jpg" if doc_type == DocType.PHOTO else "pdf"
    assert doc_type in BY_EXTENSION[ext]
    assert len(BY_EXTENSION[ext]) >= N_OPTIONS


# ------------------------------------------------------------ baselines --


@pytest.mark.parametrize(
    ("path", "want"),
    [
        ("Downloads/2021-01 pay stub.pdf", DocType.PAY_STUB),
        ("Documents/Finance/Harrison Platinum Card/2024/2024-05 statement.pdf",
         DocType.CREDIT_CARD_STATEMENT),
        ("Downloads/20211004-stmt.pdf", DocType.BANK_STATEMENT),
        ("Documents/Medical/2021/checkup.pdf", DocType.MEDICAL_RECORD),  # from the folder
        ("Pictures/2022/Lima/20220323_073209.jpg", DocType.PHOTO),  # from the extension
        ("Downloads/99e2c1e1.bin", None),
    ],
)  # fmt: skip
def test_guess_type(path: str, want: DocType | None) -> None:
    assert guess_type(path) == want


def test_heuristic_sits_between_the_floors_and_the_oracle() -> None:
    records = list(generate(9, 120, CONTENT, trees="life-small"))
    mean = {}
    for solver in ("oracle", "heuristic", "noop", "print-all"):
        scores = score_records(records, solver)
        assert all(s is not None for s in scores)
        mean[solver] = sum(s.reward for s in scores if s) / len(scores)
    assert mean["oracle"] == 1.0
    assert mean["noop"] == 0.0
    assert mean["print-all"] < mean["heuristic"] < mean["oracle"]
