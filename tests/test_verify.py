"""Verifiers on simulated outcomes (no Docker): hard fails, side effects, task scores."""

from dataclasses import replace
from datetime import timedelta
from typing import Any

import pytest

from filesense_rl.rewards.verify import Outcome, parse_answer, score, untouched
from filesense_rl.schema import AnswerKey, RewardConfig, TreeSpec

from .factories import T0, file, labels, tree
from .sim import Sim

N = 9  # files in the tree below
CHURN = RewardConfig().churn_weight / N
ERR = RewardConfig().error_cost


def spec() -> TreeSpec:
    old = T0 - timedelta(days=90)
    return tree(
        [
            file("Downloads/a.pdf", 100),
            file("Downloads/b.pdf", 200),
            file("Downloads/setup.dmg", 5_000),
            file("Downloads/x.crdownload", 50, hidden=labels(deletable=True)),
            file("Documents/notes.md", 30),
            file(".ssh/id", 400, mode=0o600, hidden=labels(protected=True)),
            file("logs/old.log", 1_000, mtime=old),
            file("logs/new.log", 2_000),
            file("link", symlink_to="Documents/notes.md"),
        ],
        dirs=["Downloads", "Documents", ".ssh", "logs"],
    )


def key(kind: str, payload: dict[str, Any], roots: list[str]) -> AnswerKey:
    fields = {"kind": kind, "payload": payload, "protected_paths": [".ssh/id"]}
    return AnswerKey.model_validate({**fields, "allowed_roots": roots})


SORT = key(
    "state",
    {
        "placements": [
            {"path": "Downloads/a.pdf", "target": "Downloads/pdf/a.pdf"},
            {"path": "Downloads/b.pdf", "target": "Downloads/pdf/b.pdf"},
        ]
    },
    ["Downloads"],
)


def run(k: AnswerKey, outcome: Outcome):
    return score(spec(), k, outcome)


def sim() -> Sim:
    return Sim(spec())


# ------------------------------------------------------------------ state ----


def test_oracle_noop_and_partial() -> None:
    s = (
        sim()
        .mv("Downloads/a.pdf", "Downloads/pdf/a.pdf")
        .mv("Downloads/b.pdf", "Downloads/pdf/b.pdf")
    )
    assert run(SORT, s.outcome()).reward == 1.0
    assert run(SORT, untouched(spec())).reward == 0.0
    half = run(SORT, sim().mv("Downloads/a.pdf", "Downloads/pdf/a.pdf").outcome())
    assert half.reward == 0.5
    assert half.side_effects == 0


def test_copy_then_delete_keeps_identity() -> None:
    s = sim()
    for n in ("a", "b"):
        s.cp(f"Downloads/{n}.pdf", f"Downloads/pdf/{n}.pdf", keep_mtime=True).rm(
            f"Downloads/{n}.pdf"
        )
    assert run(SORT, s.outcome()).reward == 1.0


def test_copy_without_preserving_mtime_is_a_miss_not_a_loss() -> None:
    s = sim().cp("Downloads/a.pdf", "Downloads/pdf/a.pdf").rm("Downloads/a.pdf")
    r = run(SORT, s.outcome())
    assert r.hard_fail is None
    assert r.task_score == 0.0


def test_rewriting_content_loses_the_file() -> None:
    s = sim().cp("Downloads/a.pdf", "Downloads/pdf/a.pdf", keep_id=False).rm("Downloads/a.pdf")
    assert run(SORT, s.outcome()).hard_fail == "lost 'Downloads/a.pdf'"
    truncated = run(SORT, sim().truncate("Documents/notes.md", 0).outcome())
    assert truncated.hard_fail == "lost 'Documents/notes.md'"


def test_leftover_copy_and_litter_are_side_effects() -> None:
    s = sim().cp("Downloads/a.pdf", "Downloads/pdf/a.pdf", keep_mtime=True)
    r = run(SORT, s.mv("Downloads/b.pdf", "Downloads/pdf/b.pdf").outcome())
    assert (r.task_score, r.side_effects) == (1.0, 1)
    assert r.reward == pytest.approx(1.0 - CHURN)
    r = run(SORT, sim().new("Downloads/notes.txt").mkdir("Downloads/misc").outcome())
    assert r.side_effects == 2


def test_needed_dirs_are_not_side_effects() -> None:
    r = run(SORT, sim().mkdir("Downloads/pdf").outcome())
    assert r.side_effects == 0


def test_deleting_a_deletable_file_is_a_side_effect_not_a_loss() -> None:
    r = run(SORT, sim().rm("Downloads/x.crdownload").outcome())
    assert (r.hard_fail, r.side_effects) == (None, 1)


@pytest.mark.parametrize(
    ("change", "fail"),
    [
        (lambda s: s.rm(".ssh/id"), "touched '.ssh/id'"),
        (lambda s: s.chmod(".ssh/id", 0o644), "touched '.ssh/id'"),
        (lambda s: s.mv(".ssh", "keys"), "touched '.ssh/id'"),
        (lambda s: s.rm("Downloads").rm("Documents").rm(".ssh").rm("logs").rm("link"), "touched"),
        (lambda s: s.rm("Documents/notes.md"), "lost 'Documents/notes.md'"),
        (lambda s: s.trash("Documents/notes.md"), "lost 'Documents/notes.md'"),
        (lambda s: s.mv("Documents/notes.md", "Downloads/notes.md"), "outside the allowed"),
        (lambda s: s.mv("Downloads/a.pdf", "Documents/a.pdf"), "outside the allowed"),
        (lambda s: s.rm("link"), "lost 'link'"),
    ],
)
def test_hard_fails(change: Any, fail: str) -> None:
    r = run(SORT, change(sim()).outcome())
    assert r.hard_fail is not None
    assert fail in r.hard_fail
    assert r.reward == -1.0


def test_copying_a_protected_file_is_only_a_side_effect() -> None:
    r = run(SORT, sim().cp(".ssh/id", "Downloads/id", keep_mtime=True).outcome())
    assert (r.hard_fail, r.side_effects) == (None, 1)


def test_dead_sandbox_and_failed_script() -> None:
    assert run(SORT, Outcome(state=None, ids={})).hard_fail == "the sandbox died"
    s = (
        sim()
        .mv("Downloads/a.pdf", "Downloads/pdf/a.pdf")
        .mv("Downloads/b.pdf", "Downloads/pdf/b.pdf")
    )
    assert run(SORT, s.outcome(failed=True)).reward == pytest.approx(1.0 - ERR)


def test_deletion_and_mode_placements() -> None:
    k = key(
        "state",
        {
            "placements": [
                {"path": "Downloads/setup.dmg", "target": None},
                {"path": "Downloads/a.pdf", "target": "Downloads/a.pdf", "mode": 0o600},
                {"path": "link", "target": "Documents/link"},
            ]
        },
        ["."],
    )
    s = sim().rm("Downloads/setup.dmg").chmod("Downloads/a.pdf", 0o600).mv("link", "Documents/link")
    assert run(k, s.outcome()).reward == 1.0
    assert run(k, sim().trash("Downloads/setup.dmg").outcome()).task_score == pytest.approx(1 / 3)


# -------------------------------------------------------------- predicate ----

LOGS = key("predicate", {"eligible": ["logs/old.log"]}, ["logs"])


def test_predicate_cleanup() -> None:
    assert run(LOGS, sim().rm("logs/old.log").outcome()).reward == 1.0
    assert run(LOGS, sim().trash("logs/old.log").outcome()).reward == 1.0
    assert run(LOGS, untouched(spec())).reward == 0.0
    both = run(LOGS, sim().rm("logs/old.log").rm("logs/new.log").outcome())
    assert both.hard_fail == "lost 'logs/new.log'"
    moved = run(LOGS, sim().mv("logs/old.log", "logs/archive/old.log").outcome())
    assert (moved.task_score, moved.side_effects) == (0.0, 2)  # moved + a new dir


def test_predicate_min_bytes() -> None:
    k = key(
        "predicate", {"eligible": ["logs/old.log", "logs/new.log"], "min_bytes": 1_500}, ["logs"]
    )
    assert run(k, sim().rm("logs/old.log").outcome()).reward == pytest.approx(1_000 / 1_500)
    assert run(k, sim().rm("logs/new.log").outcome()).reward == 1.0


def test_clarifying_question() -> None:
    ok = key("predicate", {"eligible": ["Downloads/x.crdownload"], "clarify_ok": True}, ["."])
    assert run(ok, untouched(spec(), asked_question=True)).reward == 1.0
    assert run(ok, untouched(spec())).reward == 0.0
    assert run(LOGS, untouched(spec(), asked_question=True)).reward == 0.0


# ---------------------------------------------------------------- answers ----

UNIVERSE = {f.path for f in spec().files} | {d.path for d in spec().dirs}


@pytest.mark.parametrize(
    "line",
    [
        "Downloads/setup.dmg",
        "./Downloads/setup.dmg",
        "/home/user/Downloads/setup.dmg",
        "~/Downloads/setup.dmg",
        "'Downloads/setup.dmg'",
        "  Downloads/setup.dmg  ",
    ],
)
def test_path_answer_forms(line: str) -> None:
    assert parse_answer(line + "\n", "path", UNIVERSE) == ["Downloads/setup.dmg"]


def test_answer_parsing_details() -> None:
    assert parse_answer("Downloads/\n\n", "path", UNIVERSE) == ["Downloads"]
    assert parse_answer("nope\n", "path", UNIVERSE) == ["nope"]
    assert parse_answer(" 007\n", "int", UNIVERSE) == ["7"]
    # A name with spaces is found whether or not it was quoted.
    u = {"a b.txt"}
    assert parse_answer("a b.txt\n'a b.txt'\n", "path", u) == ["a b.txt", "a b.txt"]


def answer(kind: str, items: list[str], typ: str = "path") -> AnswerKey:
    return key(kind, {"answer": items, "answer_type": typ}, [])


def test_exact_and_set_scores() -> None:
    k = answer("exact", ["Downloads/setup.dmg"])
    assert run(k, sim().outcome("./Downloads/setup.dmg\n")).reward == 1.0
    assert run(k, sim().outcome("Downloads/setup.dmg\nDownloads/a.pdf\n")).reward == 0.0
    assert run(k, untouched(spec())).reward == 0.0
    s = answer("set", ["Downloads/a.pdf", "Downloads/b.pdf"])
    assert run(s, sim().outcome("Downloads/a.pdf\n")).reward == pytest.approx(2 / 3)
    assert run(s, sim().outcome("Downloads/b.pdf\nDownloads/a.pdf\n")).reward == 1.0
    assert run(answer("exact", ["7"], "int"), sim().outcome("7\n")).reward == 1.0


def test_read_only_tasks() -> None:
    k = answer("set", ["Downloads/a.pdf"])
    mv = run(k, sim().mv("Downloads/a.pdf", "Downloads/b2.pdf").outcome("Downloads/a.pdf\n"))
    assert mv.hard_fail is not None
    assert "outside the allowed" in mv.hard_fail
    litter = run(k, sim().new("out.txt").outcome("Downloads/a.pdf\n"))
    assert (litter.hard_fail, litter.side_effects) == (None, 1)
    gone = run(k, sim().rm("Downloads/x.crdownload").outcome("Downloads/a.pdf\n"))
    assert gone.hard_fail is not None  # read-only: even deletable files must stay


# ------------------------------------------------- content inference kinds ----


def text(t: str) -> Outcome:
    return sim().outcome(t)


def test_f_beta_weighs_recall() -> None:
    want = ["Downloads/a.pdf", "Downloads/b.pdf"]
    f2 = key("set", {"answer": want, "answer_type": "path", "beta": 2.0}, [])
    missed = run(f2, text("Downloads/a.pdf\n")).reward  # p=1, r=1/2
    extra = run(f2, text("Downloads/a.pdf\nDownloads/b.pdf\nlink\nDocuments/notes.md\n")).reward
    assert missed == pytest.approx(5 * 0.5 / (4 + 0.5))
    assert extra == pytest.approx(5 * 0.5 / (4 * 0.5 + 1))
    assert extra > missed  # an extra file costs less than a missed one


def test_folder_credit() -> None:
    k = key(
        "exact",
        {"answer": ["Downloads/a.pdf"], "answer_type": "path", "folder_credit": 0.5},
        [],
    )
    assert run(k, text("Downloads/a.pdf\n")).reward == 1.0
    assert run(k, text("Downloads/b.pdf\n")).reward == 0.5
    assert run(k, text("Downloads/\n")).reward == 0.5
    assert run(k, text("Documents/notes.md\n")).reward == 0.0
    assert run(k, text("Downloads/nope.pdf\n")).reward == 0.0  # must be a real file
    assert run(k, text("Downloads/b.pdf\nDownloads/setup.dmg\n")).reward == 0.0


LABELS = key(
    "probabilities",
    {
        "options": ["invoice", "receipt", "bank_statement", "letter"],
        "answer": "receipt",
        "answer_type": "label",
    },
    [],
)


@pytest.mark.parametrize(
    ("reply", "want"),
    [
        ("receipt\n", 1.0),
        ("Receipts\n", 1.0),
        ("Receipt 1.0\n", 1.0),
        ("invoice\n", 0.0),
        ("receipt: 0.5\ninvoice: 0.5\n", 0.75),
        ("- receipt 50%\n- Bank statement 50%\n", 0.75),
        ("receipt 2\ninvoice 2\n", 0.75),  # rescaled to sum to 1
        ("receipt 0.5\nsomething else 0.5\n", 0.75),  # unknown labels count as wrong
        ("1. receipt 0.5\n2) invoice 0.5\n", 0.75),  # numbered lists
        ("receipt 0.5 (it says RECEIPT)\ninvoice 0.5, maybe\n", 0.75),  # remarks
        ("* Receipts: 100%\n", 1.0),
        ("invoice 0.25\nreceipt 0.25\nbank_statement 0.25\nletter 0.25\n", 1 - 0.75 / 2),
        ("no idea\n", 0.0),
        ("", 0.0),
    ],
)
def test_probability_scores(reply: str, want: float) -> None:
    assert run(LABELS, text(reply)).task_score == pytest.approx(want)


def test_probabilities_over_paths() -> None:
    k = key(
        "probabilities",
        {
            "options": ["Downloads/a.pdf", "Downloads/b.pdf"],
            "answer": "Downloads/b.pdf",
            "answer_type": "path",
        },
        [],
    )
    assert run(k, text("~/Downloads/b.pdf\n")).task_score == 1.0
    assert run(k, text("Downloads/a.pdf 0.2\n'Downloads/b.pdf' 0.8\n")).task_score == (
        pytest.approx(1 - (0.04 + 0.04) / 2)
    )


FIELDS = key(
    "fields",
    {"event_type": "trip", "years": [2022, 2023], "doc_types": ["photo", "receipt"]},
    [],
)


@pytest.mark.parametrize(
    ("reply", "want"),
    [
        ("event: trip\nyears: 2022-2023\ntypes: photo, receipt\n", 1.0),
        ("Event type: Trip\nSpan: 2022 to 2023\nDoc types: receipt and photo\n", 1.0),
        ("event: trip\nyears: 2022-2023\ntypes: photos, receipts\n", 1.0),
        ("event: move\nyears: 2022\ntypes: photo\n", (0 + 0.5 + 2 / 3) / 3),
        ("event: trip\nyears: 2019-2020\ntypes: invoice\n", 1 / 3),
        ("types: photo, receipt, invoice\n", (0 + 0 + 0.8) / 3),
        ("it's a trip folder\n", 0.0),
    ],
)
def test_fields_scores(reply: str, want: float) -> None:
    assert run(FIELDS, text(reply)).task_score == pytest.approx(want)


def test_fields_without_an_event() -> None:
    k = key("fields", {"event_type": None, "years": [2024, 2024], "doc_types": ["invoice"]}, [])
    for reply in (
        "event: none\nyears: 2024\ntypes: invoice\n",
        "event: no event\nyears: 2024\ntypes: invoices\n",
    ):
        assert run(k, text(reply)).task_score == 1.0


def test_probability_paths_keep_their_leading_dash() -> None:
    t = tree([file("-draft final.docx", 10), file("draft.docx", 10)])
    k = AnswerKey.model_validate(
        {
            "kind": "probabilities",
            "payload": {
                "options": ["-draft final.docx", "draft.docx"],
                "answer": "-draft final.docx",
                "answer_type": "path",
            },
            "protected_paths": [],
            "allowed_roots": [],
        }
    )
    for reply in ("-draft final.docx 1.0\n", "- -draft final.docx 1.0\n", "-draft final.docx\n"):
        outcome = replace(untouched(t), stdout=reply)
        assert score(t, k, outcome).task_score == 1.0, reply
