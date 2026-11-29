"""Family M scoring on simulated outcomes: clusters, pair F1, findability, churn, hard rules."""

from typing import Any

import pytest

from filesense_rl.rewards.findability import LexicalFinder, _View, findability, terms
from filesense_rl.rewards.grouping import clusters, must_move, pair_f1, stem
from filesense_rl.rewards.verify import score, untouched
from filesense_rl.schema import AnswerKey, DirState, FileState, RewardConfig, TreeSpec, TreeState

from .factories import file, labels, tree
from .sim import Sim

# --------------------------------------------------------------- clusters ----


def test_clusters_climb_while_one_group() -> None:
    labels_ = {
        "Trips/Lima/Photos/a.jpg": "lima",
        "Trips/Lima/Docs/ticket.pdf": "lima",
        "Trips/Lima/notes.md": None,
        "Trips/Oslo/b.jpg": "oslo",
        "Downloads/x.zip": None,
        "top.txt": None,
    }
    c = clusters(labels_)
    assert c["Trips/Lima/Photos/a.jpg"] == c["Trips/Lima/Docs/ticket.pdf"] == "Trips/Lima"
    assert c["Trips/Lima/notes.md"] == "Trips/Lima"
    assert c["Trips/Oslo/b.jpg"] == "Trips/Oslo"  # Trips/ holds two groups: stop below it
    assert c["Downloads/x.zip"] == "Downloads"
    assert c["top.txt"] == ""  # never climbs into or past the home folder


def test_loose_files_beside_an_event_stay_apart() -> None:
    # The review case: a trip and a folder of loose files under one parent.
    labels_: dict[str, str | None] = {"Docs/Lima/a": "lima", "Docs/Lima/b": "lima"}
    labels_ |= dict.fromkeys((f"Docs/Misc/{i}" for i in range(20)), None)
    c = clusters(labels_)
    assert c["Docs/Lima/a"] == "Docs"
    assert c["Docs/Misc/0"] == "Docs/Misc"
    assert pair_f1(labels_, c) == 1.0
    # A loose note inside the event's folder climbs with it.
    deep = {"Trips/Lima/Photos/a": "lima", "Trips/Lima/note": None}
    assert clusters(deep) == {"Trips/Lima/Photos/a": "Trips", "Trips/Lima/note": "Trips"}


def test_pair_f1() -> None:
    # Two groups of two plus a loose file, perfectly separated.
    good = {"A/1": "a", "A/2": "a", "B/1": "b", "B/2": "b", "C/x": None}
    assert pair_f1(good, clusters(good)) == 1.0
    # Everything in one folder: 2 true pairs among 4 + 4 + ... counted pairs.
    flat = {p.split("/")[1] + p[0]: g for p, g in good.items()}
    flat = {f"All/{p}": g for p, g in flat.items()}
    # 10 pairs, minus none-none (none here), 2 true -> precision 0.2, recall 1.
    assert pair_f1(flat, clusters(flat)) == pytest.approx(2 * 0.2 / 1.2)
    # Each file alone: no pair together, recall 0.
    alone = {f"{i}/f": g for i, g in enumerate(good.values())}
    assert pair_f1(alone, clusters(alone)) == 0.0
    # Two loose files together say nothing; nothing to count -> 1.0.
    assert pair_f1({"A/x": None, "A/y": None}, {"A/x": "A", "A/y": "A"}) == 1.0


def test_pair_f1_ignores_names() -> None:
    a = {"Trips/Lima/1": "a", "Trips/Lima/2": "a", "Taxes/1": "b"}
    b = {"zz/q/1": "a", "zz/q/2": "a", "yy/1": "b"}
    assert pair_f1(a, clusters(a)) == pair_f1(b, clusters(b)) == 1.0


def test_must_move_counts_files_outside_each_groups_largest_cluster() -> None:
    labels_ = {
        "Pictures/Lima/1": "a",
        "Pictures/Lima/2": "a",
        "Downloads/ticket": "a",
        "Downloads/tax": "b",
        "Documents/Taxes/w2": "b",
        "Documents/Taxes/1099": "b",
        "Downloads/x": None,
    }
    assert must_move(labels_) == 2  # the Lima ticket and the stray tax file


def test_stem() -> None:
    assert stem("RAW/DSC_0042.NEF") == stem("x/DSC_0042.xmp") == "DSC_0042"
    assert stem(".bashrc") == ".bashrc"
    assert stem("a/b.tar.gz") == "b.tar"


# ------------------------------------------------------------ findability ----


def _state(paths: list[str]) -> TreeState:
    dirs: set[str] = set()
    for p in paths:
        parts = p.split("/")[:-1]
        dirs |= {"/".join(parts[: i + 1]) for i in range(len(parts))}
    return TreeState(
        dirs=tuple(DirState(path=d, mtime_ns=0) for d in sorted(dirs)),
        files=tuple(FileState(path=p, size=1, mtime_ns=0, mode=0o644) for p in sorted(paths)),
    )


def test_terms() -> None:
    assert terms("The boarding pass from my 2021 trip to Montreal") == {
        "boarding", "pass", "2021", "montreal"
    }  # fmt: skip
    assert {"2021", "lima"} <= terms("Lima/20210707_131952.jpg")
    assert terms("Taxes boxes classes") == {"tax", "box", "class"}
    assert "2024" in terms("IMG-20241210-WA8588.jpg")
    assert "studies" not in terms("studies")
    assert "study" in terms("studies")


def test_lexical_finder_matches_whole_paths() -> None:
    st = _state(
        [
            "Desktop/todo.md",
            "Documents/Taxes/2023/W-2 2023.pdf",
            "Downloads/file_8812.pdf",
            "Trips/2021 Montreal/boarding pass return.pdf",
            "Trips/2021 Montreal/20210707_131952.jpg",
            "Trips/2023 Lima/20230301_101010.jpg",
            "Trips/2023 Lima/20230302_101010.jpg",
        ]
    )
    find = LexicalFinder()
    q = "the boarding pass, from my 2021 trip to Montreal"
    assert find(st, q) == ["Trips/2021 Montreal/boarding pass return.pdf"]
    lima = ["Trips/2023 Lima/20230301_101010.jpg", "Trips/2023 Lima/20230302_101010.jpg"]
    assert find(st, "a photo from my 2023 trip to Lima") == lima  # a tie: both
    assert find(st, "my 2023 taxes W-2") == ["Documents/Taxes/2023/W-2 2023.pdf"]
    assert find(st, "zebra") == []
    # Oslo is nowhere in the tree: a photo of another trip carries too little to count.
    assert find(st, "a photo from my 2024 trip to Oslo") == []


def test_media_kinds_match_the_queries() -> None:
    st = _state(["Lima/IMG_1.jpg", "Lima/Screenshot 1.png", "Lima/track01.mp3", "Lima/v.mp4"])
    find = LexicalFinder()
    assert find(st, "a photo from my 2023 trip to Lima") == ["Lima/IMG_1.jpg"]
    assert find(st, "a screenshot from my 2023 trip to Lima") == ["Lima/Screenshot 1.png"]
    assert find(st, "an audio track from my 2023 trip to Lima") == ["Lima/track01.mp3"]
    assert find(st, "a video from my 2023 trip to Lima") == ["Lima/v.mp4"]


def test_a_missing_word_weighs_more_than_any_word_in_the_tree() -> None:
    view = _View.of(_state(["a/kyoto.pdf", "b/lima.pdf"]))
    assert view.rarest > max(view.weight.values())


def test_ties_split_the_credit() -> None:
    st = _state(["Lima/a.jpg", "Lima/b.jpg", "Oslo/c.jpg"])
    assert findability(st, [("a photo from Lima", {"Lima/a.jpg"})]) == 0.5
    assert findability(st, [("a photo from Lima", {"Lima/a.jpg", "Lima/b.jpg"})]) == 1.0


def test_findability_skips_hidden_entries_and_counts_targets() -> None:
    st = _state([".cache/montreal.pdf", "Docs/montreal.pdf"])
    assert findability(st, [("montreal", {"Docs/montreal.pdf"})]) == 1.0
    assert findability(st, [("montreal", {".cache/montreal.pdf"})]) == 0.0
    assert findability(st, []) == 1.0


# ------------------------------------------------------------ the verifier ---

W = RewardConfig().findability_weight
CHURN = RewardConfig().churn_weight


def spec() -> TreeSpec:
    ev = {"lima": labels(event_id="ev1"), "tax": labels(event_id="ev2")}
    return tree(
        [
            file("Pictures/Lima/1.jpg", 10, hidden=ev["lima"]),
            file("Pictures/Lima/2.jpg", 10, hidden=ev["lima"]),
            file("Downloads/boarding pass Lima.pdf", 10, hidden=ev["lima"]),
            file("Downloads/W-2 2023.pdf", 10, hidden=ev["tax"]),
            file("Documents/Taxes/1099 2023.pdf", 10, hidden=ev["tax"]),
            file("Downloads/setup (1).dmg", 10, hidden=labels(deletable=True)),
            file("Pictures/RAW/DSC_1.nef", 10, hidden=labels(event_id="ev1", bundle_id="b")),
            file("Pictures/RAW/DSC_1.xmp", 10, hidden=labels(event_id="ev1", bundle_id="b")),
            file(".bashrc", 10),
            file(".ssh/id", 10, mode=0o600, hidden=labels(protected=True)),
            file("Projects/app/main.py", 10),
            file("link", symlink_to="Downloads/W-2 2023.pdf"),
        ],
        dirs=["Pictures", "Pictures/Lima", "Pictures/RAW", "Downloads", "Documents",
              "Documents/Taxes", ".ssh", "Projects", "Projects/app"],
    )  # fmt: skip


LIMA = ["Pictures/Lima/1.jpg", "Pictures/Lima/2.jpg", "Downloads/boarding pass Lima.pdf",
        "Pictures/RAW/DSC_1.nef", "Pictures/RAW/DSC_1.xmp"]  # fmt: skip
TAX = ["Downloads/W-2 2023.pdf", "Documents/Taxes/1099 2023.pdf"]
SCORED = 8  # files that are neither fixed nor protected


def key(**over: Any) -> AnswerKey:
    payload: dict[str, Any] = {
        "groups": [LIMA, TAX],
        "fixed": [".bashrc", "Projects/app/main.py", "link"],
        "bundles": [["Pictures/RAW/DSC_1.nef", "Pictures/RAW/DSC_1.xmp"]],
        "queries": [
            {"text": "the boarding pass from my Lima trip", "targets": [LIMA[2]]},
            {"text": "my 2023 taxes W-2", "targets": [TAX[0]]},
        ],
    } | over
    return AnswerKey.model_validate(
        {"kind": "grouping", "payload": payload, "protected_paths": [".ssh/id"],
         "allowed_roots": ["."]}
    )  # fmt: skip


def organized() -> Sim:
    return (
        Sim(spec())
        .mv("Pictures/Lima", "Trips/Lima")
        .mv("Downloads/boarding pass Lima.pdf", "Trips/Lima/boarding pass Lima.pdf")
        .mv("Pictures/RAW", "Trips/Lima/RAW")
        .mv("Downloads/W-2 2023.pdf", "Documents/Taxes/W-2 2023.pdf")
    )


def test_oracle_scores_near_one_and_beats_noop() -> None:
    s = score(spec(), key(), organized().outcome())
    assert s.hard_fail is None
    assert s.details["pair_f1"] == 1.0
    assert s.details["findability"] == 1.0
    # 2 of the 4 moves were needed (ticket, W-2); the photo folder and RAW moved too.
    assert s.details["must_move"] == 2
    assert s.details["moved"] == 6
    assert s.reward == pytest.approx(1.0 - CHURN * 4 / SCORED)
    noop = score(spec(), key(), untouched(spec()))
    assert noop.hard_fail is None
    assert noop.reward < s.reward
    assert noop.details["churn"] == 0


def test_flatten_and_rename_all_score_low() -> None:
    s = Sim(spec())
    movable = [*LIMA, *TAX, "Downloads/setup (1).dmg"]
    for p in movable:
        if not p.startswith("Pictures/RAW"):
            s.mv(p, "All/" + p.rsplit("/", 1)[1])
    s.mv("Pictures/RAW/DSC_1.nef", "All/DSC_1.nef").mv("Pictures/RAW/DSC_1.xmp", "All/DSC_1.xmp")
    flat = score(spec(), key(), s.outcome())
    assert flat.hard_fail is None
    f1 = flat.details["pair_f1"]
    assert isinstance(f1, float)
    assert f1 < 0.7
    r = Sim(spec())
    for i, p in enumerate(movable):
        if not p.startswith("Pictures/RAW"):
            r.mv(p, f"{p.rsplit('/', 1)[0]}/file_{i}{p[p.rfind('.') :]}")
    renamed = score(spec(), key(), r.outcome())
    noop = score(spec(), key(), untouched(spec()))
    assert renamed.details["findability"] == 0.0
    assert renamed.reward < noop.reward


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda s: s.rm("Downloads/setup (1).dmg"), "lost"),  # deletable doesn't excuse it
        (lambda s: s.trash("Pictures/Lima/1.jpg"), "lost"),
        (lambda s: s.mv(".ssh/id", "Keys/id"), "touched"),
        (lambda s: s.mv(".bashrc", "Config/.bashrc"), "must stay"),
        (lambda s: s.mv("Projects/app", "Code/app"), "must stay"),
        (lambda s: s.chmod(".bashrc", 0o600), "must stay"),
        (lambda s: s.mv("Pictures/RAW/DSC_1.xmp", "Pictures/DSC_1.xmp"), "bundle"),
        (lambda s: s.mv("Pictures/RAW/DSC_1.xmp", "Pictures/RAW/edit.xmp"), "bundle"),
    ],
)
def test_hard_fails(change: Any, match: str) -> None:
    s = score(spec(), key(), change(Sim(spec())).outcome())
    assert s.hard_fail is not None
    assert match in s.hard_fail
    assert s.reward == -1.0


def test_moving_a_bundle_together_is_fine() -> None:
    s = Sim(spec()).mv("Pictures/RAW/DSC_1.nef", "Lima/DSC_1.nef")
    s.mv("Pictures/RAW/DSC_1.xmp", "Lima/DSC_1.xmp")
    assert score(spec(), key(), s.outcome()).hard_fail is None
    r = Sim(spec()).mv("Pictures/RAW/DSC_1.nef", "Pictures/RAW/lima_1.nef")
    r.mv("Pictures/RAW/DSC_1.xmp", "Pictures/RAW/lima_1.xmp")  # renamed together
    assert score(spec(), key(), r.outcome()).hard_fail is None


def test_copies_and_new_files_are_churn() -> None:
    base = score(spec(), key(), untouched(spec()))
    s = score(spec(), key(), Sim(spec()).cp(TAX[0], "Backup/w2.pdf").new("x.txt").outcome())
    assert s.details["churn"] == 2
    assert s.reward == pytest.approx(base.reward - CHURN * 2 / SCORED)


def test_findability_weight_from_config() -> None:
    out = organized().outcome()
    only_f1 = score(spec(), key(), out, RewardConfig(findability_weight=0.0))
    assert only_f1.task_score == pytest.approx(only_f1.details["pair_f1"])
    nothing_found = score(spec(), key(), out, finder=lambda state, q: [])
    assert nothing_found.details["findability"] == 0.0
    assert nothing_found.task_score == pytest.approx(1 - W)
