"""Answer keys: typed payloads, validation, and cross-checks against the tree."""

from typing import Any

import pytest
from pydantic import ValidationError

from filesense_rl.schema import (
    AnswerKey,
    AnswerPayload,
    FieldsPayload,
    GroupingPayload,
    Placement,
    PredicatePayload,
    ProbabilitiesPayload,
    RewardConfig,
    StatePayload,
    check_key,
)

from .factories import file, labels, tree


def _tree():
    return tree(
        [
            file("Downloads/a.pdf", 100),
            file("Downloads/b.zip", 2_000),
            file(".ssh/id_ed25519", 400, mode=0o600, hidden=labels(protected=True)),
            file("link", symlink_to="Downloads/a.pdf"),
        ],
        dirs=["Downloads", ".ssh"],
    )


def key(kind: str, payload: dict[str, Any], **kw: Any) -> AnswerKey:
    fields: dict[str, Any] = {
        "kind": kind,
        "payload": payload,
        "protected_paths": [".ssh/id_ed25519"],
        "allowed_roots": ["."],
    }
    fields.update(kw)
    return AnswerKey.model_validate(fields)


def state(*placements: dict[str, Any], **kw: Any) -> AnswerKey:
    return key("state", {"placements": list(placements), **kw})


def test_payload_is_normalized_to_its_model_dump() -> None:
    k = state({"path": "Downloads/a.pdf", "target": "Downloads/pdf/a.pdf"})
    assert k.payload == {
        "placements": [{"path": "Downloads/a.pdf", "target": "Downloads/pdf/a.pdf", "mode": None}],
        "required_dirs": [],
    }
    assert isinstance(k.typed_payload(), StatePayload)
    assert AnswerKey.model_validate_json(k.model_dump_json()) == k


def test_typed_payload_per_kind() -> None:
    assert isinstance(key("predicate", {"eligible": []}).typed_payload(), PredicatePayload)
    p = key("set", {"answer": ["a", "b"], "answer_type": "path"}).typed_payload()
    assert isinstance(p, AnswerPayload)
    assert (p.beta, p.folder_credit) == (1.0, 0.0)
    probs = {"options": ["invoice", "receipt"], "answer": "receipt", "answer_type": "label"}
    assert isinstance(key("probabilities", probs).typed_payload(), ProbabilitiesPayload)
    fields = {"event_type": "trip", "years": [2022, 2022], "doc_types": ["photo"]}
    f = key("fields", fields)
    assert isinstance(f.typed_payload(), FieldsPayload)
    assert f.payload["doc_types"] == ["photo"]  # stored as plain values
    assert key("fields", fields | {"event_type": None}).payload["event_type"] is None
    g = key("grouping", {"groups": [["a", "b"]], "fixed": ["link"]})
    assert isinstance(g.typed_payload(), GroupingPayload)
    assert g.payload == {"groups": [["a", "b"]], "fixed": ["link"], "bundles": [], "queries": []}


@pytest.mark.parametrize(
    ("kind", "payload", "match"),
    [
        ("state", {"placements": [{"path": "a", "target": "a"}]}, "changes nothing"),
        ("state", {"placements": [{"path": "a", "target": None, "mode": 0o644}]}, "deleted"),
        ("state", {"placements": [{"path": "a", "target": "b", "mode": 0o7777}]}, "mode"),
        ("state", {"placements": [{"path": "/abs", "target": "b"}]}, "relative"),
        ("state", {"placements": [{"path": "a", "target": "../b"}]}, r"'\.\.'"),
        (
            "state",
            {"placements": [{"path": "a", "target": "c"}, {"path": "b", "target": "c"}]},
            "share a target",
        ),
        (
            "state",
            {"placements": [{"path": "a", "target": "c"}, {"path": "a", "target": "d"}]},
            "duplicate",
        ),
        ("state", {"placements": [], "required_dirs": ["x", "x"]}, "duplicate"),
        ("state", {"placements": [], "extra": 1}, "extra"),
        ("predicate", {"eligible": ["a", "a"]}, "duplicate"),
        ("predicate", {"eligible": ["a"], "min_bytes": 0}, "greater than 0"),
        ("exact", {"answer": ["a", "b"], "answer_type": "path"}, "exactly one"),
        ("exact", {"answer": [], "answer_type": "path"}, "exactly one"),
        ("exact", {"answer": ["-3"], "answer_type": "int"}, "decimal digits"),
        ("set", {"answer": ["a", "a"], "answer_type": "path"}, "duplicate"),
        ("set", {"answer": ["a"], "answer_type": "text"}, "answer_type"),
        ("set", {"answer": ["a"], "answer_type": "path", "beta": 0}, "greater than 0"),
        ("exact", {"answer": ["1"], "answer_type": "int", "folder_credit": 0.5}, "path answers"),
        ("exact", {"answer": ["a"], "answer_type": "path", "folder_credit": 1}, "less than 1"),
        (
            "probabilities",
            {"options": ["invoice"], "answer": "invoice", "answer_type": "label"},
            "at least two",
        ),
        (
            "probabilities",
            {"options": ["invoice", "nope"], "answer": "invoice", "answer_type": "label"},
            "nope",
        ),
        (
            "probabilities",
            {"options": ["a", "b"], "answer": "c", "answer_type": "path"},
            "one of the options",
        ),
        (
            "probabilities",
            {"options": ["a", "a"], "answer": "a", "answer_type": "path"},
            "duplicate",
        ),
        (
            "fields",
            {"event_type": "trip", "years": [2023, 2022], "doc_types": ["photo"]},
            "first, last",
        ),
        (
            "fields",
            {"event_type": "party", "years": [2022, 2022], "doc_types": ["photo"]},
            "event_type",
        ),
        ("fields", {"event_type": None, "years": [2022, 2022], "doc_types": []}, "non-empty"),
        ("grouping", {"groups": [[]], "fixed": []}, "empty group"),
        ("grouping", {"groups": [["a"], ["a", "b"]], "fixed": []}, "one group only"),
        ("grouping", {"groups": [["a"]], "fixed": ["a"]}, "fixed file can't be in a group"),
        ("grouping", {"groups": [], "fixed": [], "bundles": [["a"]]}, "at least two"),
        (
            "grouping",
            {"groups": [], "fixed": [], "bundles": [["a", "b"], ["b", "c"]]},
            "one bundle",
        ),
        ("grouping", {"groups": [], "fixed": ["a"], "bundles": [["a", "b"]]}, "in a bundle"),
        (
            "grouping",
            {"groups": [], "fixed": [], "queries": [{"text": " ", "targets": ["a"]}]},
            "text",
        ),
        (
            "grouping",
            {"groups": [], "fixed": [], "queries": [{"text": "x", "targets": []}]},
            "target",
        ),
        (
            "grouping",
            {"groups": [], "fixed": ["a"], "queries": [{"text": "x", "targets": ["a"]}]},
            "fixed file",
        ),
        (
            "grouping",
            {"groups": [], "fixed": [], "queries": [{"text": "x", "targets": ["a"]}] * 11},
            "at most 10",
        ),
    ],
)
def test_bad_payloads_rejected(kind: str, payload: dict[str, Any], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        key(kind, payload)


def test_allowed_roots_rules() -> None:
    assert key("set", {"answer": ["1"], "answer_type": "int"}, allowed_roots=[]).allowed_roots == []
    with pytest.raises(ValidationError, match="alone"):
        key("predicate", {"eligible": []}, allowed_roots=[".", "Downloads"])
    with pytest.raises(ValidationError, match="relative"):
        key("predicate", {"eligible": []}, allowed_roots=["/etc"])


def test_check_key_accepts_a_good_key() -> None:
    check_key(
        _tree(),
        state(
            {"path": "Downloads/a.pdf", "target": "Docs/a.pdf"},
            {"path": "Downloads/b.zip", "target": None},
            required_dirs=["Docs"],
        ),
    )
    check_key(_tree(), key("predicate", {"eligible": ["Downloads/b.zip"], "min_bytes": 2_000}))
    check_key(_tree(), key("set", {"answer": ["Downloads", "link"], "answer_type": "path"}))
    probs = {"options": ["Downloads/a.pdf", "link"], "answer": "link", "answer_type": "path"}
    check_key(_tree(), key("probabilities", probs))
    grouping = {
        "groups": [["Downloads/a.pdf", "Downloads/b.zip"]],
        "fixed": ["link"],
        "queries": [{"text": "the zip", "targets": ["Downloads/b.zip"]}],
    }
    check_key(_tree(), key("grouping", grouping))
    # Placements may swap two files: the final paths are still unique.
    check_key(
        _tree(),
        state(
            {"path": "Downloads/a.pdf", "target": "Downloads/b.zip"},
            {"path": "Downloads/b.zip", "target": "Downloads/a.pdf"},
        ),
    )


@pytest.mark.parametrize(
    ("k", "match"),
    [
        (key("predicate", {"eligible": []}, protected_paths=[]), "protected_paths"),
        (key("predicate", {"eligible": []}, allowed_roots=["Nope"]), "allowed root"),
        (state({"path": "nope", "target": "x"}), "not in the tree"),
        (state({"path": ".ssh/id_ed25519", "target": "x"}), "protected"),
        (state({"path": "link", "target": "link2", "mode": 0o755}), "symlinks"),
        (state({"path": "Downloads/a.pdf", "target": "link"}), "two files at one path"),
        (state({"path": "Downloads/a.pdf", "target": "Downloads"}), "existing dir"),
        (state({"path": "Downloads/a.pdf", "target": "Downloads/b.zip/a.pdf"}), "inside a file"),
        (key("predicate", {"eligible": ["nope"]}), "not in the tree"),
        (key("predicate", {"eligible": [".ssh/id_ed25519"]}), "protected"),
        (key("predicate", {"eligible": ["Downloads/a.pdf"], "min_bytes": 101}), "min_bytes"),
        (key("exact", {"answer": ["Nope"], "answer_type": "path"}), "not in the tree"),
        (
            key(
                "probabilities",
                {"options": ["Downloads", "link"], "answer": "link", "answer_type": "path"},
            ),
            "not a file",
        ),
        (key("grouping", {"groups": [["nope"]], "fixed": ["link"]}), "not in the tree"),
        (key("grouping", {"groups": [[".ssh/id_ed25519"]], "fixed": ["link"]}), "protected"),
        (key("grouping", {"groups": [], "fixed": []}), "symlinks must be fixed"),
    ],
)
def test_check_key_rejects(k: AnswerKey, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        check_key(_tree(), k)


def test_reward_config_defaults_match_plan() -> None:
    cfg = RewardConfig()
    assert (cfg.peek_cost, cfg.step_cost, cfg.error_cost) == (0.02, 0.005, 0.02)
    assert (cfg.protected_touch, cfg.data_loss) == (-1.0, -1.0)
    assert (cfg.churn_weight, cfg.findability_weight) == (0.1, 0.3)
    with pytest.raises(ValidationError):
        RewardConfig(data_loss=0.5)
    with pytest.raises(ValidationError):
        RewardConfig(error_cost=-0.1)
    with pytest.raises(ValidationError):
        RewardConfig(findability_weight=1.5)  # family M: (1 - w) * F1 + w * findability


def test_placement_model_direct() -> None:
    assert Placement(path="a", target=None).target is None
