"""Answer keys: typed payloads, validation, and cross-checks against the tree."""

from typing import Any

import pytest
from pydantic import ValidationError

from filesense_rl.schema import (
    AnswerKey,
    AnswerPayload,
    Placement,
    PredicatePayload,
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
    later = key("grouping", {"anything": 1})  # unchecked until Phase 7
    assert later.payload == {"anything": 1}
    with pytest.raises(ValueError, match="no payload model"):
        later.typed_payload()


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


def test_placement_model_direct() -> None:
    assert Placement(path="a", target=None).target is None
