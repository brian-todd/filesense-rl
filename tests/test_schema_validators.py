from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from filesense_rl.schema import DirSpec, TreeSpec, load_spec, save_spec, spec_hash
from filesense_rl.schema.filespec import MAX_LOOKBACK

from .factories import AWKWARD_NAMES, T0, file, tree


@pytest.mark.parametrize("name", AWKWARD_NAMES)
def test_awkward_names_accepted(name: str) -> None:
    assert file(name).path == name


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/abs",
        "a/",
        "a//b",
        "./a",
        "a/./b",
        "..",
        "a/../b",
        "nul\0byte",
        "lone\ud800surrogate",
        "é",  # NFD form of "é"
        "a" * 256,
        "é" * 128,  # 256 bytes
    ],
)
def test_unsafe_paths_rejected(path: str) -> None:
    with pytest.raises(ValidationError):
        file(path)


def test_naive_timestamp_rejected() -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        file("a", mtime=datetime(2024, 1, 1))


def test_timestamps_normalized_to_utc() -> None:
    plus5 = timezone(timedelta(hours=5))
    f = file("a", mtime=T0.astimezone(plus5))
    assert f.mtime == T0
    assert f.mtime.tzinfo is UTC


def test_hash_ignores_timezone_representation() -> None:
    plus5 = timezone(timedelta(hours=5))
    a = tree([file("a", mtime=T0)])
    b = tree([file("a", mtime=T0.astimezone(plus5))])
    assert spec_hash(a) == spec_hash(b)


@pytest.mark.parametrize("mode", [-1, 0o1000, 0o4755])
def test_bad_mode_rejected(mode: int) -> None:
    with pytest.raises(ValidationError, match="mode"):
        file("a", mode=mode)


@pytest.mark.parametrize("mode", [0, 0o400, 0o644, 0o777])
def test_good_mode_accepted(mode: int) -> None:
    assert file("a", mode=mode).mode == mode


def test_negative_size_rejected() -> None:
    with pytest.raises(ValidationError, match="size"):
        file("a", size=-1)


@pytest.mark.parametrize(
    ("link", "target"),
    [
        ("link", "missing"),  # dangling is fine
        ("link", "d/sub/x"),
        ("d/link", "../x"),
        ("d/e/link", "../../x"),
        ("d/link", "."),
        ("link", "a/../b"),
    ],
)
def test_symlink_targets_accepted(link: str, target: str) -> None:
    assert file(link, symlink_to=target).is_symlink


@pytest.mark.parametrize(
    ("link", "target"),
    [
        ("link", "/etc/passwd"),
        ("link", ".."),
        ("link", "../x"),
        ("d/link", "../../x"),
        ("link", "a/../../x"),
        ("link", ""),
        ("link", "nul\0"),
    ],
)
def test_symlink_targets_rejected(link: str, target: str) -> None:
    with pytest.raises(ValidationError):
        file(link, symlink_to=target)


def test_symlink_size_must_be_zero() -> None:
    with pytest.raises(ValidationError, match="size 0"):
        file("link", size=10, symlink_to="x")


def test_tree_requires_all_parent_dirs() -> None:
    with pytest.raises(ValidationError, match="missing from dirs"):
        tree([file("a/b/c.txt")], dirs=["a/b"])
    with pytest.raises(ValidationError, match="missing from dirs"):
        tree([], dirs=["a/b"])
    tree([file("a/b/c.txt")], dirs=["a", "a/b"])


def test_tree_rejects_duplicates_and_conflicts() -> None:
    with pytest.raises(ValidationError, match="duplicate file"):
        tree([file("a"), file("a")])
    with pytest.raises(ValidationError, match="duplicates"):
        tree([], dirs=["a", "a"])
    with pytest.raises(ValidationError, match="both a file and a dir"):
        tree([file("a")], dirs=["a"])
    with pytest.raises(ValidationError, match="missing from dirs"):
        tree([file("a"), file("a/b")])  # a file used as a parent


def test_tree_rejects_bad_dir_path() -> None:
    with pytest.raises(ValidationError):
        tree([], dirs=["a/../b"])


def test_spec_hash_is_stable_and_sensitive() -> None:
    a = tree([file("x", 1)], seed=1)
    assert spec_hash(a) == spec_hash(tree([file("x", 1)], seed=1))
    assert spec_hash(a) != spec_hash(tree([file("x", 2)], seed=1))
    assert spec_hash(a) != spec_hash(tree([file("x", 1)], seed=2))


def test_save_load_round_trip(tmp_path: Path) -> None:
    spec = tree([file("d/名前 'x'.txt", 5)], dirs=["d"])
    out = tmp_path / "spec.json"
    save_spec(spec, out)
    loaded = load_spec(out)
    assert loaded == spec
    assert spec_hash(loaded) == spec_hash(spec)


def test_dir_mtime_derived_from_newest_child() -> None:
    older, newer, newest = T0 - timedelta(days=30), T0 - timedelta(days=1), T0
    spec = tree(
        [
            file("a/old.txt", mtime=older),
            file("a/b/c/deep.txt", mtime=newest),  # propagates up through b/c and b
            file("x/link", symlink_to="../a", mtime=newer),
        ],
        dirs=["a", "a/b", "a/b/c", "x"],
    )
    mtimes = {d.path: d.mtime for d in spec.dirs}
    assert mtimes == {"a": newest, "a/b": newest, "a/b/c": newest, "x": newer}


def test_explicit_dir_mtime_wins_and_propagates() -> None:
    pinned = T0 - timedelta(days=400)
    spec = tree(
        [file("a/b/f", mtime=T0)],
        dirs=["a", DirSpec(path="a/b", mtime=pinned)],
    )
    assert {d.path: d.mtime for d in spec.dirs} == {"a": pinned, "a/b": pinned}


def test_empty_dir_needs_explicit_mtime() -> None:
    with pytest.raises(ValidationError, match="needs an explicit mtime"):
        tree([], dirs=["empty"])
    assert tree([], dirs=[DirSpec(path="empty", mtime=T0)]).dirs[0].mtime == T0


def test_dirs_accept_bare_strings_and_fill_mtimes_once() -> None:
    raw = tree([file("a/f")], dirs=["a"]).model_dump(mode="json") | {"dirs": ["a"]}
    spec = TreeSpec.model_validate(raw)
    assert spec.dirs == [DirSpec(path="a", mtime=T0)]
    # A validated spec stores explicit mtimes, so re-validating is a no-op.
    assert TreeSpec.model_validate_json(spec.model_dump_json()) == spec
    assert spec_hash(spec) == spec_hash(tree([file("a/f")], dirs=[DirSpec(path="a", mtime=T0)]))


def test_dir_mtime_must_be_aware() -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        DirSpec(path="a", mtime=datetime(2024, 1, 1))


def test_timestamps_must_fit_30_year_lookback() -> None:
    edge = T0 - MAX_LOOKBACK
    tree([file("new", mtime=T0), file("old", mtime=edge, atime=edge, ctime=edge)])
    too_old = edge - timedelta(microseconds=1)
    for field in ("mtime", "ctime", "atime"):
        overrides: dict[str, Any] = {field: too_old}
        with pytest.raises(ValidationError, match="30-year"):
            tree([file("new", mtime=T0), file("old", **overrides)])
    with pytest.raises(ValidationError, match="30-year"):
        tree([file("d/f", mtime=T0)], dirs=[DirSpec(path="d", mtime=too_old)])


def test_now_defaults_to_newest_timestamp() -> None:
    spec = tree([file("a", mtime=T0 - timedelta(days=3), atime=T0 + timedelta(hours=1))])
    assert spec.now == T0 + timedelta(hours=1)


def test_explicit_now_must_not_precede_timestamps() -> None:
    later = T0 + timedelta(days=10)
    assert tree([file("a")], now=later).now == later
    with pytest.raises(ValidationError, match="after the tree's now"):
        tree([file("a")], now=T0 - timedelta(seconds=1))


def test_lookback_is_measured_from_now() -> None:
    now = T0 + timedelta(days=365)
    # The window ends at `now`, not at the newest file timestamp (T0).
    tree([file("a", mtime=T0 - MAX_LOOKBACK + timedelta(days=366))], now=now)
    with pytest.raises(ValidationError, match="30-year"):
        tree([file("a", mtime=T0 - MAX_LOOKBACK + timedelta(days=364))], now=now)


def test_empty_tree_needs_explicit_now() -> None:
    with pytest.raises(ValidationError, match="explicit now"):
        tree([])
    assert tree([], now=T0).now == T0
