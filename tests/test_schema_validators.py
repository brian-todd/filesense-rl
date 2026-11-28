from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from filesense_rl.schema import load_spec, save_spec, spec_hash

from .factories import T0, file, tree

AWKWARD_NAMES = [
    "has space.txt",
    " leading space",
    "trailing space ",
    "-rf",
    "--help",
    ".hidden",
    "it's.txt",
    'say "hi".txt',
    "back\\slash",
    "*glob?[x]",
    "$HOME",
    "new\nline",
    "名前.txt",
    "émoji 😀.png",
    "a" * 255,
    "é" * 127,  # 254 bytes
]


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
