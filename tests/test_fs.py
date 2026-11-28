import os
import stat
from datetime import UTC, datetime
from pathlib import Path

import pytest

from filesense_rl.fs import disk_usage, materialize, snapshot, state_from_spec
from filesense_rl.fs.times import from_ns, to_ns
from filesense_rl.schema import DirSpec

from .factories import AWKWARD_NAMES, file, tree

GB = 10**9


def test_times_round_trip_exactly() -> None:
    dt = datetime(2023, 7, 4, 1, 2, 3, 456789, tzinfo=UTC)
    assert to_ns(dt) == 1688432523456789000
    assert from_ns(to_ns(dt)) == dt
    assert to_ns(datetime(1970, 1, 1, tzinfo=UTC)) == 0
    assert to_ns(datetime(1969, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)) == -1000


def test_sparse_file_has_logical_size_but_no_blocks(tmp_path: Path) -> None:
    root = materialize(tree([file("big.iso", 50 * GB)]), tmp_path / "t")
    st = os.lstat(root / "big.iso")
    assert st.st_size == 50 * GB
    assert st.st_blocks == 0


def test_modes_and_timestamps(tmp_path: Path) -> None:
    mtime = datetime(2021, 5, 6, 7, 8, 9, 123456, tzinfo=UTC)
    atime = datetime(2022, 1, 1, tzinfo=UTC)
    spec = tree(
        [
            file("ro.txt", 3, mode=0o400, mtime=mtime, atime=atime),
            file("none", 3, mode=0o000, mtime=mtime),
            file("run.sh", 3, mode=0o755, mtime=mtime),
        ]
    )
    root = materialize(spec, tmp_path / "t")
    for name, mode in [("ro.txt", 0o400), ("none", 0o000), ("run.sh", 0o755)]:
        st = os.lstat(root / name)
        assert stat.S_IMODE(st.st_mode) == mode
        assert st.st_mtime_ns == to_ns(mtime)
    assert os.lstat(root / "ro.txt").st_atime_ns == to_ns(atime)


def test_symlinks(tmp_path: Path) -> None:
    link_mtime = datetime(2020, 2, 2, tzinfo=UTC)
    spec = tree(
        [
            file("d/target.txt", 7),
            file("to_file", symlink_to="d/target.txt", mtime=link_mtime),
            file("d/up", symlink_to="../to_file"),
            file("to_dir", symlink_to="d"),
            file("dangling", symlink_to="nope/missing"),
        ],
        dirs=["d"],
    )
    root = materialize(spec, tmp_path / "t")
    assert (root / "to_file").read_bytes() == b"\0" * 7
    assert (root / "d" / "up").resolve() == (root / "d" / "target.txt").resolve()
    assert (root / "to_dir").is_symlink()
    assert (root / "to_dir" / "target.txt").exists()
    assert (root / "dangling").is_symlink()
    assert not (root / "dangling").exists()
    assert os.lstat(root / "to_file").st_mtime_ns == to_ns(link_mtime)
    assert snapshot(root) == state_from_spec(spec)


def test_awkward_names(tmp_path: Path) -> None:
    dirs = ["-dir with space", "-dir with space/.hidden dir"]
    files = [file(f"{dirs[1]}/{name}", i) for i, name in enumerate(AWKWARD_NAMES)]
    files += [file(name, 1) for name in AWKWARD_NAMES]
    spec = tree(files, dirs=dirs)
    root = materialize(spec, tmp_path / "t")
    assert (root / "-rf").exists()
    assert (root / dirs[1] / "new\nline").stat().st_size == AWKWARD_NAMES.index("new\nline")
    assert snapshot(root) == state_from_spec(spec)


def test_empty_dirs_and_empty_tree(tmp_path: Path) -> None:
    t = datetime(2019, 9, 9, tzinfo=UTC)
    spec = tree([], dirs=["a", DirSpec(path="a/b", mtime=t), DirSpec(path="c", mtime=t)])
    assert snapshot(materialize(spec, tmp_path / "t")) == state_from_spec(spec)
    empty = tree([], now=t)
    assert snapshot(materialize(empty, tmp_path / "e")) == state_from_spec(empty)


def test_existing_empty_root_is_ok(tmp_path: Path) -> None:
    spec = tree([file("a", 1)])
    assert snapshot(materialize(spec, tmp_path)) == state_from_spec(spec)


def test_refuses_non_empty_root(tmp_path: Path) -> None:
    (tmp_path / "keep.txt").write_text("precious")
    with pytest.raises(FileExistsError):
        materialize(tree([file("a")]), tmp_path)
    assert (tmp_path / "keep.txt").read_text() == "precious"


def test_refuses_file_root(tmp_path: Path) -> None:
    (tmp_path / "f").write_text("x")
    with pytest.raises(NotADirectoryError):
        materialize(tree([], now=datetime(2020, 1, 1, tzinfo=UTC)), tmp_path / "f")


def test_snapshot_detects_drift(tmp_path: Path) -> None:
    spec = tree([file("d/a", 10), file("b", 5)], dirs=["d"])
    expected = state_from_spec(spec)
    root = materialize(spec, tmp_path / "t")
    assert snapshot(root) == expected

    os.utime(root / "b", ns=(0, 0))
    assert snapshot(root) != expected
    os.utime(root / "b", ns=(0, to_ns(spec.files[1].mtime)))
    assert snapshot(root) == expected

    (root / "d" / "a").chmod(0o600)
    assert snapshot(root) != expected
    (root / "d" / "a").chmod(0o644)
    assert snapshot(root) == expected

    (root / "d" / "new").touch()  # adding an entry bumps the dir's mtime
    (root / "d" / "new").unlink()
    assert snapshot(root) != expected


def test_snapshot_rejects_fifo(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "pipe")
    with pytest.raises(ValueError, match="unsupported file type"):
        snapshot(tmp_path)


def test_materialize_is_deterministic(tmp_path: Path) -> None:
    spec = tree(
        [file("d/x", 100, mode=0o640), file("y", 5 * GB), file("l", symlink_to="d/x")],
        dirs=["d"],
    )
    a = snapshot(materialize(spec, tmp_path / "a"))
    b = snapshot(materialize(spec, tmp_path / "b"))
    assert a == b == state_from_spec(spec)


def test_disk_usage_counts_real_blocks(tmp_path: Path) -> None:
    root = materialize(tree([file("sparse", 10 * GB)]), tmp_path / "t")
    sparse = disk_usage(root)
    (root / "dense").write_bytes(os.urandom(1 << 20))
    assert disk_usage(root) - sparse >= 1 << 20
    assert sparse < 1 << 20


def test_dir_mtimes_materialize(tmp_path: Path) -> None:
    old = datetime(2015, 1, 1, tzinfo=UTC)
    new = datetime(2025, 6, 1, 8, 30, 0, 250000, tzinfo=UTC)
    spec = tree(
        [file("a/b/f", 1, mtime=old), file("a/g", 1, mtime=new)],
        dirs=["a", "a/b", DirSpec(path="e", mtime=old)],
    )
    root = materialize(spec, tmp_path / "t")
    assert os.lstat(root / "a").st_mtime_ns == to_ns(new)
    assert os.lstat(root / "a" / "b").st_mtime_ns == to_ns(old)
    assert os.lstat(root / "e").st_mtime_ns == to_ns(old)
    assert snapshot(root) == state_from_spec(spec)
