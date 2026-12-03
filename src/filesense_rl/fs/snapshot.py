"""Filesystem state, comparable between a spec and a scan of the tree on disk."""

from __future__ import annotations

from filesense_rl.fs.diskops import DirEntry, FileEntry
from filesense_rl.fs.times import to_ns
from filesense_rl.schema import DirState, FileState, TreeSpec, TreeState


def _canonical(dirs: list[DirState], files: list[FileState]) -> TreeState:
    return TreeState(
        dirs=tuple(sorted(dirs, key=lambda d: d.path)),
        files=tuple(sorted(files, key=lambda f: f.path)),
    )


def state_from_spec(spec: TreeSpec) -> TreeState:
    """The state that materializing `spec` should produce."""
    files = [
        FileState(
            path=f.path,
            size=f.size,
            mtime_ns=to_ns(f.mtime),
            mode=None if f.is_symlink else f.mode,
            symlink_to=f.symlink_to,
        )
        for f in spec.files
    ]
    dirs = []
    for d in spec.dirs:
        assert d.mtime is not None  # TreeSpec validation fills every dir mtime
        dirs.append(DirState(path=d.path, mtime_ns=to_ns(d.mtime)))
    return _canonical(dirs, files)


def state_from_scan(dirs: list[DirEntry], files: list[FileEntry], offset_ns: int = 0) -> TreeState:
    """Convert raw scan records (disk-frame times) into spec-frame state."""
    return _canonical(
        [DirState(path=p, mtime_ns=m - offset_ns) for p, m, _ino in dirs],
        [
            FileState(path=p, size=size, mtime_ns=m - offset_ns, mode=mode, symlink_to=target)
            for p, size, m, mode, target, _ino, _id in files
        ],
    )


def identities(files: list[FileEntry]) -> dict[str, str]:
    """Path -> file identity (the spec file index tagged at materialization) for every
    tagged regular file. `mv` keeps the tag, and so does the sandbox's `cp`."""
    return {p: file_id for p, *_rest, file_id in files if file_id is not None}
