"""Read a directory back into comparable state, without following symlinks."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from filesense_rl.fs.diskops import DirEntry, FileEntry, scan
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


def snapshot(root: str | Path) -> TreeState:
    """Snapshot every entry under `root` (excluding root itself).

    Raises ValueError on entries a spec can't describe (FIFOs, sockets, devices).
    """
    return state_from_scan(*scan(os.fspath(root)))


def disk_usage(root: str | Path) -> int:
    """Real bytes allocated under `root`, including root itself (like `du -s --bytes`
    but counting allocated blocks, not logical size). Hard links are counted once."""
    total = 0
    seen: set[tuple[int, int]] = set()
    stack = [os.fspath(root)]
    root_st = os.lstat(stack[0])
    total += root_st.st_blocks * 512
    while stack:
        with os.scandir(stack.pop()) as it:
            for entry in it:
                st = entry.stat(follow_symlinks=False)
                key = (st.st_dev, st.st_ino)
                if key in seen:
                    continue
                seen.add(key)
                total += st.st_blocks * 512
                if stat.S_ISDIR(st.st_mode):
                    stack.append(entry.path)
    return total
