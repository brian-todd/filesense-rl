"""Write a TreeSpec to disk. The result is a pure function of the spec.

Files are sparse: each is created empty and truncated to its logical size, so a tree with
hundreds of gigabytes of logical data uses almost no real disk. Only names, sizes, modes,
timestamps (file and dir), and symlinks are written; file contents are bound later, through `peek`.

`ctime` cannot be set (the kernel stamps it) and `xattrs` are not written yet.
"""

from __future__ import annotations

import os
from pathlib import Path

from filesense_rl.fs.times import to_ns
from filesense_rl.schema import FileSpec, TreeSpec

DIR_MODE = 0o755


def _times(f: FileSpec) -> tuple[int, int]:
    return to_ns(f.atime), to_ns(f.mtime)


def materialize(spec: TreeSpec, root: str | Path) -> Path:
    """Write `spec` under `root`, which must be missing or empty. Returns the root path.

    Not atomic: if it fails partway, a partial tree is left behind.
    """
    root = Path(root)
    if root.exists():
        if not root.is_dir() or root.is_symlink():
            raise NotADirectoryError(f"materialize root is not a directory: {root}")
        if any(root.iterdir()):
            raise FileExistsError(f"materialize root is not empty: {root}")
    else:
        root.mkdir(parents=True)
    base = os.fspath(root)

    # A path sorts after every one of its prefixes, so parents are created before children.
    for d in sorted(d.path for d in spec.dirs):
        p = os.path.join(base, d)
        os.mkdir(p)
        os.chmod(p, DIR_MODE)  # independent of umask

    # Regular files first, symlinks last, so nothing is ever created through a symlink.
    for f in spec.files:
        if f.is_symlink:
            continue
        fd = os.open(
            os.path.join(base, f.path),
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600,
        )
        try:
            os.ftruncate(fd, f.size)
            os.fchmod(fd, f.mode)
            os.utime(fd, ns=_times(f))  # after truncate, which bumps mtime
        finally:
            os.close(fd)

    for f in spec.files:
        if not f.is_symlink:
            continue
        assert f.symlink_to is not None
        p = os.path.join(base, f.path)
        os.symlink(f.symlink_to, p)
        os.utime(p, ns=_times(f), follow_symlinks=False)

    # Dir mtimes last: creating entries inside a dir bumps its mtime.
    # Setting a dir's times doesn't touch its parent, so order doesn't matter here.
    for d in spec.dirs:
        assert d.mtime is not None  # TreeSpec validation fills every dir mtime
        t = to_ns(d.mtime)
        os.utime(os.path.join(base, d.path), ns=(t, t))

    return root
