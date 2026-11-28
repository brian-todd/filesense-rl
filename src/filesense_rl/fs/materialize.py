"""Write a TreeSpec to disk. The result is a pure function of the spec.

Files are sparse: each is created empty and truncated to its logical size, so a tree with
hundreds of gigabytes of logical data uses almost no real disk. Only names, sizes, modes,
timestamps (file and dir), and symlinks are written; contents are bound later, via `peek`.

`ctime` cannot be set (the kernel stamps it) and `xattrs` are not written yet.
"""

from __future__ import annotations

import os
from pathlib import Path

from filesense_rl.fs.diskops import DirOp, FileOp, apply
from filesense_rl.fs.times import to_ns
from filesense_rl.schema import TreeSpec


def spec_ops(spec: TreeSpec) -> tuple[list[DirOp], list[FileOp]]:
    """The spec as plain disk operations (spec-frame ns timestamps). A file's identity is
    its index in `spec.files`."""
    dirs: list[DirOp] = []
    for d in spec.dirs:
        assert d.mtime is not None  # TreeSpec validation fills every dir mtime
        dirs.append((d.path, to_ns(d.mtime)))
    files: list[FileOp] = [
        (
            f.path,
            f.size,
            f.mode,
            to_ns(f.atime),
            to_ns(f.mtime),
            to_ns(f.ctime),
            f.symlink_to,
            str(i),
        )
        for i, f in enumerate(spec.files)
    ]
    return dirs, files


def materialize(spec: TreeSpec, root: str | Path) -> Path:
    """Write `spec` under `root`, which must be missing or empty. Returns the root path.

    Not atomic: if it fails partway, a partial tree is left behind.
    """
    dirs, files = spec_ops(spec)
    apply(os.fspath(root), dirs, files)
    return Path(root)
