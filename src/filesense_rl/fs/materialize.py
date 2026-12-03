"""A TreeSpec as disk operations (fs/diskops.py), a pure function of the spec.

Files are sparse: each is created empty and truncated to its logical size, so a tree with
hundreds of gigabytes of logical data uses almost no real disk. Only names, sizes, modes,
timestamps (file and dir), and symlinks are written; contents are bound later, via `peek`.
The sandbox writes them inside its container; `ctime`, which the kernel stamps, goes in an
xattr that the shim reports.
"""

from __future__ import annotations

from filesense_rl.fs.diskops import DirOp, FileOp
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
