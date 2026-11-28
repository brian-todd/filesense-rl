"""Read a directory back into comparable state, without following symlinks."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from filesense_rl.fs.times import to_ns
from filesense_rl.schema import TreeSpec


class FileState(BaseModel):
    """What the filesystem records about one non-directory entry."""

    model_config = ConfigDict(frozen=True)

    path: str
    size: int  # 0 for symlinks, matching the spec convention
    mtime_ns: int
    mode: int | None  # permission bits; None for symlinks (not settable on Linux)
    symlink_to: str | None = None


class TreeState(BaseModel):
    """Canonical (sorted) state of a tree: directly comparable with `==`."""

    model_config = ConfigDict(frozen=True)

    dirs: tuple[str, ...]
    files: tuple[FileState, ...]


def _canonical(dirs: list[str], files: list[FileState]) -> TreeState:
    return TreeState(dirs=tuple(sorted(dirs)), files=tuple(sorted(files, key=lambda f: f.path)))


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
    return _canonical(list(spec.dirs), files)


def snapshot(root: str | Path) -> TreeState:
    """Snapshot every entry under `root` (excluding root itself).

    Raises ValueError on entries a spec can't describe (FIFOs, sockets, devices).
    """
    dirs: list[str] = []
    files: list[FileState] = []
    stack: list[tuple[str, str]] = [(os.fspath(root), "")]
    while stack:
        abs_dir, rel_dir = stack.pop()
        with os.scandir(abs_dir) as it:
            for entry in it:
                rel = f"{rel_dir}/{entry.name}" if rel_dir else entry.name
                st = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(st.st_mode):
                    files.append(
                        FileState(
                            path=rel,
                            size=0,
                            mtime_ns=st.st_mtime_ns,
                            mode=None,
                            symlink_to=os.readlink(entry.path),
                        )
                    )
                elif stat.S_ISDIR(st.st_mode):
                    dirs.append(rel)
                    stack.append((entry.path, rel))
                elif stat.S_ISREG(st.st_mode):
                    files.append(
                        FileState(
                            path=rel,
                            size=st.st_size,
                            mtime_ns=st.st_mtime_ns,
                            mode=stat.S_IMODE(st.st_mode),
                        )
                    )
                else:
                    raise ValueError(f"unsupported file type at {rel!r}: {oct(st.st_mode)}")
    return _canonical(dirs, files)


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
