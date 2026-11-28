"""Write and scan trees on disk. Standard library only.

This module is shared by the host materializer and the sandbox helper that runs inside the
container (which has a bare Python and none of our dependencies), so it must not import
anything outside the standard library. Records are plain tuples to keep it that way.

Timestamps are integer nanoseconds. `offset_ns` shifts every timestamp written to disk
(disk = spec + offset); the sandbox uses it to keep kernel-assigned times consistent with a
tree whose `now` is in the past. Scans return raw disk times; callers subtract the offset.
"""

from __future__ import annotations

import os
import stat

DIR_MODE = 0o755
XATTR_CTIME = "user.filesense.ctime"  # spec-frame ctime, decimal ns (read by the sandbox shim)
XATTR_ID = "user.filesense.id"  # stable file identity (peek, and verifiers telling moved from lost)

# (path, mtime_ns)
DirOp = tuple[str, int]
# (path, size, mode, atime_ns, mtime_ns, ctime_ns, symlink_to, file_id)
FileOp = tuple[str, int, int, int, int, int, "str | None", "str | None"]
# (path, mtime_ns, ino)
DirEntry = tuple[str, int, int]
# (path, size, mtime_ns, mode or None for symlinks, symlink_to, ino, file_id or None)
FileEntry = tuple[str, int, int, "int | None", "str | None", int, "str | None"]


def apply(
    root: str,
    dirs: list[DirOp],
    files: list[FileOp],
    offset_ns: int = 0,
    tag: bool = False,
) -> None:
    """Write a tree under `root`, which must be missing or empty.

    With `tag`, regular files get the spec ctime and identity as user xattrs.
    Not atomic: if it fails partway, a partial tree is left behind.
    """
    if os.path.lexists(root):
        if os.path.islink(root) or not os.path.isdir(root):
            raise NotADirectoryError(f"materialize root is not a directory: {root}")
        if os.listdir(root):
            raise FileExistsError(f"materialize root is not empty: {root}")
    else:
        os.makedirs(root)

    # A path sorts after every one of its prefixes, so parents are created before children.
    for path in sorted(d[0] for d in dirs):
        p = os.path.join(root, path)
        os.mkdir(p)
        os.chmod(p, DIR_MODE)  # independent of umask

    # Regular files first, symlinks last, so nothing is ever created through a symlink.
    for path, size, mode, atime, mtime, ctime, target, file_id in files:
        if target is not None:
            continue
        fd = os.open(
            os.path.join(root, path),
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600,
        )
        try:
            os.ftruncate(fd, size)
            if tag:
                os.setxattr(fd, XATTR_CTIME, str(ctime).encode())
                if file_id is not None:
                    os.setxattr(fd, XATTR_ID, file_id.encode())
            os.fchmod(fd, mode)
            os.utime(fd, ns=(atime + offset_ns, mtime + offset_ns))  # after truncate
        finally:
            os.close(fd)

    for path, _size, _mode, atime, mtime, _ctime, target, _id in files:
        if target is None:
            continue
        p = os.path.join(root, path)
        os.symlink(target, p)
        os.utime(p, ns=(atime + offset_ns, mtime + offset_ns), follow_symlinks=False)

    # Dir mtimes last: creating entries inside a dir bumps its mtime.
    # Setting a dir's times doesn't touch its parent, so order doesn't matter here.
    for path, mtime in dirs:
        t = mtime + offset_ns
        os.utime(os.path.join(root, path), ns=(t, t))


def _file_id(path: str) -> str | None:
    try:
        return os.getxattr(path, XATTR_ID, follow_symlinks=False).decode()
    except OSError:  # untagged (ENODATA) or no xattr support
        return None


def scan(root: str) -> tuple[list[DirEntry], list[FileEntry]]:
    """Every entry under `root` (excluding root itself), without following symlinks.

    Raises ValueError on entries a spec can't describe (FIFOs, sockets, devices).
    """
    dirs: list[DirEntry] = []
    files: list[FileEntry] = []
    stack: list[tuple[str, str]] = [(root, "")]
    while stack:
        abs_dir, rel_dir = stack.pop()
        with os.scandir(abs_dir) as it:
            for entry in it:
                rel = f"{rel_dir}/{entry.name}" if rel_dir else entry.name
                st = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(st.st_mode):
                    target = os.readlink(entry.path)
                    files.append((rel, 0, st.st_mtime_ns, None, target, st.st_ino, None))
                elif stat.S_ISDIR(st.st_mode):
                    dirs.append((rel, st.st_mtime_ns, st.st_ino))
                    stack.append((entry.path, rel))
                elif stat.S_ISREG(st.st_mode):
                    mode = stat.S_IMODE(st.st_mode)
                    file_id = _file_id(entry.path)
                    files.append((rel, st.st_size, st.st_mtime_ns, mode, None, st.st_ino, file_id))
                else:
                    raise ValueError(f"unsupported file type at {rel!r}: {oct(st.st_mode)}")
    return dirs, files
