"""Tree listings shown to the model in the one-shot prompt.

One line per entry, in tree order (a dir comes right before its contents):

    drwxr-xr-x          -  2024-02-28 11:43:00  Documents/
    -rw-r--r--     245760  2024-02-10 09:00:00  'Documents/Taxes/2023 W-2.pdf'
    lrwxrwxrwx          -  2024-02-28 12:00:00  notes -> Documents/notes.md

Columns: type and permissions, size in bytes ("-" for dirs and symlinks), modification
time in UTC, and the path relative to the home folder. Dirs end in "/". Paths are quoted
exactly as GNU `ls` quotes names in a terminal (QUOTING_STYLE=shell-escape), so the
model sees the same quoting the tools show.
"""

from __future__ import annotations

import stat
from dataclasses import dataclass
from datetime import UTC, datetime

from filesense_rl.env.sandbox.helper import quote as _quote_always
from filesense_rl.fs.diskops import DIR_MODE
from filesense_rl.fs.times import to_ns
from filesense_rl.schema import TreeSpec, TreeState

# Measured against GNU ls 9.7 in the sandbox (tests/test_render.py re-checks it).
_QUOTE_ANYWHERE = frozenset(" !\"$&'()*;<=>?[\\^`|")
_QUOTE_AT_START = frozenset("#~")


def shell_escape(name: str) -> str:
    """GNU 'shell-escape' quoting: bare when safe, otherwise as 'shell-escape-always'."""
    needs = (
        not name
        or name[0] in _QUOTE_AT_START
        or any(c in _QUOTE_ANYWHERE or ord(c) < 32 or ord(c) == 127 for c in name)
    )
    return _quote_always(name) if needs else name


@dataclass(frozen=True)
class Row:
    path: str
    kind: str  # "d", "-", or "l"
    mode: int  # permission bits
    size: int | None  # None for dirs and symlinks
    mtime_ns: int
    target: str | None = None  # symlink target


def rows_from_spec(spec: TreeSpec) -> list[Row]:
    rows = [Row(d.path, "d", DIR_MODE, None, to_ns(d.mtime)) for d in spec.dirs if d.mtime]
    for f in spec.files:
        if f.is_symlink:
            rows.append(Row(f.path, "l", 0o777, None, to_ns(f.mtime), f.symlink_to))
        else:
            rows.append(Row(f.path, "-", f.mode, f.size, to_ns(f.mtime)))
    return rows


def rows_from_state(state: TreeState, *, dirs: bool = True) -> list[Row]:
    rows = [Row(d.path, "d", DIR_MODE, None, d.mtime_ns) for d in state.dirs] if dirs else []
    for f in state.files:
        if f.symlink_to is not None:
            rows.append(Row(f.path, "l", 0o777, None, f.mtime_ns, f.symlink_to))
        else:
            rows.append(Row(f.path, "-", f.mode or 0, f.size, f.mtime_ns))
    return rows


def _mode_string(kind: str, mode: int) -> str:
    type_bits = {"d": stat.S_IFDIR, "-": stat.S_IFREG, "l": stat.S_IFLNK}[kind]
    return stat.filemode(type_bits | mode)


def _time(ns: int) -> str:
    return datetime.fromtimestamp(ns // 1_000_000_000, UTC).strftime("%Y-%m-%d %H:%M:%S")


def render_rows(rows: list[Row]) -> str:
    """The listing text, one line per row, ending in a newline (empty for no rows)."""
    ordered = sorted(rows, key=lambda r: r.path.split("/"))
    sizes = ["-" if r.size is None else str(r.size) for r in ordered]
    width = max((len(s) for s in sizes), default=1)
    lines = []
    for r, size in zip(ordered, sizes, strict=True):
        name = shell_escape(r.path) + ("/" if r.kind == "d" else "")
        if r.target is not None:
            name += " -> " + shell_escape(r.target)
        lines.append(
            f"{_mode_string(r.kind, r.mode)}  {size:>{width}}  {_time(r.mtime_ns)}  {name}"
        )
    return "".join(line + "\n" for line in lines)


def render_listing(spec: TreeSpec) -> str:
    return render_rows(rows_from_spec(spec))
