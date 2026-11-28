"""Hypothesis strategies for random, valid tree specs."""

from __future__ import annotations

import posixpath
import unicodedata
from datetime import UTC, datetime, timedelta, timezone

from hypothesis import strategies as st

from filesense_rl.schema import DirSpec, FileSpec, TreeSpec
from filesense_rl.schema.filespec import MAX_LOOKBACK

from .factories import AWKWARD_NAMES, labels, persona

_ZONES = [UTC, timezone(timedelta(hours=-8)), timezone(timedelta(hours=5, minutes=30))]


def _valid_name(name: str) -> bool:
    return name not in (".", "..") and len(name.encode("utf-8")) <= 255


random_names = (
    st.text(
        alphabet=st.characters(exclude_categories=("Cs",), exclude_characters="/\0"),
        min_size=1,
        max_size=40,
    )
    .map(lambda s: unicodedata.normalize("NFC", s))
    .filter(_valid_name)
)

names = st.one_of(st.sampled_from(AWKWARD_NAMES), random_names)

# Each tree's `now` is drawn between 2000 and 2100.
anchors = st.datetimes(
    min_value=datetime(2000, 1, 1), max_value=datetime(2100, 1, 1), timezones=st.just(UTC)
)


def timestamps_before(now: datetime) -> st.SearchStrategy[datetime]:
    """Aware microsecond-precision datetimes in several zones, inside the 30-year lookback
    before `now`. The bounds are naive (local to the drawn zone), so a day of margin at each
    end absorbs UTC offsets."""
    naive_now = now.replace(tzinfo=None)
    return st.datetimes(
        min_value=naive_now - MAX_LOOKBACK + timedelta(days=1),
        max_value=naive_now - timedelta(days=1),
        timezones=st.sampled_from(_ZONES),
    )


def _join(parent: str, name: str) -> str:
    return f"{parent}/{name}" if parent else name


@st.composite
def tree_specs(draw: st.DrawFn, max_dirs: int = 8, max_files: int = 20) -> TreeSpec:
    now = draw(anchors)
    timestamps = timestamps_before(now)
    used: set[str] = set()
    dirs: list[str] = []
    for _ in range(draw(st.integers(0, max_dirs))):
        path = _join(draw(st.sampled_from(["", *dirs])), draw(names))
        if path not in used:
            used.add(path)
            dirs.append(path)

    files: list[FileSpec] = []
    for _ in range(draw(st.integers(0, max_files))):
        parent = draw(st.sampled_from(["", *dirs]))
        path = _join(parent, draw(names))
        if path in used:
            continue
        used.add(path)
        mtime, ctime, atime = draw(timestamps), draw(timestamps), draw(timestamps)
        if draw(st.booleans()):
            # Symlink to an existing entry, or to a name that may not exist (dangling).
            dest = draw(st.one_of(st.sampled_from(sorted(used)), names))
            target: str | None = posixpath.relpath(dest, start=parent or ".")
            size, mode = 0, 0o644
        else:
            target = None
            size = draw(st.integers(0, 2**40))
            mode = draw(st.integers(0, 0o777))
        files.append(
            FileSpec(
                path=path,
                size=size,
                mtime=mtime,
                ctime=ctime,
                atime=atime,
                mode=mode,
                symlink_to=target,
                hidden=labels(),
                content=None,
            )
        )

    # Empty dirs need an explicit mtime; others may have one or derive it from their children.
    non_empty = {posixpath.dirname(p) for p in [*dirs, *(f.path for f in files)]}
    dir_specs = [
        DirSpec(
            path=d,
            mtime=draw(timestamps if d not in non_empty else st.one_of(st.none(), timestamps)),
        )
        for d in dirs
    ]

    return TreeSpec(
        seed=draw(st.integers(0, 2**32)),
        generator_version="hypothesis",
        # Explicit now, or derived from the newest timestamp (needs at least one timestamp).
        now=now if draw(st.booleans()) or not (dirs or files) else None,
        persona=persona(),
        events=[],
        dirs=dir_specs,
        files=files,
    )
