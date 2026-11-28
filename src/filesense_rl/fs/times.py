"""Exact conversion between spec datetimes and filesystem nanosecond timestamps."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_US = timedelta(microseconds=1)


def to_ns(dt: datetime) -> int:
    """Nanoseconds since the epoch, computed with integers (no float rounding)."""
    if dt.tzinfo is None:
        raise ValueError(f"timestamp must be timezone-aware: {dt!r}")
    return ((dt - EPOCH) // _US) * 1000


def from_ns(ns: int) -> datetime:
    """Inverse of `to_ns`, truncating to datetime's microsecond resolution."""
    return EPOCH + timedelta(microseconds=ns // 1000)
