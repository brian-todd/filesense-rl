"""Validation rules for paths inside a tree spec.

Spec paths are POSIX-style, relative to the tree root, and must be safe to join onto any root
without escaping it.
"""

from __future__ import annotations

import posixpath
import unicodedata
from collections.abc import Iterator

NAME_MAX_BYTES = 255  # per-component limit on Linux and macOS


def _utf8(s: str, what: str) -> bytes:
    try:
        return s.encode("utf-8")
    except UnicodeEncodeError as e:
        raise ValueError(f"{what} is not valid UTF-8 (lone surrogate?): {s!r}") from e


def check_rel_path(path: str) -> str:
    """Validate a spec path; return it unchanged or raise ValueError."""
    if not path:
        raise ValueError("path must not be empty")
    if path.startswith("/"):
        raise ValueError(f"path must be relative: {path!r}")
    if "\0" in path:
        raise ValueError(f"path must not contain NUL: {path!r}")
    _utf8(path, "path")
    if not unicodedata.is_normalized("NFC", path):
        raise ValueError(f"path must be NFC-normalized: {path!r}")
    for part in path.split("/"):
        if part in ("", ".", ".."):
            raise ValueError(f"path has an empty, '.' or '..' component: {path!r}")
        if len(part.encode("utf-8")) > NAME_MAX_BYTES:
            raise ValueError(f"path component exceeds {NAME_MAX_BYTES} bytes: {path!r}")
    return path


def check_symlink_target(link_path: str, target: str) -> str:
    """Validate a symlink target: relative, and lexically inside the root. It may dangle."""
    if not target:
        raise ValueError(f"symlink target must not be empty ({link_path!r})")
    if target.startswith("/"):
        raise ValueError(f"symlink target must be relative: {link_path!r} -> {target!r}")
    if "\0" in target:
        raise ValueError(f"symlink target must not contain NUL: {link_path!r}")
    _utf8(target, "symlink target")
    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(link_path), target))
    if resolved == ".." or resolved.startswith("../"):
        raise ValueError(f"symlink escapes the tree root: {link_path!r} -> {target!r}")
    return target


def ancestors(path: str) -> Iterator[str]:
    """Yield every proper ancestor directory of `path`, nearest first ('a/b/c' -> 'a/b', 'a')."""
    parent = posixpath.dirname(path)
    while parent:
        yield parent
        parent = posixpath.dirname(parent)
