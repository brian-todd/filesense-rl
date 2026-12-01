"""Which code made a dataset: the git commit, and whether the package had uncommitted
changes. Recorded in build manifests, to tell which code a dataset came from. Read-only
git; None outside a git checkout."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
SRC = "src/filesense_rl"


def _git(*args: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def code_version() -> dict[str, Any] | None:
    """{"commit": HEAD, "dirty": whether the package differs from it}, or None."""
    if not (REPO / ".git").exists():
        return None
    try:
        return {
            "commit": _git("rev-parse", "HEAD"),
            "dirty": bool(_git("status", "--porcelain", "--", SRC)),
        }
    except OSError, subprocess.CalledProcessError:
        return None
