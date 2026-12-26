"""Build provenance: the commit that made a dataset."""

import subprocess
from pathlib import Path

import pytest

from filesense_rl import provenance


def git(repo: Path, *args: str) -> str:
    # A throwaway repo: never sign (a global commit.gpgsign would prompt for a passphrase).
    ident = [
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "-c",
        "commit.gpgsign=false",
    ]
    cmd = ["git", "-C", str(repo), *ident, *args]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def test_commit_and_changes_in_a_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "src" / "filesense_rl"
    src.mkdir(parents=True)
    (src / "a.py").write_text("x = 1\n")
    (tmp_path / "README.md").write_text("readme\n")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "one")
    monkeypatch.setattr(provenance, "REPO", tmp_path)
    head = git(tmp_path, "rev-parse", "HEAD")
    assert provenance.code_version() == {"commit": head, "dirty": False}
    (tmp_path / "README.md").write_text("changed outside the package\n")
    assert provenance.code_version() == {"commit": head, "dirty": False}
    (src / "a.py").write_text("x = 2\n")
    (src / "b.py").write_text("new\n")
    assert provenance.code_version() == {"commit": head, "dirty": True}


def test_outside_a_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provenance, "REPO", tmp_path)
    assert provenance.code_version() is None
