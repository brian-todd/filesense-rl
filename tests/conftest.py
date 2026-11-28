"""Shared fixtures. Docker-backed tests use `sandbox_image`; without Docker they are
skipped, unless FILESENSE_REQUIRE_DOCKER=1 (as in CI), which turns the skip into a failure."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterator

import pytest

from filesense_rl.env.docker import LABEL
from filesense_rl.env.image import docker_available

from .docker import require_image


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--update-goldens",
        action="store_true",
        help="rewrite tests/golden/*.txt from current tool output instead of comparing",
    )


@pytest.fixture(scope="session")
def sandbox_image() -> str:
    return require_image(os.environ.get("FILESENSE_REQUIRE_DOCKER") == "1")


def _sandbox_containers() -> list[str]:
    r = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label={LABEL}=1"],
        capture_output=True,
        text=True,
        check=False,
    )
    return r.stdout.split()


@pytest.fixture(scope="session", autouse=True)
def _no_leaked_containers() -> Iterator[None]:
    yield
    if docker_available():
        leaked = _sandbox_containers()
        assert not leaked, f"sandbox containers left behind: {leaked}"
