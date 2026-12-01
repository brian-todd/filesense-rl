"""Sandbox image errors say what's wrong with Docker, using a fake `docker` on PATH."""

from pathlib import Path

import pytest

from filesense_rl.env import image


def fake_docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "docker"
    exe.write_text("#!/bin/sh\n" + script)
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))


DENIED = (
    "permission denied while trying to connect to the docker API at unix:///var/run/docker.sock"
)


def test_permission_denied_is_reported_not_rebuilt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_docker(tmp_path, monkeypatch, f'echo "{DENIED}" >&2\nexit 1\n')
    problem = image.docker_problem()
    assert problem is not None
    assert "permission denied" in problem
    assert "docker group" in problem
    assert not image.docker_available()
    with pytest.raises(image.DockerError, match="not usable: permission denied"):
        image.ensure_image()


def test_failed_build_shows_dockers_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_docker(
        tmp_path,
        monkeypatch,
        'case "$1" in\n'
        "  info) exit 0 ;;\n"
        "  image) exit 1 ;;\n"  # not built yet
        '  build) echo "step 3: no space left on device" >&2; exit 1 ;;\n'
        "esac\n",
    )
    with pytest.raises(image.DockerError, match="no space left on device"):
        image.ensure_image()


def test_no_docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    assert image.docker_problem() == "docker is not installed"
