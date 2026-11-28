import subprocess
import sys
from pathlib import Path

import pytest

from filesense_rl.cli import main
from filesense_rl.fs import snapshot, state_from_spec
from filesense_rl.schema import save_spec

from .factories import file, tree


def test_help_runs(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for command in ("gen", "materialize", "tasks", "sft", "eval"):
        assert command in out


def test_console_script_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "filesense_rl.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "filesense" in result.stdout


def test_pending_command_reports_phase(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["sft"]) == 2
    assert "phase 8" in capsys.readouterr().err


def test_materialize_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec = tree([file("d/-x y.txt", 10**9), file("l", symlink_to="d")], dirs=["d"])
    spec_path = tmp_path / "spec.json"
    save_spec(spec, spec_path)
    out = tmp_path / "out"

    assert main(["materialize", str(spec_path), str(out)]) == 0
    assert "materialized 2 files, 1 dirs" in capsys.readouterr().out
    assert snapshot(out) == state_from_spec(spec)

    # A second run into the now non-empty root is refused, not merged.
    assert main(["materialize", str(spec_path), str(out)]) == 1
    assert "not empty" in capsys.readouterr().err


def test_sandbox_build(sandbox_image: str, capsys: pytest.CaptureFixture[str]) -> None:
    # (`sandbox gc` isn't exercised here: it would kill any live sandbox on the machine.)
    assert main(["sandbox", "build"]) == 0
    assert capsys.readouterr().out.strip() == sandbox_image
