import subprocess
import sys

import pytest

from filesense_rl.cli import main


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
