import json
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
    for command in ("gen", "materialize", "sandbox", "tasks", "sft", "eval"):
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


def test_eval_forwards_to_the_harness(capsys: pytest.CaptureFixture[str]) -> None:
    import importlib.util

    if importlib.util.find_spec("torch") is None:  # CI: no train group
        assert main(["eval", "--help"]) == 1
        assert "uv sync --group train" in capsys.readouterr().err
        return
    with pytest.raises(SystemExit) as exc:
        main(["eval", "--help"])  # the harness's own help
    assert exc.value.code == 0
    assert "eval.report" in capsys.readouterr().out


def test_gen_writes_trees_and_reports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from filesense_rl.emit.life import PRESETS, life_tree
    from filesense_rl.schema import load_spec, spec_hash

    out = tmp_path / "trees"
    args = ["gen", "--seed", "4", "--n", "3", "--size", "small", "--out", str(out), "--report"]
    assert main(args) == 0
    report = capsys.readouterr().out
    assert "generated 3 small trees" in report
    assert "median_size" in report
    for seed in (4, 5, 6):
        spec = life_tree(seed, PRESETS["small"])
        assert load_spec(out / "trees" / f"{spec_hash(spec)}.json") == spec
    assert '"size": "small"' in (out / "manifest.json").read_text()
    assert main(args) == 1  # refuses a non-empty output directory
    assert "not empty" in capsys.readouterr().err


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


def test_tasks_gen_is_deterministic_and_loads_back(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from filesense_rl.tasks.build import generate
    from filesense_rl.tasks.store import load_task_set

    a, b = tmp_path / "a", tmp_path / "b"
    for out in (a, b):
        assert main(["tasks", "gen", "--n", "12", "--seed", "3", "--out", str(out)]) == 0
    assert "wrote 12 tasks" in capsys.readouterr().out
    files = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    for rel in files:
        assert (a / rel).read_bytes() == (b / rel).read_bytes()
    loaded = load_task_set(a)
    assert loaded == list(generate(3, 12))
    # A second run into the same directory is refused.
    assert main(["tasks", "gen", "--n", "2", "--out", str(a)]) == 1
    assert "not empty" in capsys.readouterr().err


def test_tasks_gen_on_life_trees(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from filesense_rl.tasks.build import generate
    from filesense_rl.tasks.store import load_task_set

    out = tmp_path / "life"
    assert main(["tasks", "gen", "--n", "6", "--trees", "life-small", "--out", str(out)]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["trees"] == "life-small"
    assert manifest["generator_version"].startswith("life-")
    assert load_task_set(out) == list(generate(0, 6, trees="life-small"))


def test_tasks_gen_rejects_unknown_family(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["tasks", "gen", "--families", "A,Z"]) == 1
    assert "unknown families ['Z']" in capsys.readouterr().err
    assert main(["tasks", "gen", "--families", "A,G"]) == 1
    assert "need --trees life-small" in capsys.readouterr().err


def test_tasks_check(
    tmp_path: Path, sandbox_image: str, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "set"
    assert main(["tasks", "gen", "--n", "6", "--seed", "1", "--out", str(out)]) == 0
    capsys.readouterr()
    assert main(["tasks", "check", str(out), "--solver", "oracle", "--workers", "6"]) == 0
    report = capsys.readouterr().out
    assert "solver oracle: 6 tasks" in report
    rows = [line.split() for line in report.splitlines()[2:]]
    assert len(rows) == 6
    assert all(row[2] == "1.000" for row in rows)


def test_tasks_check_limit(
    tmp_path: Path, sandbox_image: str, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "set"
    assert main(["tasks", "gen", "--n", "3", "--out", str(out)]) == 0
    capsys.readouterr()
    assert main(["tasks", "check", str(out), "--limit", "0"]) == 0
    assert "solver oracle: 0 tasks" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["tasks", "check", str(out), "--limit", "-1"])
    assert "must be 0 or more" in capsys.readouterr().err


def test_tasks_check_content_needs_no_docker(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "content"
    gen = ["tasks", "gen", "--n", "12", "--families", "G,H,I,J,K,L", "--trees", "life-small"]
    assert main([*gen, "--out", str(out)]) == 0
    capsys.readouterr()
    assert main(["tasks", "check", str(out), "--solver", "heuristic"]) == 0
    report = capsys.readouterr().out
    assert "solver heuristic: 12 tasks" in report
    assert "clear mean" in report
    assert main(["tasks", "check", str(out), "--solver", "oracle"]) == 0
    lines = capsys.readouterr().out.splitlines()[2:]
    assert [line.split()[2] for line in lines] == ["1.000"] * 6


def test_tasks_check_organize(
    tmp_path: Path, sandbox_image: str, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "organize"
    gen = ["tasks", "gen", "--n", "2", "--families", "M", "--trees", "life-small"]
    assert main([*gen, "--out", str(out)]) == 0
    capsys.readouterr()
    assert main(["tasks", "check", str(out), "--solver", "oracle"]) == 0
    rows = [line.split() for line in capsys.readouterr().out.splitlines()[2:]]
    assert rows[0][:2] == ["M", "2"]
    assert float(rows[0][2]) > 0.75
    assert rows[0][5] == "0"  # no hard fails
    assert main(["tasks", "check", str(out), "--solver", "heuristic"]) == 0
    assert "solver heuristic: 0 tasks" in capsys.readouterr().out  # no M version


def test_tasks_check_organize_noop_needs_no_docker(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import filesense_rl.env.image as image

    out = tmp_path / "organize"
    gen = ["tasks", "gen", "--n", "2", "--families", "M", "--trees", "life-small"]
    assert main([*gen, "--out", str(out)]) == 0
    monkeypatch.setattr(image, "docker_available", lambda: False)
    capsys.readouterr()
    assert main(["tasks", "check", str(out), "--solver", "noop"]) == 0
    assert "solver noop: 2 tasks" in capsys.readouterr().out
    assert main(["tasks", "check", str(out), "--solver", "flatten"]) == 1
    assert "Docker is not available" in capsys.readouterr().err
