"""Listings, the one-shot prompt, and response parsing."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from filesense_rl.env.docker import TOOL_ENV, DockerSandbox
from filesense_rl.render.listing import render_listing, render_rows, rows_from_state, shell_escape
from filesense_rl.render.prompt import (
    content_messages,
    content_system,
    episode_messages,
    one_shot_messages,
    organize_messages,
)
from filesense_rl.render.response import parse_response, script_response
from filesense_rl.schema import DirSpec, Task

from .factories import AWKWARD_NAMES, file, tree
from .test_golden import GOLDEN_DIR, golden_spec

T = datetime(2024, 3, 1, 12, 0, 0, tzinfo=UTC)


def test_listing_format() -> None:
    spec = tree(
        [
            file("Docs/a b.txt", 1_234, mtime=datetime(2024, 1, 2, 3, 4, 5, 999_999, tzinfo=UTC)),
            file("Docs-old/x", 7, mode=0o755),
            file("run.sh", 12_345_678, mode=0o700),
            file("link", symlink_to="Docs/a b.txt"),
        ],
        dirs=["Docs", "Docs-old", DirSpec(path="Empty", mtime=T)],
        now=T,
    )
    assert render_listing(spec) == (
        "drwxr-xr-x         -  2024-01-02 03:04:05  Docs/\n"
        "-rw-r--r--      1234  2024-01-02 03:04:05  'Docs/a b.txt'\n"
        "drwxr-xr-x         -  2024-03-01 12:00:00  Docs-old/\n"
        "-rwxr-xr-x         7  2024-03-01 12:00:00  Docs-old/x\n"
        "drwxr-xr-x         -  2024-03-01 12:00:00  Empty/\n"
        "lrwxrwxrwx         -  2024-03-01 12:00:00  link -> 'Docs/a b.txt'\n"
        "-rwx------  12345678  2024-03-01 12:00:00  run.sh\n"
    )


def test_listing_from_state_matches_spec_listing() -> None:
    from filesense_rl.fs import state_from_spec

    spec = golden_spec()
    assert render_rows(rows_from_state(state_from_spec(spec))) == render_listing(spec)


def test_empty_listing() -> None:
    assert render_listing(tree([], now=T)) == ""


QUOTE_PROBES = sorted(
    {
        *AWKWARD_NAMES,
        *(f"a{c}b" for c in "!\"#$%&'()*+,-:;<=>?@[\\]^_`{|}~ é😀"),
        *(f"{c}b" for c in "#~-=%{}"),
        "plain.txt",
    }
)


def test_shell_escape_matches_gnu_ls(sandbox_image: str) -> None:
    spec = tree([file(f"d/{n}") for n in QUOTE_PROBES], dirs=["d"])
    with DockerSandbox(spec, image=sandbox_image) as sb:
        shown = sb.run(["ls", "-1AU", "d"], env=TOOL_ENV).stdout.decode().splitlines()
    # Quoted names never span lines, so compare as sorted lists.
    assert sorted(shown) == sorted(shell_escape(n) for n in QUOTE_PROBES)


def test_prompt_golden(request: pytest.FixtureRequest) -> None:
    task = Task(
        id="A.example.0",
        family="A",
        instruction="Move the installers in Downloads into a new folder, Installers.",
        observation="listing",
        read_mode="none",
        read_budget=0,
        tree_ref="golden",
        difficulty={},
    )
    got = "".join(
        f"### {m['role']}\n{m['content']}\n" for m in one_shot_messages(task, golden_spec())
    )
    path: Path = GOLDEN_DIR / "prompt_one_shot.txt"
    if request.config.getoption("--update-goldens"):
        path.write_text(got, encoding="utf-8")
        pytest.skip(f"rewrote {path.name}")
    assert got == path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("text", "script", "asks"),
    [
        ("```bash\nmv a b\n```", "mv a b\n", False),
        ("Sure:\n\n```sh\nls\n```\nDone.", "ls\n", False),
        ("```\necho hi\n```", "echo hi\n", False),
        ("```python\nprint(1)\n```\n```bash\necho 2\n```", "echo 2\n", False),
        ("```bash\nfirst\n```\n```bash\nsecond\n```", "first\n", False),
        ("```python\nprint(1)\n```", None, False),
        ("```bash\n\n```\nWhich folder do you mean?", None, False),
        ("Is this ok?\n```python\nshutil.rmtree('x')\n```", None, False),
        ("Which files count as old?", None, True),
        ("I can't help with that.", None, False),
        ("", None, False),
    ],
)
def test_parse_response(text: str, script: str | None, asks: bool) -> None:
    r = parse_response(text)
    assert r.script == script
    assert r.asks_question is asks


def test_question_mark_inside_script_is_not_a_question() -> None:
    r = parse_response("```bash\nls *.tx?\n```")
    assert r.script == "ls *.tx?\n"
    assert not r.asks_question


def test_script_response_round_trips() -> None:
    for script in ["mv -- 'a b' c", "printf '%s\\n' x\n", "cat <<'EOF'\n```\nEOF\n"]:
        expected = script if script.endswith("\n") else script + "\n"
        if "```" in script:
            continue  # a fence inside the script can't round-trip; oracles never emit one
        assert parse_response(script_response(script)).script == expected


def test_content_prompt_golden(request: pytest.FixtureRequest) -> None:
    task = Task(
        id="G.example.0",
        family="G",
        instruction=(
            "What kind of document is Downloads/scan0042.pdf? Give a probability for each "
            "of these types, one per line (like `receipt 0.6`): receipt, invoice, letter, form."
        ),
        observation="listing",
        read_mode="sample",
        read_budget=8,
        tree_ref="golden",
        difficulty={},
    )
    got = "".join(
        f"### {m['role']}\n{m['content']}\n" for m in content_messages(task, golden_spec())
    )
    path: Path = GOLDEN_DIR / "prompt_content.txt"
    if request.config.getoption("--update-goldens"):
        path.write_text(got, encoding="utf-8")
        pytest.skip(f"rewrote {path.name}")
    assert got == path.read_text(encoding="utf-8")
    off = content_system(task.model_copy(update={"read_mode": "none", "read_budget": 0}))
    assert "Peeking is off" in off
    full = content_system(task.model_copy(update={"read_mode": "full"}))
    assert "as many files as you need" in full
    assert "at most 12 tool calls" in content_system(task, max_steps=12)


def test_organize_prompt_golden(request: pytest.FixtureRequest) -> None:
    from filesense_rl.tasks.reorganize import ASKS, RULES

    task = Task(
        id="M.example.0",
        family="M",
        instruction=f"{ASKS[0]} {RULES}",
        observation="listing",
        read_mode="sample",
        read_budget=8,
        tree_ref="golden",
        difficulty={},
    )
    msgs = organize_messages(task, golden_spec())
    assert episode_messages(task, golden_spec()) == msgs
    got = "".join(f"### {m['role']}\n{m['content']}\n" for m in msgs)
    path: Path = GOLDEN_DIR / "prompt_organize.txt"
    if request.config.getoption("--update-goldens"):
        path.write_text(got, encoding="utf-8")
        pytest.skip(f"rewrote {path.name}")
    assert got == path.read_text(encoding="utf-8")
    g = task.model_copy(update={"family": "G"})
    assert episode_messages(g, golden_spec()) == content_messages(g, golden_spec())
