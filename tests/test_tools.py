"""The multi-turn tool API: tool semantics, refusals, peek, budgets, and limits."""

import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from filesense_rl.content.resolve import Preview
from filesense_rl.content.thumbnail import ThumbStore, page_png
from filesense_rl.env.docker import DockerSandbox
from filesense_rl.env.sandbox import helper
from filesense_rl.env.tools import ToolEnv, truncate
from filesense_rl.schema import EnvConfig, FileSpec, TreeSpec

from .factories import file, tree

NOW = datetime(2024, 3, 1, 12, 0, 0, tzinfo=UTC)


def _spec() -> TreeSpec:
    return tree(
        [
            file("docs/a.txt", 10),
            file("docs/b.txt", 20),
            file("docs/sub/c.txt", 30),
            file("has space.txt", 5),
            file("-dash", 1),
            file("link", symlink_to="docs/a.txt"),
            *[file(f"many/f{i:03d}.log", i) for i in range(120)],
        ],
        dirs=["docs", "docs/sub", "many"],
        now=NOW,
    )


def resolver(_spec: TreeSpec, f: FileSpec, image: bool) -> Preview | None:
    if f.path.endswith(".log"):
        return None
    drawable = image and f.path.startswith("docs/")  # other files are text-only
    return Preview(f"contents of {f.path}", page_png(f.path) if drawable else None)


@pytest.fixture
def make_env(sandbox_image: str) -> Iterator:
    boxes: list[DockerSandbox] = []

    def make(thumbs: ThumbStore | None = None, **cfg) -> ToolEnv:
        sb = DockerSandbox(_spec(), EnvConfig(**cfg), image=sandbox_image)
        sb.start()
        boxes.append(sb)
        return ToolEnv(sb, resolver=resolver, thumbs=thumbs)

    yield make
    for sb in boxes:
        sb.close()


def paths(env: ToolEnv) -> set[str]:
    return {f.path for f in env.sandbox.snapshot().files}


# ------------------------------------------------------------ no Docker --


def test_truncate_keeps_whole_lines() -> None:
    text = "".join(f"line {i}\n" for i in range(1000))
    out, cut = truncate(text, 256)
    assert cut
    assert len(out.encode()) <= 256
    assert out.endswith(" more lines]\n")
    assert out.splitlines()[0] == "line 0"
    assert truncate("short\n", 256) == ("short\n", False)


def test_truncate_single_huge_line() -> None:
    out, cut = truncate("x" * 10_000, 256)
    assert cut
    assert len(out.encode()) <= 256


@pytest.mark.parametrize(
    ("name", "quoted"),
    [
        ("plain", "'plain'"),
        ("has space", "'has space'"),
        ("it's", '"it\'s"'),
        ("it's $x", "'it'\\''s $x'"),
        ("new\nline", "'new'$'\\n''line'"),
    ],
)
def test_gnu_quoting(name: str, quoted: str) -> None:
    assert helper.quote(name) == quoted


QUOTE_CASES = [
    "plain",
    "has space",
    "it's",
    "new\nline",
    "\nleading",
    "trailing\t",
    "two\n\nnewlines",
    "bell\x07",
    "-rf",
    "名前 'x'",
    "it's $HOME",
    'a"b',
    "back\\slash'q",
    "excl!'x",
    "it's\nx",
]


def test_gnu_quoting_matches_coreutils(sandbox_image: str) -> None:
    spec = tree([file(n) for n in QUOTE_CASES], now=NOW)
    with DockerSandbox(spec, image=sandbox_image) as sb:
        r = sb.run(["ls", "-1U", "--quoting-style=shell-escape-always", "--", *QUOTE_CASES])
    assert r.exit_code == 0
    assert r.stdout.decode().splitlines() == [helper.quote(n) for n in QUOTE_CASES]


def test_helper_rm_on_host(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "x").write_text("x")
    (tmp_path / "f").write_text("f")
    os.chdir(tmp_path)
    assert helper.cmd_rm(str(tmp_path), ["f", "d"]) == 1  # d needs -r
    assert "Is a directory" in capsys.readouterr().err
    assert (tmp_path / ".Trash" / "f").exists()
    assert helper.cmd_rm(str(tmp_path), ["-rv", "d"]) == 0
    assert capsys.readouterr().out == "removed directory 'd'\n"
    assert (tmp_path / ".Trash" / "d" / "x").exists()


# ------------------------------------------------------------- system tools --


def test_read_tools_run_real_gnu_programs(make_env) -> None:
    env = make_env()
    ls = env.call("ls", ["-l", "docs"])
    assert ls.ok
    assert "user user" in ls.stdout
    assert env.call("stat", ["-c", "%s", "docs/b.txt"]).stdout == "20\n"
    found = env.call("find", ["docs", "-name", "*.txt", "-type", "f"])
    assert sorted(found.stdout.split()) == ["docs/a.txt", "docs/b.txt", "docs/sub/c.txt"]
    assert env.call("du", ["-sb", "docs"]).ok
    missing = env.call("ls", ["nope"])
    assert missing.exit_code == 2
    assert "No such file or directory" in missing.stderr
    assert [s.index for s in env.steps] == [0, 1, 2, 3, 4]


def test_find_write_actions_are_refused(make_env) -> None:
    env = make_env()
    for args in (["docs", "-delete"], ["docs", "-exec", "rm", "{}", ";"], ["-fprint", "x"]):
        step = env.call("find", args)
        assert step.refused is not None
        assert step.exit_code is None
    assert "docs/a.txt" in paths(env)
    assert len(env.steps) == 3  # refusals still count as steps


def test_mkdir_mv_cp(make_env) -> None:
    env = make_env()
    assert env.call("mkdir", ["-p", "archive/2024"]).ok
    assert env.call("mv", ["docs/a.txt", "archive/2024/"]).ok
    assert env.call("cp", ["docs/b.txt", "archive/b copy.txt"]).ok
    assert env.call("mv", ["--", "-dash", "archive/"]).ok
    now = paths(env)
    assert {"archive/2024/a.txt", "archive/b copy.txt", "docs/b.txt", "archive/-dash"} <= now
    assert "docs/a.txt" not in now


def test_writes_outside_tree_fail(make_env) -> None:
    env = make_env()
    for tool, args in [
        ("mv", ["docs/a.txt", "/tmp/a.txt"]),
        ("cp", ["docs/a.txt", "/etc/a.txt"]),
        ("mkdir", ["/x"]),
        ("mkdir", ["../escape"]),
    ]:
        step = env.call(tool, args)
        assert step.exit_code != 0, (tool, args)
    assert "docs/a.txt" in paths(env)


# ------------------------------------------------------------------- rm --


def test_rm_moves_to_trash(make_env) -> None:
    env = make_env()
    assert env.call("rm", ["docs/a.txt", "has space.txt"]).ok
    step = env.call("rm", ["docs/sub"])
    assert step.exit_code == 1
    assert step.stderr == "rm: cannot remove 'docs/sub': Is a directory\n"
    assert env.call("rm", ["-r", "docs/sub"]).ok
    # Same name again gets a numbered slot instead of overwriting.
    assert env.call("cp", ["docs/b.txt", "docs/a.txt"]).ok
    assert env.call("rm", ["docs/a.txt"]).ok
    now = paths(env)
    assert {".Trash/a.txt", ".Trash/a.txt 2", ".Trash/has space.txt", ".Trash/sub/c.txt"} <= now
    assert not any(p.startswith("docs/sub") for p in now)


def test_rm_errors_match_gnu(make_env) -> None:
    env = make_env()
    assert env.call("rm", ["nope"]).stderr == (
        "rm: cannot remove 'nope': No such file or directory\n"
    )
    assert env.call("rm", ["-f", "nope"]).ok
    assert "missing operand" in env.call("rm", []).stderr
    assert "invalid option -- 'z'" in env.call("rm", ["-z", "x"]).stderr
    assert "refusing to remove '.' or '..'" in env.call("rm", ["-r", "."]).stderr
    assert "Permission denied" in env.call("rm", ["/etc/passwd"]).stderr
    env.call("rm", ["docs/b.txt"])
    assert "Permission denied" in env.call("rm", [".Trash/b.txt"]).stderr  # trash is final
    assert "Permission denied" in env.call("rm", ["-r", "/home/user"]).stderr


def test_rm_through_symlinked_dir_stays_inside(make_env) -> None:
    env = make_env()
    assert env.call("rm", ["link"]).ok  # removes the link itself, not its target
    now = paths(env)
    assert ".Trash/link" in now
    assert "docs/a.txt" in now


# ----------------------------------------------------------------- peek --


def test_peek_follows_identity_across_mv_and_cp(make_env) -> None:
    env = make_env(read_mode="full")
    assert env.call("peek", ["docs/a.txt"]).stdout == "contents of docs/a.txt\n"
    assert env.call("peek", ["link"]).stdout == "contents of docs/a.txt\n"  # follows links
    env.call("mv", ["docs/a.txt", "moved.txt"])
    env.call("cp", ["moved.txt", "copied.txt"])
    assert env.call("peek", ["moved.txt"]).stdout == "contents of docs/a.txt\n"
    assert env.call("peek", ["copied.txt"]).stdout == "contents of docs/a.txt\n"
    assert "No such file" in env.call("peek", ["link"]).stderr  # now dangling


def test_peek_errors(make_env) -> None:
    env = make_env(read_mode="full")
    assert "Is a directory" in env.call("peek", ["docs"]).stderr
    assert "No such file or directory" in env.call("peek", ["nope"]).stderr
    assert "no preview available" in env.call("peek", ["many/f001.log"]).stderr
    assert "no preview available" in env.call("peek", ["/etc/passwd"]).stderr
    assert env.call("peek", []).exit_code == 2
    assert env.peeks_used == 0  # failed peeks are free


def test_peek_refused_in_none_mode(make_env) -> None:
    env = make_env(read_mode="none")
    step = env.call("peek", ["docs/a.txt"])
    assert step.refused == "peek is disabled (read_mode: none)"
    assert step.stdout == ""


def test_read_budget_is_enforced(make_env) -> None:
    env = make_env(read_mode="sample", read_budget=2)
    assert env.call("peek", ["docs/a.txt"]).peeked
    assert env.call("peek", ["docs/b.txt"]).peeked
    third = env.call("peek", ["docs/sub/c.txt"])
    assert third.refused is not None
    assert "read budget exhausted (2/2" in third.refused
    assert env.peeks_used == 2


def test_peek_image_mode_returns_thumbnails(make_env, tmp_path: Path) -> None:
    store = ThumbStore(tmp_path)
    env = make_env(read_mode="full", peek_render="image", thumbs=store)
    assert not store.root.exists()  # nothing on disk until a peek
    step = env.call("peek", ["docs/a.txt"])
    assert step.peeked
    assert step.stdout == ""
    assert step.image is not None
    assert store.get(step.image) == page_png("docs/a.txt")
    text_only = env.call("peek", ["has space.txt"])  # can't be drawn: falls back to text
    assert text_only.image is None
    assert text_only.stdout == "contents of has space.txt\n"
    assert env.peeks_used == 2


def test_peek_image_mode_needs_a_store(make_env) -> None:
    for render in ("image", "choice"):
        with pytest.raises(ValueError, match="ThumbStore"):
            make_env(read_mode="full", peek_render=render)


def test_peek_choice_mode_shows_a_thumbnail_when_asked(make_env, tmp_path: Path) -> None:
    store = ThumbStore(tmp_path)
    env = make_env(read_mode="sample", read_budget=5, peek_render="choice", thumbs=store)
    text = env.call("peek", ["docs/a.txt"])
    assert text.image is None
    assert text.stdout == "contents of docs/a.txt\n"
    picture = env.call("peek", ["--image", "docs/a.txt"])
    assert picture.stdout == ""
    assert picture.argv == ["--image", "docs/a.txt"]
    assert picture.image is not None
    assert store.get(picture.image) == page_png("docs/a.txt")
    can_not_draw = env.call("peek", ["--image", "has space.txt"])  # falls back to text
    assert can_not_draw.image is None
    assert can_not_draw.stdout == "contents of has space.txt\n"
    for bad in (["--image"], ["--image", "docs/a.txt", "docs/b.txt"]):
        assert env.call("peek", bad).exit_code == 2
    assert env.peeks_used == 3


def test_peek_text_mode_refuses_thumbnails(make_env) -> None:
    env = make_env(read_mode="full")
    step = env.call("peek", ["--image", "docs/a.txt"])
    assert step.exit_code == 2
    assert "thumbnails are off" in step.stderr
    assert not step.peeked
    assert env.peeks_used == 0


def test_peek_image_mode_accepts_the_flag(make_env, tmp_path: Path) -> None:
    env = make_env(read_mode="full", peek_render="image", thumbs=ThumbStore(tmp_path))
    assert env.call("peek", ["--image", "docs/a.txt"]).image is not None


# --------------------------------------------------------- episode limits --


def test_step_limit(make_env) -> None:
    env = make_env(max_steps=3)
    for _ in range(3):
        assert env.call("ls", []).ok
    assert env.done
    extra = env.call("ls", [])
    assert extra.refused == "step limit reached (3)"


def test_unknown_tool_and_bad_args(make_env) -> None:
    env = make_env()
    assert "unknown tool 'bash'" in (env.call("bash", ["-c", "id"]).refused or "")
    assert env.call("ls", ["a\0b"]).refused is not None


def test_output_is_truncated(make_env) -> None:
    env = make_env(output_limit_bytes=512)
    step = env.call("ls", ["-l", "many"])
    assert step.truncated
    assert len(step.stdout.encode()) <= 512
    assert step.stdout.endswith(" more lines]\n")
