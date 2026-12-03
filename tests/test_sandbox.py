"""The Docker sandbox: in-container materialization, the shim's time frame, timeouts."""

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest
from hypothesis import HealthCheck, given, settings

from filesense_rl.env.docker import TOOL_ENV, DockerSandbox
from filesense_rl.env.tools import run_script
from filesense_rl.fs import state_from_spec
from filesense_rl.fs.times import to_ns
from filesense_rl.schema import DirSpec, TreeSpec

from .factories import AWKWARD_NAMES, file, tree
from .strategies import tree_specs

NOW = datetime(2024, 3, 1, 12, 0, 0, tzinfo=UTC)
MTIME = datetime(2023, 11, 5, 8, 30, 15, 123456, tzinfo=UTC)
CTIME = datetime(2023, 12, 24, 18, 0, 0, tzinfo=UTC)


def _spec() -> TreeSpec:
    return tree(
        [
            file("docs/report.pdf", 3 * 10**9, mtime=MTIME, ctime=CTIME, atime=MTIME),
            file("docs/notes.txt", 100, mtime=MTIME, ctime=MTIME),
            file("link", symlink_to="docs/report.pdf", mtime=MTIME),
            *[file(f"odd/{n}", i) for i, n in enumerate(AWKWARD_NAMES)],
        ],
        dirs=[DirSpec(path="docs", mtime=MTIME), "odd"],
        now=NOW,
    )


@pytest.fixture
def sb(sandbox_image: str) -> Iterator[DockerSandbox]:
    with DockerSandbox(_spec(), image=sandbox_image) as box:
        yield box


def sh(sb: DockerSandbox, script: str, **kw) -> str:
    r = sb.run(["bash", "-c", script], **kw)
    assert r.exit_code == 0, r.stderr.decode()
    return r.stdout.decode()


def test_in_container_tree_matches_spec(sb: DockerSandbox) -> None:
    assert sb.snapshot() == state_from_spec(sb.spec)


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(spec=tree_specs(max_dirs=5, max_files=10))
def test_in_container_round_trip(spec: TreeSpec, sandbox_image: str) -> None:
    with DockerSandbox(spec, image=sandbox_image) as box:
        assert box.snapshot() == state_from_spec(spec)


# ---------------------------------------------------------------- the shim --


def test_clock_starts_at_spec_now(sb: DockerSandbox) -> None:
    now = int(sh(sb, "date +%s"))
    py_now = float(sh(sb, "python3 -c 'import time; print(time.time())'"))
    spec_now = int(NOW.timestamp())
    assert spec_now <= now < spec_now + 30
    assert spec_now <= py_now < spec_now + 30


def test_stat_shows_spec_times_blocks_and_ctime(sb: DockerSandbox) -> None:
    out = sh(sb, "stat -c '%Y %.9Y %Z %W %s %b' docs/report.pdf").split()
    mtime_s, mtime_ns_str, ctime_s, birth_s, size, blocks = out
    assert int(mtime_s) == int(MTIME.timestamp())
    assert mtime_ns_str == f"{to_ns(MTIME) // 10**9}.{to_ns(MTIME) % 10**9:09d}"
    assert int(ctime_s) == int(CTIME.timestamp())  # from the xattr, not the kernel
    assert int(birth_s) == int(MTIME.timestamp())  # min(ctime, mtime)
    assert int(size) == 3 * 10**9
    assert int(blocks) * 512 >= 3 * 10**9  # sparse, but reported as allocated


def test_python_stat_goes_through_the_shim(sb: DockerSandbox) -> None:
    out = sh(sb, "python3 -c 'import os; s = os.stat(\"docs/report.pdf\"); print(s.st_mtime_ns)'")
    assert int(out) == to_ns(MTIME)


def test_dirs_look_like_ext4_and_du_counts_logical(sb: DockerSandbox) -> None:
    assert sh(sb, "stat -c '%s %b' docs").split() == ["4096", "8"]
    du_kb = int(sh(sb, "du -sk docs").split()[0])
    assert du_kb >= 3 * 10**9 // 1024


def test_find_mtime_measures_from_spec_now(sb: DockerSandbox) -> None:
    # MTIME is ~117 days before NOW.
    assert "docs/notes.txt" in sh(sb, "find docs -type f -mtime +100 -mtime -130")
    assert sh(sb, "find docs -type f -mtime -30") == ""


def test_touch_d_and_new_files_land_in_spec_frame(sb: DockerSandbox) -> None:
    sh(sb, "touch -d '2022-02-02 02:02:02' docs/notes.txt && mkdir made && touch made/new")
    state = {f.path: f for f in sb.snapshot().files}
    dirs = {d.path: d for d in sb.snapshot().dirs}
    assert state["docs/notes.txt"].mtime_ns == to_ns(datetime(2022, 2, 2, 2, 2, 2, tzinfo=UTC))
    for t in (state["made/new"].mtime_ns, dirs["made"].mtime_ns):
        assert to_ns(NOW) <= t < to_ns(NOW + timedelta(seconds=30))
    # Untouched files still report the spec ctime; changed ones report "now".
    ctimes = sh(sb, "stat -c '%Z' docs/report.pdf docs/notes.txt").split()
    assert int(ctimes[0]) == int(CTIME.timestamp())
    assert int(NOW.timestamp()) <= int(ctimes[1]) < int(NOW.timestamp()) + 30


def test_cp_p_round_trips_times(sb: DockerSandbox) -> None:
    sh(sb, "cp -p docs/notes.txt docs/copy.txt")
    state = {f.path: f for f in sb.snapshot().files}
    assert state["docs/copy.txt"].mtime_ns == to_ns(MTIME)


def test_ls_shows_fixed_owner_and_shell_escaped_names(sb: DockerSandbox) -> None:
    out = sh(sb, "ls -l odd", env=TOOL_ENV)
    assert " user user " in out
    assert "'has space.txt'" in out
    assert "'new'$'\\n''line'" in out


def test_scripts_see_raw_names_in_pipelines(sb: DockerSandbox) -> None:
    # As on a real machine: no terminal, so ls doesn't quote. `while read` idioms work.
    out = sh(sb, "ls odd | grep space")
    assert out.splitlines() == [" leading space", "has space.txt", "trailing space "]


# ----------------------------------------------------------- file identity --


def test_identity_survives_mv_and_cp_but_not_rewrites(sandbox_image: str) -> None:
    script = (
        "mv docs/report.pdf moved.pdf"
        " && cp docs/notes.txt plain-copy && cp -p docs/notes.txt p-copy"
        " && cat docs/notes.txt > cat-copy && : > docs/notes.txt"
    )
    res = run_script(_spec(), script, image=sandbox_image)
    assert res.step.exit_code == 0, res.step.stderr
    assert res.state is not None
    index = {f.path: str(i) for i, f in enumerate(_spec().files)}
    ids = res.ids
    assert ids["moved.pdf"] == index["docs/report.pdf"]
    assert ids["plain-copy"] == ids["p-copy"] == index["docs/notes.txt"]
    assert "cat-copy" not in ids  # new content, new file
    # Truncating in place keeps the identity; verifiers also compare size.
    assert ids["docs/notes.txt"] == index["docs/notes.txt"]
    assert "link" not in ids  # symlinks can't carry user xattrs
    sizes = {f.path: f.size for f in res.state.files}
    assert sizes["docs/notes.txt"] == 0


# ------------------------------------------------------- timeouts & cleanup --


def test_timeout_kills_and_sandbox_survives(sb: DockerSandbox) -> None:
    r = sb.run(["bash", "-c", "sleep 30"], timeout_s=1)
    assert r.timed_out
    assert r.exit_code is None
    assert r.duration_s < 10
    assert sh(sb, "echo alive") == "alive\n"


def test_background_processes_are_reaped(sb: DockerSandbox) -> None:
    sh(sb, "setsid sleep 300 >/dev/null 2>&1 & nohup sleep 300 >/dev/null 2>&1 &")
    # No leftover sleeps, and no zombies (which would count against the pids limit).
    leftovers = sh(
        sb,
        "for p in /proc/[0-9]*; do [ -O $p ] || continue; "
        "[ \"$(cut -d' ' -f3 $p/stat)\" = Z ] && echo zombie; "
        "[ \"$(tr '\\0' ' ' < $p/cmdline)\" = 'sleep 300 ' ] && echo sleep; done; true",
    )
    assert leftovers == ""


def test_command_exit_codes_pass_through(sb: DockerSandbox) -> None:
    assert sb.run(["bash", "-c", "exit 3"]).exit_code == 3
    assert sb.run(["ls", "nope"]).exit_code == 2


def test_shim_leaves_files_outside_the_tree_alone(sb: DockerSandbox) -> None:
    # Shifting system files would make their dates drift as real time passes.
    cmd = ["stat", "-c", "%Y %Z %s", "/etc/passwd", "/home", "/usr/bin"]
    got, raw = sb.run(cmd).stdout.splitlines(), sb.run(cmd, shim=False).stdout.splitlines()
    assert got[0] == raw[0]
    # Every directory reports 4096 bytes, so `ls -la ~` (whose `..` is /home) reads the
    # same whatever filesystem the host's Docker stores images on.
    for g, r in zip(got[1:], raw[1:], strict=True):
        assert g.split()[:2] == r.split()[:2]
        assert g.split()[2] == b"4096"


def test_tree_root_mtime_is_spec_now(sb: DockerSandbox) -> None:
    assert sh(sb, "stat -c %.9Y .").strip() == f"{int(NOW.timestamp())}.000000000"
    assert sh(sb, "stat -c %y ..").startswith("2020-01-01 00:00:00")
