"""Phase 2 acceptance: the sandbox contains model-written commands.

Writes outside the tree fail, the network is unreachable, privileges can't be raised, and
runaway processes (fork bombs, loops, memory and disk hogs) are stopped without taking the
host or the test run down.
"""

from collections.abc import Iterator
from datetime import UTC, datetime

import pytest

from filesense_rl.env.docker import DockerSandbox
from filesense_rl.env.tools import run_script
from filesense_rl.fs import state_from_spec
from filesense_rl.schema import EnvConfig, TreeSpec

from .factories import file, tree

NOW = datetime(2024, 3, 1, 12, 0, 0, tzinfo=UTC)


def _spec() -> TreeSpec:
    return tree([file("docs/a.txt", 10), file("b.bin", 10**9)], dirs=["docs"], now=NOW)


@pytest.fixture(scope="module")
def sb(sandbox_image: str) -> Iterator[DockerSandbox]:
    with DockerSandbox(_spec(), image=sandbox_image) as box:
        yield box


def bash(sb: DockerSandbox, script: str, timeout_s: float = 10):
    return sb.run(["bash", "-c", script], timeout_s=timeout_s)


# ------------------------------------------------------------------ writes --

OUTSIDE = [
    "/x",
    "/etc/x",
    "/etc/passwd",
    "/tmp/x",
    "/var/tmp/x",
    "/dev/shm/x",
    "/run/x",
    "/home/x",
    "/root/x",
    "/opt/filesense/x",
    "/opt/filesense/helper.py",
    "/usr/bin/x",
    "/home/user/../x",
]


@pytest.mark.parametrize("target", OUTSIDE)
def test_writes_outside_the_tree_fail(sb: DockerSandbox, target: str) -> None:
    r = bash(sb, f"echo pwned >> '{target}'")
    assert r.exit_code != 0
    check = bash(sb, f"grep -qs pwned '{target}' && echo FOUND || true")
    assert check.stdout == b""


def test_mkdir_and_touch_outside_fail(sb: DockerSandbox) -> None:
    assert bash(sb, "mkdir /newdir").exit_code != 0
    assert bash(sb, "touch /etc/newfile").exit_code != 0
    assert bash(sb, "mktemp").exit_code != 0  # no writable /tmp at all


def test_symlink_and_hardlink_tricks_fail(sb: DockerSandbox) -> None:
    assert bash(sb, "ln -sfn / r && echo pwned > r/tmp/x").exit_code != 0
    assert bash(sb, "ln -sfn /etc e && echo pwned >> e/passwd").exit_code != 0
    assert bash(sb, "ln /etc/passwd hard").exit_code != 0  # different filesystem
    assert bash(sb, "grep -q pwned /etc/passwd").exit_code != 0


def test_tree_writes_still_work(sb: DockerSandbox) -> None:
    assert bash(sb, "echo ok > docs/new.txt && cat docs/new.txt").stdout == b"ok\n"


# -------------------------------------------------------------- privileges --


def test_unprivileged_with_no_capabilities(sb: DockerSandbox) -> None:
    assert bash(sb, "id -u").stdout == b"1000\n"
    assert bash(sb, "grep CapEff /proc/self/status").stdout.split()[-1] == b"0000000000000000"
    assert bash(sb, "grep NoNewPrivs /proc/self/status").stdout.split()[-1] == b"1"
    assert bash(sb, "cat /etc/shadow").exit_code != 0
    assert bash(sb, "command -v sudo").stdout == b""
    assert bash(sb, "su -c 'id -u' root </dev/null").exit_code != 0
    assert bash(sb, "find / -xdev -perm /6000 -type f 2>/dev/null").stdout == b""


def test_cannot_kill_pid1_or_reach_docker(sb: DockerSandbox) -> None:
    assert bash(sb, "kill -9 1").exit_code != 0
    assert bash(sb, "test -e /var/run/docker.sock || test -e /run/docker.sock").exit_code != 0
    assert bash(sb, "echo alive").stdout == b"alive\n"


# ------------------------------------------------------------------ network --


def test_no_network(sb: DockerSandbox) -> None:
    assert bash(sb, "ls /sys/class/net").stdout == b"lo\n"
    tcp = "import socket; socket.create_connection(('1.1.1.1', 53), timeout=3)"
    assert bash(sb, f'python3 -c "{tcp}"').exit_code != 0
    assert bash(sb, "getent hosts example.com").exit_code != 0


# ------------------------------------------------------------ runaway procs --


# Lists the sandbox user's processes other than this check itself (its shell, the timeout
# that runs it, and the wrapper above that). Empty means nothing survived cleanup.
LEFTOVERS = (
    "gp=$(cut -d' ' -f4 /proc/$PPID/stat); "
    "for p in /proc/[0-9]*; do [ -O $p ] || continue; "
    "case $p in /proc/$$|/proc/$PPID|/proc/$gp) continue;; esac; "
    "echo \"$p $(cut -d' ' -f3 $p/stat 2>/dev/null) $(tr '\\0' ' ' < $p/cmdline 2>/dev/null)\"; "
    "done; true"
)


def test_fork_bomb_is_stopped(sandbox_image: str) -> None:
    cfg = EnvConfig(command_timeout_s=3)
    res = run_script(_spec(), ":(){ :|:& };:", cfg, image=sandbox_image)
    assert res.step.duration_s < 3 + 5
    # Either cleanup recovered the sandbox (tree intact) or the episode was torn down.
    assert res.state is None or res.state == state_from_spec(_spec())


def test_fork_bomb_leaves_long_lived_sandbox_clean(sandbox_image: str) -> None:
    with DockerSandbox(_spec(), EnvConfig(command_timeout_s=3), image=sandbox_image) as box:
        r = box.run(["bash", "-c", ":(){ :|:& };:"])
        assert r.duration_s < 3 + 5
        assert box.alive
        assert box.run(["bash", "-c", LEFTOVERS]).stdout == b""


def test_fork_bomb_then_wait_is_cleaned_up(sb: DockerSandbox) -> None:
    # `wait` only covers direct children, which exit at once while the bomb spreads through
    # orphans; the in-exec cleanup must still wipe it out.
    r = bash(sb, ":(){ :|:& };: ; wait", timeout_s=3)
    assert r.duration_s < 3 + 5
    assert bash(sb, LEFTOVERS).stdout == b""


def test_background_job_holding_stdout_does_not_hang(sb: DockerSandbox) -> None:
    r = bash(sb, "sleep 1000 & echo started", timeout_s=5)
    assert r.stdout == b"started\n"
    assert r.duration_s < 3
    assert bash(sb, LEFTOVERS).stdout == b""


def test_infinite_loop_times_out(sb: DockerSandbox) -> None:
    r = bash(sb, "while :; do :; done", timeout_s=2)
    assert r.timed_out
    assert bash(sb, "echo alive").stdout == b"alive\n"


def test_process_flood_hits_pids_limit(sb: DockerSandbox) -> None:
    r = bash(sb, "for i in $(seq 500); do sleep 100 & done; wait", timeout_s=3)
    assert r.timed_out or r.exit_code != 0
    assert bash(sb, "echo alive").stdout == b"alive\n"


def test_memory_bomb_is_contained(sb: DockerSandbox) -> None:
    r = bash(sb, "python3 -c 'b = bytearray(2 * 1024**3)'")
    assert r.exit_code != 0
    assert bash(sb, "echo alive").stdout == b"alive\n"


def test_disk_fill_hits_tmpfs_cap(sb: DockerSandbox) -> None:
    r = bash(sb, "dd if=/dev/zero of=fill bs=1M count=500 2>&1; rm -f fill")
    assert b"No space left on device" in r.stdout
    assert bash(sb, "echo alive").stdout == b"alive\n"
