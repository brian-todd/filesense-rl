"""Docker sandbox: one container per episode, the tree on a container-local tmpfs.

Nothing on the host is mounted writable. The container has no network, a read-only root
filesystem, no capabilities, and pid/memory/cpu limits; only the tree at /home/user is
writable. PID 1 is tini (reaps orphans) and the main process runs as root (it only
sleeps); model commands and the helper run as uid 1000, so a cleanup `kill -9 -1` as that
user can't take the container down.

The tree is written shifted into the real-time frame (disk = spec + offset) and the
LD_PRELOAD shim shifts everything the model observes back; see sandbox/shim.c.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
import uuid
from dataclasses import dataclass
from types import TracebackType
from typing import Self

from filesense_rl.env.image import ensure_image
from filesense_rl.fs.materialize import spec_ops
from filesense_rl.fs.snapshot import identities, state_from_scan
from filesense_rl.fs.times import to_ns
from filesense_rl.schema import EnvConfig, TreeSpec, TreeState

HOME = "/home/user"
USER = "1000:1000"
SHIM = "/opt/filesense/libfilesense_shim.so"
HELPER = ["python3", "/opt/filesense/helper.py"]
LABEL = "filesense.sandbox"

BASE_ENV = {
    "HOME": HOME,
    "USER": "user",
    "LOGNAME": "user",
    "PATH": "/usr/local/bin:/usr/bin:/bin",  # /usr/local/bin/cp keeps file identity
    "LANG": "C.UTF-8",
    "TZ": "UTC",
}
# Tool output is shown to the model as if on a terminal, where GNU ls quotes odd names.
# Scripts don't get this: inside a pipeline, ls prints raw names, as on a real machine.
TOOL_ENV = {"QUOTING_STYLE": "shell-escape"}

_HOST_GRACE_S = 15.0  # host-side backstop beyond the in-container timeout

# Every command runs inside this wrapper: a hard timeout, then kill every remaining process
# of the sandbox user (background jobs, setsid escapes, fork bombs) before the exec returns.
# The kill is a bash builtin, so it works even when the pids limit is exhausted, and the
# exec can't hang on a background process holding stdout open. kill(-1) skips the caller;
# the second pass catches anything forked while the first was being delivered.
_WRAPPER = (
    'timeout -s KILL "$0" "$@"; rc=$?; kill -9 -1 2>/dev/null; kill -9 -1 2>/dev/null; exit $rc'
)
_INFRA_TIMEOUT_S = 120.0  # container start, materialize, scan


class SandboxError(RuntimeError):
    """The sandbox itself failed (not the model's command)."""


@dataclass(frozen=True)
class ExecResult:
    stdout: bytes
    stderr: bytes
    exit_code: int | None  # None when the command was killed
    timed_out: bool
    duration_s: float


def _docker(*args: str, input: bytes | None = None, timeout: float = _INFRA_TIMEOUT_S):
    return subprocess.run(
        ["docker", *args], input=input, capture_output=True, timeout=timeout, check=False
    )


class DockerSandbox:
    """Use as a context manager: the container is removed on exit."""

    def __init__(
        self,
        spec: TreeSpec,
        cfg: EnvConfig | None = None,
        *,
        image: str | None = None,
        episode_id: str | None = None,
    ) -> None:
        self.spec = spec
        self.cfg = cfg or EnvConfig()
        self.image = image
        self.episode_id = episode_id or uuid.uuid4().hex[:12]
        self.name = f"filesense-{self.episode_id}-{uuid.uuid4().hex[:6]}"
        self.offset_s = 0
        self.mat_end_ns = 0
        self.tree_dev = -1
        self.alive = False

    # ---------------------------------------------------------------- lifecycle --

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def start(self) -> None:
        image = self.image or ensure_image()
        cfg = self.cfg
        r = _docker(
            "run",
            "-d",
            "--name",
            self.name,
            "--label",
            f"{LABEL}=1",
            "--label",
            f"filesense.episode={self.episode_id}",
            "--network",
            "none",
            "--ipc",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            str(cfg.pids_limit),
            "--memory",
            f"{cfg.memory_mb}m",
            "--memory-swap",
            f"{cfg.memory_mb}m",
            "--cpus",
            str(cfg.cpus),
            "--tmpfs",
            # noatime: reads never change atime, so it stays exactly as the spec set it.
            f"{HOME}:rw,exec,noatime,size={cfg.tree_tmpfs_mb}m,mode=0755,uid=1000,gid=1000",
            "--user",
            "0:0",
            "--init",  # tini as PID 1 reaps orphans; without it, killed processes stay
            # zombies and count against the pids limit
            "--entrypoint",
            "sleep",
            image,
            "infinity",
        )
        if r.returncode != 0:
            raise SandboxError(f"docker run failed: {r.stderr.decode(errors='replace')}")
        self.alive = True
        try:
            self._materialize()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        _docker("rm", "-f", self.name)
        self.alive = False

    def _materialize(self) -> None:
        assert self.spec.now is not None  # TreeSpec validation fills it
        # Whole seconds keep the shim's timeval/utimbuf conversions exact.
        self.offset_s = math.floor(time.time()) - math.floor(self.spec.now.timestamp())
        dirs, files = spec_ops(self.spec)
        req = {
            "root": HOME,
            "offset_s": self.offset_s,
            "now_ns": to_ns(self.spec.now),
            "dirs": dirs,
            "files": files,
        }
        out = json.loads(self._helper("apply", input=json.dumps(req).encode()))
        self.mat_end_ns = out["mat_end_ns"]
        self.tree_dev = out["tree_dev"]

    # ------------------------------------------------------------------ running --

    def _env_flags(self, shim: bool, extra: dict[str, str] | None = None) -> list[str]:
        env = BASE_ENV | (extra or {})
        if shim:
            env |= {
                "LD_PRELOAD": SHIM,
                "FILESENSE_OFFSET_S": str(self.offset_s),
                "FILESENSE_MAT_END_NS": str(self.mat_end_ns),
                "FILESENSE_TREE_DEV": str(self.tree_dev),
            }
        flags: list[str] = []
        for k, v in env.items():
            flags += ["-e", f"{k}={v}"]
        return flags

    def _helper(self, *args: str, input: bytes | None = None) -> bytes:
        """Run the helper (no shim, raw disk values); raise on failure."""
        self._require_alive()
        r = _docker(
            "exec",
            *(["-i"] if input is not None else []),
            "-u",
            USER,
            "-w",
            HOME,
            *self._env_flags(shim=False),
            self.name,
            *HELPER,
            *args,
            input=input,
        )
        if r.returncode != 0:
            raise SandboxError(f"helper {args[0]} failed: {r.stderr.decode(errors='replace')}")
        return r.stdout

    def run(
        self,
        argv: list[str],
        *,
        timeout_s: float | None = None,
        shim: bool = True,
        stdin: bytes | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        """Run argv (no shell) as the sandbox user in /home/user, then kill leftovers.
        `env` adds variables on top of BASE_ENV."""
        self._require_alive()
        timeout_s = timeout_s if timeout_s is not None else self.cfg.command_timeout_s
        cmd = [
            "exec",
            *(["-i"] if stdin is not None else []),
            "-u",
            USER,
            "-w",
            HOME,
            *self._env_flags(shim, env),
            self.name,
            "bash",
            "-c",
            _WRAPPER,
            f"{timeout_s}s",
            *argv,
        ]
        t0 = time.monotonic()
        try:
            r = _docker(*cmd, input=stdin, timeout=timeout_s + _HOST_GRACE_S)
        except subprocess.TimeoutExpired as e:
            # The in-container timeout didn't fire (e.g. pids exhausted); kill everything.
            self.close()
            return ExecResult(
                stdout=e.stdout or b"",
                stderr=e.stderr or b"",
                exit_code=None,
                timed_out=True,
                duration_s=time.monotonic() - t0,
            )
        duration = time.monotonic() - t0
        # timeout -s KILL exits 137; only call it a timeout if the deadline actually passed.
        timed_out = r.returncode == 137 and duration >= timeout_s
        if r.returncode in (125, 126):  # docker exec itself failed (e.g. pids exhausted)
            self._reap()
        return ExecResult(
            stdout=r.stdout,
            stderr=r.stderr,
            exit_code=None if timed_out else r.returncode,
            timed_out=timed_out,
            duration_s=duration,
        )

    def _reap(self) -> None:
        """Fallback cleanup when a command's exec failed to start: kill every process the
        sandbox user has. If even that can't start, the container is unrecoverable."""
        for _ in range(3):
            r = _docker(
                "exec", "-u", USER, self.name, "bash", "-c", "kill -9 -1 2>/dev/null; exit 0"
            )
            if r.returncode == 0:
                return
            time.sleep(0.2)
        self.close()

    def _require_alive(self) -> None:
        if not self.alive:
            raise SandboxError("sandbox is not running")

    # ----------------------------------------------------------------- state --

    def scan(self) -> tuple[list[tuple], list[tuple]]:
        """Raw scan records (disk-frame times), as diskops.scan returns them."""
        data = json.loads(self._helper("scan", HOME))
        return [tuple(d) for d in data["dirs"]], [tuple(f) for f in data["files"]]

    def snapshot(self) -> TreeState:
        """The tree's current state in the spec frame, comparable to state_from_spec."""
        return self.snapshot_with_ids()[0]

    def snapshot_with_ids(self) -> tuple[TreeState, dict[str, str]]:
        """The snapshot, plus path -> file identity (spec file index) for tagged files."""
        dirs, files = self.scan()
        state = state_from_scan(dirs, files, offset_ns=self.offset_s * 1_000_000_000)
        return state, identities(files)


def gc_containers() -> list[str]:
    """Remove every FileSense sandbox container (e.g. left behind by a crash)."""
    r = _docker("ps", "-aq", "--filter", f"label={LABEL}=1")
    ids = r.stdout.decode().split()
    if ids:
        _docker("rm", "-f", *ids)
    return ids
