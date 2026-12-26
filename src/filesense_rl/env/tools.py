"""Multi-turn tool API over a sandbox, and the one-shot bash runner.

Tools take an argv (the arguments after the tool name) and never go through a shell.
`ls`, `find`, `stat`, `du`, `mkdir`, `mv`, and `cp` are the real GNU programs, so their
output is exactly what a user would see. `rm` moves operands into ~/.Trash. `peek` returns
a file's content rendering, subject to `read_mode` and `read_budget`: text on stdout, or
a thumbnail (StepResult.image, kept in a ThumbStore) for files whose source can draw one:
always with `peek_render: image`, and when the call asks (`peek --image PATH`) with
`peek_render: choice`. With `peek_render: text`, `--image` is an error.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from filesense_rl.content.resolve import Resolver, no_content
from filesense_rl.content.thumbnail import ThumbStore
from filesense_rl.env.docker import (
    HELPER,
    HOME,
    TOOL_ENV,
    DockerSandbox,
    ExecResult,
    SandboxError,
)
from filesense_rl.schema import EnvConfig, StepResult, TreeSpec, TreeState

SYSTEM_TOOLS = ("ls", "find", "stat", "du", "mkdir", "mv", "cp")
TOOLS = (*SYSTEM_TOOLS, "rm", "peek")
IMAGE_FLAG = "--image"  # `peek --image PATH`: a thumbnail, where `peek_render: choice`

# find actions that write, delete, or run commands. Tools are read-only except via
# mkdir/mv/cp/rm, so these are refused before anything runs.
FIND_FORBIDDEN = frozenset(
    {"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls"}
)


def _decode(data: bytes) -> str:
    return data.decode("utf-8", errors="backslashreplace")


def truncate(text: str, limit: int) -> tuple[str, bool]:
    """Cut `text` at a line boundary so it fits in `limit` UTF-8 bytes, noting what's left."""
    if len(text.encode()) <= limit:
        return text, False
    lines = text.splitlines(keepends=True)
    kept: list[str] = []
    used = 0
    budget = limit - 64  # room for the marker
    for line in lines:
        size = len(line.encode())
        if used + size > budget:
            break
        kept.append(line)
        used += size
    if not kept:  # a single huge line: cut it by bytes
        head = text.encode()[:budget].decode("utf-8", errors="ignore")
        return f"{head}\n[… output truncated]\n", True
    return "".join(kept) + f"[… {len(lines) - len(kept)} more lines]\n", True


BUDGET_EXHAUSTED = "read budget exhausted"  # how a peek past the budget is refused


class ToolEnv:
    """One episode of multi-turn tool use. Owns step counting and the read budget."""

    def __init__(
        self,
        sandbox: DockerSandbox,
        resolver: Resolver = no_content,
        thumbs: ThumbStore | None = None,
    ) -> None:
        self.sandbox = sandbox
        self.spec: TreeSpec = sandbox.spec
        self.cfg: EnvConfig = sandbox.cfg
        if self.cfg.peek_render != "text" and thumbs is None:
            raise ValueError(
                f"peek_render: {self.cfg.peek_render} needs a ThumbStore to keep thumbnails in"
            )
        self.resolver = resolver
        self.thumbs = thumbs
        self.steps: list[StepResult] = []
        self.peeks_used = 0

    @property
    def done(self) -> bool:
        return len(self.steps) >= self.cfg.max_steps or not self.sandbox.alive

    def call(self, tool: str, args: list[str]) -> StepResult:
        """Run one tool call and record it. Never raises for model mistakes."""
        index = len(self.steps)
        refusal = self._precheck(index, tool, args)
        if refusal is not None:
            step = self._refused(index, tool, args, refusal)
        elif tool == "peek":
            step = self._peek(index, args)
        else:
            argv = self._argv(tool, args)
            step = self._from_exec(index, tool, args, self.sandbox.run(argv, env=TOOL_ENV))
        self.steps.append(step)
        return step

    # -------------------------------------------------------------- internals --

    def _precheck(self, index: int, tool: str, args: list[str]) -> str | None:
        if index >= self.cfg.max_steps:
            return f"step limit reached ({self.cfg.max_steps})"
        if not self.sandbox.alive:
            return "the sandbox has stopped; the episode is over"
        if tool not in TOOLS:
            return f"unknown tool {tool!r}; available: {', '.join(TOOLS)}"
        if not all(isinstance(a, str) for a in args) or any("\0" in a for a in args):
            return "arguments must be strings without NUL bytes"
        if tool == "find":
            bad = sorted(set(args) & FIND_FORBIDDEN)
            if bad:
                return f"find: {', '.join(bad)} not allowed (find is read-only; use mv/cp/rm)"
        return None

    def _argv(self, tool: str, args: list[str]) -> list[str]:
        if tool == "rm":
            return [*HELPER, "rm", HOME, *args]
        # `cp` resolves to the image's wrapper, which keeps the file identity xattr.
        return [tool, *args]

    def _refused(self, index: int, tool: str, args: list[str], why: str) -> StepResult:
        return StepResult(
            index=index,
            tool=tool,
            argv=list(args),
            stdout="",
            stderr=f"{why}\n",
            exit_code=None,
            refused=why,
        )

    def _from_exec(self, index: int, tool: str, args: list[str], r: ExecResult) -> StepResult:
        limit = self.cfg.output_limit_bytes
        stdout, cut_out = truncate(_decode(r.stdout), limit)
        stderr, cut_err = truncate(_decode(r.stderr), limit)
        if r.timed_out:
            stderr += f"{tool}: timed out after {self.cfg.command_timeout_s:g}s\n"
        return StepResult(
            index=index,
            tool=tool,
            argv=list(args),
            stdout=stdout,
            stderr=stderr,
            exit_code=r.exit_code,
            timed_out=r.timed_out,
            truncated=cut_out or cut_err,
            duration_s=r.duration_s,
        )

    def _peek(self, index: int, args: list[str]) -> StepResult:
        t0 = time.monotonic()

        def result(
            stdout: str, stderr: str, code: int, *, peeked: bool = False, image: str | None = None
        ) -> StepResult:
            return StepResult(
                index=index,
                tool="peek",
                argv=list(args),
                stdout=stdout,
                stderr=stderr,
                exit_code=code,
                peeked=peeked,
                image=image,
                duration_s=time.monotonic() - t0,
            )

        mode = self.cfg.read_mode
        if mode == "none":
            return self._refused(index, "peek", args, "peek is disabled (read_mode: none)")
        if mode == "sample" and self.peeks_used >= self.cfg.read_budget:
            why = f"{BUDGET_EXHAUSTED} ({self.peeks_used}/{self.cfg.read_budget} peeks used)"
            return self._refused(index, "peek", args, why)
        asked = bool(args) and args[0] == IMAGE_FLAG
        if asked and self.cfg.peek_render == "text":
            return result("", "peek: --image: thumbnails are off here; peek shows text\n", 2)
        paths = args[1:] if asked else args
        if len(paths) != 1:
            return result("", "peek: expected exactly one path (after --image, if given)\n", 2)

        path = paths[0]
        r = self.sandbox.run([*HELPER, "ident", HOME, path], shim=False)
        if r.exit_code != 0:
            raise SandboxError(f"ident failed: {_decode(r.stderr)}")
        info = json.loads(r.stdout)
        shown = path.replace("'", "'\\''")
        if info["kind"] == "missing":
            return result("", f"peek: '{shown}': No such file or directory\n", 1)
        if info["kind"] == "dir":
            return result("", f"peek: '{shown}': Is a directory\n", 1)
        file_id = info["id"]
        known = file_id is not None and file_id.isdigit() and int(file_id) < len(self.spec.files)
        want_image = self.cfg.peek_render == "image" or asked
        preview = (
            self.resolver(self.spec, self.spec.files[int(file_id)], want_image) if known else None
        )
        if preview is None:
            return result("", f"peek: '{shown}': no preview available\n", 1)
        self.peeks_used += 1
        if want_image and preview.image is not None and self.thumbs is not None:
            return result("", "", 0, peeked=True, image=self.thumbs.put(preview.image))
        text = preview.text if preview.text.endswith("\n") else preview.text + "\n"
        out, _cut = truncate(text, self.cfg.output_limit_bytes)
        return result(out, "", 0, peeked=True)


@dataclass(frozen=True)
class ScriptResult:
    """A one-shot run: the step, and the final tree (None if the sandbox died, e.g. a fork
    bomb that defeated cleanup; callers treat that as a failed episode)."""

    step: StepResult
    state: TreeState | None
    ids: dict[str, str] = field(default_factory=dict)  # path -> file identity


def run_script(
    spec: TreeSpec,
    script: str,
    cfg: EnvConfig | None = None,
    *,
    image: str | None = None,
) -> ScriptResult:
    """One-shot mode: run a bash script against a fresh sandbox of `spec`, as the sandbox
    user in the home folder. Unlike tool calls, scripts see a non-terminal environment:
    `ls` in a pipeline prints raw names."""
    with DockerSandbox(spec, cfg, image=image) as sb:
        r = sb.run(["bash", "-c", script])
        limit = sb.cfg.output_limit_bytes
        stdout, cut_out = truncate(_decode(r.stdout), limit)
        stderr, cut_err = truncate(_decode(r.stderr), limit)
        if r.timed_out:
            stderr += f"bash: timed out after {sb.cfg.command_timeout_s:g}s\n"
        step = StepResult(
            index=0,
            tool="bash",
            argv=[script],
            stdout=stdout,
            stderr=stderr,
            exit_code=r.exit_code,
            timed_out=r.timed_out,
            truncated=cut_out or cut_err,
            duration_s=r.duration_s,
        )
        if not sb.alive:
            return ScriptResult(step, None)
        state, ids = sb.snapshot_with_ids()
    return ScriptResult(step, state, ids)
