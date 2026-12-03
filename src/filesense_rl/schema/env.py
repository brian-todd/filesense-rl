"""Environment configuration and the record of one tool call."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from filesense_rl.schema.base import SpecModel


class EnvConfig(SpecModel):
    """The environment's settings: observation, sandbox, limits, and read mode."""

    observation: Literal["listing", "tools"] = "tools"
    sandbox: Literal["docker", "bwrap"] = "docker"
    max_steps: int = Field(default=40, ge=1)
    command_timeout_s: float = Field(default=10.0, gt=0)
    read_mode: Literal["none", "sample", "full"] = "sample"  # full = no read budget
    read_budget: int = Field(default=8, ge=0)
    sample_strategy: Literal["sequential", "random", "stratified", "agent"] = "stratified"
    # What a peek shows: text; a thumbnail where the file can be drawn; or text unless
    # the call asks for a thumbnail (`peek --image PATH`).
    peek_render: Literal["text", "image", "choice"] = "text"
    output_limit_bytes: int = Field(default=8192, ge=256)  # per stream, per step
    # Container limits.
    memory_mb: int = Field(default=256, ge=64)
    pids_limit: int = Field(default=64, ge=8)
    cpus: float = Field(default=1.0, gt=0)
    tree_tmpfs_mb: int = Field(default=64, ge=1)  # real bytes; sparse files cost ~nothing


class StepResult(SpecModel):
    """One tool call (or one-shot script) and what came back. Rewards count steps, errors,
    and peeks from these; SFT rendering turns them into transcripts."""

    index: int  # 0-based step number within the episode
    tool: str  # ls | find | stat | du | mkdir | mv | cp | rm | peek | bash
    argv: list[str]  # arguments after the tool name (for bash: [script])
    stdout: str
    stderr: str
    exit_code: int | None  # None when the command never ran or was killed
    timed_out: bool = False
    truncated: bool = False  # stdout or stderr hit output_limit_bytes
    refused: str | None = None  # why the env refused to run it (step limit, flag, read_mode)
    peeked: bool = False  # a peek that returned content (counts against read_budget)
    image: str | None = None  # a peek's thumbnail: SHA-256 of the PNG/JPEG in the ThumbStore
    duration_s: float = 0.0

    @property
    def ok(self) -> bool:
        return self.refused is None and not self.timed_out and self.exit_code == 0
