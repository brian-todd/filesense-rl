"""Running on several GPUs: one process per GPU, started by `torchrun` (part of torch).

    uv run torchrun --nproc-per-node 8 -m train.sft --out <dir> ...

torchrun sets RANK, LOCAL_RANK, and WORLD_SIZE; without them (a plain `python -m`) the
scripts run as one process, as before. Uses torch.distributed directly, so no launcher
dependency beyond torch.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class Dist:
    rank: int = 0
    local_rank: int = 0
    world: int = 1
    cuda: bool = True

    @property
    def main(self) -> bool:
        return self.rank == 0

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.local_rank) if self.cuda else torch.device("cpu")

    def mean(self, x: float) -> float:
        """The mean of `x` over all processes."""
        if self.world == 1:
            return x
        t = torch.tensor([x], dtype=torch.float64, device=self.device)
        dist.all_reduce(t)
        return t.item() / self.world

    def total(self, x: int) -> int:
        """The sum of `x` over all processes."""
        if self.world == 1:
            return x
        t = torch.tensor([x], dtype=torch.int64, device=self.device)
        dist.all_reduce(t)
        return int(t.item())

    def barrier(self) -> None:
        if self.world > 1:
            dist.barrier()


def from_env(*, cpu: bool = False) -> Dist:
    """This process's place, as torchrun set it (one process if not under torchrun),
    on its GPU, or on the CPU if there is none or `cpu`."""
    return Dist(
        rank=int(os.environ.get("RANK", "0")),
        local_rank=int(os.environ.get("LOCAL_RANK", "0")),
        world=int(os.environ.get("WORLD_SIZE", "1")),
        cuda=torch.cuda.is_available() and not cpu,
    )


def local_device() -> str:
    """This process's GPU ("cuda:<local rank>"), for loading a model onto."""
    return f"cuda:{from_env().local_rank}"


def setup(*, cpu: bool = False) -> Dist:
    """Join the process group (NCCL on GPUs, gloo on CPU) when there is more than one
    process, and pin this process to its GPU."""
    d = from_env(cpu=cpu)
    if d.cuda:
        torch.cuda.set_device(d.local_rank)
    if d.world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl" if d.cuda else "gloo")
    return d


def teardown(d: Dist) -> None:
    if d.world > 1 and dist.is_initialized():
        dist.destroy_process_group()


def require_out(out: Path | None, d: Dist) -> None:
    """With several processes, --out must be given: a default name made from the time
    could differ between processes started a second apart."""
    if d.world > 1 and out is None:
        raise SystemExit("--out is required when running on several processes")
