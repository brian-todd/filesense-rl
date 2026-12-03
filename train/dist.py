"""Running on several GPUs: one process per GPU, started by `torchrun` (part of torch).

    uv run torchrun --nproc-per-node 8 -m train.sft --out <dir> ...

torchrun sets RANK, LOCAL_RANK, and WORLD_SIZE; without them (a plain `python -m`) the
scripts run as one process, as before. Uses torch.distributed directly, so no launcher
dependency beyond torch.

Run as a module, it checks that the processes can talk (an all-reduce and a gather):

    uv run torchrun --nproc-per-node 8 -m train.dist [--cpu]
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, TypeVar

import torch
import torch.distributed as dist

T = TypeVar("T")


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

    def gather(self, obj: T) -> list[T]:
        """`obj` from every process, in rank order (on every process)."""
        if self.world == 1:
            return [obj]
        out: list[Any] = [None] * self.world
        dist.all_gather_object(out, obj)
        return out

    def barrier(self) -> None:
        if self.world > 1:
            dist.barrier()


class Queue:
    """Hands out 0, 1, 2, ... across processes, each number to exactly one of them: a
    process takes the next item when it is free, so a slow item doesn't hold up a share
    of fixed size. Uses the process group's store (an atomic counter)."""

    def __init__(self, d: Dist, name: str) -> None:
        self.d, self.key, self.next = d, f"queue/{name}", 0

    def take(self) -> int:
        if self.d.world == 1:
            self.next += 1
            return self.next - 1
        from torch.distributed.distributed_c10d import _get_default_store

        return int(_get_default_store().add(self.key, 1)) - 1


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


def setup(*, cpu: bool = False, timeout: timedelta | None = None) -> Dist:
    """Join the process group (NCCL on GPUs, gloo on CPU) when there is more than one
    process, and pin this process to its GPU. `timeout`: how long a collective waits for
    the other processes (torch's default if None)."""
    d = from_env(cpu=cpu)
    if d.cuda:
        torch.cuda.set_device(d.local_rank)
    if d.world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl" if d.cuda else "gloo", timeout=timeout)
    return d


def teardown(d: Dist) -> None:
    if d.world > 1 and dist.is_initialized():
        dist.destroy_process_group()


def require_out(out: Path | None, d: Dist) -> None:
    """With several processes, --out must be given: a default name made from the time
    could differ between processes started a second apart."""
    if d.world > 1 and out is None:
        raise SystemExit("--out is required when running on several processes")


def check(cpu: bool = False) -> int:
    """Every process adds its rank; each must see the same total."""
    d = setup(cpu=cpu)
    try:
        t = torch.tensor([float(d.rank)], device=d.device)
        if d.world > 1:
            dist.all_reduce(t)
        want = d.world * (d.world - 1) / 2
        names = d.gather(torch.cuda.get_device_name(d.device) if d.cuda else "cpu")
        if t.item() != want:
            raise SystemExit(f"rank {d.rank}: all-reduce gave {t.item()}, want {want}")
        if d.main:
            print(f"ok: {d.world} process(es) agree; devices: {', '.join(names)}")
        return 0
    finally:
        teardown(d)


if __name__ == "__main__":
    raise SystemExit(check(cpu="--cpu" in sys.argv[1:]))
