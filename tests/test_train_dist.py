"""Multi-process SFT (DDP), checked on the CPU: two processes with gradient accumulation
1 make the same updates as one process accumulating over 2. Skipped where the train
group isn't installed (CI)."""

import contextlib
import os
import socket
from pathlib import Path
from unittest import mock

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from train import dist  # noqa: E402
from train.model import (  # noqa: E402
    IGNORE,
    Tokenized,
    set_checkpointing,
)
from train.sft import micro_batches, train_loop  # noqa: E402

STEPS = 3


def tiny_lora(checkpointing: bool = False):
    cfg = transformers.Qwen2Config(
        vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=256,
    )  # fmt: skip
    torch.manual_seed(0)
    model = transformers.Qwen2ForCausalLM(cfg)
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora = peft.LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", init_lora_weights=False)
    return peft.get_peft_model(model, lora)


def tiny_data(n: int = 6) -> list[Tokenized]:
    g = torch.Generator().manual_seed(1)
    data = []
    for k in range(n):
        ids = torch.randint(0, 97, (20 + 3 * k,), generator=g).tolist()
        labels = [IGNORE] * 10 + ids[10:]
        data.append(Tokenized(ids, labels))
    return data


def run(d, grad_accum: int, *, fp32: bool = False, **kw) -> tuple[list[float], dict]:
    """Train the tiny model. `fp32`: without bf16 autocast, whose rounding depends on
    the shapes of a pass (so batched passes match unbatched ones only in fp32)."""
    model = tiny_lora(checkpointing=kw.get("checkpoint_above", 0) > 0)
    exact = mock.patch.object(torch, "autocast", return_value=contextlib.nullcontext())
    with exact if fp32 else contextlib.nullcontext():
        losses = train_loop(
            model, tiny_data(), d, steps=STEPS, grad_accum=grad_accum, lr=1e-2, warmup=1,
            seed=0, log_every=STEPS, **kw,
        )  # fmt: skip
    weights = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}
    return losses, weights


def worker(rank: int, world: int, port: int, out: str, grad_accum: int = 1, budget: int = 0):
    os.environ.update(
        RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world),
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
    )  # fmt: skip
    d = dist.setup(cpu=True)
    try:
        losses, weights = run(d, grad_accum=grad_accum, fp32=budget > 0, batch_tokens=budget)
        if d.main:
            torch.save({"losses": losses, "weights": weights}, out)
    finally:
        dist.teardown(d)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_two_processes_match_one_with_double_accumulation(tmp_path: Path) -> None:
    out = tmp_path / "ddp.pt"
    torch.multiprocessing.spawn(worker, args=(2, free_port(), str(out)), nprocs=2)
    ddp = torch.load(out)
    losses, weights = run(dist.Dist(cuda=False), grad_accum=2)
    assert ddp["losses"] == pytest.approx(losses, rel=1e-4)
    assert weights.keys() == ddp["weights"].keys()
    for k, w in weights.items():
        assert torch.allclose(ddp["weights"][k], w, atol=1e-5), k
    start = dict(tiny_lora().named_parameters())
    assert any(not torch.equal(w, start[k]) for k, w in weights.items())  # it trained


def same_training(a: tuple[list[float], dict], b: tuple[list[float], dict]) -> None:
    assert a[0] == pytest.approx(b[0], rel=1e-4)
    assert a[1].keys() == b[1].keys()
    for k, w in a[1].items():
        assert torch.allclose(b[1][k], w, atol=1e-5), k


def test_micro_batches_fit_the_budget() -> None:
    data = tiny_data(6)  # 20, 23, ..., 35 tokens
    assert micro_batches(data, 0) == [[t] for t in data]
    groups = micro_batches(data, 70)
    assert sorted(len(t.input_ids) for g in groups for t in g) == [20, 23, 26, 29, 32, 35]
    assert all(len(g) * len(g[0].input_ids) <= 70 for g in groups)
    assert [len(g) for g in groups] == [2, 2, 2]  # 35 32 | 29 26 | 23 20
    assert micro_batches(data, 10) == [[t] for t in sorted(data, key=lambda t: -len(t.input_ids))]


def test_batched_and_partly_checkpointed_passes_train_alike() -> None:
    """Grouping a step's examples into padded passes, or checkpointing only long passes,
    changes the work, not the update."""
    cpu = dist.Dist(cuda=False)
    plain = run(cpu, grad_accum=3, fp32=True)
    same_training(run(cpu, grad_accum=3, fp32=True, batch_tokens=70), plain)
    same_training(run(cpu, grad_accum=3, fp32=True, checkpoint_above=25), plain)


def test_set_checkpointing_flips_each_layer() -> None:
    model = tiny_lora(checkpointing=True)
    layers = [m for m in model.modules() if hasattr(m, "_gradient_checkpointing_func")]
    assert layers
    assert all(m.gradient_checkpointing for m in layers)
    set_checkpointing(model, False)
    assert not any(m.gradient_checkpointing for m in layers)
    set_checkpointing(model, True)
    assert all(m.gradient_checkpointing for m in layers)


def test_two_processes_with_batched_passes(tmp_path: Path) -> None:
    """Processes may make different numbers of passes per step (their examples group
    differently); gradients still average once per step."""
    out = tmp_path / "ddp.pt"
    torch.multiprocessing.spawn(worker, args=(2, free_port(), str(out), 2, 60), nprocs=2)
    ddp = torch.load(out)
    one = run(dist.Dist(cuda=False), grad_accum=4, fp32=True)
    same_training((ddp["losses"], ddp["weights"]), one)


def test_dist_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(k, raising=False)
    d = dist.from_env(cpu=True)
    assert (d.rank, d.world, d.main, d.device.type) == (0, 1, True, "cpu")
    assert d.mean(2.5) == 2.5
    assert d.total(3) == 3
    dist.require_out(None, d)  # one process: a default name is fine
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "4")
    d = dist.from_env(cpu=True)
    assert (d.rank, d.local_rank, d.world, d.main) == (3, 1, 4, False)
    assert dist.local_device() == "cuda:1"
    with pytest.raises(SystemExit, match="--out is required"):
        dist.require_out(None, d)


def gather_worker(rank: int, world: int, port: int, out: str) -> None:
    os.environ.update(
        RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world),
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
    )  # fmt: skip
    d = dist.setup(cpu=True)
    try:
        got = d.gather({"rank": rank, "rows": list(range(rank))})
        if d.main:
            torch.save(got, out)
    finally:
        dist.teardown(d)


def test_gather_collects_every_process_in_rank_order(tmp_path: Path) -> None:
    out = tmp_path / "gather.pt"
    torch.multiprocessing.spawn(gather_worker, args=(3, free_port(), str(out)), nprocs=3)
    assert torch.load(out) == [{"rank": r, "rows": list(range(r))} for r in range(3)]
    assert dist.Dist(cuda=False).gather("x") == ["x"]


def queue_worker(rank: int, world: int, port: int, out: str) -> None:
    os.environ.update(
        RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world),
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
    )  # fmt: skip
    d = dist.setup(cpu=True)
    try:
        taken = {}
        for name in ("a", "b"):  # separate queues don't share numbers
            q = dist.Queue(d, name)
            taken[name] = []
            while (i := q.take()) < 30:
                taken[name].append(i)
        got = d.gather(taken)
        if d.main:
            torch.save(got, out)
    finally:
        dist.teardown(d)


def test_queue_hands_out_each_item_once(tmp_path: Path) -> None:
    out = tmp_path / "queue.pt"
    torch.multiprocessing.spawn(queue_worker, args=(3, free_port(), str(out)), nprocs=3)
    parts = torch.load(out)
    for name in ("a", "b"):
        every = [i for p in parts for i in p[name]]
        assert sorted(every) == list(range(30))  # all of them, none twice
    q = dist.Queue(dist.Dist(cuda=False), "local")
    assert [q.take() for _ in range(3)] == [0, 1, 2]
