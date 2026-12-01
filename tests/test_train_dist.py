"""Multi-process SFT (DDP), checked on the CPU: two processes with gradient accumulation
1 make the same updates as one process accumulating over 2. Skipped where the train
group isn't installed (CI)."""

import os
import socket
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from train import dist  # noqa: E402
from train.model import IGNORE, Tokenized  # noqa: E402
from train.sft import train_loop  # noqa: E402

STEPS = 3


def tiny_lora():
    cfg = transformers.Qwen2Config(
        vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=256,
    )  # fmt: skip
    torch.manual_seed(0)
    model = transformers.Qwen2ForCausalLM(cfg)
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


def run(d, grad_accum: int) -> tuple[list[float], dict]:
    model = tiny_lora()
    losses = train_loop(
        model, tiny_data(), d, steps=STEPS, grad_accum=grad_accum, lr=1e-2, warmup=1,
        seed=0, log_every=STEPS,
    )  # fmt: skip
    weights = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}
    return losses, weights


def worker(rank: int, world: int, port: int, out: str) -> None:
    os.environ.update(
        RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world),
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
    )  # fmt: skip
    d = dist.setup(cpu=True)
    try:
        losses, weights = run(d, grad_accum=1)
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
