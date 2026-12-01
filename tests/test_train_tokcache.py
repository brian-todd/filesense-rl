"""The token cache: same tokens as tokenizing directly, reused across runs and processes.
Needs the train group and the small model's tokenizer in the data root's cache."""

import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from filesense_rl.env.agent import Answer, ToolCall
from filesense_rl.render.chat import episode_example
from filesense_rl.schema import StepResult
from train import tokcache
from train.dist import Dist
from train.model import load_tokenizer, tokenize

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def tok():
    try:
        return load_tokenizer(MODEL)
    except OSError:
        pytest.skip("the small model's tokenizer isn't cached")


def examples(n: int = 4):
    out = []
    for k in range(n):
        prompt = [{"role": "system", "content": "SYS"}, {"role": "user", "content": f"TASK {k}"}]
        actions = [ToolCall("peek", [f"f{k}.pdf"], "Peek."), Answer("x\n" * (k + 1), "Done.")]
        steps = [StepResult(index=0, tool="peek", argv=[f"f{k}.pdf"], stdout="TEXT " * k,
                            stderr="", exit_code=0, peeked=True)]  # fmt: skip
        out.append(episode_example(task_id=f"G.{k}", family="G", prompt=prompt,
                                   actions=actions, steps=steps, score=1.0))  # fmt: skip
    return out


def test_build_matches_direct_tokenize(tok) -> None:
    exs = examples()
    store = tokcache.build(exs, MODEL, thinking=True, workers=2)
    assert len(store) == len(exs)
    for k, e in enumerate(exs):
        want = tokenize(e, tok, thinking=True)
        assert store[k] == want
        assert store.length(k) == len(want.input_ids)
    sub = store.subset([3, 1])
    assert [t.input_ids for t in sub] == [store[3].input_ids, store[1].input_ids]
    assert len(store[1:3]) == 2


def test_cached_after_the_first_run(tok, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exs = examples(3)
    first, cached = tokcache.tokenized(exs, MODEL, thinking=True, cache=tmp_path)
    assert not cached
    assert len(list(tmp_path.glob("*.npz"))) == 1

    def no_build(*_a, **_k):
        raise AssertionError("tokenized again")

    monkeypatch.setattr(tokcache, "build", no_build)
    again, cached = tokcache.tokenized(exs, MODEL, thinking=True, cache=tmp_path)
    assert cached
    assert list(again) == list(first)
    assert tokcache.cache_key(exs, tok, True) != tokcache.cache_key(exs, tok, False)
    assert tokcache.cache_key(exs, tok, True) != tokcache.cache_key(exs[:2], tok, True)


def test_other_processes_wait_for_the_first(tok, tmp_path: Path) -> None:
    exs = examples(2)
    store = tokcache.build(exs, MODEL, thinking=True, workers=1)
    path = tmp_path / f"{tokcache.cache_key(exs, tok, True)}.npz"
    threading.Timer(1.0, tokcache.save, (store, path)).start()  # rank 0, a second later
    t0 = time.time()
    got, cached = tokcache.tokenized(
        exs, MODEL, thinking=True, d=Dist(rank=1, world=2, cuda=False), cache=tmp_path
    )
    assert time.time() - t0 >= 0.9
    assert not cached
    assert list(got) == list(store)


def test_thumbnails_survive_the_cache(tmp_path: Path) -> None:
    from tests import vision as tv

    try:
        gemma = load_tokenizer(tv.GEMMA)
    except OSError:
        pytest.skip("Gemma's tokenizer isn't cached")
    store, shas = tv.thumbs(tmp_path / "content", "INVOICE\nTotal $12", "RECEIPT\nCafe")
    v = tv.vision(gemma, store)
    exs = [tv.image_episode(shas, "G.0"), examples(1)[0], tv.image_episode(shas[::-1], "G.2")]
    built = tokcache.build(exs, tv.GEMMA, thinking=True, vision=v, workers=2)
    assert [t.images for t in built] == [tuple(shas), (), tuple(shas[::-1])]
    for k, e in enumerate(exs):
        assert built[k] == tokenize(e, gemma, thinking=True, vision=v)
    path = tmp_path / "x.npz"
    tokcache.save(built, path)
    again = tokcache.load(path)
    assert list(again) == list(built)
    assert [t.images for t in again.subset([2, 1])] == [tuple(shas[::-1]), ()]
    assert tokcache.cache_key(exs, gemma, True, v) != tokcache.cache_key(exs, gemma, True)
