"""Training model code: the chunked assistant-only loss and tokenized labels. Skipped
where the train group isn't installed (CI); the tokenizer test also needs the small
model's tokenizer in the data root's cache."""

import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from filesense_rl.env.agent import Answer, ToolCall  # noqa: E402
from filesense_rl.render.chat import episode_example  # noqa: E402
from filesense_rl.schema import StepResult  # noqa: E402
from tests import vision as tv  # noqa: E402
from train import model as tm  # noqa: E402
from train.vision import Vision, mm_token_types  # noqa: E402


def tiny_model():
    cfg = transformers.Qwen2Config(
        vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=256,
    )  # fmt: skip
    torch.manual_seed(0)
    return transformers.Qwen2ForCausalLM(cfg).eval()


def test_assistant_loss_equals_the_usual_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    model = tiny_model()
    ids = torch.randint(0, 97, (1, 60))
    labels = torch.full_like(ids, tm.IGNORE)
    labels[0, 20:31] = ids[0, 20:31]
    labels[0, 45:58] = ids[0, 45:58]
    want = model(input_ids=ids, labels=labels).loss
    monkeypatch.setattr(tm, "LOSS_CHUNK", 5)  # several chunks
    got = tm.assistant_loss(model, ids, labels)
    assert torch.allclose(got, want, atol=1e-5)
    got.backward()  # gradients flow through the checkpointed chunks
    assert model.lm_head.weight.grad is not None


def test_tokenized_labels_are_the_assistant_turns() -> None:
    try:
        tok = tm.load_tokenizer("Qwen/Qwen2.5-0.5B-Instruct")
    except OSError:
        pytest.skip("the small model's tokenizer isn't cached")
    prompt = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "TASK"}]
    actions = [ToolCall("peek", ["a.pdf"], "Peek."), Answer("invoice 1\n", "An invoice.")]
    steps = [StepResult(index=0, tool="peek", argv=["a.pdf"], stdout="INVOICE\n", stderr="",
                        exit_code=0, peeked=True)]  # fmt: skip
    ex = episode_example(
        task_id="G.x", family="G", prompt=prompt, actions=actions, steps=steps, score=1.0
    )
    t = tm.tokenize(ex, tok, thinking=True)
    runs, cur = [], []
    for i, label in zip(t.input_ids, t.labels, strict=True):
        if label != tm.IGNORE:
            cur.append(i)
        elif cur:
            runs.append(tok.decode(cur))
            cur = []
    if cur:
        runs.append(tok.decode(cur))
    assert len(runs) == 2
    assert runs[0].startswith("<think>\nPeek.\n</think>")
    assert '"a.pdf"' in runs[0]
    assert runs[1].endswith("invoice 1\n<|im_end|>\n")
    assert "INVOICE" not in "".join(runs)
    assert "TASK" not in "".join(runs)


def test_a_padded_batch_averages_its_examples_losses() -> None:
    """Right-padded rows give each example's own loss, unchanged by the padding."""
    model = tiny_model()
    g = torch.Generator().manual_seed(3)
    items = []
    for n, lo in ((40, 10), (25, 5)):
        ids = torch.randint(1, 97, (n,), generator=g).tolist()
        items.append(tm.Tokenized(ids, [tm.IGNORE] * lo + ids[lo:]))
    alone = [tm.assistant_loss(model, *tm.pad_batch([t], "cpu")) for t in items]
    ids, labels = tm.pad_batch(items, "cpu")
    assert ids.shape == (2, 40)
    assert (labels[1, 25:] == tm.IGNORE).all()
    got = tm.assistant_loss(model, ids, labels)
    assert torch.allclose(got, sum(alone) / 2, atol=1e-5)
    none = tm.Tokenized([1, 2, 3], [tm.IGNORE] * 3)  # nothing labeled
    assert tm.assistant_loss(model, *tm.pad_batch([none], "cpu")).item() == 0.0


def qwen_vision(store) -> Vision:
    return Vision(tv.qwen_processor(), tv.QWEN_PAD, None, None, thumbs=store)


def test_qwen35_thumbnail_expands_to_its_merged_patch_grid(tmp_path) -> None:
    """Qwen's template writes the markers itself, so only the pad token repeats: once
    per 2x2 block of 16-pixel patches (a 448x580 page: 28 x 36 patches -> 252)."""
    store, shas = tv.thumbs(tmp_path, "INVOICE\nTotal $12")
    v = qwen_vision(store)
    n = v.soft_tokens(shas[0])
    grid = v.inputs(shas)["image_grid_thw"]
    assert n == int(grid[0].prod()) // 4 == 252
    ids = [5, tv.QWEN_START, tv.QWEN_PAD, tv.QWEN_END, 6]
    labels = [tm.IGNORE] * 4 + [6]
    got, got_labels = v.expand(ids, labels, shas)
    assert got == [5, tv.QWEN_START, *[tv.QWEN_PAD] * n, tv.QWEN_END, 6]
    assert got_labels == [tm.IGNORE] * (n + 3) + [6]
    assert set(v.inputs(shas)) == {"pixel_values", "image_grid_thw"}


def test_qwen35_loss_sees_the_thumbnail(tmp_path) -> None:
    store, shas = tv.thumbs(tmp_path, "INVOICE\nTotal $12")
    v = qwen_vision(store)
    model = tv.tiny_qwen35()
    ids, labels = v.expand([5, tv.QWEN_START, tv.QWEN_PAD, tv.QWEN_END, 7, 8, 9],
                           [tm.IGNORE] * 5 + [8, 9], shas)  # fmt: skip
    x, y = torch.tensor([ids]), torch.tensor([labels])
    images = v.inputs(shas)
    got = tm.assistant_loss(model, x, y, images)
    assert torch.isfinite(got)
    with torch.no_grad():
        blank = tm.assistant_loss(model, x, y)  # the image tokens, without the image
    assert not torch.allclose(got, blank)
    got.backward()


@pytest.mark.parametrize("kind", ["gemma", "qwen35"])
def test_a_padded_batch_with_thumbnails_matches_its_rows(kind: str, tmp_path) -> None:
    """Rows with thumbnails batch together: each row's images and positions stay its own
    (Qwen's multimodal positions, Gemma's soft tokens)."""
    store, shas = tv.thumbs(tmp_path, "INVOICE\nTotal $12", "RECEIPT\nCafe")
    if kind == "gemma":
        v = Vision(tv.processor(), 90, 88, 89, thumbs=store)
        model = tiny_gemma(image_token_id=90, boi_token_id=88, eoi_token_id=89)
        slot = [90]
    else:
        v, model = qwen_vision(store), tv.tiny_qwen35()
        slot = [tv.QWEN_START, tv.QWEN_PAD, tv.QWEN_END]
    rows = []
    for k, sha in enumerate(shas):
        ids = [5 + k] * (3 + 4 * k) + slot + [7, 8, 9]
        labels = [tm.IGNORE] * (len(ids) - 2) + [8, 9]
        rows.append(tm.Tokenized(*v.expand(ids, labels, [sha]), (sha,)))
    with torch.no_grad():
        alone = [tm.assistant_loss(model, *tm.pad_batch([t], "cpu"), v.inputs(t.images))
                 for t in rows]  # fmt: skip
        together = tm.assistant_loss(model, *tm.pad_batch(rows, "cpu"), v.inputs(shas))
    assert torch.allclose(together, sum(alone) / 2, atol=1e-5)


def test_lora_reaches_qwen35_linear_attention_not_vision() -> None:
    model = tv.tiny_qwen35()
    lora = peft.get_peft_model(model, peft.LoraConfig(r=2, target_modules=tm.lora_targets(model)))
    adapted = {n.split(".lora_A")[0] for n, _ in lora.named_parameters() if ".lora_A" in n}
    assert any(n.endswith("linear_attn.in_proj_qkv") for n in adapted)
    assert any(n.endswith("linear_attn.out_proj") for n in adapted)
    assert any(n.endswith("self_attn.q_proj") for n in adapted)
    assert not any(".visual." in n for n in adapted)


def labeled_runs(t, tok) -> list[str]:
    """The decoded runs of labeled (trained) tokens."""
    runs, cur = [], []
    for i, label in zip(t.input_ids, t.labels, strict=True):
        if label != tm.IGNORE:
            cur.append(i)
        elif cur:
            runs.append(tok.decode(cur))
            cur = []
    return [*runs, tok.decode(cur)] if cur else runs


def slipped_example():
    prompt = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "TASK"}]
    actions = [ToolCall("peek", ["a.pdf", "b.pdf"], "Peek.", mistake=True),
               ToolCall("peek", ["a.pdf"], "One at a time. Peek."),
               Answer("invoice 1\n", "An invoice.")]  # fmt: skip
    steps = [StepResult(index=0, tool="peek", argv=["a.pdf", "b.pdf"], stdout="",
                        stderr="peek: expected exactly one path\n", exit_code=2),
             StepResult(index=1, tool="peek", argv=["a.pdf"], stdout="INVOICE\n", stderr="",
                        exit_code=0, peeked=True)]  # fmt: skip
    return episode_example(
        task_id="G.x", family="G", prompt=prompt, actions=actions, steps=steps, score=1.0
    )


@pytest.mark.parametrize("model", ["Qwen/Qwen2.5-0.5B-Instruct", tv.GEMMA, tv.QWEN35])
def test_a_mistaken_call_is_context_not_a_label(model: str) -> None:
    """A demonstrated slip (train: false) stays in the tokens but out of the labels; the
    fix and the answer are learned."""
    try:
        tok = tm.load_tokenizer(model)
    except OSError:
        pytest.skip(f"{model}'s tokenizer isn't cached")
    t = tm.tokenize(slipped_example(), tok, thinking=True)
    runs = labeled_runs(t, tok)
    assert len(runs) == 2
    assert "b.pdf" in tok.decode(t.input_ids)
    assert "b.pdf" not in "".join(runs)
    assert "One at a time." in runs[0]
    assert "invoice 1" in runs[1]


def tiny_gemma(vocab: int = 97, **kw):
    """A tiny random Gemma 4 (multimodal class, soft-capped logits like the real one)."""
    tc = transformers.Gemma4TextConfig(
        vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=256,
        hidden_size_per_layer_input=8, vocab_size_per_layer_input=vocab, num_kv_shared_layers=0,
        sliding_window=8, layer_types=["sliding_attention", "full_attention"],
        final_logit_softcapping=30.0,
    )  # fmt: skip
    vc = transformers.Gemma4VisionConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=2, head_dim=8,
    )  # fmt: skip
    ac = transformers.Gemma4AudioConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2)
    cfg = transformers.Gemma4Config(
        text_config=tc.to_dict(), vision_config=vc.to_dict(), audio_config=ac.to_dict(), **kw
    )
    torch.manual_seed(0)
    return transformers.Gemma4ForConditionalGeneration(cfg).eval()


def test_assistant_loss_matches_gemma_with_its_softcap(monkeypatch: pytest.MonkeyPatch) -> None:
    model = tiny_gemma()
    assert tm.softcap(model) == 30.0
    with torch.no_grad():  # logits big enough for the cap to bite, as real ones get
        model.lm_head.weight.mul_(200)
    ids = torch.randint(3, 97, (1, 60))
    labels = torch.full_like(ids, tm.IGNORE)
    labels[0, 20:31] = ids[0, 20:31]
    labels[0, 45:58] = ids[0, 45:58]
    want = model(input_ids=ids, labels=labels).loss
    monkeypatch.setattr(tm, "LOSS_CHUNK", 5)
    got = tm.assistant_loss(model, ids, labels)
    assert torch.allclose(got, want, atol=1e-5)
    monkeypatch.setattr(tm, "softcap", lambda _m: None)  # without the cap, it would differ
    assert not torch.allclose(tm.assistant_loss(model, ids, labels), want, atol=1e-3)


def test_lora_goes_on_the_language_model_only() -> None:
    from peft import LoraConfig, get_peft_model

    gemma = tiny_gemma()
    assert tm.lora_targets(gemma) == tm.LM_PROJECTIONS
    assert tm.lora_targets(tiny_model()) == "all-linear"
    cfg = LoraConfig(r=2, lora_alpha=4, target_modules=tm.lora_targets(gemma))
    peft = get_peft_model(gemma, cfg)
    adapted = {n.rsplit(".lora_A", 1)[0] for n, _ in peft.named_parameters() if ".lora_A" in n}
    assert adapted
    assert all(".language_model." in n for n in adapted), sorted(adapted)[:3]
    kinds = {n.rsplit(".", 1)[1] for n in adapted}
    assert kinds == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def test_expand_puts_each_thumbnails_soft_tokens_between_markers(tmp_path) -> None:
    store, shas = tv.thumbs(tmp_path, "INVOICE\nTotal $12", "RECEIPT\nCafe")
    v = Vision(tv.processor(), image=5, boi=6, eoi=7, thumbs=store)
    n = [v.soft_tokens(s) for s in shas]
    assert all(0 < k <= tv.BUDGET for k in n)
    I = tm.IGNORE  # noqa: E741
    ids, labels = v.expand([1, 5, 2, 5, 3], [I, I, 2, I, 3], shas)
    assert ids == [1, 6, *[5] * n[0], 7, 2, 6, *[5] * n[1], 7, 3]
    assert labels == [I] * (n[0] + 3) + [2] + [I] * (n[1] + 2) + [3]
    with pytest.raises(ValueError, match="placeholders"):
        v.expand([1, 5], [I, I], shas)
    with pytest.raises(ValueError, match="assistant turn"):
        v.expand([1, 5], [I, 5], shas[:1])


@pytest.fixture(scope="module")
def gemma_tok():
    try:
        return tm.load_tokenizer(tv.GEMMA)
    except OSError:
        pytest.skip("Gemma's tokenizer isn't cached")


def test_gemma_tokens_for_thumbnails(gemma_tok, tmp_path) -> None:
    store, shas = tv.thumbs(tmp_path, "INVOICE\nTotal $12", "RECEIPT\nCafe")
    v = tv.vision(gemma_tok, store)
    ex = tv.image_episode(shas)
    t = tm.tokenize(ex, gemma_tok, thinking=True, vision=v)
    text = tm.tokenize(ex, gemma_tok, thinking=True)
    assert t.images == tuple(shas)
    assert text.images == ()
    assert v.image not in text.input_ids
    n = [v.soft_tokens(s) for s in shas]
    assert t.input_ids.count(v.image) == sum(n)
    starts = [i for i, x in enumerate(t.input_ids) if x == v.boi]
    assert len(starts) == 2 == t.input_ids.count(v.eoi)
    for s, k in zip(starts, n, strict=True):
        assert t.input_ids[s + 1 : s + k + 2] == [v.image] * k + [v.eoi]
    # The images sit after their own tool results, and nothing about them is labeled.
    decoded = gemma_tok.decode(t.input_ids)
    assert decoded.index("NOTES") < decoded.index(gemma_tok.boi_token)
    marks = {v.image, v.boi, v.eoi}
    assert all(y == tm.IGNORE for x, y in zip(t.input_ids, t.labels, strict=True) if x in marks)
    assert [y for y in t.labels if y != tm.IGNORE] == [y for y in text.labels if y != tm.IGNORE]


def test_assistant_loss_with_a_thumbnail_matches_gemma(tmp_path, monkeypatch) -> None:
    model = tiny_gemma(image_token_id=90, boi_token_id=91, eoi_token_id=92)
    store, shas = tv.thumbs(tmp_path, "INVOICE\nTotal $12")
    v = Vision(tv.processor(), image=90, boi=91, eoi=92, thumbs=store)
    pre, post = torch.randint(3, 89, (20,)).tolist(), torch.randint(3, 89, (30,)).tolist()
    ids_, labels_ = v.expand([*pre, 90, *post], [tm.IGNORE] * 21 + post, shas)
    ids, labels = torch.tensor([ids_]), torch.tensor([labels_])
    images = v.inputs(shas)
    with torch.no_grad():
        want = model(input_ids=ids, labels=labels, mm_token_type_ids=mm_token_types(ids, 90),
                     **images).loss  # fmt: skip
        blind = tm.assistant_loss(model, ids, labels)  # the image tokens, without the image
    monkeypatch.setattr(tm, "LOSS_CHUNK", 7)
    got = tm.assistant_loss(model, ids, labels, images)
    assert torch.allclose(got, want, atol=1e-5)
    assert not torch.allclose(got, blind, atol=1e-5)
    got.backward()
    assert model.lm_head.weight.grad is not None


def test_expansion_matches_gemmas_processor(gemma_tok, tmp_path) -> None:
    """Our placeholder expansion against Gemma's own (Gemma4Processor.replace_image_token,
    called without building the processor, which needs torchvision for video), with the
    real image processor at its real budget."""
    import io
    from types import SimpleNamespace
    from typing import Any, cast

    from PIL import Image
    from transformers import AutoImageProcessor
    from transformers.models.gemma4 import Gemma4Processor

    ip = AutoImageProcessor.from_pretrained(tv.GEMMA, cache_dir=tm.HF_CACHE)
    store, shas = tv.thumbs(tmp_path, "INVOICE\nTotal $12")
    buf = io.BytesIO()
    Image.new("RGB", (448, 300), (200, 120, 40)).save(buf, format="JPEG")  # a photo's shape
    shas.append(store.put(buf.getvalue()))
    v = tv.vision(gemma_tok, store)
    v.processor = ip
    tokens = SimpleNamespace(boi_token=gemma_tok.boi_token, eoi_token=gemma_tok.eoi_token,
                             image_token=gemma_tok.image_token)  # fmt: skip
    for sha in shas:
        out = ip(images=[v.picture(sha)], return_tensors="pt")
        theirs = Gemma4Processor.replace_image_token(cast(Any, tokens), out, 0)
        want = gemma_tok(theirs, add_special_tokens=False).input_ids
        ours, _ = v.expand([v.image], [tm.IGNORE], [sha])
        assert ours == want
        assert 250 <= v.soft_tokens(sha) <= 280


def test_sft_loop_trains_on_thumbnails_with_the_vision_tower_frozen(tmp_path) -> None:
    peft = pytest.importorskip("peft")
    from train.dist import Dist
    from train.sft import train_loop

    base = tiny_gemma(image_token_id=90, boi_token_id=91, eoi_token_id=92)
    cfg = peft.LoraConfig(r=4, lora_alpha=8, target_modules=tm.lora_targets(base),
                          init_lora_weights=False)  # fmt: skip
    model = peft.get_peft_model(base, cfg)
    store, shas = tv.thumbs(tmp_path, "INVOICE\nTotal $12", "RECEIPT\nCafe")
    v = Vision(tv.processor(), image=90, boi=91, eoi=92, thumbs=store)
    data = []
    for k, images in enumerate([shas[:1], [], shas]):
        ids = torch.randint(3, 89, (24 + k,)).tolist()
        ids[4 : 4 + len(images)] = [90] * len(images)
        ids_, labels = v.expand(ids, [tm.IGNORE] * 12 + ids[12:], images)
        data.append(tm.Tokenized(ids_, labels, tuple(images)))
    lora = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    tower = {n: p.detach().clone() for n, p in model.named_parameters() if "vision" in n}
    assert lora
    assert tower
    assert not any("vision" in n for n in lora)
    losses = train_loop(model, data, Dist(cuda=False), steps=2, grad_accum=3, lr=1e-2,
                        warmup=1, seed=0, log_every=2, vision=v)  # fmt: skip
    assert all(math.isfinite(x) for x in losses)
    after = dict(model.named_parameters())
    assert any(not torch.equal(after[n], w) for n, w in lora.items())
    assert all(torch.equal(after[n], w) and after[n].grad is None for n, w in tower.items())
    with pytest.raises(ValueError, match="no vision model"):
        train_loop(model, data[:1], Dist(cuda=False), steps=1, grad_accum=1, lr=1e-2,
                   warmup=1, seed=0, log_every=1)  # fmt: skip


def test_generator_shows_the_episodes_thumbnails(gemma_tok, tmp_path, monkeypatch) -> None:
    """An eval step after a thumbnail peek: the reply gets the thumbnail, and a tiny Gemma
    (with the real vocabulary, so the real tokenizer fits) generates from its pixels."""
    store, shas = tv.thumbs(tmp_path, "INVOICE\nTotal $12")
    v = tv.vision(gemma_tok, store)
    model = tiny_gemma(len(gemma_tok), image_token_id=v.image, boi_token_id=v.boi,
                       eoi_token_id=v.eoi)  # fmt: skip
    gen = tm.Generator(model, gemma_tok, max_new_tokens=3, vision=v)
    seen: list = []
    reply = gen.reply

    def spy(msgs, tools, images=()):
        seen.append((msgs[-1], list(images)))
        return reply(msgs, tools, images)  # really generates

    monkeypatch.setattr(gen, "reply", spy)
    first = ToolCall("peek", ["--image", "b.pdf"])
    monkeypatch.setattr(tm, "parse_reply", lambda _text: first)
    act = gen.policy(tv.PROMPT, [])
    assert act([]) == first
    assert seen[-1][1] == []
    step = StepResult(index=0, tool="peek", argv=first.args, stdout="", stderr="",
                      exit_code=0, peeked=True, image=shas[0])  # fmt: skip
    act([step])
    last, images = seen[-1]
    assert images == shas
    assert last == {"role": "tool", "content": [{"type": "text", "text": "(no output)"},
                                                {"type": "image"}]}  # fmt: skip
    replies, tokens, capped = gen.counts()  # eval's per-task cost
    assert replies == 2
    assert 2 <= tokens <= 6
    assert capped <= 2
    assert (tokens == 6) == (capped == 2)


@pytest.fixture(scope="module")
def qwen35_tok():
    try:
        return tm.load_tokenizer(tv.QWEN35)
    except OSError:
        pytest.skip("Qwen3.5's tokenizer isn't cached")


def test_qwen35_labels_are_the_assistant_turns(qwen35_tok) -> None:
    """With thinking, the generation prompt opens the thought (`<think>\\n`), so a
    turn's labels start at the rationale; without, at the call or answer."""
    ex = tv.image_episode(["0" * 64, "1" * 64])  # text only: the images are dropped
    runs = labeled_runs(tm.tokenize(ex, qwen35_tok, thinking=True), qwen35_tok)
    assert len(runs) == 4
    assert runs[0].startswith("Peek a.txt.\n</think>\n\n<tool_call>\n<function=peek>")
    assert runs[-1] == "An invoice.\n</think>\n\ninvoice 1<|im_end|>\n"
    plain = labeled_runs(tm.tokenize(ex, qwen35_tok, thinking=False), qwen35_tok)
    assert plain[0].startswith("<tool_call>")
    assert plain[-1] == "invoice 1<|im_end|>\n"
    assert "NOTES" not in "".join(runs + plain)


def test_qwen35_tokens_for_thumbnails(qwen35_tok, tmp_path) -> None:
    """The real tokenizer and image processor: each thumbnail is its markers around one
    pad token per merged patch block, in its own tool result, and none of it labeled."""
    from train.vision import vision_for

    v = vision_for(tv.QWEN35)
    assert v is not None
    assert v.boi is None
    store, shas = tv.thumbs(tmp_path, "INVOICE\nTotal $12", "RECEIPT\nCafe")
    v.thumbs = store
    ex = tv.image_episode(shas)
    t = tm.tokenize(ex, qwen35_tok, thinking=True, vision=v)
    text = tm.tokenize(ex, qwen35_tok, thinking=True)
    start, end = qwen35_tok.convert_tokens_to_ids(["<|vision_start|>", "<|vision_end|>"])
    n = [v.soft_tokens(s) for s in shas]
    assert t.input_ids.count(v.image) == sum(n)
    starts = [i for i, x in enumerate(t.input_ids) if x == start]
    assert len(starts) == 2 == t.input_ids.count(end)
    for s, k in zip(starts, n, strict=True):
        assert t.input_ids[s + 1 : s + k + 2] == [v.image] * k + [end]
    decoded = qwen35_tok.decode(t.input_ids)
    assert decoded.index("NOTES") < decoded.index("<|vision_start|>")
    assert decoded.count("<tool_response>") == 3
    marks = {v.image, start, end}
    assert all(y == tm.IGNORE for x, y in zip(t.input_ids, t.labels, strict=True) if x in marks)
    assert [y for y in t.labels if y != tm.IGNORE] == [y for y in text.labels if y != tm.IGNORE]


def test_expansion_matches_qwens_processor(qwen35_tok, tmp_path) -> None:
    """Our pad-token count against Qwen's own (Qwen3VLProcessor.replace_image_token,
    called without building the processor, which needs torchvision for video)."""
    import io
    from types import SimpleNamespace
    from typing import Any, cast

    from PIL import Image
    from transformers.models.qwen3_vl import Qwen3VLProcessor

    from train.vision import vision_for

    v = vision_for(tv.QWEN35)
    assert v is not None
    store, shas = tv.thumbs(tmp_path, "INVOICE\nTotal $12")
    buf = io.BytesIO()
    Image.new("RGB", (448, 300), (200, 120, 40)).save(buf, format="JPEG")  # a photo's shape
    shas.append(store.put(buf.getvalue()))
    v.thumbs = store
    me = SimpleNamespace(image_processor=v.processor, image_token="<|image_pad|>")
    for sha in shas:
        out = v.processor(images=[v.picture(sha)], return_tensors="pt")
        theirs = Qwen3VLProcessor.replace_image_token(cast(Any, me), out, 0)
        want = qwen35_tok(theirs, add_special_tokens=False).input_ids
        ours, _ = v.expand([v.image], [tm.IGNORE], [sha])
        assert ours == want
        assert 100 <= v.soft_tokens(sha) <= 300
