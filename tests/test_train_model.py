"""Training model code: the chunked assistant-only loss, tokenized labels, thumbnails,
and generation. Skipped where the train group isn't installed (CI); the tokenizer tests
also need Qwen3.5's tokenizer in the data root's cache."""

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
from train.vision import mm_token_types  # noqa: E402


def tiny_model():
    """A tiny text-only causal LM, for the loss alone."""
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


def test_qwen35_thumbnail_expands_to_its_merged_patch_grid(tmp_path) -> None:
    """Qwen's template writes the markers itself, so only the pad token repeats: once
    per 2x2 block of 16-pixel patches (a 448x580 page: 28 x 36 patches -> 252)."""
    store, shas = tv.thumbs(tmp_path, "INVOICE\nTotal $12")
    v = tv.vision(store)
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
    v = tv.vision(store)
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


def test_a_padded_batch_with_thumbnails_matches_its_rows(tmp_path) -> None:
    """Rows with thumbnails batch together: each row's images and multimodal positions
    stay its own."""
    store, shas = tv.thumbs(tmp_path, "INVOICE\nTotal $12", "RECEIPT\nCafe")
    v, model = tv.vision(store), tv.tiny_qwen35()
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
    assert tm.lora_targets(model) == tm.LM_PROJECTIONS
    assert tm.lora_targets(tiny_model()) == "all-linear"
    lora = peft.get_peft_model(model, peft.LoraConfig(r=2, target_modules=tm.lora_targets(model)))
    adapted = {n.split(".lora_A")[0] for n, _ in lora.named_parameters() if ".lora_A" in n}
    assert all(".language_model." in n for n in adapted), sorted(adapted)[:3]
    assert any(n.endswith("linear_attn.in_proj_qkv") for n in adapted)
    assert any(n.endswith("linear_attn.out_proj") for n in adapted)
    assert any(n.endswith("self_attn.q_proj") for n in adapted)
    assert any(n.endswith("mlp.down_proj") for n in adapted)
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


@pytest.fixture(scope="module")
def qwen35_tok():
    try:
        return tm.load_tokenizer(tv.QWEN35)
    except OSError:
        pytest.skip("Qwen3.5's tokenizer isn't cached")


def test_a_mistaken_call_is_context_not_a_label(qwen35_tok) -> None:
    """A demonstrated slip (train: false) stays in the tokens but out of the labels; the
    fix and the answer are learned."""
    tok = qwen35_tok
    t = tm.tokenize(slipped_example(), tok, thinking=True)
    runs = labeled_runs(t, tok)
    assert len(runs) == 2
    assert "b.pdf" in tok.decode(t.input_ids)
    assert "b.pdf" not in "".join(runs)
    assert "One at a time." in runs[0]
    assert "invoice 1" in runs[1]


def test_expand_repeats_each_thumbnails_pad_token(tmp_path) -> None:
    store, shas = tv.thumbs(tmp_path, "INVOICE\nTotal $12", "RECEIPT\nCafe")
    v = tv.vision(store, image=5)
    n = [v.soft_tokens(s) for s in shas]
    I = tm.IGNORE  # noqa: E741
    ids, labels = v.expand([1, 5, 2, 5, 3], [I, I, 2, I, 3], shas)
    assert ids == [1, *[5] * n[0], 2, *[5] * n[1], 3]
    assert labels == [I] * (n[0] + 1) + [2] + [I] * n[1] + [3]
    with pytest.raises(ValueError, match="placeholders"):
        v.expand([1, 5], [I, I], shas)
    with pytest.raises(ValueError, match="assistant turn"):
        v.expand([1, 5], [I, 5], shas[:1])


def test_assistant_loss_with_a_thumbnail_matches_the_models_own(tmp_path, monkeypatch) -> None:
    model = tv.tiny_qwen35()
    store, shas = tv.thumbs(tmp_path, "INVOICE\nTotal $12")
    v = tv.vision(store)
    pre, post = torch.randint(3, 88, (20,)).tolist(), torch.randint(3, 88, (30,)).tolist()
    slot = [tv.QWEN_START, tv.QWEN_PAD, tv.QWEN_END]
    ids_, labels_ = v.expand([*pre, *slot, *post], [tm.IGNORE] * 23 + post, shas)
    ids, labels = torch.tensor([ids_]), torch.tensor([labels_])
    images = v.inputs(shas)
    with torch.no_grad():
        want = model(input_ids=ids, labels=labels, mm_token_type_ids=mm_token_types(ids, v.image),
                     **images).loss  # fmt: skip
        blind = tm.assistant_loss(model, ids, labels)  # the image tokens, without the image
    monkeypatch.setattr(tm, "LOSS_CHUNK", 7)
    got = tm.assistant_loss(model, ids, labels, images)
    assert torch.allclose(got, want, atol=1e-5)
    assert not torch.allclose(got, blind, atol=1e-5)
    got.backward()
    assert model.lm_head.weight.grad is not None


def test_sft_loop_trains_on_thumbnails_with_the_vision_tower_frozen(tmp_path) -> None:
    peft = pytest.importorskip("peft")
    from train.dist import Dist
    from train.sft import train_loop

    base = tv.tiny_qwen35()
    cfg = peft.LoraConfig(r=4, lora_alpha=8, target_modules=tm.lora_targets(base),
                          init_lora_weights=False)  # fmt: skip
    model = peft.get_peft_model(base, cfg)
    store, shas = tv.thumbs(tmp_path, "INVOICE\nTotal $12", "RECEIPT\nCafe")
    v = tv.vision(store)
    slot = [tv.QWEN_START, tv.QWEN_PAD, tv.QWEN_END]
    data = []
    for k, images in enumerate([shas[:1], [], shas]):
        ids = torch.randint(3, 88, (24 + k,)).tolist()
        ids[4 : 4 + 3 * len(images)] = slot * len(images)
        ids_, labels = v.expand(ids, [tm.IGNORE] * 12 + ids[12:], images)
        data.append(tm.Tokenized(ids_, labels, tuple(images)))
    lora = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    tower = {n: p.detach().clone() for n, p in model.named_parameters() if ".visual." in n}
    assert lora
    assert tower
    assert not any(".visual." in n for n in lora)
    losses = train_loop(model, data, Dist(cuda=False), steps=2, grad_accum=3, lr=1e-2,
                        warmup=1, seed=0, log_every=2, vision=v)  # fmt: skip
    assert all(math.isfinite(x) for x in losses)
    after = dict(model.named_parameters())
    assert any(not torch.equal(after[n], w) for n, w in lora.items())
    assert all(torch.equal(after[n], w) and after[n].grad is None for n, w in tower.items())
    with pytest.raises(ValueError, match="no vision model"):
        train_loop(model, data[:1], Dist(cuda=False), steps=1, grad_accum=1, lr=1e-2,
                   warmup=1, seed=0, log_every=1)  # fmt: skip


def test_generator_shows_the_episodes_thumbnails(qwen35_tok, tmp_path, monkeypatch) -> None:
    """An eval step after a thumbnail peek: the reply gets the thumbnail, and a tiny
    Qwen3.5 (with the real vocabulary, so the real tokenizer fits) generates from its
    pixels."""
    store, shas = tv.thumbs(tmp_path, "INVOICE\nTotal $12")
    start, end, pad, video = qwen35_tok.convert_tokens_to_ids(
        ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
    )
    v = tv.vision(store, image=pad)
    model = tv.tiny_qwen35(len(qwen35_tok), start, end, pad, video)
    gen = tm.Generator(model, qwen35_tok, max_new_tokens=3, vision=v)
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


class RunOn:
    """A stand-in model that replies `reply` and then, like Qwen3.5 when nothing stops
    it, runs on into a turn it invents; it stops where generate's eos_token_id says,
    as transformers does."""

    def __init__(self, tok, reply: str, eos: int) -> None:
        self.tok, self.device = tok, torch.device("cpu")
        self.generation_config = transformers.GenerationConfig(eos_token_id=eos)
        run_on = "<|im_start|>user\nan invented turn<|im_end|>\n" * 50
        self.ids = tok(reply + run_on, add_special_tokens=False).input_ids

    def generate(self, input_ids, max_new_tokens, eos_token_id, **_kw):
        out = self.ids[:max_new_tokens]
        stop = next((i for i, t in enumerate(out) if t in eos_token_id), None)
        new = out if stop is None else out[: stop + 1]
        return torch.cat([input_ids, torch.tensor([new])], dim=1)


def test_a_reply_ends_at_the_end_of_its_turn(qwen35_tok) -> None:
    """Qwen3.5 declares only <|endoftext|>; eval must also stop at <|im_end|>, or every
    tool turn runs to max_new_tokens (the 2026-12-25 run's 30-45 minute episodes)."""
    tok = qwen35_tok
    endoftext, im_end = tok.convert_tokens_to_ids(["<|endoftext|>", "<|im_end|>"])
    call = '<function=ls>\n<parameter=args>\n["."]\n</parameter>\n</function>'
    reply = f"<tool_call>\n{call}\n</tool_call><|im_end|>"
    model = RunOn(tok, reply, eos=endoftext)
    assert tm.stop_ids(model, tok) == [im_end, endoftext]
    gen = tm.Generator(model, tok, max_new_tokens=400)
    text = gen.reply([{"role": "user", "content": "List my home folder."}], None)
    assert text.endswith("</tool_call><|im_end|>")
    assert "invented" not in text
    replies, tokens, capped = gen.counts()
    assert (replies, capped) == (1, 0)
    assert tokens == len(tok(reply, add_special_tokens=False).input_ids)


def test_stop_ids_keep_what_the_model_declares(qwen35_tok) -> None:
    im_end = qwen35_tok.convert_tokens_to_ids("<|im_end|>")
    for declared, want in ((None, [im_end]), (im_end, [im_end]), ([5, im_end], [5, im_end]),
                           ([5], [im_end, 5])):  # fmt: skip
        model = RunOn(qwen35_tok, "", eos=5)
        model.generation_config.eos_token_id = declared
        assert tm.stop_ids(model, qwen35_tok) == want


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
