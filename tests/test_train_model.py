"""Training model code: the chunked assistant-only loss and tokenized labels. Skipped
where the train group isn't installed (CI); the tokenizer test also needs the small
model's tokenizer in the data root's cache."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from filesense_rl.env.agent import Answer, ToolCall  # noqa: E402
from filesense_rl.render.chat import episode_example  # noqa: E402
from filesense_rl.schema import StepResult  # noqa: E402
from train import model as tm  # noqa: E402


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


def tiny_gemma():
    """A tiny random Gemma 4 (multimodal class, soft-capped logits like the real one)."""
    tc = transformers.Gemma4TextConfig(
        vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=256,
        hidden_size_per_layer_input=8, vocab_size_per_layer_input=97, num_kv_shared_layers=0,
        sliding_window=8, layer_types=["sliding_attention", "full_attention"],
        final_logit_softcapping=30.0,
    )  # fmt: skip
    vc = transformers.Gemma4VisionConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2
    )
    ac = transformers.Gemma4AudioConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2)
    cfg = transformers.Gemma4Config(
        text_config=tc.to_dict(), vision_config=vc.to_dict(), audio_config=ac.to_dict()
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
