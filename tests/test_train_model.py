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
