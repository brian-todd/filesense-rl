"""train.push: the upload folder and model card, built from a run directory (no upload)."""

import json
from pathlib import Path

import pytest

from train import push


def fake_run(root: Path) -> Path:
    run = root / "run"
    for stage in ("sft", "grpo"):
        (run / stage).mkdir(parents=True)
        (run / stage / "adapter_config.json").write_text("{}")
        (run / stage / "adapter_model.safetensors").write_bytes(b"\0" * 16)
    (run / "grpo" / "tokenizer.json").write_text("{}")
    sft = {"model": "Qwen/Qwen2.5-0.5B-Instruct", "lora_r": 16, "steps": 160,
           "examples_per_step": 32, "examples": 10281, "max_length": 16384, "lr": 2e-4,
           "first_loss": 1.2, "final_loss": 0.25, "processes": 2, "thinking": True}  # fmt: skip
    grpo = {"max_steps": 30, "num_generations": 4, "lr": 5e-6, "beta": 0.0, "processes": 2,
            "reward_curve": [{"step": i, "reward": i / 10} for i in range(10)]}  # fmt: skip
    (run / "sft" / "train_meta.json").write_text(json.dumps(sft))
    (run / "grpo" / "grpo_meta.json").write_text(json.dumps(grpo))
    (run / "summary.md").write_text(
        "# Small config\n\n## eval-id-life\n\n| family | base | sft | grpo |\n"
    )
    (run / "eval-base").mkdir()
    (run / "eval-base" / "results.jsonl").write_text("{}\n" * 64)
    return run


def test_folder_and_card(tmp_path: Path) -> None:
    run = fake_run(tmp_path)
    assert push.main(["--run", str(run), "--repo", "someone/filesense-test"]) == 0  # no --push
    out = run / "hub-grpo"
    assert sorted(p.name for p in out.iterdir()) == [
        "README.md", "adapter_config.json", "adapter_model.safetensors", "eval_summary.md",
        "grpo_meta.json", "tokenizer.json", "train_meta.json",
    ]  # fmt: skip
    text = (out / "README.md").read_text()
    assert text.startswith("---\nbase_model: Qwen/Qwen2.5-0.5B-Instruct\n")
    assert "license_name: polyform-noncommercial-1.0.0" in text
    assert "160 steps of 32 examples" in text
    assert "on 2 GPU(s)" in text
    assert "0.200 (first 5 steps) -> 0.700 (last 5)" in text
    assert "64 tasks in all" in text
    assert "### eval-id-life" in text  # summary headings one level down
    assert "# Small config" not in text
    assert '"someone/filesense-test"' in text


def test_sft_stage_and_apache(tmp_path: Path) -> None:
    run = fake_run(tmp_path)
    push.main(["--run", str(run), "--stage", "sft", "--repo", "a/b", "--license", "apache-2.0"])
    out = run / "hub-sft"
    text = (out / "README.md").read_text()
    assert "license: apache-2.0" in text
    assert "GRPO** (from" not in text
    assert not (out / "grpo_meta.json").exists()


def test_missing_adapter(tmp_path: Path) -> None:
    run = fake_run(tmp_path)
    (run / "grpo" / "adapter_model.safetensors").unlink()
    with pytest.raises(SystemExit, match="has no adapter"):
        push.main(["--run", str(run), "--repo", "a/b"])
