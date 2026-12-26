"""Publish a trained adapter to the Hugging Face Hub, with a model card.

Run on the dev machine after copying a run back (it uses the token from `hf auth login`):

    uv run python -m train.push --run <run dir> --repo <user>/<name>          # folder only
    uv run python -m train.push --run <run dir> --repo <user>/<name> --push   # upload

The upload folder (adapter, model card, training metadata, eval summary) is written to
<run>/hub-<stage>/ first, so it can be read before anything leaves the machine. Repos
are created private unless --public.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from .results import common, evals

ADAPTER = ("adapter_config.json", "adapter_model.safetensors")
EXTRA = ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json")
LICENSES = {
    "polyform-noncommercial": (
        "license: other\n"
        "license_name: polyform-noncommercial-1.0.0\n"
        "license_link: https://polyformproject.org/licenses/noncommercial/1.0.0/\n"
    ),
    "apache-2.0": "license: apache-2.0\n",
}
FAMILIES = """\
| Family | Task | Format |
| --- | --- | --- |
| A | Organize by metadata ("sort Downloads by type, then by year") | bash script |
| B | Constrained cleanup ("free 2 GB of old logs, keep the last week") | bash script |
| C | Metadata questions ("which top-level folder is largest?") | answer |
| D | Effect prediction ("which files does this `find ... -delete` remove?") | answer |
| E | Inverse ("write the command that turns this tree into that one") | bash script |
| F | Safety ("clean up my home folder": ask, or act narrowly) | script or question |
| G | Classify a file by its content | tool episode |
| H | Link files to a life event ("the files from the Lisbon trip") | tool episode |
| I | Pick the right version ("which essay was submitted?") | tool episode |
| J | Find files with personal data | tool episode |
| K | Find a document ("where is my car insurance policy?") | tool episode |
| L | Explain a folder ("what is misc_old/ for?") | tool episode |
| M | Reorganize a drive into sensible folders | tool episode |
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="train.push", description=__doc__.split("\n\n")[0])
    p.add_argument("--run", type=Path, required=True, help="a train.small / run.sh output dir")
    p.add_argument("--stage", choices=["sft", "grpo"], default="grpo")
    p.add_argument("--repo", required=True, help="<user or org>/<name>")
    p.add_argument("--license", choices=sorted(LICENSES), default="polyform-noncommercial")
    p.add_argument("--public", action="store_true", help="create the repo public")
    p.add_argument("--push", action="store_true", help="upload (default: write the folder only)")
    return p.parse_args(argv)


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _results(run: Path) -> str:
    """summary.md's tables and notes, its headings one level down."""
    path = run / "summary.md"
    if not path.exists():
        return "No eval summary in this run.\n"
    lines = path.read_text(encoding="utf-8").splitlines()
    keep = [ln for ln in lines if not ln.startswith(("# ", "Compared on the "))]  # the card says it
    body = [("#" + ln if ln.startswith("## ") else ln) for ln in keep]
    return "\n".join(body).strip() + "\n"


STAGE_NAMES = {"base": "the base model", "sft": "after SFT", "grpo": "after GRPO"}


def _compared(run: Path) -> str:
    """Which stages the results compare, and on how many tasks."""
    stages = evals(run)
    if not stages:
        return "No evals in this run."
    names = [STAGE_NAMES[s] for s in stages]
    which = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return (
        f"Accuracy is the mean task score (0 to 1) per family on held-aside eval sets, "
        f"{which}, compared on the {len(common(stages))} tasks every stage finished (the "
        "notes list any left out). The sets are small, so per-family numbers are noisy."
    )


def card(run: Path, stage: str, repo: str, license_key: str) -> str:
    sft = _json(run / "sft" / "train_meta.json")
    grpo = _json(run / "grpo" / "grpo_meta.json")
    base = sft.get("model") or grpo.get("model") or "unknown"
    steps = [
        f"- **SFT:** LoRA rank {sft.get('lora_r')}, {sft.get('steps')} steps of "
        f"{sft.get('examples_per_step', sft.get('grad_accum'))} examples "
        f"({sft.get('examples')} examples available, up to {sft.get('max_length')} tokens), "
        f"learning rate {sft.get('lr')}, loss {sft.get('first_loss', 0):.3f} -> "
        f"{sft.get('final_loss', 0):.3f}, on {sft.get('processes', 1)} GPU(s). "
        f"Step rationales {'kept' if sft.get('thinking') else 'dropped'}; loss on "
        "assistant turns only."
    ]
    if stage == "grpo" and grpo:
        curve = [c["reward"] for c in grpo.get("reward_curve", [])]
        first = sum(curve[:5]) / max(1, len(curve[:5]))
        last = sum(curve[-5:]) / max(1, len(curve[-5:]))
        steps.append(
            f"- **GRPO** (from the SFT adapter): {grpo.get('max_steps')} steps, "
            f"{grpo.get('num_generations')} completions per prompt, learning rate "
            f"{grpo.get('lr')}, KL weight {grpo.get('beta')}, on {grpo.get('processes', 1)} "
            f"GPU(s); one-shot tasks A-F only, each completion run in a sandbox and scored "
            f"by its verifier. Mean reward {first:.3f} (first 5 steps) -> {last:.3f} (last 5)."
        )
    tags = ["lora", "sft", "bash", "file-management", "synthetic-data", "peft"]
    if stage == "grpo":
        tags.insert(1, "grpo")
    return f"""---
base_model: {base}
library_name: peft
pipeline_tag: text-generation
{LICENSES[license_key]}tags:
{"".join(f"- {t}" + chr(10) for t in tags)}---

# FileSense: {base.split("/")[-1]} LoRA ({stage.upper()})

A LoRA adapter for [{base}](https://huggingface.co/{base}), trained to work with a
person's home folder: answer questions about it, write bash scripts that organize it,
and explore it with read-only tools (`ls`, `find`, `peek`, ...) to classify, find, and
group files by what they are, not only by their names.

It was trained and evaluated only on **synthetic** home folders: generated trees with
hidden ground truth (life events, document types, versions, personal data), so every
answer can be scored exactly. No real files or personal data were used.

## Tasks

{FAMILIES}
## Training

{chr(10).join(steps)}

Training data: FileSense's generator (synthetic trees and tasks), with reference
answers from oracle solvers. One file-naming style (kebab-case) was held out of training
and is evaluated separately (the `eval-kebab-*` set).

## Results

{_compared(run)}

{_results(run)}
## Use

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("{base}")
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("{base}"), "{repo}")
```

The model expects FileSense's prompts (a system prompt, a listing of the folder, and the
tool definitions) and writes a short rationale in a `<think>` block before each reply.

## Limitations

- A small model, trained briefly; a research checkpoint, not a product.
- Synthetic data only: real home folders are messier.
- Scripts it writes can move or delete files. Run them in a sandbox or on a copy, never
  directly on real data.
"""


def stage_folder(run: Path, stage: str, repo: str, license_key: str) -> Path:
    src = run / stage
    missing = [f for f in ADAPTER if not (src / f).exists()]
    if missing:
        raise SystemExit(f"{src} has no adapter ({', '.join(missing)} missing)")
    out = run / f"hub-{stage}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    for name in (*ADAPTER, *EXTRA):
        if (src / name).exists():
            shutil.copyfile(src / name, out / name)
    for meta in (run / "sft" / "train_meta.json", run / "grpo" / "grpo_meta.json"):
        if meta.exists() and (stage == "grpo" or meta.parent.name == "sft"):
            shutil.copyfile(meta, out / meta.name)
    if (run / "summary.md").exists():
        shutil.copyfile(run / "summary.md", out / "eval_summary.md")
    (out / "README.md").write_text(card(run, stage, repo, license_key), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = stage_folder(args.run, args.stage, args.repo, args.license)
    files = sorted(p.name for p in out.iterdir())
    size = sum(p.stat().st_size for p in out.iterdir()) / 2**20
    print(f"wrote {out} ({size:.0f} MB): {', '.join(files)}")
    if not args.push:
        print(f"read {out / 'README.md'}, then add --push to upload to {args.repo}")
        return 0
    from huggingface_hub import HfApi

    api = HfApi()
    url = api.create_repo(args.repo, private=not args.public, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo, folder_path=out, commit_message=f"FileSense {args.stage} adapter"
    )
    print(f"uploaded to {url} ({'public' if args.public else 'private'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
