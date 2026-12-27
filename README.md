# FileSense

FileSense generates synthetic personal filesystems with hidden ground truth, then trains a small
language model to answer questions about them and reorganize them from metadata. One generator
produces both supervised (SFT) data and the RL environment. See [DESIGN.md](DESIGN.md) for the design.

**Status:** early development. This is a non-commercial research project. The first trained
adapter (Qwen3.5-0.8B, SFT + GRPO) is on the Hub:
[brian-todd/filesense-qwen3.5-0.8b-lora](https://huggingface.co/brian-todd/filesense-qwen3.5-0.8b-lora).

## How it works

```mermaid
flowchart TD
    seed["Seed + config"] --> gen["Tree generator<br/>persona → life events → labeled files → noise"]
    gen --> spec["TreeSpec<br/>every file + its hidden labels"]
    spec --> tasks["Task builder, families A–M<br/>instruction + answer key"]

    subgraph env["Environment"]
        sandbox["Docker sandbox<br/>tree on a tmpfs, real GNU tools, peek"]
        verify["Verifiers<br/>final tree and answer vs. the key"]
        sandbox --> verify
    end

    tasks --> oracle["Oracle and reference solvers"]
    oracle --> sandbox
    verify -->|"passing trajectories,<br/>after the leak check"| sft["SFT data"]
    sft --> sfttrain["SFT: LoRA on Qwen3.5-0.8B"]
    sfttrain --> grpo["GRPO on one-shot tasks"]
    tasks --> grpo
    grpo -->|"the model's scripts"| sandbox
    verify -->|"reward"| grpo
    grpo --> evalsets["Eval on held-out seeds<br/>and an unseen naming style"]
```

1. **Generate a tree.** A seed picks a persona (student, developer, or photographer) whose
   timeline of life events (trips, jobs, tax years, photo shoots, ...) creates files. Each file
   is labeled when it is made: which event it belongs to, what kind of document it is, how
   sensitive it is, and whether it is safe to delete. Noise then makes the tree realistic:
   meaningless names, "(1)" copies, reset dates. The result is a `TreeSpec`, the ground truth.
2. **Build tasks.** Thirteen families, each with an answer key computed from the spec. A–F are
   one-shot: the model sees a listing and replies with one bash script ("free 2 GB of old
   logs"). G–L ask about content ("which files are from my trip to Lima?"), and M asks for a
   sensible reorganization; both are tool episodes where the model explores with `ls`, `find`,
   `stat`, and `peek` (a file's text or thumbnail, on a budget).
3. **Run and verify.** Every attempt runs in a fresh, network-less container holding the tree.
   A verifier compares the final tree and answer with the key. Destructive mistakes (losing a
   file, touching `.ssh/`) score −1, worse than doing nothing; peeks and commands cost a little.
4. **SFT.** Scripted oracles solve every task. Trajectories are kept only if the verifier passes
   them and a leak check confirms they claim nothing the episode didn't show, so the model
   learns to reason from evidence rather than recite hidden labels.
5. **GRPO.** The fine-tuned model writes scripts for one-shot tasks; each runs in its own
   sandbox, and the verifier's score is the reward.
6. **Eval** on task sets with their own seeds, including a file-naming style never seen in
   training.

## Development

```sh
uv sync
uv run filesense --help
uv run ruff check && uv run ruff format --check && uv run ty check && uv run pytest
uv run pytest -m slow   # acceptance runs (thousands of sandbox episodes; not in CI)
```

Task sets: families A-F are one-shot bash tasks on metadata; G-L ask about content and M
reorganizes the tree, both as tool episodes with `peek` (they need life trees):

```sh
uv run filesense tasks gen --n 1000 --seed 0          # A-F -> /data/projects/filesense-rl/tasks/...
uv run filesense tasks gen --n 1000 --trees life-small  # A-M on life-simulator trees
uv run filesense tasks check <dir> --solver oracle    # rewards per family (A-F in the sandbox)
uv run filesense tasks check <dir> --solver heuristic # baselines: heuristic, flatten, noop, ...
```

SFT data: oracle trajectories in Hugging Face chat format (tool calls, rationales in the
`reasoning` field, thumbnails for image peeks), kept only if the verifiers pass them and the
leak check finds nothing:

```sh
uv run filesense sft build --seed 0   # ~10,900 tasks -> /data/projects/filesense-rl/sft/...
```

Training and eval need the optional `train` group (torch, transformers, peft,
bitsandbytes, TRL), a GPU, and Docker. Weights and checkpoints go to the data root:

```sh
uv sync --group train
uv run python -m train.sft --max-steps 200            # LoRA SFT on an sft build (--no-thinking drops rationales)
uv run python -m train.grpo --adapter <sft adapter>   # GRPO on one-shot tasks, sandbox reward
uv run filesense eval --tasks <task set> ... --adapter <adapter>   # accuracy per family, by peeks
uv run python -m train.small --eval-limit 13           # base eval, SFT, eval, GRPO, eval
uv run python -m train.push --run <run> --repo <user>/<name>   # Hub folder + model card; --push uploads
```

For a reference point, `eval.claude` runs a Claude model through the same eval (same
tasks, prompts, sandbox and verifier; the API's own tool use). It needs the optional `claude`
group and `ANTHROPIC_API_KEY`, and it is the only script that uses the network:

```sh
uv sync --inexact --group claude
uv run python -m eval.claude --tasks <task set> ... --limit 26   # claude-sonnet-5-6, effort medium
```

On several GPUs, start SFT or GRPO with `torchrun` (part of torch), one process per GPU;
`--out` is then required. A step covers `--grad-accum` x GPUs examples (SFT) or prompt
groups (GRPO), so lower `--grad-accum` to keep the same batch:

```sh
uv run torchrun --nproc-per-node 8 -m train.sft --grad-accum 1 --out /data/projects/filesense-rl/checkpoints/sft-8gpu
uv run torchrun --nproc-per-node 8 -m train.grpo --adapter <sft adapter> --out <dir>
```

`train.small --gpus N` runs every stage that way, eval included. For a rented
multi-GPU machine, `scripts/lambda/` has setup, smoke-test and run scripts and a
checklist (`scripts/lambda/CHECKLIST.md`).

File content for `peek` is synthetic by default. Real photos come from Open Images:

```sh
uv run filesense content fetch photos   # ~5 GB, one ~500 MB file at a time; keeps 46 MB in
                                        # /data/projects/filesense-rl/cache/content
```

Generated data (caches, materialized trees, downloaded content) lives outside the repository, in
`/data/projects/filesense-rl`. Nothing under `data/` is committed.

## Safety

The environment runs **model-written shell commands**. They run inside a Docker sandbox with no
network, a read-only root filesystem, no capabilities, and process/memory limits; only the
episode's tree (a tmpfs inside the container) is writable. There is no way to run without it.

The sandbox needs Docker and Linux ≥ 6.6. Build its image once with `uv run filesense sandbox
build` (it pulls a pinned Debian base); `uv run filesense sandbox gc` removes leftover containers.

## Data

This repository contains code and `(source, key)` pointers only, never third-party file contents.
Check each source's license before publishing any generated data.

## License

FileSense is non-commercial research software, licensed under the
[PolyForm Noncommercial License 1.0.0](LICENSE.md): use, change, and share it for research,
study, and other non-commercial purposes. Data sources keep their own terms; see
[DATA_LICENSES.md](DATA_LICENSES.md).
