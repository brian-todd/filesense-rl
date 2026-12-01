# FileSense

FileSense generates synthetic personal filesystems with hidden ground truth, then trains a small
language model to answer questions about them and reorganize them from metadata. One generator
produces both supervised (SFT) data and the RL environment. See [PLAN.md](PLAN.md) for the design.

**Status:** early development. This is a non-commercial research project.

## Development

```sh
uv sync
uv run filesense --help
uv run ruff check && uv run ruff format --check && uv run ty check && uv run pytest
uv run pytest -m slow   # acceptance runs (thousands of sandbox episodes; not in CI)
```

Life-simulator trees (persona -> timeline -> labeled files -> noise):

```sh
uv run filesense gen --n 100 --size full --report     # shape metrics; add --out DIR to save
```

Task sets: families A-F are one-shot bash tasks on metadata; G-L ask about content and M
reorganizes the tree, both as tool episodes with `peek` (they need life trees):

```sh
uv run filesense tasks gen --n 1000 --seed 0          # A-F -> /data/projects/filesense-rl/tasks/...
uv run filesense tasks gen --n 1000 --trees life-small  # A-M on life-simulator trees
uv run filesense tasks check <dir> --solver oracle    # rewards per family (A-F in the sandbox)
uv run filesense tasks check <dir> --solver heuristic # G-L metadata baseline, no peeks
uv run filesense tasks check <dir> --solver flatten   # M floors: flatten, random, rename-all, ...
```

SFT data: oracle trajectories in Hugging Face chat format (tool calls, rationales in the
`reasoning` field, thumbnails for image peeks), kept only if the verifiers pass them and the
leak check finds nothing:

```sh
uv run filesense sft build --seed 0   # ~10,900 tasks -> /data/projects/filesense-rl/sft/...
```

Training and eval (Phase 9) need the optional `train` group (torch, transformers, peft,
bitsandbytes, TRL), a GPU, and Docker. Weights and checkpoints go to the data root:

```sh
uv sync --group train
uv run python -m train.sft --max-steps 200            # LoRA SFT on an sft build (--no-thinking drops rationales)
uv run python -m train.grpo --adapter <sft adapter>   # GRPO on one-shot tasks, sandbox reward
uv run filesense eval --tasks <task set> ... --adapter <adapter>   # accuracy per family, by peeks
uv run python -m train.small --eval-limit 13           # the whole small config on a 0.5B model
uv run python -m train.push --run <run> --repo <user>/<name>   # Hub folder + model card; --push uploads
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
episode's tree (a tmpfs inside the container) is writable. Running without the sandbox is not
supported yet and will only ever be available behind an explicit flag.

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
