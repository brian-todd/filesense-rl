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
```

Generated data (caches, materialized trees, downloaded content) lives outside the repository, in
`/data/projects/filesense-rl`. Nothing under `data/` is committed.

## Safety

The environment runs **model-written shell commands**. It is designed to run them inside a Docker
sandbox with no network, and will run them without the sandbox only behind an explicit flag.

## Data

This repository contains code and `(source, key)` pointers only, never third-party file contents.
Check each source's license before publishing any generated data.
