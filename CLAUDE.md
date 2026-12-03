# FileSense — working rules

DESIGN.md records how the system works, why, what has been measured, and the roadmap.
Read it before starting new work, and keep it current: record each decision (with its date and
reason) and each measured result there. If the code and DESIGN.md disagree, stop and ask.

## Core rules

- **The TreeSpec is the source of truth.** Everything the model sees and everything a verifier
  checks derives from the spec. Writing a spec to disk is a pure function of the spec.
  Ground-truth labels are set by generator code when a file is created, never inferred afterwards.
- **Deterministic by seed.** Same config + seed → identical spec hash, tasks, and answer keys.
  No unseeded randomness, no wall-clock time, no dict/set-order dependence in outputs.
  LLM calls are cached on disk keyed by hash(prompt, model).
- **Schemas are contracts.** Models live in `src/filesense_rl/schema/`.
  Never change a schema silently: propose the change and get approval first.
- **Tests gate the work.** A feature is done only when its acceptance criteria pass as
  automated tests. Run `uv run ruff check`, `uv run ruff format --check`, `uv run ty check`,
  and `uv run pytest` before every commit. Before calling a milestone done, also run
  `uv run pytest -m slow` (long acceptance runs; local only, CI stays minimal).
- **Destructive mistakes cost more than unfinished work** — in rewards, and in how you work.

## Data and public-repo hygiene

- **Generated data lives outside the repo, in `/data/projects/filesense-rl`** (caches, datasets,
  materialized trees, LLM caches, checkpoints, `private/`). A repo-local `data/` is gitignored as a
  fallback and must never be committed.
- **No third-party content in git**: commit download scripts and `(source, key)` pointers only,
  never content bytes, OCR text, or captions. Every source gets an entry in `DATA_LICENSES.md`.
- Synthetic PII only (Faker with a fixed seed), never real records.
- Gated sources fail with a clear "accept the terms on the Hub" message; never work around a gate.
- Tests write trees and fixtures under pytest tmp paths, never into the repo.

## Working conventions

- Use `uv` for everything (`uv add`, `uv run`). Ask before adding a dependency
  not already in pyproject.toml.
- Small commits, one logical step each.
- No network access except installing packages.
