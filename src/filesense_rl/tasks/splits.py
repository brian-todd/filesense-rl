"""Train / held-out splits (PLAN.md, Open decisions).

The held-out split is a naming style no training data uses: trees whose persona names
files in kebab-case. Eval reports in-distribution and held-out scores apart, to see
whether a model reads names or memorizes a format. Held-out archetypes wait for their
timeline templates (Deferred items). Eval sets also use seeds of their own: task i of a
seed is the same task in `tasks gen` and `sft build`.
"""

from __future__ import annotations

from filesense_rl.world.persona import NAMING_STYLES

HELD_OUT_NAMING: tuple[str, ...] = ("kebab",)
SPLITS: dict[str, tuple[str, ...]] = {
    "train": tuple(s for s in NAMING_STYLES if s not in HELD_OUT_NAMING),
    "held-out": HELD_OUT_NAMING,
    "all": NAMING_STYLES,
}
