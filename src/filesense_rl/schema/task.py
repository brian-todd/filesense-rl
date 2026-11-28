"""Tasks posed to the model and the answer keys verifiers score against."""

from __future__ import annotations

from typing import Literal

from filesense_rl.schema.base import SpecModel


class Task(SpecModel):
    id: str
    family: str  # see PLAN.md "Task families"
    instruction: str
    observation: Literal["listing", "tools"]
    read_mode: Literal["none", "sample", "full"]
    read_budget: int
    tree_ref: str  # path or hash of the TreeSpec
    difficulty: dict[str, float]


class AnswerKey(SpecModel):
    kind: Literal["state", "exact", "set", "probabilities", "grouping"]
    payload: dict
    protected_paths: list[str]
    allowed_roots: list[str]
