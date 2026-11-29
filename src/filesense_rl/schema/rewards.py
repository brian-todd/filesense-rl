"""Reward weights (mirrors the `rewards:` section of the YAML config)."""

from __future__ import annotations

from pydantic import Field

from filesense_rl.schema.base import SpecModel


class RewardConfig(SpecModel):
    # Costs, subtracted from a task score.
    peek_cost: float = Field(default=0.02, ge=0)  # per peek
    step_cost: float = Field(default=0.005, ge=0)  # per tool call (not in one-shot mode)
    error_cost: float = Field(default=0.02, ge=0)  # per failed command
    # Hard fails: the reward is set to this and nothing else counts.
    protected_touch: float = Field(default=-1.0, le=0)
    data_loss: float = Field(default=-1.0, le=0)
    # Weights.
    churn_weight: float = Field(default=0.1, ge=0)  # side effects nobody asked for
    findability_weight: float = Field(default=0.3, ge=0, le=1)  # family M, vs pair F1
