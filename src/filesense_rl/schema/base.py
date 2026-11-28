"""Shared base for all schema models."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class SpecModel(BaseModel):
    """Rejects unknown fields, so a typo in a hand-written spec is an error, not silently lost."""

    model_config = ConfigDict(extra="forbid")
