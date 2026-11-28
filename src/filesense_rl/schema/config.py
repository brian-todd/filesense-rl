"""Generation config (mirrors the `world:` and `tree:` sections of the YAML config).

Left out until they are needed: `world.llm` (no teacher model yet), `persona_source:
personahub`, and `tree.metadata_level` (xattrs are not materialized yet).
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from filesense_rl.schema.base import SpecModel
from filesense_rl.schema.persona import Archetype


def _train_archetypes() -> list[Archetype]:
    return ["student", "developer", "photographer"]


class NoiseConfig(SpecModel):
    """Per-file rates, scaled up for messy personas and down for tidy ones."""

    duplicate_rate: float = Field(default=0.05, ge=0, le=1)  # "name (1).ext" copies
    hashed_name_rate: float = Field(default=0.08, ge=0, le=1)  # names that say nothing
    mtime_damage_rate: float = Field(default=0.10, ge=0, le=1)  # copies that reset mtimes
    misleading_name_rate: float = Field(default=0.03, ge=0, le=1)  # name suggests another type


class WorldConfig(SpecModel):
    archetypes: list[Archetype] = Field(default_factory=_train_archetypes)
    persona_source: Literal["templates"] = "templates"
    timeline_years: tuple[int, int] = (2021, 2026)  # inclusive; the tree's now is in the last

    @field_validator("archetypes")
    @classmethod
    def _archetypes(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("archetypes must not be empty")
        if len(set(v)) != len(v):
            raise ValueError(f"archetypes must be unique: {v}")
        return v

    @field_validator("timeline_years")
    @classmethod
    def _years(cls, v: tuple[int, int]) -> tuple[int, int]:
        start, end = v
        if not 1990 <= start <= end <= 2100:
            raise ValueError(f"timeline_years must satisfy 1990 <= start <= end <= 2100: {v}")
        return v


class TreeConfig(SpecModel):
    target_files: tuple[int, int] = (200, 5000)  # inclusive range; each tree lands inside it
    max_depth: int = Field(default=8, ge=2)  # path components of any file, name included
    noise: NoiseConfig = Field(default_factory=NoiseConfig)

    @model_validator(mode="after")
    def _files(self) -> Self:
        lo, hi = self.target_files
        if not 1 <= lo <= hi:
            raise ValueError(f"target_files must satisfy 1 <= lo <= hi: {self.target_files}")
        return self


class GenConfig(SpecModel):
    world: WorldConfig = Field(default_factory=WorldConfig)
    tree: TreeConfig = Field(default_factory=TreeConfig)
