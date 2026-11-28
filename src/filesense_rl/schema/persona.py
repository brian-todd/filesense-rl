"""Persona: who owns the synthetic filesystem."""

from __future__ import annotations

from typing import Literal

from filesense_rl.schema.base import SpecModel

Archetype = Literal[
    "student", "developer", "photographer", "small_business", "parent", "researcher"
]


class Persona(SpecModel):
    id: str
    archetype: Archetype
    source_ref: str | None  # PersonaHub row id it was seeded from
    tidiness: float  # 0 = chaos, 1 = meticulous; drives noise rates
    naming_style: str  # e.g. "snake", "spaces", "dated_prefix", "camera_default"
    os_flavor: Literal["macos", "linux"]
