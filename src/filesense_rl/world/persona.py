"""Personas from templates: who owns the tree, how tidy they are, how they name files."""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import UTC, datetime

from filesense_rl.schema import Persona
from filesense_rl.schema.config import WorldConfig
from filesense_rl.world.names import NameBank

# Same styles as the template generator; held-out styles can be added for eval splits.
NAMING_STYLES = ("snake", "spaces", "dated_prefix", "kebab")


@dataclass(frozen=True)
class Owner:
    """Generator-side facts about the owner that only surface through file names."""

    name: str
    home_city: str


def make_persona(
    seed: int, rng: random.Random, names: NameBank, cfg: WorldConfig
) -> tuple[Persona, Owner]:
    archetype = rng.choice(cfg.archetypes)
    # Tidiness is drawn from a Beta so both extremes occur but the middle is common.
    tidiness = round(rng.betavariate(2.0, 2.0), 3)
    persona = Persona(
        id=f"life-{seed}",
        archetype=archetype,
        source_ref=None,
        tidiness=tidiness,
        naming_style=rng.choice(NAMING_STYLES),
        os_flavor="linux",
    )
    return persona, Owner(name=names.person(), home_city=names.home_city())


def sample_now(rng: random.Random, cfg: WorldConfig) -> datetime:
    """The tree's present: a whole second within the last year of the timeline."""
    end = cfg.timeline_years[1]
    lo = datetime(end, 1, 1, tzinfo=UTC).timestamp()
    hi = datetime(end, 12, 31, 23, 59, 59, tzinfo=UTC).timestamp()
    return datetime.fromtimestamp(int(rng.uniform(lo, hi)), UTC)
