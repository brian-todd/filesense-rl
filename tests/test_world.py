"""Personas, timelines, and the NameBank: deterministic, valid, and archetype-shaped."""

import collections
import random
import unicodedata
from datetime import date

import pytest

from filesense_rl.schema import Event, Persona
from filesense_rl.schema.config import WorldConfig
from filesense_rl.world.names import NameBank, clean
from filesense_rl.world.persona import Owner, make_persona, sample_now
from filesense_rl.world.timeline import make_timeline

CFG = WorldConfig()
FIRST = date(CFG.timeline_years[0], 1, 1)


def world(seed: int, archetype: str | None = None) -> tuple[Persona, Owner, list[Event]]:
    cfg = WorldConfig.model_validate({"archetypes": [archetype]}) if archetype else CFG
    rng = random.Random(f"life:{seed}")
    names = NameBank(str(seed))
    persona, owner = make_persona(seed, rng, names, cfg)
    now = sample_now(rng, cfg)
    return persona, owner, make_timeline(rng, names, persona, owner, FIRST, now)


def test_same_seed_same_world() -> None:
    assert world(7) == world(7)
    assert world(7) != world(8)


@pytest.mark.parametrize("archetype", ["student", "developer", "photographer"])
def test_timelines_fit_the_archetype(archetype: str) -> None:
    counts: collections.Counter[str] = collections.Counter()
    for seed in range(20):
        persona, _, events = world(seed, archetype)
        assert persona.archetype == archetype
        assert [e.id for e in events] == [f"ev{i:03d}" for i in range(len(events))]
        assert events == sorted(events, key=lambda e: e.start)
        for e in events:
            assert FIRST <= e.start <= e.end
        assert any(e.type == "trip" for e in events)
        counts.update(e.type for e in events)
    signature = {
        "student": "school_term",
        "developer": "project",
        "photographer": "freelance_client",
    }[archetype]
    assert counts[signature] >= 20


def test_events_end_by_now() -> None:
    for seed in range(30):
        rng = random.Random(f"life:{seed}")
        names = NameBank(str(seed))
        persona, owner = make_persona(seed, rng, names, CFG)
        now = sample_now(rng, CFG)
        assert now.year == CFG.timeline_years[1]
        for e in make_timeline(rng, names, persona, owner, FIRST, now):
            assert e.end <= now.date()


def test_unsupported_archetype_is_an_error() -> None:
    cfg = WorldConfig(archetypes=["parent"])
    rng = random.Random(0)
    names = NameBank("0")
    persona, owner = make_persona(0, rng, names, cfg)
    with pytest.raises(ValueError, match="no timeline template"):
        make_timeline(rng, names, persona, owner, FIRST, sample_now(rng, cfg))


def test_names_are_safe_path_components() -> None:
    bank = NameBank("x")
    made = [bank.person(), bank.company(), bank.school(), bank.clinic(), bank.artist()]
    made += [bank.home_city(), bank.job_title(), bank.project(), bank.title()]
    for _ in range(200):
        made += [bank.company(), bank.artist(), bank.bank(), bank.card(), bank.carrier()]
        made += [bank.utility(bank.home_city())]
    for name in made:
        assert name == clean(name)
        assert "/" not in name
        assert unicodedata.is_normalized("NFC", name)


@pytest.mark.parametrize(
    ("raw", "cleaned"),
    [
        ("a/b", "a-b"),
        ("  x  y ", "x y"),
        ("tab\there", "tab here"),
        ("...", "untitled"),
        ("é", "é"),
        ("bell\x07", "bell"),
    ],
)
def test_clean(raw: str, cleaned: str) -> None:
    assert clean(raw) == cleaned
