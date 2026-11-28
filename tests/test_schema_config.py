"""GenConfig: defaults mirror PLAN.md's YAML, and bad values are rejected."""

from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from filesense_rl.schema import GenConfig, NoiseConfig, TreeConfig, WorldConfig


def test_defaults_match_the_plan() -> None:
    cfg = GenConfig()
    assert cfg.world.archetypes == ["student", "developer", "photographer"]
    assert cfg.world.persona_source == "templates"
    assert cfg.world.timeline_years == (2021, 2026)
    assert cfg.tree.target_files == (200, 5000)
    assert cfg.tree.max_depth == 8
    assert cfg.tree.noise == NoiseConfig(
        duplicate_rate=0.05,
        hashed_name_rate=0.08,
        mtime_damage_rate=0.10,
        misleading_name_rate=0.03,
    )


def test_round_trips_through_json() -> None:
    cfg = GenConfig(tree=TreeConfig(target_files=(30, 150), max_depth=6))
    assert GenConfig.model_validate_json(cfg.model_dump_json()) == cfg


@pytest.mark.parametrize(
    ("model", "fields"),
    [
        (WorldConfig, {"archetypes": []}),
        (WorldConfig, {"archetypes": ["student", "student"]}),
        (WorldConfig, {"archetypes": ["pirate"]}),
        (WorldConfig, {"timeline_years": (2026, 2021)}),
        (WorldConfig, {"timeline_years": (1970, 2021)}),
        (WorldConfig, {"persona_source": "personahub"}),
        (TreeConfig, {"target_files": (0, 10)}),
        (TreeConfig, {"target_files": (50, 10)}),
        (TreeConfig, {"max_depth": 1}),
        (NoiseConfig, {"duplicate_rate": 1.5}),
        (NoiseConfig, {"hashed_name_rate": -0.1}),
        (GenConfig, {"llm": {}}),
    ],
)
def test_rejects_bad_values(model: type[BaseModel], fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(fields)
