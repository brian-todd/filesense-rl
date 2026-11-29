from typing import Any

import pytest
from pydantic import ValidationError

from filesense_rl.schema import ContentPointer, DocType, EnvConfig, StepResult, TreeSpec

from .factories import T0, file, tree


def test_doctype_taxonomy_is_frozen() -> None:
    # Frozen at the end of Phase 4: 16 RVL-CDIP classes + 22 FileSense additions.
    assert [d.value for d in DocType] == [
        "letter", "form", "email", "handwritten", "advertisement", "scientific_report",
        "scientific_publication", "specification", "file_folder", "news_article", "budget",
        "invoice", "presentation", "questionnaire", "resume", "memo",
        "receipt", "tax_form", "lease", "id_scan", "bank_statement",
        "credit_card_statement", "pay_stub", "boarding_pass", "photo", "screenshot", "video",
        "audio_track", "source_code", "config", "installer", "archive", "log", "dataset",
        "notes", "essay", "contract", "medical_record",
    ]  # fmt: skip


def test_treespec_json_round_trip() -> None:
    spec = tree([file("notes.txt", 10)], dirs=[])
    assert TreeSpec.model_validate_json(spec.model_dump_json()) == spec


def test_unknown_fields_rejected() -> None:
    data = tree([file("a")]).model_dump(mode="json")
    data["files"][0]["sizee"] = 5  # typo
    with pytest.raises(ValidationError, match="sizee"):
        TreeSpec.model_validate(data)
    data = tree([], now=T0).model_dump(mode="json")
    data["persona"]["tidyness"] = 0.3
    with pytest.raises(ValidationError, match="tidyness"):
        TreeSpec.model_validate(data)


def test_env_config_defaults_match_plan() -> None:
    cfg = EnvConfig()
    assert (cfg.max_steps, cfg.command_timeout_s, cfg.read_mode, cfg.read_budget) == (
        40,
        10.0,
        "sample",
        8,
    )
    with pytest.raises(ValidationError):
        EnvConfig(max_steps=0)
    with pytest.raises(ValidationError):
        EnvConfig.model_validate({"max_stepz": 3})


def _step(exit_code: int | None, **kw: Any) -> StepResult:
    return StepResult(index=0, tool="ls", argv=[], stdout="", stderr="", exit_code=exit_code, **kw)


def test_step_result_ok() -> None:
    assert _step(0).ok
    assert not _step(1).ok
    assert not _step(None, refused="step limit").ok
    assert not _step(None, timed_out=True).ok


def test_content_pointer_facts_default_and_round_trip() -> None:
    assert ContentPointer(source="synthetic", key="00001").facts == {}
    p = ContentPointer(source="synthetic", key="00001", render="both", facts={"owner": "A B"})
    assert ContentPointer.model_validate_json(p.model_dump_json()) == p


def test_step_result_image_defaults_to_none() -> None:
    assert _step(0).image is None
    assert _step(0, image="ab" * 32).image == "ab" * 32
