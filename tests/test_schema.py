import pytest
from pydantic import ValidationError

from filesense_rl.schema import DocType, TreeSpec

from .factories import T0, file, tree


def test_doctype_taxonomy_size() -> None:
    # 16 RVL-CDIP classes + 18 FileSense additions.
    assert len(DocType) == 34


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
