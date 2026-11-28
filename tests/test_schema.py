from filesense_rl.schema import DocType, TreeSpec

from .factories import file, tree


def test_doctype_taxonomy_size() -> None:
    # 16 RVL-CDIP classes + 18 FileSense additions.
    assert len(DocType) == 34


def test_treespec_json_round_trip() -> None:
    spec = tree([file("notes.txt", 10)], dirs=[])
    assert TreeSpec.model_validate_json(spec.model_dump_json()) == spec
