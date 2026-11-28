"""Property tests: random specs survive JSON and disk round trips unchanged."""

import pytest
from hypothesis import HealthCheck, given, settings

from filesense_rl.fs import materialize, snapshot, state_from_spec
from filesense_rl.schema import TreeSpec, canonical_json, spec_hash

from .strategies import tree_specs

fs_settings = settings(
    max_examples=200,
    deadline=None,  # filesystem latency varies
    suppress_health_check=[HealthCheck.too_slow],
)


@fs_settings
@given(spec=tree_specs())
def test_materialize_snapshot_round_trip(
    spec: TreeSpec, tmp_path_factory: pytest.TempPathFactory
) -> None:
    root = tmp_path_factory.mktemp("rt")
    assert snapshot(materialize(spec, root)) == state_from_spec(spec)


@settings(max_examples=200)
@given(spec=tree_specs())
def test_json_round_trip_preserves_spec_and_hash(spec: TreeSpec) -> None:
    again = TreeSpec.model_validate_json(spec.model_dump_json())
    assert again == spec
    assert spec_hash(again) == spec_hash(spec)
    assert TreeSpec.model_validate_json(canonical_json(spec)) == spec


@settings(max_examples=50)
@given(spec=tree_specs())
def test_strategy_specs_revalidate(spec: TreeSpec) -> None:
    # Everything the strategy builds must pass the schema validators from raw data too.
    assert TreeSpec.model_validate(spec.model_dump()) == spec
