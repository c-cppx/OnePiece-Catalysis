from __future__ import annotations

import pytest

from onepiece.nodes import recipe_catalog


@pytest.mark.scientific
def test_recipe_catalog_has_unique_kinds_and_complete_required_fields() -> None:
    entries = recipe_catalog()
    assert len({entry.kind for entry in entries}) == len(entries)
    for entry in entries:
        assert entry.kind
        assert entry.label
        assert entry.inputs
        assert entry.outputs
        for contract in entry.inputs:
            names = [field.name for field in contract.fields]
            assert len(names) == len(set(names))
            for field in contract.fields:
                assert field.value_type
                assert field.grain
                assert field.allowed_sources
