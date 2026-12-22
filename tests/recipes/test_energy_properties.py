from __future__ import annotations

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from onepiece.nodes import GraphEdge, GraphNode, NodeGraph, builtin_node_registry, execute_graph


@pytest.mark.scientific
@given(
    energy=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    count=st.integers(min_value=1, max_value=100),
    reference=st.floats(min_value=-100, max_value=100, allow_nan=False, allow_infinity=False),
)
def test_formation_energy_matches_definition_for_arbitrary_valid_values(
    energy: float,
    count: int,
    reference: float,
) -> None:
    frame = pd.DataFrame({"Name": ["row"], "unusual_E": [energy], "unusual_n": [count]})
    graph = NodeGraph(
        nodes=(
            GraphNode("source", "source.dataframe", {"dataset_id": "property-test"}),
            GraphNode(
                "formation",
                "energy.formation",
                {
                    "energy_column": "unusual_E",
                    "count_columns": {"X": "unusual_n"},
                    "reference_energies": {"X": reference},
                    "normalization": "total",
                    "output_column": "result",
                },
            ),
        ),
        edges=(GraphEdge("source", "table", "formation", "table"),),
    )

    result = execute_graph(
        graph,
        builtin_node_registry(),
        source_frames={"source": frame},
    ).output("formation", "table")

    assert result.loc[0, "result"] == pytest.approx(energy - count * reference)
