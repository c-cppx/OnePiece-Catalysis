from __future__ import annotations

import pandas as pd
import pytest
from onepiece_studio.workbench_v3.phase_migration import migrate_phase_views_to_prepared_data

from onepiece.phase_view_data import (
    prepare_fixed_temperature_phase_intervals,
    prepare_temperature_phase_regions,
    select_valid_phase_candidates,
)
from onepiece.workbench_v2 import (
    DataFrameGraph,
    DataFrameNode,
    PreparedViewRenderService,
    ViewSpec,
    WorkspaceSession,
    onepiece_operation_registry,
)


def _phase_candidates() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Name": ["clean-like", "oxide"],
            "alloy_percent": [0.0, 25.0],
            "phase_expression": [
                "0.2*log(p_H2_over_p_H2O)",
                "-0.3 - 0.2*log(p_H2_over_p_H2O)",
            ],
        },
        index=["row-clean", "row-oxide"],
    )


def test_temperature_phase_preparation_materializes_long_form_regions() -> None:
    regions = prepare_temperature_phase_regions(
        _phase_candidates(),
        ratio_log10_bounds=(-2, 2),
        ratio_points=9,
        temperature_bounds_k=(400, 500),
        temperature_points=3,
    )

    assert len(regions) == 27
    assert {
        "temperature_K",
        "p_H2_over_p_H2O",
        "p_H2O_over_p_H2",
        "stable_phase",
        "stable_row_index",
    } <= set(regions)
    assert regions["phase_source_count"].eq(2).all()


def test_temperature_phase_preparation_rejects_hidden_invalid_rows() -> None:
    candidates = _phase_candidates()
    candidates.loc["row-oxide", "phase_expression"] = None

    with pytest.raises(ValueError, match="explicit upstream operation"):
        prepare_temperature_phase_regions(candidates)


def test_phase_candidate_selection_materializes_exclusion_accounting() -> None:
    candidates = _phase_candidates()
    candidates.loc["row-oxide", "phase_expression"] = None

    selected = select_valid_phase_candidates(candidates)

    assert list(selected.index) == ["row-clean"]
    assert selected.attrs["onepiece_excluded_row_count"] == 1
    assert "missing 'phase_expression'" in selected.attrs["onepiece_filter_reason"]


def test_fixed_temperature_preparation_materializes_intervals() -> None:
    intervals = prepare_fixed_temperature_phase_intervals(
        _phase_candidates(),
        displayed_ratio_bounds=(1e-2, 1e2),
        panel="Surface 111",
    )

    assert not intervals.empty
    assert intervals["panel"].eq("Surface 111").all()
    assert {"ratio_start", "ratio_end", "phase_label", "color_value"} <= set(intervals)


def test_empty_phase_candidates_materialize_schema_valid_missing_asset() -> None:
    empty = _phase_candidates().iloc[0:0]

    regions = prepare_temperature_phase_regions(empty)
    intervals = prepare_fixed_temperature_phase_intervals(empty)

    assert regions.empty and intervals.empty
    assert {"stable_phase", "phase_preparation_status"} <= set(regions)
    assert {"phase_label", "phase_preparation_status"} <= set(intervals)


def test_v3_migration_inserts_registered_phase_preparation_edges() -> None:
    graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)},
        views={
            "phase": ViewSpec(
                "phase",
                ("source",),
                "phase_temperature",
                parameters={"config": {"expression": "phase_expression"}},
            )
        },
    )

    migrated = migrate_phase_views_to_prepared_data(graph)

    assert len(migrated.edges) == 2
    filter_edge = next(
        edge
        for edge in migrated.edges.values()
        if edge.operation_id == "phase_view.select_valid_candidates"
    )
    preparation_edge = next(
        edge
        for edge in migrated.edges.values()
        if edge.operation_id == "phase_view.prepare_temperature_regions"
    )
    assert preparation_edge.source_nodes == (filter_edge.target_node,)
    assert migrated.views["phase"].source_nodes == (preparation_edge.target_node,)
    assert migrated.views["phase"].parameters["config"]["prepared_phase_data"] is True
    migrated.validate(onepiece_operation_registry())


def test_prepared_renderer_plots_materialized_phase_regions() -> None:
    regions = prepare_temperature_phase_regions(
        _phase_candidates(),
        ratio_log10_bounds=(-2, 2),
        ratio_points=9,
        temperature_bounds_k=(400, 500),
        temperature_points=3,
    )
    graph = DataFrameGraph(
        nodes={"regions": DataFrameNode("regions", "Regions", is_root=True)},
        views={
            "phase": ViewSpec(
                "phase",
                ("regions",),
                "phase_temperature",
                parameters={"config": {"prepared_phase_data": True}},
            )
        },
    )
    session = WorkspaceSession(onepiece_operation_registry())
    session.set_root("regions", regions)

    figure = PreparedViewRenderService(session).render(graph, "phase")

    assert len(figure.axes) == 1
    assert figure.axes[0].get_yscale() == "log"
    session.close()
