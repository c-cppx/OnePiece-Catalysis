from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sympy as sp

from onepiece.phase_diagrams import (
    PhaseCandidateValidationRules,
    annotate_phase_diagram_sections,
    build_corrected_phase_expressions,
    build_fixed_temperature_phase_intervals,
    build_grouped_surface_phase_diagrams,
    build_h2_h2o_temperature_phase_diagram,
    build_ordered_phase_boundaries,
    build_phase_field_grid,
    build_surface_phase_diagram,
    chapter3_surface_phase_candidate_audit,
    clean_phase_candidates,
    co2_conversion_percent_from_h2o_h2_ratio,
    default_phase_variables,
    estimate_pairwise_log_linear_crossings,
    estimate_phase_scan_slopes,
    filter_chapter3_surface_phase_candidates,
    filter_comparable_surface_alloy_rows,
    h2o_h2_ratio_from_co2_conversion_percent,
    is_miller_index,
    log_axis_limits_from_transition_values,
    materialize_surface_alloy_coverage_columns,
    normalize_miller_index,
    normalize_phase_expressions_by_count,
    path_discriminator_labels,
    phase_diagram_section,
    plot_fixed_temperature_phase_diagram,
    plot_h2_h2o_temperature_phase_diagram,
    plot_ordered_phase_boundaries,
    prepare_multiphase_context_table,
    prepare_phase_candidate_plot_table,
    prepare_phase_field_plot_table,
    prepare_phase_transition_plot_table,
    prepare_plot_dataframe_for_latex,
    prepare_surface_h2_h2o_phase_candidates,
    shared_phase_boundary_log10_bounds,
    solve_phase_boundaries,
    stable_log_linear_envelope_intervals,
    stable_log_linear_envelope_transitions,
    stable_phase_scan,
    surface_alloy_comparability_rules_for_preset,
    surface_oxide_reference_candidates_from_frame,
    validate_comparable_surface_alloy_rows,
    validate_phase_candidates,
    write_latex_dataframe_table,
    write_multiphase_context_latex_table,
)


def test_h2o_h2_ratio_from_co2_conversion_percent_uses_methanol_stoichiometry() -> None:
    ratios = h2o_h2_ratio_from_co2_conversion_percent([1.0, 10.0, 90.0])

    np.testing.assert_allclose(
        ratios,
        np.array(
            [
                0.01 / (3.0 * 0.99),
                0.10 / (3.0 * 0.90),
                0.90 / (3.0 * 0.10),
            ]
        ),
    )
    assert np.isnan(h2o_h2_ratio_from_co2_conversion_percent(100.0))


def test_co2_conversion_percent_round_trips_h2o_h2_ratio() -> None:
    expected = np.array([1.0, 10.0, 90.0])
    ratios = h2o_h2_ratio_from_co2_conversion_percent(expected)

    np.testing.assert_allclose(co2_conversion_percent_from_h2o_h2_ratio(ratios), expected)


def test_fixed_temperature_phase_diagram_uses_shared_composition_colors() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["low alloy", "high alloy"],
            "alloy_percent": [25.0, 75.0],
            "phase_expression": [
                "0.1 - 0.02*log(p_H2_over_p_H2O)",
                "0.3 - 0.06*log(p_H2_over_p_H2O)",
            ],
        }
    )
    result = build_fixed_temperature_phase_intervals(
        frame,
        temperature_k=500.0,
        displayed_ratio_bounds=(1e-8, 1.0),
        ratio_points=401,
    )

    assert result.temperature_k == 500.0
    assert set(result.intervals["phase_label"]) == {"clean reference", "high alloy"}
    figure, axes = plot_fixed_temperature_phase_diagram(
        {"111": result},
        colors=("#0000ff", "#ffffff", "#ff0000"),
        co2_conversion_percentages=(1.0, 10.0),
        plot_label_fontsize=13,
        legend_fontsize=12,
        tick_fontsize=11,
        axis_label_fontsize=14,
        x_axis_label="pressure ratio",
        colorbar_label="alloy %",
    )
    assert len(axes) == 1
    assert tuple(round(value, 1) for value in figure.get_size_inches()) == (11.0, 4.8)
    assert axes[-1].get_xlabel() == "pressure ratio"
    assert figure.axes[-1].get_ylabel() == "alloy %"
    assert axes[0].get_xscale() == "log"
    assert axes[0].get_xlim()[0] > axes[0].get_xlim()[1]
    assert axes[0].get_xlabel() == "pressure ratio"
    phase_texts = [
        text for text in axes[0].texts if text.get_text() in {"clean reference", "high alloy"}
    ]
    assert phase_texts
    assert all(text.get_rotation() == 90.0 for text in phase_texts)
    guide_texts = [text for text in axes[0].texts if text.get_text().endswith("% CO2")]
    assert len(guide_texts) == 2
    assert all(text.get_position()[1] > 1.0 for text in guide_texts)
    assert axes[0].xaxis.label.get_fontsize() == 14
    assert all(label.get_fontsize() == 11 for label in axes[0].get_xticklabels())
    assert all(text.get_fontsize() == 13 for text in axes[0].texts)
    colorbar_axis = next(axis for axis in figure.axes if axis not in axes)
    assert colorbar_axis.yaxis.label.get_fontsize() == 12
    figure.clear()

    forward_figure, forward_axes = plot_fixed_temperature_phase_diagram(
        {"111": result},
        invert_x_axis=False,
    )
    assert forward_axes[0].get_xlim()[0] < forward_axes[0].get_xlim()[1]
    forward_figure.clear()


def test_phase_diagram_section_classifies_miller_indices_as_surface_family() -> None:
    assert normalize_miller_index("111") == "111"
    assert normalize_miller_index(211) == "211"
    assert normalize_miller_index((1, 1, 0)) == "110"
    assert normalize_miller_index("facet (1, 0, 0)") == "100"
    assert is_miller_index("surface 111")

    surface = phase_diagram_section("111")
    assert surface.is_surface
    assert surface.family == "surface"
    assert surface.miller_index == "111"
    assert surface.label == "surface 111"

    bulk = phase_diagram_section("Bulk")
    assert bulk.is_bulk
    assert bulk.family == "bulk"
    assert bulk.miller_index == ""


def test_annotate_phase_diagram_sections_adds_surface_family_metadata() -> None:
    frame = pd.DataFrame({"panel": ["Bulk", "111", "facet (1, 0, 0)"]})

    annotated = annotate_phase_diagram_sections(frame, source_column="panel")

    assert annotated["phase_diagram_family"].tolist() == ["bulk", "surface", "surface"]
    assert annotated["miller_index"].tolist() == ["", "111", "100"]
    assert annotated["phase_diagram_label"].tolist() == ["Bulk", "surface 111", "surface 100"]


def test_write_latex_dataframe_table_constrains_width(tmp_path: Path) -> None:
    output_path = write_latex_dataframe_table(
        pd.DataFrame({"long label": ["Cu-bulk + ZnO-bulk"], "value": [1e-8]}),
        tmp_path / "table.tex",
    )

    latex = output_path.read_text(encoding="utf-8")
    assert r"\noindent\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}" in latex
    assert "Cu-bulk + ZnO-bulk" in latex
    assert "1.000e-08" in latex


def test_prepare_plot_dataframe_for_latex_selects_and_renames_columns() -> None:
    frame = pd.DataFrame(
        {
            "very_long_internal_phase_name": ["Cu9Ga"],
            "formation_energy_eV": [-0.421],
            "unused_internal_audit_column": ["keep out"],
        }
    )

    table = prepare_plot_dataframe_for_latex(
        frame,
        columns=("very_long_internal_phase_name", "formation_energy_eV"),
        column_labels={"very_long_internal_phase_name": "Phase"},
    )

    assert table.columns.tolist() == ["Phase", "Gform (eV)", "Structure"]
    assert table.iloc[0].tolist() == ["Cu9Ga", -0.421, ""]


def test_prepare_phase_candidate_plot_table_keeps_important_plot_columns() -> None:
    frame = pd.DataFrame(
        {
            "panel": ["111"],
            "Name": ["Cu-111-Ga-4"],
            "Formula": ["Cu60Ga4"],
            "Monolayer_alloy": [0.25],
            "energy_reference": ["Cu(111)+Ga2O3"],
            "gform_500K_eV": [-0.5],
            "Path": ["/calculation/tree/not-needed-in-report"],
        }
    )

    table = prepare_phase_candidate_plot_table(frame)

    assert table.columns.tolist() == [
        "Panel",
        "Phase",
        "Formula",
        "Coverage (ML)",
        "Reference",
        "Gform 500 K (eV)",
        "Structure",
    ]
    assert "Path" not in table.columns


def test_prepare_phase_transition_plot_table_uses_compact_crossing_headers() -> None:
    crossings = pd.DataFrame(
        {
            "panel": ["111"],
            "left_name": ["Cu"],
            "right_name": ["25 %"],
            "left_label": [0.0],
            "right_label": [0.25],
            "crossing_value": [12.0],
            "crossing_energy": [-0.1],
            "axis_ratio_low": [1e-3],
        }
    )

    table = prepare_phase_transition_plot_table(crossings)

    assert table.columns.tolist() == [
        "Panel",
        "Phase 1",
        "Phase 2",
        "Value 1",
        "Value 2",
        "p(H2O)/p(H2)",
        "Gcross (eV)",
        "Structure",
    ]
    assert "axis_ratio_low" not in table.columns


def test_prepare_phase_field_plot_table_reserves_structure_column() -> None:
    summary = pd.DataFrame(
        {
            "phase_diagram_label": ["surface 211"],
            "miller_index": ["211"],
            "Name": ["Cu-Ga-step"],
            "stable_fraction": [0.4],
            "internal_index": [7],
        }
    )

    table = prepare_phase_field_plot_table(summary)

    assert table.columns.tolist() == ["Panel", "Facet", "Phase", "Stable fraction", "Structure"]


def test_prepare_multiphase_context_table_compacts_plotted_calculations() -> None:
    intervals = pd.DataFrame(
        {
            "system": ["CuZn", "CuZn", "CuZn"],
            "phase_set": ["Bulk", "Bulk", "111"],
            "phase_plot_label": ["Cu+ZnO", "Cu+ZnO", "1 ML Zn"],
            "phase_name": ["Cu+ZnO", "Cu+ZnO", "Cu-slabs-111-Zn-surface-2x2x6-4"],
            "phase_path": [
                "Cu bulk + ZnO bulk",
                "Cu bulk + ZnO bulk",
                "/calc/Cu/slabs/111/Zn-surface/2x2x6/4",
            ],
            "n_M": [32, 32, 20],
            "n_MO": [0, 0, 4],
            "n_O": [1, 1, 0],
            "gform_plot_temperature_eV": [0.0, 0.0, 0.052],
            "stability_expression_unit": ["eV/atom", "eV/atom", "eV/A^2"],
            "ratio_start": [1e2, 1e0, 1e-4],
            "ratio_end": [1e0, 1e-2, 1e-6],
            "energy_reference": ["Cu+ZnO", "Cu+ZnO", "Cu(111)+ZnO"],
        }
    )

    table = prepare_multiphase_context_table(intervals)

    assert table.columns.tolist() == [
        "Panel",
        "Phase",
        "Calculation",
        "M",
        "MO",
        "O",
        "Gform (eV)",
        "Unit",
        "CO2 conv. (%)",
        "Reference",
    ]
    assert table["Calculation"].tolist() == ["Cu+ZnO", "Cu-slabs-111-Zn-surface-2x2x6-4"]
    assert table.loc[0, "CO2 conv. (%)"] == "75--99.7; 2.91--75"
    assert table.loc[1, "Reference"] == "Cu(111)+ZnO"


def test_prepare_multiphase_context_table_prefers_existing_conversion_range() -> None:
    intervals = pd.DataFrame(
        {
            "phase_set": ["111"],
            "phase_plot_label": ["25 %"],
            "phase_name": ["Cu-111-Zn"],
            "co2_conversion_percent_range": ["1--10"],
            "ratio_start": [1e-6],
            "ratio_end": [1e6],
        }
    )

    table = prepare_multiphase_context_table(intervals)

    assert table.loc[0, "CO2 conv. (%)"] == "1--10"


def test_prepare_multiphase_context_table_derives_conversion_from_log_inverse_ratio() -> None:
    intervals = pd.DataFrame(
        {
            "phase_set": ["111"],
            "phase_plot_label": ["25 %"],
            "phase_name": ["Cu-111-Zn"],
            "ln_h2_h2o_start": [math.log(27.0)],
            "ln_h2_h2o_end": [math.log(297.0)],
        }
    )

    table = prepare_multiphase_context_table(intervals)

    assert table.loc[0, "CO2 conv. (%)"] == "1--10"


def test_write_multiphase_context_latex_table_writes_fragment(tmp_path: Path) -> None:
    intervals = pd.DataFrame(
        {
            "phase_set": ["111"],
            "phase_plot_label": ["25 %"],
            "phase_name": ["Cu-slabs-111-Zn-surface-4x4x4-2"],
            "gform_plot_temperature_eV": [0.1234],
            "ratio_start": [10.0],
            "ratio_end": [1.0],
        }
    )

    output_path = write_multiphase_context_latex_table(intervals, tmp_path / "context_table.tex")

    latex = output_path.read_text(encoding="utf-8")
    assert r"\resizebox" in latex
    assert "Cu-slabs-111-Zn-surface-4x4x4-2" in latex
    assert "0.123" in latex


def test_path_discriminator_labels_use_first_differing_calculation_level() -> None:
    frame = pd.DataFrame(
        {
            "phase_family_short": ["bulk alloy", "bulk alloy", "bulk alloy"],
            "Name": ["Cu-bulk-Cu9Ga", "Cu-bulk-Cu6Ga", "Cu-bulk-Cu30Ga2_b"],
            "Path": [
                "/Users/dk2994/Desktop/Uni/Calculations/Cu/bulk/Cu9Ga",
                "/Users/dk2994/Desktop/Uni/Calculations/Cu/bulk/Cu6Ga",
                "/Users/dk2994/Desktop/Uni/Calculations/Cu/bulk/Cu30Ga2_b",
            ],
        }
    )

    labels = path_discriminator_labels(frame, group_columns=("phase_family_short",))

    assert labels.tolist() == ["Cu9Ga", "Cu6Ga", "Cu30Ga2_b"]


def test_path_discriminator_labels_append_path_levels_until_unique() -> None:
    frame = pd.DataFrame(
        {
            "phase_family_short": ["surface alloy", "surface alloy", "surface alloy"],
            "Name": [
                "Cu-slabs-211-Ga-surface-3x3x4-5-b",
                "Cu-slabs-211-Ga-surface-3x3x4-7",
                "Cu-slabs-211-Ga-surface-4x3x4-6",
            ],
            "Path": [
                "/Users/dk2994/Desktop/Uni/Calculations/Cu/slabs/211/Ga-surface/3x3x4/5/b",
                "/Users/dk2994/Desktop/Uni/Calculations/Cu/slabs/211/Ga-surface/3x3x4/7",
                "/Users/dk2994/Desktop/Uni/Calculations/Cu/slabs/211/Ga-surface/4x3x4/6",
            ],
        }
    )

    labels = path_discriminator_labels(frame, group_columns=("phase_family_short",))

    assert labels.tolist() == ["3x3x4-5", "3x3x4-7", "4x3x4-6"]


def test_path_discriminator_labels_remain_unique_after_compaction() -> None:
    frame = pd.DataFrame(
        {
            "phase_family_short": ["surface alloy", "surface alloy"],
            "Name": ["abcdefghijklA", "abcdefghijklB"],
            "Path": ["", ""],
        }
    )

    labels = path_discriminator_labels(frame, group_columns=("phase_family_short",), max_length=12)

    assert labels.tolist() == ["abcdefghij-1", "abcdefghij-2"]


def test_stable_phase_scan_matches_notebook_style_hull_selection() -> None:
    frame = pd.DataFrame(
        {
            "legend": ["A", "B", "C"],
            "expr": [sp.Float(0), sp.Symbol("x") - 1, 1 - sp.Symbol("x")],
        },
        index=["phase_a", "phase_b", "phase_c"],
    )

    result = stable_phase_scan(
        frame,
        expression_column="expr",
        variable_values=np.array([0.5, 1.0, 1.5, 2.5, 3.5]),
    )

    assert set(result.stable_frame.index) == {"phase_a", "phase_b", "phase_c"}
    assert list(result.scan_table["phase_minimum"]) == [
        "phase_b",
        "phase_a",
        "phase_c",
        "phase_c",
        "phase_c",
    ]


def test_solve_phase_boundaries_finds_crossing_between_neighbor_phases() -> None:
    x = sp.Symbol("x", positive=True)
    stable = pd.DataFrame(
        {
            "Name": ["left", "right"],
            "coverage": [0.0, 1.0],
            "expr": [0, x - 2],
        },
        index=["left_idx", "right_idx"],
    )

    boundaries = solve_phase_boundaries(
        stable,
        expression_column="expr",
        solve_symbol="x",
        sort_by="coverage",
    )

    assert len(boundaries) == 1
    assert boundaries.iloc[0]["left_name"] == "left"
    assert boundaries.iloc[0]["right_name"] == "right"
    assert boundaries.iloc[0]["solutions"] == [2]


def test_build_corrected_phase_expressions_supports_generic_reference_map() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["clean", "covered"],
            "form_G": [0.0, 4.0],
            "Area": [2.0, 2.0],
            "delta_M": [0.0, 2.0],
            "mu_M": [1.0, 1.0],
        }
    )

    corrected = build_corrected_phase_expressions(
        frame,
        correction_map={"delta_M": ("mu_M", "x")},
        output_column="expr",
        normalized_energy_column=None,
    )

    expr = corrected.loc[1, "expr"]
    assert str(sp.simplify(expr)) == "3.0 - 1.0*x"
    assert corrected.loc[0, "expr"] == 0


def test_build_corrected_phase_expressions_records_area_normalization() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["covered"],
            "form_G": [4.0],
            "Area": [2.0],
        }
    )

    corrected = build_corrected_phase_expressions(
        frame,
        normalized_energy_column=None,
        output_column="phase_expression",
    )

    assert corrected.loc[0, "phase_expression"] == 2.0
    assert corrected.loc[0, "phase_expression_unit"] == "eV/A^2"
    assert corrected.loc[0, "phase_expression_normalization"] == "area"


def test_normalize_phase_expressions_by_count_keeps_zero_reference() -> None:
    x = sp.Symbol("x", positive=True)
    frame = pd.DataFrame(
        {
            "Name": ["reference", "covered", "invalid"],
            "total_expr": [0, 4.0 - x, 1.0],
            "n_Ga": [0.0, 2.0, 0.0],
        }
    )

    normalized = normalize_phase_expressions_by_count(
        frame,
        expression_column="total_expr",
        count_column="n_Ga",
        output_column="expr_per_ga",
        unit="eV/Ga",
        normalization="modifier",
    )

    assert normalized.loc[0, "expr_per_ga"] == 0
    assert sp.simplify(normalized.loc[1, "expr_per_ga"] - (2.0 - 0.5 * x)) == 0
    assert normalized.loc[2, "expr_per_ga"] is sp.nan
    assert normalized.loc[1, "expr_per_ga_unit"] == "eV/Ga"
    assert normalized.loc[1, "expr_per_ga_normalization"] == "modifier"


def test_build_corrected_phase_expressions_prefers_canonical_free_energy_expression() -> None:
    mu_cu = sp.Symbol("mu_Cu")
    frame = pd.DataFrame(
        {
            "Name": ["Cu2"],
            "form_G": [100.0],
            "Area": [2.0],
            "delta_M": [2.0],
            "mu_M": [10.0],
            "free_energy_expression": [4.0 - 2.0 * mu_cu],
        }
    )

    corrected = build_corrected_phase_expressions(
        frame,
        correction_map={"delta_M": ("mu_M", "x")},
        normalized_energy_column=None,
        output_column="expr",
    )

    assert corrected.loc[0, "phase_expression_source_column"] == "free_energy_expression"
    assert sp.simplify(corrected.loc[0, "expr"] - (2.0 - mu_cu)) == 0


def test_build_phase_field_grid_accepts_chemical_potential_scan_symbol() -> None:
    frame = pd.DataFrame(
        {
            "expr": [
                sp.Float(0),
                sp.Symbol("mu_Cu") + sp.Symbol("T") / 1000,
            ]
        },
        index=["reference", "cu_phase"],
    )

    field = build_phase_field_grid(
        frame,
        expression_column="expr",
        x_symbol="mu_Cu",
        x_values=np.array([-2.0, 2.0]),
        t_symbol="T",
        t_values=np.array([500.0]),
    )

    assert field.energy_grid.shape == (2, 1, 2)
    assert field.stable_index[0, 0] == 1
    assert field.stable_index[0, 1] == 0


def test_build_phase_field_grid_handles_symbolic_temperature_and_pressure_ratio() -> None:
    frame = pd.DataFrame(
        {
            "expr": [
                sp.Float(0),
                sp.Symbol("x") - 2,
                sp.Symbol("T") / 1000 - sp.Symbol("x"),
            ]
        },
        index=["phase_a", "phase_b", "phase_c"],
    )

    field = build_phase_field_grid(
        frame,
        expression_column="expr",
        x_symbol="x",
        x_values=np.array([0.5, 1.5, 2.5]),
        t_symbol="T",
        t_values=np.array([300.0, 800.0]),
    )

    assert field.energy_grid.shape == (3, 2, 3)
    assert field.stable_index.shape == (2, 3)
    assert field.stable_index[0, 0] == 1
    assert field.stable_index[1, 2] == 2


def test_build_h2_h2o_temperature_phase_diagram_uses_explicit_oxide_coefficient() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["clean host", "Zn alloy"],
            "Free_G": [sp.Integer(0), sp.Float(-0.1)],
            "pressure_coefficient": [0.0, -1.0],
        },
        index=["clean", "alloy"],
    )

    result = build_h2_h2o_temperature_phase_diagram(
        frame,
        expression_column="Free_G",
        pressure_coefficient_column="pressure_coefficient",
        ratio_values=np.array([1e-4, 1e4]),
        temperature_values=np.array([500.0, 600.0]),
    )

    assert result.field.stable_index[:, 0].tolist() == [0, 0]
    assert result.field.stable_index[:, 1].tolist() == [1, 1]
    assert len(result.region_table) == 4
    assert set(result.region_table["stable_phase"]) == {"clean host", "Zn alloy"}
    assert result.region_table["p_H2_over_p_H2O"].min() == pytest.approx(1e-4)
    assert frame.columns.tolist() == ["Name", "Free_G", "pressure_coefficient"]


def test_build_h2_h2o_temperature_phase_diagram_inverts_historical_ratio_symbol() -> None:
    x = sp.Symbol("x", positive=True)
    frame = pd.DataFrame({"Name": ["phase"], "expr": [sp.log(x)]})

    result = build_h2_h2o_temperature_phase_diagram(
        frame,
        expression_column="expr",
        ratio_values=np.array([0.1, 10.0]),
        temperature_values=np.array([400.0, 500.0]),
    )

    ratio = sp.Symbol("p_H2_over_p_H2O", positive=True)
    assert sp.simplify(result.candidates.loc[0, result.expression_column] + sp.log(ratio)) == 0


def test_h2_h2o_temperature_phase_canonicalizes_round_tripped_symbol_assumptions() -> None:
    ratio_without_assumptions = sp.Symbol("p_H2_over_p_H2O")
    temperature_without_assumptions = sp.Symbol("T")
    frame = pd.DataFrame(
        {
            "Name": ["phase"],
            "expr": [temperature_without_assumptions * sp.log(ratio_without_assumptions)],
        }
    )

    result = build_h2_h2o_temperature_phase_diagram(
        frame,
        expression_column="expr",
        source_ratio_symbol="p_H2_over_p_H2O",
        ratio_values=np.array([0.1, 10.0]),
        temperature_values=np.array([400.0, 500.0]),
    )

    assert result.field.stable_index.shape == (2, 2)


def test_ordered_phase_boundaries_solve_only_adjacent_stable_phases() -> None:
    temperature = sp.Symbol("T", real=True)
    ratio = sp.Symbol("p_H2_over_p_H2O", positive=True)
    frame = pd.DataFrame(
        {
            "Name": ["quarter", "half", "hidden"],
            "expr": [
                0.9 - 0.001 * temperature - 0.1 * sp.log(ratio),
                1.9 - 0.002 * temperature - 0.2 * sp.log(ratio),
                2.0 - 0.001 * temperature - 0.1 * sp.log(ratio),
            ],
        }
    )

    result = build_ordered_phase_boundaries(
        frame,
        expression_column="expr",
        clean_reference_label="clean Cu",
        ordering_temperature_k=500.0,
        ratio_bounds=(1.0, math.exp(8.0)),
    )

    assert result.phase_order["Name"].tolist() == ["clean Cu", "quarter", "half"]
    assert result.boundaries[["left_name", "right_name"]].values.tolist() == [
        ["clean Cu", "quarter"],
        ["quarter", "half"],
    ]
    np.testing.assert_allclose(
        result.boundaries["crossing_log_ratio_at_ordering_temperature"],
        [4.0, 5.0],
    )
    assert "hidden" not in set(result.boundaries["left_name"]) | set(
        result.boundaries["right_name"]
    )

    figure, axes = plot_ordered_phase_boundaries(
        result,
        temperature_values=np.linspace(400.0, 800.0, 11),
        plot_label_fontsize=13,
        legend_fontsize=12,
        legend_ncol=2,
        tick_fontsize=11,
        axis_label_fontsize=14,
    )
    assert axes.get_yscale() == "log"
    assert axes.get_box_aspect() is None
    assert len(axes.lines) == 2
    assert axes.xaxis.label.get_fontsize() == 14
    assert all(label.get_fontsize() == 11 for label in axes.get_xticklabels())
    assert all(text.get_fontsize() == 12 for text in axes.get_legend().get_texts())
    assert axes.get_legend()._ncols == 2
    assert axes.get_legend().get_bbox_to_anchor() is not None
    legend_box = axes.get_legend().get_bbox_to_anchor()._bbox
    assert legend_box.x0 == 0.19
    assert legend_box.width == 0.78
    assert axes.get_title() == ""
    assert axes.get_legend().get_title().get_text() == ""
    from matplotlib import pyplot as plt

    plt.close(figure)

    reciprocal_figure, reciprocal_axes = plot_ordered_phase_boundaries(
        result,
        temperature_values=np.linspace(400.0, 800.0, 11),
        displayed_ratio="h2o_over_h2",
    )
    assert reciprocal_axes.get_ylabel() == r"$p(H_2O)/p(H_2)$"
    assert [text.get_text() for text in reciprocal_axes.get_legend().get_texts()] == [
        "half",
        "quarter",
        "clean Cu",
    ]
    plt.close(reciprocal_figure)


def test_ordered_phase_boundaries_include_negative_reference_phase() -> None:
    ratio = sp.Symbol("p_H2_over_p_H2O", positive=True)
    frame = pd.DataFrame(
        {
            "Name": ["minus 25%", "plus 25%"],
            "alloy_percent": [-25.0, 25.0],
            "phase_expression": [1 + sp.log(ratio), 1 - sp.log(ratio)],
        }
    )

    result = build_ordered_phase_boundaries(
        frame,
        expression_column="phase_expression",
        clean_reference_label="0%",
        ratio_bounds=(1e-3, 1e3),
    )

    assert result.phase_order["Name"].tolist() == ["minus 25%", "0%", "plus 25%"]
    percentages = result.phase_order["alloy_percent"].tolist()
    assert percentages[0] == -25.0
    assert np.isnan(percentages[1])
    assert percentages[2] == 25.0


def test_shared_phase_boundary_bounds_cover_all_diagrams_with_decade_margin() -> None:
    ratio = sp.Symbol("p_H2_over_p_H2O", positive=True)
    two_transitions = pd.DataFrame(
        {
            "Name": ["first", "second"],
            "phase_expression": [
                sp.log(1e2) - sp.log(ratio),
                sp.log(1e7) - 2 * sp.log(ratio),
            ],
        }
    )
    low_transition = pd.DataFrame(
        {
            "Name": ["low"],
            "phase_expression": [sp.log(1e-3) - sp.log(ratio)],
        }
    )
    remote_transition = pd.DataFrame(
        {
            "Name": ["remote"],
            "phase_expression": [sp.log(1e50) - sp.log(ratio)],
        }
    )

    assert shared_phase_boundary_log10_bounds(
        [two_transitions, low_transition, remote_transition],
        margin_decades=1.0,
        maximum_abs_log10=20.0,
    ) == (-4.0, 6.0)


def test_prepare_surface_h2_h2o_candidates_derives_plot_columns_and_clean_reference() -> None:
    temperature = sp.Symbol("T", real=True)
    frame = pd.DataFrame(
        {
            "Name": ["one Zn", "two Zn"],
            "Zn": [1, 2],
            "surface_area_A2": [10.0, 20.0],
            "alloy_free_g": [1.0 - 0.001 * temperature, 2.0],
        }
    )

    prepared = prepare_surface_h2_h2o_phase_candidates(
        frame,
        expression_per_modifier_column="alloy_free_g",
        modifier_count_column="Zn",
        oxygen_per_modifier=1.0,
        clean_reference_label="Cu-clean-111-2x2x4",
    )

    assert prepared["Name"].tolist() == [
        "Cu-clean-111-2x2x4",
        "one Zn",
        "two Zn",
    ]
    assert prepared["pressure_coefficient_per_A2"].tolist() == [0.0, -0.1, -0.1]
    assert prepared.loc[0, "phase_expression_eV_per_A2"] == 0
    assert sp.simplify(
        prepared.loc[1, "phase_expression_eV_per_A2"]
        - (0.1 - 0.0001 * temperature)
    ) == 0
    assert prepared.loc[2, "phase_expression_eV_per_A2"] == pytest.approx(0.2)
    assert frame.columns.tolist() == [
        "Name",
        "Zn",
        "surface_area_A2",
        "alloy_free_g",
    ]


def test_plot_h2_h2o_temperature_phase_diagram_draws_filled_regions() -> None:
    from matplotlib import pyplot as plt

    frame = pd.DataFrame(
        {
            "Name": ["clean", "oxide buffered"],
            "expr": [0.0, -0.1],
            "coefficient": [0.0, -1.0],
        }
    )
    result = build_h2_h2o_temperature_phase_diagram(
        frame,
        expression_column="expr",
        pressure_coefficient_column="coefficient",
        ratio_values=np.array([1e-4, 1.0, 1e4]),
        temperature_values=np.array([400.0, 600.0]),
    )

    figure, axes = plot_h2_h2o_temperature_phase_diagram(
        result, title="test", legend_ncol=2
    )

    assert axes.get_yscale() == "log"
    assert axes.get_box_aspect() is None
    assert axes.get_ylabel() == r"$p(H_2)/p(H_2O)$"
    assert axes.collections
    assert axes.get_legend()._ncols == 2
    assert axes.get_title() == ""
    assert axes.get_legend().get_title().get_text() == ""
    plt.close(figure)


def test_chapter3_surface_candidate_filter_is_reason_based_and_reduces_coverage_duplicates() -> None:
    from ase import Atoms

    def slab(symbols: str) -> Atoms:
        return Atoms(
            symbols,
            positions=[(index % 2, index // 2, 0.0) for index in range(len(Atoms(symbols)))],
            cell=[(4, 0, 0), (0, 4, 0), (0, 0, 15)],
            pbc=True,
        )

    frame = pd.DataFrame(
        {
            "Name": ["Cu-111-Zn-1-a", "Cu-111-Zn-1-b", "Cu-111-Zn-2-bulk"],
            "Path": [
                "/calc/Cu/slabs/111/Zn-surface/2x2x4/a",
                "/calc/Cu/slabs/111/Zn-surface/2x2x4/b",
                "/calc/Cu/slabs/111/Zn-surface/2x2x4/bulk",
            ],
            "Cu": [15.0, 15.0, 14.0],
            "Zn": [1.0, 1.0, 2.0],
            "struc": [slab("Cu15Zn"), slab("Cu15Zn"), slab("Cu14Zn2")],
            "surface_alloying_free_energy_symbolic_eV_per_modifier": [0.2, 0.1, -1.0],
            "alloy_percent": [25.0, 25.0, 50.0],
        }
    )

    audit = chapter3_surface_phase_candidate_audit(
        frame, host="Cu", modifier="Zn", hkl="111"
    )
    filtered = filter_chapter3_surface_phase_candidates(
        frame, host="Cu", modifier="Zn", hkl="111"
    )

    assert audit["status"].tolist() == ["dropped", "kept", "dropped"]
    assert audit.loc[0, "drop_reasons"] == "higher_energy_duplicate_coverage"
    assert "bulk_like_configuration" in audit.loc[2, "drop_reasons"]
    assert filtered["Name"].tolist() == ["Cu-111-Zn-1-b"]


def test_estimate_phase_scan_slopes_returns_symbolic_derivatives() -> None:
    variables = default_phase_variables(T=500.0)
    x = sp.Symbol("x", positive=True)
    frame = pd.DataFrame(
        {
            "expr": [
                0,
                sp.log(x),
                sp.Symbol("T") * sp.log(x),
            ]
        },
        index=["flat", "log", "scaled_log"],
    )

    slopes = estimate_phase_scan_slopes(
        frame,
        expression_column="expr",
        temperature=variables["T"],
    )

    assert slopes["flat"] == 0
    assert sp.simplify(slopes["log"] - 1) == 0
    assert sp.simplify(slopes["scaled_log"] - variables["T"]) == 0


def test_estimate_pairwise_log_linear_crossings_reports_all_candidate_line_crossings() -> None:
    x = sp.Symbol("x", positive=True)
    frame = pd.DataFrame(
        {
            "Name": ["reference", "same-label", "covered"],
            "coverage": [0.0, 0.0, 1.0],
            "expr": [0, sp.log(x) - 1, sp.log(x) - 2],
        },
        index=["ref", "same", "covered"],
    )

    crossings = estimate_pairwise_log_linear_crossings(
        frame,
        expression_column="expr",
        label_column="coverage",
        variable_low=0.1,
        variable_high=100.0,
    )

    assert crossings["left_name"].tolist() == ["reference"]
    assert crossings["right_name"].tolist() == ["covered"]
    assert crossings.iloc[0]["left_label"] == 0.0
    assert crossings.iloc[0]["right_label"] == 1.0
    assert np.isclose(crossings.iloc[0]["crossing_value"], np.exp(2.0))
    assert np.isclose(crossings.iloc[0]["crossing_energy"], 0.0)
    assert np.isclose(crossings.iloc[0]["crossing_ln_value"], 2.0)


def test_estimate_pairwise_log_linear_crossings_skips_unrepresentable_ratio() -> None:
    x = sp.Symbol("x", positive=True)
    frame = pd.DataFrame(
        {
            "Name": ["reference", "astronomical"],
            "coverage": [0.0, 1.0],
            "expr": [0, sp.log(x) - 800],
        }
    )

    crossings = estimate_pairwise_log_linear_crossings(
        frame,
        expression_column="expr",
        label_column="coverage",
    )

    assert crossings.empty


def test_log_axis_limits_from_transition_values_places_outer_crossings_at_edges() -> None:
    values = [0.2, 100.0]
    low, high = log_axis_limits_from_transition_values(
        values,
        fallback_limits=(1e-3, 1e3),
        edge_fraction=0.20,
    )

    log_span = np.log(high) - np.log(low)
    high_value_fraction_from_left = (np.log(high) - np.log(max(values))) / log_span
    low_value_fraction_from_left = (np.log(high) - np.log(min(values))) / log_span

    assert np.isclose(high_value_fraction_from_left, 0.20)
    assert np.isclose(low_value_fraction_from_left, 0.80)


def test_stable_log_linear_envelope_transitions_excludes_hidden_pairwise_crossings() -> None:
    x = sp.Symbol("x", positive=True)
    frame = pd.DataFrame(
        {
            "Name": ["one_ml", "half_ml", "reference"],
            "coverage": [1.0, 0.5, 0.0],
            "expr": [sp.log(x), 0.5 * sp.log(x) - 1, 0],
        }
    )

    transitions = stable_log_linear_envelope_transitions(
        frame,
        expression_column="expr",
        label_column="coverage",
    )

    assert transitions["left_name"].tolist() == ["one_ml", "half_ml"]
    assert transitions["right_name"].tolist() == ["half_ml", "reference"]
    np.testing.assert_allclose(transitions["crossing_ln_value"], [-2.0, 2.0])
    assert len(estimate_pairwise_log_linear_crossings(frame, expression_column="expr", label_column="coverage")) == 3


def test_stable_log_linear_envelope_intervals_are_exact_and_clipped() -> None:
    x = sp.Symbol("x", positive=True)
    frame = pd.DataFrame(
        {
            "Name": ["one_ml", "half_ml", "reference"],
            "coverage": [1.0, 0.5, 0.0],
            "expr": [sp.log(x), 0.5 * sp.log(x) - 1, 0],
        }
    )

    intervals = stable_log_linear_envelope_intervals(
        frame,
        expression_column="expr",
        label_column="coverage",
        variable_low=math.exp(-4),
        variable_high=math.exp(4),
    )

    assert intervals["name"].tolist() == ["one_ml", "half_ml", "reference"]
    np.testing.assert_allclose(intervals["ln_variable_start"], [-4.0, -2.0, 2.0])
    np.testing.assert_allclose(intervals["ln_variable_end"], [-2.0, 2.0, 4.0])


def test_stable_log_linear_envelope_uses_row_identity_for_duplicate_labels() -> None:
    x = sp.Symbol("x", positive=True)
    frame = pd.DataFrame(
        {
            "Name": ["coverage_a", "coverage_b", "reference"],
            "coverage": [0.5, 0.5, 0.0],
            "expr": [sp.log(x), -sp.log(x), -2],
        }
    )

    transitions = stable_log_linear_envelope_transitions(
        frame,
        expression_column="expr",
        label_column="coverage",
    )

    assert transitions["left_name"].tolist() == ["coverage_a", "reference"]
    assert transitions["right_name"].tolist() == ["reference", "coverage_b"]


def test_build_surface_phase_diagram_returns_summary_and_field() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["clean", "covered"],
            "Formula": ["M4", "M3X"],
            "form_G": [0.0, 4.0],
            "Area": [2.0, 2.0],
            "delta_M": [0.0, 2.0],
            "mu_M": [1.0, 1.0],
        }
    )
    result = build_surface_phase_diagram(
        frame,
        correction_map={"delta_M": ("mu_M", "x")},
        normalized_energy_column=None,
        x_values=np.array([0.5, 1.0, 5.0]),
        t_values=np.array([300.0, 500.0]),
    )

    assert result.field.energy_grid.shape == (2, 2, 3)
    assert not result.stable_summary.empty
    assert {"phase_id", "Name", "stable_percent", "x_min", "T_min"}.issubset(result.stable_summary.columns)


def test_build_grouped_surface_phase_diagrams_splits_by_group_column() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["a_clean", "a_cov", "b_clean", "b_cov"],
            "hkl": ["100", "100", "111", "111"],
            "form_G": [0.0, 4.0, 0.0, 6.0],
            "Area": [2.0, 2.0, 2.0, 2.0],
            "delta_M": [0.0, 2.0, 0.0, 2.0],
            "mu_M": [1.0, 1.0, 1.0, 1.0],
        }
    )
    grouped = build_grouped_surface_phase_diagrams(
        frame,
        group_column="hkl",
        correction_map={"delta_M": ("mu_M", "x")},
        normalized_energy_column=None,
        x_values=np.array([0.5, 5.0]),
        t_values=np.array([400.0]),
    )

    assert set(grouped.groups) == {"100", "111"}
    assert all(not result.stable_summary.empty for result in grouped.groups.values())
    metadata = grouped.section_metadata.set_index("phase_diagram_section")
    assert metadata.loc["100", "phase_diagram_family"] == "surface"
    assert metadata.loc["111", "phase_diagram_label"] == "surface 111"
    assert metadata.loc["111", "miller_index"] == "111"
    assert grouped.groups["111"].stable_summary["phase_diagram_family"].eq("surface").all()
    assert grouped.groups["111"].stable_summary["miller_index"].eq("111").all()


def test_validate_phase_candidates_supports_generic_cleaning_rules() -> None:
    rules = PhaseCandidateValidationRules(
        adsorbate_tokens=("NO3",),
        adsorbate_name_search_after_pattern=r"\d+x\d+",
        excluded_name_substrings={"backup_candidate": ("backup",)},
        element_count_columns=("M", "X", "O"),
    )
    frame = pd.DataFrame(
        {
            "Name": [
                "M-111-clean-2x2",
                "M-111-clean-2x2-backup",
                "M-111-clean-2x2-NO3-1",
                "M-111-clean-2x2-O-1",
                "M-111-clean-2x2-column",
            ],
            "adsorbate": ["", "", "", "", "CO"],
            "M": [4, 4, 4, 4, 4],
            "X": [1, 1, 1, 1, 1],
            "O": [0, 0, 0, 1, 0],
        }
    )

    audit = validate_phase_candidates(
        frame,
        system="MX",
        phase_set="111",
        allowed_elements=("M", "X"),
        rules=rules,
    )
    cleaned = clean_phase_candidates(
        frame,
        system="MX",
        phase_set="111",
        allowed_elements=("M", "X"),
        rules=rules,
    )

    assert cleaned["Name"].tolist() == ["M-111-clean-2x2"]
    assert cleaned.attrs["phase_input_cleaning_audit"].equals(audit)
    dropped_reasons = ";".join(audit.loc[audit["status"].eq("dropped"), "drop_reasons"])
    assert "backup_candidate" in dropped_reasons
    assert "adsorbate_name_marker" in dropped_reasons
    assert "extra_element_count" in dropped_reasons
    assert "adsorbate_column" in dropped_reasons


def test_phase_candidate_validation_rules_round_trip_from_mapping() -> None:
    rules = PhaseCandidateValidationRules.from_mapping(
        {
            "adsorbate_tokens": ["NO3"],
            "adsorbate_name_search_after_pattern": r"\d+x\d+",
            "excluded_name_patterns": {"temporary_candidate": [r"tmp$"]},
            "allowed_elements": ["M"],
        }
    )
    payload = rules.to_mapping()
    frame = pd.DataFrame(
        {
            "Name": ["M-clean-2x2", "M-clean-2x2-NO3-1", "M-clean-2x2-tmp"],
            "M": [4, 4, 4],
            "N": [0, 1, 0],
        }
    )

    audit = validate_phase_candidates(frame, rules=payload)

    assert rules.adsorbate_tokens == ("NO3",)
    assert payload["adsorbate_tokens"] == ["NO3"]
    assert tuple(payload["excluded_name_patterns"]["temporary_candidate"]) == (r"tmp$",)
    assert audit["status"].tolist() == ["kept", "dropped", "dropped"]
    assert "adsorbate_name_marker" in audit.loc[1, "drop_reasons"]
    assert "temporary_candidate" in audit.loc[2, "drop_reasons"]


def test_validate_phase_candidates_applies_configurable_bulk_exclusions() -> None:
    rules = PhaseCandidateValidationRules(
        bulk_excluded_name_substrings={"not_true_bulk_candidate": ("XANES",)},
        bulk_excluded_path_patterns={"not_true_bulk_candidate": (r"[/\\]slabs[/\\]",)},
    )
    frame = pd.DataFrame(
        {
            "Name": ["M-bulk", "M-bulk-XANES", "M-slab-row"],
            "Path": ["/calc/M/bulk", "/calc/M/bulk/XANES", "/calc/M/slabs/111/ads"],
            "M": [1, 1, 1],
        }
    )

    audit = validate_phase_candidates(
        frame,
        phase_set="Bulk",
        allowed_elements=("M",),
        rules=rules,
    )

    assert audit["status"].tolist() == ["kept", "dropped", "dropped"]
    assert audit.loc[1:, "drop_reasons"].tolist() == ["not_true_bulk_candidate", "not_true_bulk_candidate"]


def test_filter_comparable_surface_alloy_rows_drops_low_kpoint_variant_and_keeps_pass_through() -> None:
    frame = pd.DataFrame(
        {
            "Name": [
                "Ni-clean-2x2x6",
                "Ni-Ga-2x2x6-2-a",
                "Ni-Ga-2x2x6-2-b",
                "Ni-Ga-2x2x6-2-a-O-1",
                "Cu-Ga-2x2x6-2-a",
            ],
            "Path": [
                "/calc/Ni/slabs/110/clean/2x2x6",
                "/calc/Ni/slabs/110/Ga-surface/2x2x6/2/a",
                "/calc/Ni/slabs/110/Ga-surface/2x2x6/2/b",
                "/calc/Ni/slabs/110/Ga-surface/2x2x6/2/a/O/1",
                "/calc/Cu/slabs/110/Ga-surface/2x2x6/2/a",
            ],
            "E": [-50.0, -51.0, -50.9, -55.0, -40.0],
            "fmax": [0.005, 0.006, 0.006, 0.006, 0.006],
            "input_kpoints_grid": [(6, 6, 1), (6, 6, 1), (1, 1, 1), (6, 6, 1), (1, 1, 1)],
            "a": [7.0, 7.0, 7.0, 7.0, 7.0],
            "b": [5.0, 5.0, 5.0, 5.0, 5.0],
            "has_outcar": [True, True, True, True, True],
            "has_contcar": [True, True, True, True, True],
            "Ni": [24.0, 22.0, 22.0, 22.0, 0.0],
            "Cu": [0.0, 0.0, 0.0, 0.0, 22.0],
            "Ga": [0.0, 2.0, 2.0, 2.0, 2.0],
            "O": [0.0, 0.0, 0.0, 1.0, 0.0],
            "structure_modifier_count": [0.0, 2.0, 2.0, 2.0, 2.0],
            "modifier_top_layer_count": [0.0, 2.0, 2.0, 2.0, 2.0],
            "surface_modifier_capacity_atoms": [np.nan, 4.0, 4.0, 4.0, 4.0],
            "analysis_modifier_fraction": [0.0, 0.5, 0.5, 0.5, 0.5],
        }
    )

    kept, audit = filter_comparable_surface_alloy_rows(frame, host="Ni", modifier="Ga", hkl="110")

    assert kept["Name"].tolist() == ["Ni-clean-2x2x6", "Ni-Ga-2x2x6-2-a", "Cu-Ga-2x2x6-2-a"]
    assert kept.attrs["surface_alloy_comparability_audit"].equals(audit)
    by_name = audit.set_index("Name")
    assert by_name.loc["Ni-clean-2x2x6", "status"] == "kept"
    assert by_name.loc["Ni-Ga-2x2x6-2-a", "status"] == "kept"
    assert by_name.loc["Cu-Ga-2x2x6-2-a", "status"] == "passed_through"
    assert "kpoint_density_too_low" in by_name.loc["Ni-Ga-2x2x6-2-b", "drop_reasons"]
    assert "kpoint_density_below_clean_reference" in by_name.loc["Ni-Ga-2x2x6-2-b", "drop_reasons"]
    assert "adsorbate_or_descendant_path" in by_name.loc["Ni-Ga-2x2x6-2-a-O-1", "drop_reasons"]
    assert "extra_element_count" in by_name.loc["Ni-Ga-2x2x6-2-a-O-1", "drop_reasons"]


def test_validate_comparable_surface_alloy_rows_prefers_211_hk_family() -> None:
    frame = pd.DataFrame(
        {
            "Name": [
                "Cu-211-clean-3x3x4",
                "Cu-211-Ga-3x3x4-1-a",
                "Cu-211_hk-clean-3x3x4",
                "Cu-211_hk-Ga-3x3x4-1-a",
                "Cu-211_hk-Ga1-3x3x4-1-b",
                "Cu-211_hhk-clean-3x3x4",
            ],
            "Path": [
                "/calc/Cu/slabs/211/clean/3x3x4",
                "/calc/Cu/slabs/211/Ga-surface/3x3x4/1/a",
                "/calc/Cu/slabs/211_hk/clean/3x3x4",
                "/calc/Cu/slabs/211_hk/Ga-surface/3x3x4/1/a",
                "/calc/Cu/slabs/211_hk/Ga1-surface/3x3x4/1/b",
                "/calc/Cu/slabs/211_hhk/clean/3x3x4",
            ],
            "E": [-14.0, -15.5, -14.1, -15.6, -15.7, -14.2],
            "fmax": [0.005, 0.006, 0.005, 0.006, 0.006, 0.005],
            "input_kpoints_grid": [(6, 6, 1), (6, 6, 1), (6, 8, 1), (6, 8, 1), (6, 8, 1), (6, 10, 1)],
            "a": [6.0, 6.0, 6.0, 6.0, 6.0, 6.0],
            "b": [7.0, 7.0, 7.0, 7.0, 7.0, 7.0],
            "has_outcar": [True, True, True, True, True, True],
            "has_contcar": [True, True, True, True, True, True],
            "Cu": [36.0, 35.0, 36.0, 35.0, 35.0, 36.0],
            "Ga": [0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
            "structure_modifier_count": [0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
            "modifier_top_layer_count": [0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
            "surface_modifier_capacity_atoms": [np.nan, 3.0, np.nan, 3.0, 3.0, np.nan],
            "analysis_modifier_fraction": [0.0, 1.0 / 3.0, 0.0, 1.0 / 3.0, 1.0 / 3.0, 0.0],
            "surface_coverage_basis": [
                "211 step-edge row",
                "211 step-edge row",
                "211 step-edge row",
                "211 step-edge row",
                "211 step-edge row",
                "211 step-edge row",
            ],
        }
    )

    from ase.build import fcc211
    atoms = fcc211('Cu', size=(3, 3, 4), vacuum=6.0)
    atoms[0].symbol = 'Ga'
    frame['struc'] = [atoms.copy() for _ in range(len(frame))]
    # Clean rows have their own composition.
    for index in (0, 2, 5):
        frame.at[index, 'struc'][0].symbol = 'Cu'
    kept, audit = filter_comparable_surface_alloy_rows(frame, host="Cu", modifier="Ga", hkl="211")

    assert kept["Name"].tolist() == [
        "Cu-211_hk-clean-3x3x4",
        "Cu-211_hk-Ga-3x3x4-1-a",
        "Cu-211_hk-Ga1-3x3x4-1-b",
    ]
    by_name = audit.set_index("Name")
    assert by_name.loc["Cu-211-clean-3x3x4", "hkl"] == "211"
    assert by_name.loc["Cu-211_hk-clean-3x3x4", "hkl"] == "211"
    assert by_name.loc["Cu-211_hk-clean-3x3x4", "hkl_raw"] == "211_hk"
    assert by_name.loc["Cu-211_hk-clean-3x3x4", "hkl_variant"] == "hk"
    assert "superseded_by_preferred_hkl_variant" in by_name.loc["Cu-211-clean-3x3x4", "drop_reasons"]
    assert "superseded_by_preferred_hkl_variant" in by_name.loc["Cu-211-Ga-3x3x4-1-a", "drop_reasons"]
    assert "unsupported_hkl_variant" in by_name.loc["Cu-211_hhk-clean-3x3x4", "drop_reasons"]


def test_minimal_surface_alloy_rules_keep_plain_211_and_missing_kpoints() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["Cu-211-clean-3x3x4", "Cu-211-Ga-3x3x4-1-a", "Cu-211_hk-clean-3x3x4"],
            "Path": [
                "/calc/Cu/slabs/211/clean/3x3x4",
                "/calc/Cu/slabs/211/Ga-surface/3x3x4/1/a",
                "/calc/Cu/slabs/211_hk/clean/3x3x4",
            ],
            "E": [-14.0, -15.5, -14.1],
            "fmax": [0.005, 0.006, 0.005],
            "has_outcar": [True, True, True],
            "has_contcar": [True, True, True],
            "Cu": [36.0, 35.0, 36.0],
            "Ga": [0.0, 1.0, 0.0],
            "structure_modifier_count": [0.0, 1.0, 0.0],
            "modifier_top_layer_count": [np.nan, np.nan, np.nan],
            "surface_modifier_capacity_atoms": [np.nan, 3.0, np.nan],
            "analysis_modifier_fraction": [0.0, 1.0 / 3.0, 0.0],
            "surface_coverage_basis": ["211 step-edge row"] * 3,
        }
    )

    from ase.build import fcc211
    atoms = fcc211('Cu', size=(3, 3, 4), vacuum=6.0)
    frame['struc'] = [atoms.copy() for _ in range(len(frame))]
    frame.at[1, 'struc'][0].symbol = 'Ga'
    kept, audit = filter_comparable_surface_alloy_rows(
        frame,
        host="Cu",
        modifier="Ga",
        hkl="211",
        rules=surface_alloy_comparability_rules_for_preset("minimal"),
    )

    assert kept["Name"].tolist() == [
        "Cu-211-clean-3x3x4",
        "Cu-211-Ga-3x3x4-1-a",
        "Cu-211_hk-clean-3x3x4",
    ]
    assert audit["drop_reasons"].eq("").all()


def test_materialize_surface_alloy_coverage_columns_uses_flat_surface_capacity() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["Cu-111-clean-4x4x4", "Cu-111-Ga-4x4x4-4"],
            "Path": [
                "/calc/Cu/slabs/111/clean/4x4x4",
                "/calc/Cu/slabs/111/Ga-surface/4x4x4/4",
            ],
            "Cu": [64.0, 60.0],
            "Ga": [0.0, 4.0],
            "structure_modifier_count": [0.0, 4.0],
        }
    )

    result = materialize_surface_alloy_coverage_columns(frame, host="Cu", modifier="Ga", hkl="111")

    assert result.loc[0, "surface_modifier_capacity_atoms"] == 16.0
    assert result.loc[0, "analysis_modifier_fraction"] == 0.0
    assert result.loc[1, "surface_modifier_capacity_atoms"] == 16.0
    assert result.loc[1, "analysis_modifier_fraction"] == 0.25
    assert result.loc[1, "Monolayer_alloy"] == 0.25
    assert result.loc[1, "surface_coverage_basis"] == "one exposed surface layer"


def test_validate_comparable_surface_alloy_rows_matches_clean_reference_within_211_family() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["Cu-211-clean", "Cu-211_hk-clean", "Cu-211_hk-Ga"],
            "Path": [
                "/calc/Cu/slabs/211/clean/3x3x4",
                "/calc/Cu/slabs/211_hk/clean/3x3x4",
                "/calc/Cu/slabs/211_hk/Ga-surface/3x3x4/1/a",
            ],
            "E": [-14.0, -14.1, -15.0],
            "fmax": [0.005, 0.005, 0.005],
            "input_kpoints_grid": [(10, 10, 1), (6, 6, 1), (6, 6, 1)],
            "a": [6.0, 6.0, 6.0],
            "b": [7.0, 7.0, 7.0],
            "has_outcar": [True, True, True],
            "has_contcar": [True, True, True],
            "Cu": [36.0, 36.0, 35.0],
            "Ga": [0.0, 0.0, 1.0],
            "structure_modifier_count": [0.0, 0.0, 1.0],
            "modifier_top_layer_count": [0.0, 0.0, 1.0],
            "surface_modifier_capacity_atoms": [np.nan, np.nan, 3.0],
            "analysis_modifier_fraction": [0.0, 0.0, 1.0 / 3.0],
            "surface_coverage_basis": ["211 step-edge row"] * 3,
        }
    )

    audit = validate_comparable_surface_alloy_rows(frame, host="Cu", modifier="Ga", hkl="211")

    alloy = audit.set_index("Name").loc["Cu-211_hk-Ga"]
    assert alloy["same_size_clean_name"] == "Cu-211_hk-clean"
    assert alloy["same_size_clean_path"] == "/calc/Cu/slabs/211_hk/clean/3x3x4"


def test_validate_comparable_surface_alloy_rows_requires_materialized_211_step_edge_basis() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["Cu-211_hk-clean", "Cu-211_hk-Ga"],
            "Path": [
                "/calc/Cu/slabs/211_hk/clean/3x3x4",
                "/calc/Cu/slabs/211_hk/Ga-surface/3x3x4/1/a",
            ],
            "E": [-14.1, -15.0],
            "fmax": [0.005, 0.005],
            "input_kpoints_grid": [(6, 6, 1), (6, 6, 1)],
            "a": [6.0, 6.0],
            "b": [7.0, 7.0],
            "has_outcar": [True, True],
            "has_contcar": [True, True],
            "Cu": [36.0, 35.0],
            "Ga": [0.0, 1.0],
            "structure_modifier_count": [0.0, 1.0],
            "modifier_top_layer_count": [0.0, 0.0],
            "surface_modifier_capacity_atoms": [np.nan, 3.0],
            "analysis_modifier_fraction": [0.0, 1.0 / 3.0],
            "surface_coverage_basis": ["211 step-edge row", "one exposed surface layer"],
        }
    )

    audit = validate_comparable_surface_alloy_rows(frame, host="Cu", modifier="Ga", hkl="211")

    alloy = audit.set_index("Name").loc["Cu-211_hk-Ga"]
    assert alloy["status"] == "dropped"
    assert "missing_211_step_edge_coverage_basis" in alloy["drop_reasons"]
    assert "modifier_beyond_exposed_surface_layer" not in alloy["drop_reasons"]


def test_validate_comparable_surface_alloy_rows_requires_same_size_clean_reference_and_surface_scope() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["Ni-Ga-no-clean", "Ni-Ga-multilayer"],
            "Path": [
                "/calc/Ni/slabs/111/Ga-surface/3x3x4/1",
                "/calc/Ni/slabs/111/Ga-surface/3x3x4/2",
            ],
            "E": [-10.0, -11.0],
            "fmax": [0.005, 0.005],
            "input_kpoints_grid": [(4, 4, 1), (4, 4, 1)],
            "a": [8.0, 8.0],
            "b": [8.0, 8.0],
            "has_outcar": [True, True],
            "has_contcar": [True, True],
            "Ni": [35.0, 34.0],
            "Ga": [1.0, 2.0],
            "structure_modifier_count": [1.0, 2.0],
            "modifier_top_layer_count": [1.0, 1.0],
            "surface_modifier_capacity_atoms": [9.0, 9.0],
            "analysis_modifier_fraction": [1.0 / 9.0, 2.0 / 9.0],
        }
    )

    audit = validate_comparable_surface_alloy_rows(frame, host="Ni", modifier="Ga", hkl="111")

    by_name = audit.set_index("Name")
    assert "missing_same_size_clean_reference" in by_name.loc["Ni-Ga-no-clean", "drop_reasons"]
    assert "modifier_beyond_exposed_surface_layer" in by_name.loc["Ni-Ga-multilayer", "drop_reasons"]


def test_surface_oxide_reference_candidates_from_frame_match_clean_surface_paths() -> None:
    frame = pd.DataFrame(
        {
            "Name": [
                "Cu-111-clean-4x4x4",
                "Cu-111-clean-4x4x4-ZnO-1",
                "Cu-100-clean-4x4x4-ZnO-1",
                "Cu-111-Zn-surface-4x4x4-1-O-1",
                "Cu-111-clean-4x4x4-ZnOH-1",
            ],
            "Formula": ["Cu64", "Cu64OZn", "Cu64OZn", "Cu63OZn", "Cu64HOZn"],
            "Path": [
                "/calc/Cu/slabs/111/clean/4x4x4",
                "/calc/Cu/slabs/111/clean/4x4x4/ZnO/1",
                "/calc/Cu/slabs/100/clean/4x4x4/ZnO/1",
                "/calc/Cu/slabs/111/Zn-surface/4x4x4/1/O/1",
                "/calc/Cu/slabs/111/clean/4x4x4/ZnOH/1",
            ],
            "E": [-64.0, -70.0, -69.0, -68.0, -71.0],
            "Cu": [64.0, 64.0, 64.0, 63.0, 64.0],
            "Zn": [0.0, 1.0, 1.0, 1.0, 1.0],
            "O": [0.0, 1.0, 1.0, 1.0, 1.0],
            "H": [0.0, 0.0, 0.0, 0.0, 1.0],
        }
    )

    candidates = surface_oxide_reference_candidates_from_frame(
        frame,
        system="CuZn",
        host="Cu",
        modifier="Zn",
        host_mu_eV_per_atom=-1.0,
        modifier_mu_eV_per_atom=-2.0,
        oxygen_mu_eV_per_atom=-3.0,
    )

    assert candidates["candidate_name"].tolist() == [
        "Cu-111-clean-4x4x4-ZnO-1",
        "Cu-100-clean-4x4x4-ZnO-1",
    ]
    selected = candidates.set_index("facet")
    assert selected.loc["111", "status"] == "ok"
    assert selected.loc["111", "clean_slab_path"] == "/calc/Cu/slabs/111/clean/4x4x4"
    assert np.isclose(selected.loc["111", "surface_reference_formation_eV"], -1.0)
    assert selected.loc["100", "status"] == "missing_clean_surface"
    assert candidates["exact_MO_stoichiometry"].tolist() == [True, True]


def test_surface_oxide_reference_candidates_reject_host_count_mismatch() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["Cu-clean", "nested-isolated-GaO"],
            "Formula": ["Cu64", "Ga10O10"],
            "Path": [
                "/calc/Cu/slabs/111/clean/4x4x4",
                "/calc/Cu/slabs/111/clean/4x4x4/GaO/1",
            ],
            "E": [-64.0, -20.0],
            "Cu": [64.0, 0.0],
            "Ga": [0.0, 10.0],
            "O": [0.0, 10.0],
        }
    )

    candidates = surface_oxide_reference_candidates_from_frame(
        frame,
        system="CuGa",
        host="Cu",
        modifier="Ga",
        host_mu_eV_per_atom=-1.0,
        modifier_mu_eV_per_atom=-2.0,
        oxygen_mu_eV_per_atom=-3.0,
    )

    assert candidates.loc[0, "status"] == "host_count_mismatch"
    assert np.isnan(candidates.loc[0, "surface_reference_formation_eV_per_modifier"])
