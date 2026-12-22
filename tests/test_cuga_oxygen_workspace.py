from __future__ import annotations

import pandas as pd
import sympy as sp

from scripts.create_cuga_oxygen_workspace import workspace_graph
from onepiece.alloy_energies import surface_reference_name_from_calculation_name
from onepiece.dataframe_graph import operation_catalog
from onepiece.phase_workspace import (
    add_ga_o_adsorption_phase_expressions,
    add_ga_o_phase_color_values,
    add_ga_surface_ratio_labels,
)
from onepiece.workbench_v2 import as_onepiece_frame, onepiece_operation_registry


def test_cuga_oxygen_workspace_declares_terminal_lowest_energy_node() -> None:
    graph = workspace_graph()
    graph.validate(onepiece_operation_registry())

    normalization = graph.edges["normalize_adsorption_per_ga"]
    assert normalization.operation_id == "adsorption.normalize_per_adsorbate"
    assert normalization.parameters["adsorbate_count_column"] == "Ga"
    assert graph.edges["calculate_surface_area"].operation_id == "structures.surface_area"
    density = graph.edges["calculate_ga_per_area"]
    assert density.parameters == {"expressions": {"Ga_per_A2": "Ga / surface_area_A2"}}
    ratio = graph.edges["calculate_o_ga_ratio"]
    assert ratio.parameters == {"expressions": {"O_to_Ga_ratio": "O / Ga"}}
    threshold = graph.edges["filter_adsorption_below_0_7"]
    assert threshold.target_node == "cuga_o_below_0_7"
    assert threshold.parameters == {
        "expression": "adsorption_free_energy_500K_eV_per_Ga < 0.7"
    }
    for facet in ("100", "110", "111", "211"):
        edge = graph.edges[f"filter_threshold_{facet}"]
        assert edge.source_nodes == ("cuga_o_below_0_7",)
        assert edge.target_node == f"cuga_o_below_0_7_{facet}"
        assert edge.parameters == {"expression": f"facet == '{facet}'"}
        phase_edge = graph.edges[f"filter_phase_{facet}"]
        assert phase_edge.source_nodes == ("cuga_o_o_ga_ratio",)
        assert phase_edge.target_node == f"cuga_o_phase_{facet}"
        assert graph.edges[f"calculate_ga_o_phase_{facet}"].source_nodes == (
            f"cuga_o_phase_{facet}",
        )
    view = graph.views["ga_density_vs_adsorption_per_ga"]
    assert view.source_nodes == tuple(
        f"cuga_o_below_0_7_{facet}" for facet in ("100", "110", "111", "211")
    )
    for facet in ("100", "110", "111", "211"):
        assert f"rank_xy_{facet}" not in graph.edges
        assert f"filter_xy_lowest_{facet}" not in graph.edges
        assert f"xy_ranked_{facet}" not in graph.nodes
        assert f"xy_lowest_{facet}" not in graph.nodes
    assert {series["y"] for series in view.parameters["config"]["series"]} == {
        "adsorption_free_energy_500K_eV_per_Ga"
    }
    ratio_view = graph.views["o_ga_ratio_vs_adsorption_per_ga"]
    assert {series["x"] for series in ratio_view.parameters["config"]["series"]} == {
        "O_to_Ga_ratio"
    }
    phase_view = graph.views["combined_cuga_ga_o_phase_diagrams_500k"]
    assert phase_view.source_nodes == (
        "colored_phase_bulk",
        "colored_phase_111",
        "colored_phase_100",
        "colored_phase_211",
        "colored_phase_110",
    )
    assert graph.edges["combine_phase_100"].source_nodes == (
        "imported_cuga_100_alloy_phases",
        "ga_o_phase_lowest_100",
    )
    assert graph.edges["combine_phase_211"].source_nodes == (
        "imported_cuga_211_alloy_phases",
        "ga_o_phase_lowest_211",
    )
    for facet in ("100", "110", "111", "211"):
        rank = graph.edges[f"rank_phase_{facet}"]
        assert rank.source_nodes == (f"ga_o_phase_labeled_{facet}",)
        assert rank.parameters == {
            "column": "adsorption_free_energy_500K_eV_per_Ga",
            "output_column": "phase_energy_rank",
            "by": ["facet", "O_to_Ga_ratio"],
            "method": "first",
            "ascending": True,
        }
        assert graph.edges[f"filter_lowest_phase_{facet}"].parameters == {
            "expression": "phase_energy_rank == 1"
        }
    assert graph.edges["label_ga_o_phase_100"].operation_id == (
        "phase_workspace.ga_surface_ratio_labels"
    )
    phase_config = phase_view.parameters["config"]
    assert phase_config["include_clean_reference"] is False
    assert phase_config["panels"][0]["include_clean_reference"] is True
    assert phase_config["panels"][0]["clean_reference_label"] == "Cu"
    assert all(
        panel["include_clean_reference"] is False
        for panel in phase_config["panels"][1:]
    )
    assert phase_config["ratio_log_max"] == "4"
    assert phase_config["ratio_log_min"] == "-8"
    assert {panel["label"] for panel in phase_config["panels"]} == {"alloy_percent"}
    assert [panel["title"] for panel in phase_config["panels"]] == [
        "Bulk",
        "Cu 111 + GaO overlayer",
        "Cu 100 + GaO overlayer",
        "Cu 211 + GaO overlayer",
        "Cu 110 + GaO overlayer",
    ]
    assert phase_config["color_column"] == "ga_o_color_value"
    assert phase_config["color_min"] == -6.0
    assert phase_config["color_max"] == 6.0
    assert phase_config["colors"] == ["#C28F8F", "#C88033", "#614848"]
    convergence_filter = graph.edges["filter_converged_fmax"]
    assert convergence_filter.source_nodes == ("initial_crawl",)
    assert convergence_filter.target_node == "converged_fmax"
    assert convergence_filter.parameters == {
        "expression": "fmax.notna() and fmax <= 0.05"
    }
    first_calculation_filter = graph.edges["filter_clean_paths"]
    assert first_calculation_filter.source_nodes == ("converged_fmax",)
    assert first_calculation_filter.parameters["expression"] == (
        "Path.str.contains('clean', case=False, regex=False, na=False)"
    )
    assert graph.edges["filter_gas"].source_nodes == ("converged_fmax",)
    assert graph.edges["combine_reference_rows"].source_nodes == (
        "gas_free_g",
        "converged_fmax",
    )
    evaluation = graph.edges["evaluate_clean_500k"]
    assert evaluation.parameters["value"] == 500.0
    adsorption = graph.edges["calculate_adsorption_symbolic"]
    assert adsorption.operation_id == "energy.reference_alloy_free_energy"
    assert adsorption.parameters["count_columns"] == {
        "Cu": "Cu",
        "Ga": "Ga",
        "O": "O",
    }
    assert adsorption.parameters["modifier_columns"] == ["Ga"]
    assert adsorption.parameters["quantity_column"] == "Sympy_T_free_energy_eV"
    assert adsorption.parameters["total_output_column"] == "Sympy_T_alloy_free_energy_eV"
    assert graph.edges["evaluate_adsorption_500k"].parameters["value"] == 500.0
    references = graph.edges["create_elemental_free_g"].parameters["element_rules"]
    assert references["Ga"]["name"] == "Ga2O3-bulk-mp-886"
    assert references["Cu"]["fallback_columns"] == {
        "Sympy_T_free_energy_eV": "E"
    }
    assert references["O"] == {
        "operation": "subtract_named",
        "minuend": "gasphases-H2O",
        "subtrahend": "gasphases-H2",
    }
    assert surface_reference_name_from_calculation_name(
        "Cu-slabs-111-clean-o_5x4x4-Ga12O18-g"
    ) == "Cu-slabs-111-clean-o_5x4x4"
    assert surface_reference_name_from_calculation_name(
        "Cu-slabs-100-clean-8x8x4_edged4-Ga16O24"
    ) == "Cu-slabs-100-clean-8x8x4"


def test_rank_operation_preserves_all_first_place_ties_per_group() -> None:
    assert operation_catalog()["columns.rank"] == "Rank values"
    registry = onepiece_operation_registry()
    operation = registry.get("columns.rank")
    frame = as_onepiece_frame(
        pd.DataFrame(
            {
                "facet": ["100", "100", "100", "111", "111"],
                "adsorption_energy": [0.2, 0.2, 0.8, -0.1, 0.3],
            }
        )
    )

    ranked = operation.function(
        (frame,),
        {
            "column": "adsorption_energy",
            "output_column": "rank",
            "by": ["facet"],
            "method": "min",
            "ascending": True,
        },
    )

    assert ranked["rank"].tolist() == [1.0, 1.0, 3.0, 1.0, 2.0]
    assert ranked.loc[ranked["rank"].eq(1), "facet"].tolist() == ["100", "100", "111"]


def test_ga_o_phase_colors_center_cu_and_separate_alloys_from_overlayers() -> None:
    result = add_ga_o_phase_color_values(
        pd.DataFrame(
            {
                "Ga": [0.0, 1.0, 2.0, 1.0],
                "O": [0.0, 0.0, 1.0, 1.0],
                "alloy_percent": [0.0, 50.0, "GaO overlayer", "GaO overlayer"],
            }
        )
    )
    assert result["ga_o_color_value"].tolist() == [0.0, 3.0, -6.0, -6.0]


def test_ga_surface_ratio_label_uses_lateral_slab_dimensions() -> None:
    result = add_ga_surface_ratio_labels(
        pd.DataFrame(
            {
                "Name": ["Cu-slabs-111-clean-o_2x3x4-Ga12O12"],
                "Ga": [12.0],
            }
        )
    )
    assert result.loc[0, "Ga_per_surface_Cu"] == 2.0
    assert result.loc[0, "alloy_percent"] == "2.00 Ga/Cu"


def test_ga_o_phase_expression_varies_actual_oxygen_count_only() -> None:
    ratio = sp.Symbol("p_H2_over_p_H2O", positive=True)
    result = add_ga_o_adsorption_phase_expressions(
        pd.DataFrame(
            {
                "adsorption_free_energy_500K_eV": [2.0],
                "Ga": [2.0],
                "O": [1.0],
                "surface_area_A2": [10.0],
            }
        )
    )
    expression = result.loc[0, "Sympy_muO_phase_per_Area_eV"]
    expected = sp.Float(0.2) + sp.Float(1.0 / 10.0 * 8.617333262145e-5 * 500.0) * sp.log(ratio)
    assert sp.simplify(expression - expected) == 0
    assert (
        result.loc[0, "Sympy_muO_phase_per_Area_eV_reference_scheme"]
        == "symbolic_Ga_from_Ga2O3_and_O_from_H2O_minus_H2"
    )


def test_ga_o_phase_expression_preserves_symbolic_temperature() -> None:
    temperature = sp.Symbol("T", positive=True)
    result = add_ga_o_adsorption_phase_expressions(
        pd.DataFrame(
            {
                "Sympy_T_alloy_free_energy_eV": [1.0 + 0.01 * temperature],
                "Ga": [1.0],
                "O": [1.0],
                "surface_area_A2": [2.0],
            }
        ),
        adsorption_energy_column="Sympy_T_alloy_free_energy_eV",
        temperature_k=None,
        temperature_symbol="T",
    )
    expression = result.loc[0, "Sympy_muO_phase_per_Area_eV"]
    assert temperature in expression.free_symbols
