"""Create a graph-ready strict adsorbate/reaction DataFrame workspace."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from onepiece_studio.desktop_project import (
    _write_snapshot_hdf,
    dataframe_snapshot_fingerprint,
)

from onepiece.adsorption.stoichiometry import DEFAULT_ADSORBATE_NATOMS
from onepiece.dataframe_graph import DataFrameNode, TransformationEdge, graph_to_dict
from onepiece.workbench_v2 import (
    DataFrameExecutor,
    DataFrameGraph,
    materialization_fingerprint,
    materialization_keys,
    migrate_v1_graph,
    onepiece_operation_registry,
)

DEFAULT_SOURCE = Path("/Users/dk2994/Desktop/git/OnePieceApplications/local/phd_thesis_figures/data/crawl_results/chapter3_evaluation.hdf")
DEFAULT_TARGET = Path("workspaces/adsorbate_reaction_free_energies.onepiece-v2.json")
SOURCE_COLUMNS = ("Name","Formula","Path","struc","E","fmax","natoms","input_parameters_json","integrated_electron_populations","atomic_charges","charge_source_used","charge_coordinate_match","charge_coordinate_max_delta_A","charge_coordinate_max_delta_raw_A","charge_coordinate_validation_mode","E_ZPE","Cv_trans","Cv_rot","Cv_vib","S_trans","S_rot","S_vib","entropy_source_file","entropy_data_available","evaluation_status","evaluation_filter_reasons","source_hdf","source_row","Al","C","Ca","Cu","Ga","H","K","Mg","N","Na","Ni","O","Zn")
PLOT_FREE_ENERGY_COLUMN = "adsorption_free_energy_per_adsorbate_eV"

STATE_SLUGS = {
    "CO2*": "co2",
    "COOH*": "cooh",
    "HCOO*": "hcoo",
    "HCOOH*": "hcooh",
    "HCO* + H2O(g)": "hco_h2o",
    "CO* + H2O(g)": "co_h2o",
    "H2COO*": "h2coo",
    "H2COOH*": "h2cooh",
    "H2CO* + H2O(g)": "h2co_h2o",
    "CH3O* + H2O(g)": "ch3o_h2o",
    "CH3OH* + H2O(g)": "ch3oh_h2o",
}
SURFACES_111_33 = (
    "Cu-slabs-111-Ga-surface-3x3x4-3-a",
    "Cu-slabs-111-Zn-surface-3x3x4-3-a",
    "Ni-slabs-111-Ga-surface-3x3x4-3-a",
    "Ni-slabs-111-Zn-surface-3x3x4-3-a",
)
PURE_SURFACES_111 = (
    "Cu-slabs-111-clean-3x3x4",
    "Ni-slabs-111-clean-3x3x4",
)
NI_111_THERMOCHEMISTRY_IMPUTATION = {
    "C": {
        "E_ZPE": {"mean": 0.0835, "std": 0.0049497475, "n": 2},
        "Cv_vib": {"mean": 0.0645, "std": 0.0035355339, "n": 2},
        "S_vib": {"mean": 0.0002225, "std": 0.0000205061, "n": 2},
    },
    "CH": {
        "E_ZPE": {"mean": 0.3490, "std": 0.0070710678, "n": 2},
        "Cv_vib": {"mean": 0.0960, "std": 0.0042426407, "n": 2},
        "S_vib": {"mean": 0.0003150, "std": 0.0000155563, "n": 2},
    },
    "CH2": {
        "E_ZPE": {"mean": 0.6065, "std": 0.0134350288, "n": 2},
        "Cv_vib": {"mean": 0.1430, "std": 0.0070710678, "n": 2},
        "S_vib": {"mean": 0.0005285, "std": 0.0000289914, "n": 2},
    },
    "CH3": {
        "E_ZPE": {"mean": 0.9215, "std": 0.0120208153, "n": 2},
        "Cv_vib": {"mean": 0.1845, "std": 0.0035355339, "n": 2},
        "S_vib": {"mean": 0.0008725, "std": 0.0000035355, "n": 2},
    },
}
NI_111_THERMOCHEMISTRY_SURFACES = (
    "Ni-slabs-111-Ga-surface-3x3x4-3-a",
    "Ni-slabs-111-Zn-surface-3x3x4-3-a",
    "Ni-slabs-111-clean-3x3x4",
)
REQUESTED_111_33_SEQUENCE = (
    {"label": "CO₂(g)+H₂(g)", "source_state": "CO2(g) + H2(g)"},
    {"label": "CO*", "source_state": "CO* + H2O(g)"},
    {"label": "HCOO*", "source_state": "HCOO*"},
    {"label": "HCO*", "source_state": "HCO* + H2O(g)"},
    {"label": "H₂COO*", "source_state": "H2COO*"},
    {"label": "H₂CO*", "source_state": "H2CO* + H2O(g)"},
    {"label": "H₃CO*", "source_state": "CH3O* + H2O(g)"},
    {"label": "H₃COH(g)", "source_state": "H3COH(g)"},
    {"label": "C*", "source_state": "C* + 2 H2O(g)"},
    {"label": "CH*", "source_state": "CH* + 2 H2O(g)"},
    {"label": "CH₂*", "source_state": "CH2* + 2 H2O(g)"},
    {"label": "CH₃*", "source_state": "CH3* + 2 H2O(g)"},
    {
        "label": "CH₄(g) + 2 H₂O(g)",
        "source_state": "CH4(g) + 2 H2O(g)",
        "requires": [
            "C* + 2 H2O(g)", "CH* + 2 H2O(g)",
            "CH2* + 2 H2O(g)", "CH3* + 2 H2O(g)",
        ],
    },
)
COHORT_SPECS = (
    {
        "id": "100_2x2_surface_50",
        "title": "100 · 2×2×4 · 50% surface alloys",
        "surfaces": (
            "Cu-slabs-100-Ga-surface-2x2x4-2",
            "Cu-slabs-100-Zn-surface-2x2x4-2",
            "Ni-slabs-100-Ga-surface-2x2x4-2",
            "Ni-slabs-100-Zn-surface-2x2x4-2",
        ),
        "intermediates": tuple(STATE_SLUGS)[:-1],
    },
    {
        "id": "100_4x4_surface_50",
        "title": "100 · 4×4×4 · 50% surface alloys",
        "surfaces": (
            "Cu-slabs-100-Ga-surface-4x4x4-8",
            "Cu-slabs-100-Zn-surface-4x4x4-8",
            "Ni-slabs-100-Ga-surface-4x4x4-8",
            "Ni-slabs-100-Zn-surface-4x4x4-8",
        ),
        "intermediates": (
            "CH3O* + H2O(g)", "CO* + H2O(g)", "COOH*", "H2COO*", "HCOO*", "HCOOH*",
        ),
    },
    {
        "id": "111_3x3_surface_33_a",
        "title": "111 · 3×3×4 · 33% surface alloys (a)",
        "surfaces": SURFACES_111_33,
        "intermediates": tuple(STATE_SLUGS)[:-1],
    },
    {
        "id": "111_4x4_bulk_100_2",
        "title": "111 · 4×4×4 · bulk-alloy configuration 2",
        "surfaces": (
            "Cu-slabs-111-Ga-surface-4x4x4-16-bulk-2",
            "Cu-slabs-111-Zn-surface-4x4x4-16-bulk-2",
            "Ni-slabs-111-Ga-surface-4x4x4-16-bulk-2",
            "Ni-slabs-111-Zn-surface-4x4x4-16-bulk-2",
        ),
        "intermediates": ("CO* + H2O(g)", "HCOO*"),
    },
    {
        "id": "211_3x3_surface_11",
        "title": "211 · 3×3×4 · 11% surface alloys",
        "surfaces": (
            "Cu-slabs-211-Ga-surface-3x3x4-1-a",
            "Cu-slabs-211-Zn-surface-3x3x4-1",
            "Ni-slabs-211-Ga-surface-3x3x4-1",
            "Ni-slabs-211-Zn-surface-3x3x4-1",
        ),
        "intermediates": tuple(STATE_SLUGS),
    },
    {
        "id": "211_3x3_zn_33",
        "title": "211 · 3×3×4 · 33% Zn surface alloys",
        "surfaces": (
            "Cu-slabs-211-Zn-surface-3x3x4-3",
            "Ni-slabs-211-Zn-surface-3x3x4-3",
        ),
        "intermediates": (),
    },
    {
        "id": "211_4x3_ga_17",
        "title": "211 · 4×3×4 · 17% Ga surface alloys",
        "surfaces": (
            "Cu-slabs-211-Ga-surface-4x3x4-2",
            "Ni-slabs-211-Ga-surface-4x3x4-2-a",
        ),
        "intermediates": (),
    },
    {
        "id": "110_2x3_zn_100",
        "title": "110 · 2×3×4 · Zn-rich surfaces",
        "surfaces": (
            "Cu-slabs-110-Zn-surface-2x3x4-6",
            "Ni-slabs-110-Zn-surface-2x3x4-6",
        ),
        "intermediates": (),
    },
    {
        "id": "110_2x2_niga_50",
        "title": "110 · 2×2×4 · NiGa configurations",
        "surfaces": (
            "Ni-slabs-110-Ga-surface-2x2x4-2-a",
            "Ni-slabs-110-Ga-surface-2x2x4-2-b",
        ),
        "intermediates": (),
    },
    {
        "id": "111_3x3_cuga_33_configs",
        "title": "111 · 3×3×4 · CuGa 33% configurations",
        "surfaces": (
            "Cu-slabs-111-Ga-surface-3x3x4-3-a",
            "Cu-slabs-111-Ga-surface-3x3x4-3-b",
            "Cu-slabs-111-Ga-surface-3x3x4-3-c",
        ),
        "intermediates": (),
    },
)

def code(function: str, kwargs: str = "") -> str:
    comma = f", {kwargs}" if kwargs else ""
    return f"def transform(df):\n    from onepiece.adsorbate_workspace import {function}\n    return {function}(df{comma})\n"


def _matching_pure_surfaces(surfaces: tuple[str, ...]) -> tuple[str, ...]:
    """Return clean Cu/Ni surface names matching declared cohort geometries."""

    geometries: list[tuple[str, str]] = []
    for surface in surfaces:
        match = re.match(r"^(?:Cu|Ni)-slabs-([^-]+)-.*-([0-9]+x[0-9]+x[0-9]+)", surface)
        if match:
            geometry = (match.group(1), match.group(2))
            if geometry not in geometries:
                geometries.append(geometry)
    return tuple(
        f"{metal}-slabs-{facet}-clean-{cell}"
        for facet, cell in geometries
        for metal in ("Cu", "Ni")
    )


def _graph_paths_only(
    graph: DataFrameGraph,
    *,
    retained_nodes: tuple[str, ...] = (),
) -> DataFrameGraph:
    """Keep exactly the DataFrame ancestry required by saved graph views."""

    required = {
        node_id for view in graph.views.values() for node_id in view.source_nodes
    }
    required.update(node_id for node_id in retained_nodes if node_id in graph.nodes)
    producer = {edge.target_node: edge for edge in graph.edges.values()}
    pending = list(required)
    while pending:
        edge = producer.get(pending.pop())
        if edge is None:
            continue
        for source_node in edge.source_nodes:
            if source_node not in required:
                required.add(source_node)
                pending.append(source_node)
    return DataFrameGraph(
        nodes={node_id: node for node_id, node in graph.nodes.items() if node_id in required},
        edges={
            edge_id: edge
            for edge_id, edge in graph.edges.items()
            if edge.target_node in required
        },
        views=graph.views,
    )

def build_workspace(source: Path, target: Path, temperature_K: float = 500.0) -> dict[str,int]:
    frame = pd.read_hdf(source.resolve(), key="df")
    missing = sorted(set(SOURCE_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Source is missing required columns: {missing}")
    root = frame.loc[:, list(SOURCE_COLUMNS)].copy()
    labels = [("all_data","Evaluation source",80,520),("all_data__atomic_frame","Evaluation source · AtomicFrame",80,670),("allowed_elements","Allowed elements only",290,420),("usable_data","Usable calculations",500,420),("classified","Classified calculations",920,420),("named_ads","Adsorbates from Name",1340,420),("corrected_ads","Reviewed adsorbate labels",1550,420),("adsorbate_sites","Adsorbate metal sites",1660,620),("referenced","Clean-surface references",1760,420),("imputed_thermochemistry","Ni(111) methane thermochemistry · editable",1970,420),("strict_g",f"Strict G at {temperature_K:g} K",2180,420),("eligibility","Reaction eligibility",2600,420),("eligible","Thermochemistry-eligible adsorbates",3020,220),("gas_refs","Strict gas references",3020,920),("ads_stoich","Adsorbate stoichiometry",3440,220),("single_nads","Single adsorbate",3860,220),("per_ads","Per-adsorbate energies",4280,220),("reasonable_adsE","Reasonable adsE",4490,220),("state_candidates","Reaction-state candidates",4700,220),("rxn_valid","Reaction energies within ±10 eV",5120,220),("labeled_candidates","Geometry-labelled calculations",5330,220),("representative_states","Representative surface states",5540,220)]
    nodes = {i: DataFrameNode(i,n,x,y) for i,n,x,y in labels}
    edges = {
        "atomic_information_all_data": TransformationEdge("atomic_information_all_data",("all_data",),"all_data__atomic_frame","structures.atom_table",{"structure_column":"struc"},"Atomic information"),
        "allowed_elements": TransformationEdge("allowed_elements",("all_data",),"allowed_elements","rows.filter",{"expression":"not (Al > 0 or Ca > 0 or K > 0 or Mg > 0 or N > 0 or Na > 0)"},"Only Ni/Cu/Zn/Ga/C/O/H"),
        "usable": TransformationEdge("usable",("allowed_elements",),"usable_data","rows.filter",{"expression":"not Name.str.contains('-CI-', case=False, regex=False) and not Name.str.contains('-copt-', case=False, regex=False) and not Path.str.contains('/copt/', case=False, regex=False) and not Name.str.contains('-Ovac', case=False, regex=False) and not Name.str.contains('-H_min_distance', case=False, regex=False) and not Name.str.contains('-Ox', case=False, regex=False) and not Name.str.contains('-GaO3', case=False, regex=False)"},"Remove CI/COPT/decorated/helper calculations"),
        "classify": TransformationEdge("classify",("usable_data",),"classified","python.function",{"code":code("classify_adsorbate_rows")},"Classify calculations"),
        "named_ads": TransformationEdge("named_ads",("classified",),"named_ads","python.function",{"code":code("apply_name_adsorbates")},"Extract ads from Name"),
        "correct_ads": TransformationEdge("correct_ads",("named_ads",),"corrected_ads","columns.calculate",{"expressions":{"ads_raw":"ads","ads":"ads.where(Name != 'Ni-slabs-100-clean-2x2x4-H2COOH-AA-2', 'H2COO')","adsorbate":"ads","ads_correction":"Name.where(Name != 'Ni-slabs-100-clean-2x2x4-H2COOH-AA-2', 'geometry: 2 C-H, 2 C-O, no O-H').where(Name == 'Ni-slabs-100-clean-2x2x4-H2COOH-AA-2', '')"}},"Correct reviewed H2COOH geometry to H2COO"),
        "adsorbate_sites": TransformationEdge("adsorbate_sites",("corrected_ads",),"adsorbate_sites","structures.adsorbate_site",{"structure_column":"struc","cutoff_A":2.2,"adsorbate_elements":["C","H","O"],"metal_elements":["Cu","Ni","Ga","Zn"]},"Find metal atoms within 2.2 Å of adsorbate C/H/O"),
        "assign_refs": TransformationEdge("assign_refs",("adsorbate_sites",),"referenced","python.function",{"code":code("assign_clean_surface_ancestors")},"Resolve clean-surface ancestors"),
        "impute_thermochemistry": TransformationEdge(
            "impute_thermochemistry", ("referenced",), "imputed_thermochemistry",
            "adsorbate_workspace.impute_thermochemistry",
            {
                "surfaces": list(NI_111_THERMOCHEMISTRY_SURFACES),
                "values": NI_111_THERMOCHEMISTRY_IMPUTATION,
                "source_label": "mean of matched CuGa/CuZn 111 3x3x4 33% thermochemistry; sample std; n=2",
            },
            "Impute editable Ni(111) methane thermochemistry",
        ),
        "strict_g": TransformationEdge("strict_g",("imputed_thermochemistry",),"strict_g","python.function",{"code":code("add_strict_free_energies",f"temperature_K={temperature_K!r}")},"Calculate strict Gibbs energies"),
        "eligibility": TransformationEdge("eligibility",("strict_g",),"eligibility","python.function",{"code":code("annotate_reaction_eligibility")},"Audit reaction eligibility"),
        "eligible": TransformationEdge("eligible",("eligibility",),"eligible","python.function",{"code":code("eligible_reaction_rows")},"Keep thermochemistry-eligible adsorbates"),
        "gas_refs": TransformationEdge("gas_refs",("strict_g",),"gas_refs","python.function",{"code":code("strict_gas_reference_table")},"Resolve strict gas references"),
        "ads_stoich": TransformationEdge("ads_stoich",("eligible",),"ads_stoich","adsorption.natoms",{"adsorbate_column":"ads","adsorbate_elements":["C","H","O"],"adsorbate_natoms":DEFAULT_ADSORBATE_NATOMS,"reference_id_column":"surface_ref_row_id","row_id_column":"workspace_row_id","output_column":"adsN","multiplicity_column":"nAds"},"Calculate natoms of adsorbate"),
        "single_nads": TransformationEdge("single_nads",("ads_stoich",),"single_nads","rows.filter",{"expression":"nAds == 1"},"Keep one adsorbate"),
        "per_ads": TransformationEdge("per_ads",("single_nads",),"per_ads","columns.calculate",{"expressions":{"adsE":"adsE_tot / nAds"}},"Calculate adsE per adsorbate"),
        "reasonable_adsE": TransformationEdge("reasonable_adsE",("per_ads",),"reasonable_adsE","rows.filter",{"expression":"adsE <= -10"},"Keep reasonable adsE"),
        "states": TransformationEdge("states",("reasonable_adsE","gas_refs"),"state_candidates","python.function",{"code":"def transform(rows, gases):\n    from onepiece.adsorbate_workspace import reaction_state_candidates\n    return reaction_state_candidates(rows, gases)\n"},"Prepare reaction-state candidates"),
        "rxn_valid": TransformationEdge("rxn_valid",("state_candidates",),"rxn_valid","rows.filter",{"expression":"rxnE >= -10 and rxnE <= 10"},"Keep plausible reaction energies"),
        "label_candidates": TransformationEdge("label_candidates",("rxn_valid",),"labeled_candidates","python.function",{"code":code("add_alloy_comparison_metadata")},"Add slab geometry keys and calculation labels"),
        "representatives": TransformationEdge("representatives",("labeled_candidates",),"representative_states","python.function",{"code":code("select_representative_states")},"Select representative states"),
    }
    profile_graphs = []
    adsorbate_graphs = []

    for position, cohort in enumerate(COHORT_SPECS):
        cohort_id = str(cohort["id"])
        title = str(cohort["title"])
        surfaces = tuple(cohort["surfaces"])
        comparison_surfaces = tuple(dict.fromkeys((*surfaces, *_matching_pure_surfaces(surfaces))))
        column = position % 5
        row = position // 5
        x = 5960 + column * 900
        y = 120 + row * 250
        node_id = f"cohort_{cohort_id}"
        graph_id = f"graph_{cohort_id}"
        nodes[node_id] = DataFrameNode(node_id, title, x, y)
        nodes[graph_id] = DataFrameNode(graph_id, f"Profile · {title}", x + 420, y)
        selection_code = (
            "def transform(df):\n"
            "    from onepiece.adsorbate_workspace import prepare_alloy_comparison\n"
            f"    return prepare_alloy_comparison(df, surfaces={comparison_surfaces!r}, maximum_surfaces={len(comparison_surfaces)!r}, allow_clean_surfaces=True)\n"
        )
        edges[f"prepare_{node_id}"] = TransformationEdge(
            f"prepare_{node_id}", ("minimum_adsorption_energy_with_labels",), node_id,
            "python.function", {"code": selection_code},
            f"Prepare geometry-equivalent alloy, Cu, and Ni cohort: {title}",
        )
        edges[f"save_{graph_id}"] = TransformationEdge(
            f"save_{graph_id}", (node_id,), graph_id, "view.saved_graph",
            {"graph_type":"reaction_profile","config_version":2,"config":{"node_id":node_id,"title":title,"energy_column":PLOT_FREE_ENERGY_COLUMN,"state_order_column":"state_order","state_label_column":"reaction_state","series_column":"surface_label"}},
            "Saved geometry-equivalent adsorption-energy profile",
        )
        profile_graphs.append(
            {
                "cohort": cohort_id,
                "source_node": node_id,
                "graph_nodes": [graph_id],
                "graph_types": ["reaction_profile"],
            }
        )

    for offset, facet in enumerate(("100", "110", "111", "211")):
        data_id = f"facet_{facet}_complete_bump_data"
        graph_id = f"graph_facet_{facet}_complete_bump"
        y = 1280 + offset * 150
        nodes[data_id] = DataFrameNode(
            data_id, f"{facet} · complete six-series bump data", 10300, y
        )
        nodes[graph_id] = DataFrameNode(
            graph_id, f"Bump · {facet} · complete shared adsorbates", 10750, y
        )
        edges[f"prepare_{data_id}"] = TransformationEdge(
            f"prepare_{data_id}",
            ("referenced_adsorption_energy",),
            data_id,
            "adsorbate_workspace.complete_facet_bump_data",
            {"facet": facet},
            "Pool four-layer cells, select the most populated alloy percentage, and keep only adsorbates shared by all six systems",
        )
        edges[f"save_{graph_id}"] = TransformationEdge(
            f"save_{graph_id}",
            (data_id,),
            graph_id,
            "view.saved_graph",
            {
                "graph_type": "adsorption_bump",
                "config_version": 2,
                "config": {
                    "node_id": data_id,
                    "energy_column": PLOT_FREE_ENERGY_COLUMN,
                    "state_order_column": "state_order",
                    "state_label_column": "reaction_state",
                    "state_tick_label_column": "adsorbate",
                    "series_column": "surface_label",
                    "label_column": "Name",
                    "title": f"{facet} · strongest adsorption free energies · shared adsorbates",
                    "rank_method": "min",
                    "lower_energy_is_better": True,
                    "optimize_state_order": True,
                    "state_order_algorithm": "exact_dynamic_programming",
                    "show_endpoint_labels": True,
                    "x_axis_label": "Adsorbate",
                    "y_axis_label": "Energy rank (1 = lowest)",
                    "legend_title": "Surface",
                    "figure_width": 1954,
                    "figure_height": 760,
                    "x_tick_font_size": 8,
                    "font_sizes": {
                        "title": 18,
                        "plot_labels": 11,
                        "legend": 12,
                        "ticks": 12,
                        "axis_labels": 14,
                    },
                    "export_name": f"{facet}_reaction_bump.pdf",
                },
            },
            "Saved one complete six-series bump chart for the facet",
        )
        profile_graphs.append(
            {
                "cohort": f"facet_{facet}_complete_bump",
                "source_node": data_id,
                "graph_nodes": [graph_id],
                "graph_types": ["adsorption_bump"],
            }
        )

    for offset, facet in enumerate(("100", "110", "111", "211")):
        data_id = f"facet_{facet}_ni_bump_data"
        graph_id = f"graph_facet_{facet}_ni_bump"
        y = 1280 + offset * 150
        nodes[data_id] = DataFrameNode(
            data_id, f"{facet} · Ni/NiGa/NiZn shared bump data", 11200, y
        )
        nodes[graph_id] = DataFrameNode(
            graph_id, f"Bump · {facet} · Ni-containing systems", 11650, y
        )
        edges[f"prepare_{data_id}"] = TransformationEdge(
            f"prepare_{data_id}",
            ("referenced_adsorption_energy",),
            data_id,
            "adsorbate_workspace.complete_facet_bump_data",
            {"facet": facet, "systems": ["Ni", "NiGa", "NiZn"]},
            "Keep the strongest adsorption free energy for states shared by Ni, NiGa, and NiZn",
        )
        edges[f"save_{graph_id}"] = TransformationEdge(
            f"save_{graph_id}",
            (data_id,),
            graph_id,
            "view.saved_graph",
            {
                "graph_type": "adsorption_bump",
                "config_version": 2,
                "config": {
                    "node_id": data_id,
                    "energy_column": PLOT_FREE_ENERGY_COLUMN,
                    "state_order_column": "state_order",
                    "state_label_column": "reaction_state",
                    "state_tick_label_column": "adsorbate",
                    "series_column": "surface_label",
                    "label_column": "Name",
                    "title": f"{facet} · Ni, NiGa, and NiZn · shared adsorbates",
                    "rank_method": "min",
                    "lower_energy_is_better": True,
                    "optimize_state_order": True,
                    "state_order_algorithm": "exact_dynamic_programming",
                    "show_endpoint_labels": True,
                    "x_axis_label": "Adsorbate",
                    "y_axis_label": "Energy rank (1 = lowest)",
                    "legend_title": "Surface",
                    "figure_width": 1954,
                    "figure_height": 760,
                    "x_tick_font_size": 8,
                    "font_sizes": {
                        "title": 18,
                        "plot_labels": 11,
                        "legend": 12,
                        "ticks": 12,
                        "axis_labels": 14,
                    },
                    "export_name": f"{facet}_ni_reaction_bump.pdf",
                },
            },
            "Saved Ni-only three-series bump chart for the facet",
        )
        profile_graphs.append(
            {
                "cohort": f"facet_{facet}_ni_bump",
                "source_node": data_id,
                "graph_nodes": [graph_id],
                "graph_types": ["adsorption_bump"],
            }
        )

    methane_states = "methane_inclusive_state_candidates"
    methane_valid = "methane_inclusive_rxn_valid"
    methane_labeled = "methane_inclusive_labeled"
    methane_representatives = "methane_inclusive_representatives"
    nodes[methane_states] = DataFrameNode(methane_states, "All eligible reaction states", 5750, 700)
    nodes[methane_valid] = DataFrameNode(methane_valid, "All states within ±10 eV", 5960, 700)
    nodes[methane_labeled] = DataFrameNode(methane_labeled, "All states with geometry labels", 6170, 700)
    nodes[methane_representatives] = DataFrameNode(methane_representatives, "All representative states", 6380, 700)
    edges["methane_inclusive_states"] = TransformationEdge(
        "methane_inclusive_states", ("per_ads", "gas_refs"), methane_states,
        "adsorbate_workspace.reaction_states", {},
        "Build reaction states without the general adsE pre-screen",
    )
    edges["methane_inclusive_valid"] = TransformationEdge(
        "methane_inclusive_valid", (methane_states,), methane_valid,
        "rows.filter", {"expression":"rxnE >= -10 and rxnE <= 10"},
        "Keep methane-inclusive reaction energies within ±10 eV",
    )
    edges["methane_inclusive_labels"] = TransformationEdge(
        "methane_inclusive_labels", (methane_valid,), methane_labeled,
        "adsorbate_workspace.comparison_metadata", {},
        "Add geometry labels to methane-inclusive states",
    )
    edges["methane_inclusive_representatives"] = TransformationEdge(
        "methane_inclusive_representatives", (methane_labeled,), methane_representatives,
        "adsorbate_workspace.representative_states", {},
        "Select methane-inclusive representative states",
    )

    sequence_node = "cohort_111_3x3_surface_33_requested_sequence"
    adsorption_selected = "minimum_adsorption_energy_per_adsorbate"
    adsorption_referenced = "referenced_adsorption_energy"
    adsorption_labeled = "minimum_adsorption_energy_with_labels"
    adsorption_with_endpoints = "minimum_adsorption_energy_with_gas_endpoints"
    gas_pathway = "gas_pathway_reaction_energies"
    sequence_ads_node = "cohort_111_3x3_surface_33_adsorption_sequence"
    sequence_pure_node = "cohort_111_3x3_pure_requested_sequence"
    sequence_ads_diff_node = f"{sequence_ads_node}_with_step_differences"
    sequence_pure_diff_node = f"{sequence_pure_node}_with_step_differences"
    sequence_xy = "graph_111_3x3_surface_33_requested_sequence_xy"
    nodes[sequence_node] = DataFrameNode(sequence_node, "111 · 33% · requested sequence", 10500, 620)
    nodes[adsorption_referenced] = DataFrameNode(adsorption_referenced, "Gas-referenced adsorption free energies", 6600, 900)
    nodes[adsorption_selected] = DataFrameNode(adsorption_selected, "Minimum adsorption free energy per adsorbate", 7000, 900)
    nodes[adsorption_labeled] = DataFrameNode(adsorption_labeled, "Minimum adsorption free energies · geometry labels", 7200, 900)
    nodes[adsorption_with_endpoints] = DataFrameNode(adsorption_with_endpoints, "Minimum adsorption free energies · gas endpoints", 7600, 900)
    nodes[gas_pathway] = DataFrameNode(gas_pathway, "Gas pathway reaction energies", 7600, 1020)
    nodes[sequence_ads_node] = DataFrameNode(sequence_ads_node, "111 · 33% · adsorption-energy sequence", 10500, 740)
    nodes[sequence_pure_node] = DataFrameNode(sequence_pure_node, "111 · pure Cu/Ni · adsorption-energy sequence", 10500, 860)
    nodes[sequence_ads_diff_node] = DataFrameNode(sequence_ads_diff_node, "111 · 33% · consecutive energy differences", 10710, 740)
    nodes[sequence_pure_diff_node] = DataFrameNode(sequence_pure_diff_node, "111 · pure Cu/Ni · consecutive energy differences", 10710, 860)
    nodes[sequence_xy] = DataFrameNode(sequence_xy, "Reaction diagram · 111 · 33% requested sequence", 10920, 690)
    edges[f"prepare_{sequence_node}"] = TransformationEdge(
        f"prepare_{sequence_node}", (methane_representatives, "gas_refs"), sequence_node,
        "adsorbate_workspace.ordered_sequence",
        {"surfaces": list(SURFACES_111_33), "sequence": list(REQUESTED_111_33_SEQUENCE)},
        "Prepare requested oxygenate path followed by C → CH → CH2 → CH3 → CH4",
    )
    edges[adsorption_referenced] = TransformationEdge(
        adsorption_referenced, ("ads_stoich", "gas_refs"), adsorption_referenced,
        "adsorbate_workspace.referenced_adsorption_free_energy", {},
        "Reference strict adsorption free energies to balanced CO2/H2/H2O pathway gases",
    )
    edges[adsorption_selected] = TransformationEdge(
        adsorption_selected, (adsorption_referenced,), adsorption_selected,
        "adsorbate_workspace.minimum_adsorption_free_energy_per_adsorbate", {},
        "Keep the lowest referenced adsorption free energy per surface and adsorbate",
    )
    edges[adsorption_labeled] = TransformationEdge(
        adsorption_labeled, (adsorption_selected,), adsorption_labeled,
        "adsorbate_workspace.comparison_metadata", {},
        "Add geometry labels to selected per-adsorbate adsorption free energies",
    )
    edges[adsorption_with_endpoints] = TransformationEdge(
        adsorption_with_endpoints, (adsorption_labeled, "gas_refs"), adsorption_with_endpoints,
        "adsorbate_workspace.pathway_gas_endpoints", {},
        "Materialize CO2 and methanol gas endpoints for each surface",
    )
    edges[gas_pathway] = TransformationEdge(
        gas_pathway, ("gas_refs",), gas_pathway,
        "adsorbate_workspace.gas_pathway_free_energies", {},
        "Calculate gas formation free energies relative to CO2 and H2",
    )
    edges[f"prepare_{sequence_ads_node}"] = TransformationEdge(
        f"prepare_{sequence_ads_node}", (adsorption_labeled, "gas_refs"), sequence_ads_node,
        "adsorbate_workspace.ordered_sequence",
        {"surfaces": list(SURFACES_111_33), "sequence": list(REQUESTED_111_33_SEQUENCE), "energy_column":PLOT_FREE_ENERGY_COLUMN},
        "Prepare four-alloy adsorption-energy sequence",
    )
    edges[f"prepare_{sequence_pure_node}"] = TransformationEdge(
        f"prepare_{sequence_pure_node}", (adsorption_labeled, "gas_refs"), sequence_pure_node,
        "adsorbate_workspace.ordered_sequence",
        {"surfaces": list(PURE_SURFACES_111), "sequence": list(REQUESTED_111_33_SEQUENCE), "energy_column":PLOT_FREE_ENERGY_COLUMN},
        "Prepare matching pure Cu(111) and Ni(111) adsorption-energy pathways",
    )
    difference_parameters = {
        "group_by":"surface_ref_name",
        "order_column":"state_order",
        "value_column":PLOT_FREE_ENERGY_COLUMN,
        "output_column":"next_step_free_energy_difference_eV",
        "align_to":"next",
    }
    edges[f"prepare_{sequence_ads_diff_node}"] = TransformationEdge(
        f"prepare_{sequence_ads_diff_node}", (sequence_ads_node,), sequence_ads_diff_node,
        "rows.grouped_forward_difference", difference_parameters,
        "Materialize next-minus-current adsorption free-energy differences",
    )
    edges[f"prepare_{sequence_pure_diff_node}"] = TransformationEdge(
        f"prepare_{sequence_pure_diff_node}", (sequence_pure_node,), sequence_pure_diff_node,
        "rows.grouped_forward_difference", difference_parameters,
        "Materialize next-minus-current adsorption free-energy differences",
    )
    sequence_config = {
        "node_id": sequence_ads_node, "energy_column": PLOT_FREE_ENERGY_COLUMN,
        "state_order_column": "state_order", "state_label_column": "reaction_state",
        "series_column": "surface_label", "label_column": "calculation_label",
        "font_sizes": {"title":18,"plot_labels":11,"legend":12,"ticks":12,"axis_labels":14},
    }
    edges[f"save_{sequence_xy}"] = TransformationEdge(
        f"save_{sequence_xy}", (sequence_ads_diff_node, sequence_pure_diff_node), sequence_xy, "view.saved_graph",
        {"graph_type":"reaction_diagram","config_version":2,"config":{
            "node_id":sequence_ads_diff_node,
            "series":[
                {"node_id":sequence_ads_diff_node,"x":"state_order","y":PLOT_FREE_ENERGY_COLUMN,"tick_column":"reaction_state","label":"CuGa 33% Ga","color":"#1f77b4","filter_column":"surface_label","filter_value":"CuGa 33% Ga"},
                {"node_id":sequence_ads_diff_node,"x":"state_order","y":PLOT_FREE_ENERGY_COLUMN,"tick_column":"reaction_state","label":"CuZn 33% Zn","color":"#ff7f0e","filter_column":"surface_label","filter_value":"CuZn 33% Zn"},
                {"node_id":sequence_ads_diff_node,"x":"state_order","y":PLOT_FREE_ENERGY_COLUMN,"tick_column":"reaction_state","label":"NiGa 33% Ga","color":"#2ca02c","filter_column":"surface_label","filter_value":"NiGa 33% Ga"},
                {"node_id":sequence_ads_diff_node,"x":"state_order","y":PLOT_FREE_ENERGY_COLUMN,"tick_column":"reaction_state","label":"NiZn 33% Zn","color":"#d62728","filter_column":"surface_label","filter_value":"NiZn 33% Zn"},
                {"node_id":sequence_pure_diff_node,"x":"state_order","y":PLOT_FREE_ENERGY_COLUMN,"tick_column":"reaction_state","label":"Pure Cu(111)","color":"#111827","line_dash":"dash","filter_column":"surface_ref_name","filter_value":"Cu-slabs-111-clean-3x3x4"},
                {"node_id":sequence_pure_diff_node,"x":"state_order","y":PLOT_FREE_ENERGY_COLUMN,"tick_column":"reaction_state","label":"Pure Ni(111)","color":"#6b7280","line_dash":"dash","filter_column":"surface_ref_name","filter_value":"Ni-slabs-111-clean-3x3x4"},
            ],
            "level_half_width":0.25,
            "connect_levels":True,
            "separate_coincident_levels":True,
            "show_step_differences":True,
            "difference_column":"next_step_free_energy_difference_eV",
            "difference_label_layout":"aligned_zero_bands",
            "difference_label_auto_x_values":[1,2,12],
            "plot_preamble":"# Example: fig.update_layout(title='Reaction diagram')",
            "plot_postamble":(
                "for annotation in annotations:\n"
                "    fig.add_annotation(**annotation)"
            ),
            "legend_ncol":6,
            "legend_position":"top_center",
            "font_sizes":sequence_config["font_sizes"],
            "title":"",
            "x_axis_label":"Requested intermediate",
            "y_axis_label":"Adsorption free energy per adsorbate / eV","figure_width":1300,"figure_height":760,
            "export_name":"111_3x3_surface_33_requested_sequence_reaction_diagram.pdf"}},
        "Saved 33% requested-sequence reaction diagram",
    )
    profile_graphs.append({"cohort":"111_3x3_surface_33_requested_sequence","source_nodes":[sequence_node,sequence_ads_diff_node,sequence_pure_diff_node],"graph_nodes":[sequence_xy],"graph_types":["reaction_diagram"]})

    supplementary_node = "cohort_111_shared_supplementary_adsorbates"
    supplementary_graph = "graph_111_shared_supplementary_adsorbates"
    supplementary_surfaces = (*SURFACES_111_33, *PURE_SURFACES_111)
    nodes[supplementary_node] = DataFrameNode(
        supplementary_node,
        "111 · shared unused adsorbates · H/O/OH/COOH",
        10500,
        980,
    )
    nodes[supplementary_graph] = DataFrameNode(
        supplementary_graph,
        "Adsorption free energies · shared H/O/OH/COOH",
        10920,
        980,
    )
    edges[f"prepare_{supplementary_node}"] = TransformationEdge(
        f"prepare_{supplementary_node}",
        ("strict_g", "gas_refs"),
        supplementary_node,
        "adsorbate_workspace.supplementary_adsorbates",
        {"surfaces": list(supplementary_surfaces)},
        "Select lowest strict adsorption free energies for unused adsorbates shared by all six 111 surfaces",
    )
    supplementary_series = [
        {
            "node_id": supplementary_node,
            "x": "state_order",
            "y": PLOT_FREE_ENERGY_COLUMN,
            "tick_column": "reaction_state",
            "label": label,
            "color": color,
            "filter_column": "surface_ref_name",
            "filter_value": surface,
            **({"line_dash": "dash"} if "Pure" in label else {}),
        }
        for surface, label, color in (
            (SURFACES_111_33[0], "CuGa 33% Ga", "#1f77b4"),
            (SURFACES_111_33[1], "CuZn 33% Zn", "#ff7f0e"),
            (SURFACES_111_33[2], "NiGa 33% Ga", "#2ca02c"),
            (SURFACES_111_33[3], "NiZn 33% Zn", "#d62728"),
            (PURE_SURFACES_111[0], "Pure Cu(111)", "#111827"),
            (PURE_SURFACES_111[1], "Pure Ni(111)", "#6b7280"),
        )
    ]
    edges[f"save_{supplementary_graph}"] = TransformationEdge(
        f"save_{supplementary_graph}",
        (supplementary_node,),
        supplementary_graph,
        "view.saved_graph",
        {
            "graph_type": "reaction_diagram",
            "config_version": 2,
            "config": {
                "node_id": supplementary_node,
                "series": supplementary_series,
                "level_half_width": 0.25,
                "connect_levels": False,
                "separate_coincident_levels": True,
                "show_step_differences": False,
                "plot_preamble": "# Example: fig.update_layout(title='Adsorbate comparison')",
                "plot_postamble": "# Example: fig.add_annotation(x=0, y=0, text='label')",
                "legend_ncol": 6,
                "legend_position": "top_center",
                "font_sizes": sequence_config["font_sizes"],
                "title": "",
                "x_axis_label": "Adsorbate",
                "y_axis_label": "Adsorption free energy per adsorbate / eV",
                "figure_width": 1300,
                "figure_height": 650,
                "export_name": "111_shared_H_O_OH_COOH_adsorption_free_energies.pdf",
            },
        },
        "Saved shared supplementary-adsorbate free-energy comparison",
    )
    profile_graphs.append(
        {
            "cohort": "111_shared_supplementary_adsorbates",
            "source_nodes": [supplementary_node],
            "graph_nodes": [supplementary_graph],
            "graph_types": ["reaction_diagram"],
        }
    )

    plus_o_states = {
        "CO* + H2O(g)": {"label": "CO* + O*", "oxygen_multiplier": 1},
        "HCO* + H2O(g)": {"label": "HCO* + O*", "oxygen_multiplier": 1},
        "H2CO* + H2O(g)": {"label": "H₂CO* + O*", "oxygen_multiplier": 1},
        "CH3O* + H2O(g)": {"label": "H₃CO* + O*", "oxygen_multiplier": 1},
        "H3COH(g)": {"label": "H₃COH(g) + H₂O(g)", "oxygen_multiplier": 0},
        "C* + 2 H2O(g)": {"label": "C* + 2 O*", "oxygen_multiplier": 2},
        "CH* + 2 H2O(g)": {"label": "CH* + 2 O*", "oxygen_multiplier": 2},
        "CH2* + 2 H2O(g)": {"label": "CH₂* + 2 O*", "oxygen_multiplier": 2},
        "CH3* + 2 H2O(g)": {"label": "CH₃* + 2 O*", "oxygen_multiplier": 2},
    }
    plus_o_alloy = "cohort_111_3x3_surface_33_requested_sequence_plus_o"
    plus_o_pure = "cohort_111_3x3_pure_requested_sequence_plus_o"
    plus_o_alloy_diff = f"{plus_o_alloy}_with_step_differences"
    plus_o_pure_diff = f"{plus_o_pure}_with_step_differences"
    plus_o_graph = "graph_111_requested_sequence_plus_o"
    for node_id, label, y in (
        (plus_o_alloy, "111 · 33% · requested sequence PlusO", 1100),
        (plus_o_pure, "111 · pure Cu/Ni · requested sequence PlusO", 1220),
        (plus_o_alloy_diff, "111 · 33% · PlusO consecutive differences", 1100),
        (plus_o_pure_diff, "111 · pure Cu/Ni · PlusO consecutive differences", 1220),
    ):
        nodes[node_id] = DataFrameNode(node_id, label, 10500 if "differences" not in label else 10710, y)
    nodes[plus_o_graph] = DataFrameNode(
        plus_o_graph, "Reaction diagram · 111 · requested sequence PlusO", 10920, 1160
    )
    plus_o_parameters = {
        "states": plus_o_states,
        "energy_column": PLOT_FREE_ENERGY_COLUMN,
    }
    edges[f"prepare_{plus_o_alloy}"] = TransformationEdge(
        f"prepare_{plus_o_alloy}",
        (sequence_ads_node, supplementary_node),
        plus_o_alloy,
        "adsorbate_workspace.add_matched_oxygen_free_energy",
        plus_o_parameters,
        "Add same-surface O* free energy to one-oxygen alloy adsorbates",
    )
    edges[f"prepare_{plus_o_pure}"] = TransformationEdge(
        f"prepare_{plus_o_pure}",
        (sequence_pure_node, supplementary_node),
        plus_o_pure,
        "adsorbate_workspace.add_matched_oxygen_free_energy",
        plus_o_parameters,
        "Add same-surface O* free energy to one-oxygen pure-metal adsorbates",
    )
    edges[f"prepare_{plus_o_alloy_diff}"] = TransformationEdge(
        f"prepare_{plus_o_alloy_diff}", (plus_o_alloy,), plus_o_alloy_diff,
        "rows.grouped_forward_difference", difference_parameters,
        "Materialize PlusO alloy pathway differences",
    )
    edges[f"prepare_{plus_o_pure_diff}"] = TransformationEdge(
        f"prepare_{plus_o_pure_diff}", (plus_o_pure,), plus_o_pure_diff,
        "rows.grouped_forward_difference", difference_parameters,
        "Materialize PlusO pure-metal pathway differences",
    )
    plus_o_series = []
    for series in edges[f"save_{sequence_xy}"].parameters["config"]["series"]:
        updated = dict(series)
        updated["node_id"] = (
            plus_o_pure_diff if series["node_id"] == sequence_pure_diff_node else plus_o_alloy_diff
        )
        plus_o_series.append(updated)
    plus_o_config = dict(edges[f"save_{sequence_xy}"].parameters["config"])
    plus_o_config.update(
        {
            "node_id": plus_o_alloy_diff,
            "series": plus_o_series,
            "export_name": "111_requested_sequence_PlusO_reaction_diagram.pdf",
        }
    )
    edges[f"save_{plus_o_graph}"] = TransformationEdge(
        f"save_{plus_o_graph}",
        (plus_o_alloy_diff, plus_o_pure_diff),
        plus_o_graph,
        "view.saved_graph",
        {"graph_type": "reaction_diagram", "config_version": 2, "config": plus_o_config},
        "Saved PlusO requested-sequence reaction diagram",
    )
    profile_graphs.append(
        {
            "cohort": "111_requested_sequence_plus_o",
            "source_nodes": [plus_o_alloy_diff, plus_o_pure_diff],
            "graph_nodes": [plus_o_graph],
            "graph_types": ["reaction_diagram"],
        }
    )

    metal_comparisons = {
        "cuga": ("CuGa − Cu", "Cu-slabs-111-Ga-surface-3x3x4-3-a", "Cu-slabs-111-clean-3x3x4"),
        "cuzn": ("CuZn − Cu", "Cu-slabs-111-Zn-surface-3x3x4-3-a", "Cu-slabs-111-clean-3x3x4"),
        "niga": ("NiGa − Ni", "Ni-slabs-111-Ga-surface-3x3x4-3-a", "Ni-slabs-111-clean-3x3x4"),
        "nizn": ("NiZn − Ni", "Ni-slabs-111-Zn-surface-3x3x4-3-a", "Ni-slabs-111-clean-3x3x4"),
    }
    pathway_nodes: dict[str, str] = {}

    def pathway_node(surface: str, position: int) -> str:
        if surface in pathway_nodes:
            return pathway_nodes[surface]
        slug = surface.replace("-", "_").lower()
        base = f"pathway_{slug}_adsorbates"
        start = f"{base}_with_start"
        methanol = f"{base}_with_methanol"
        final = f"{base}_complete"
        nodes[base] = DataFrameNode(base, f"Adsorbate path · {surface}", 9200, 1100 + position * 90)
        nodes[start] = DataFrameNode(start, f"Path + CO2/H2 · {surface}", 9500, 1100 + position * 90)
        nodes[methanol] = DataFrameNode(methanol, f"Path + methanol · {surface}", 9800, 1100 + position * 90)
        nodes[final] = DataFrameNode(final, f"Complete path · {surface}", 10100, 1100 + position * 90)
        edges[f"prepare_{base}"] = TransformationEdge(
            f"prepare_{base}", (adsorption_labeled,), base,
            "adsorbate_workspace.surface_reaction_energy_path",
            {"surface_ref_name":surface,"energy_column":PLOT_FREE_ENERGY_COLUMN}, "Prepare plot-only adsorbate reaction free energies",
        )
        common = {"column_mapping":{"Reaction energy":"Reaction energy"}}
        edges[f"append_{start}"] = TransformationEdge(
            f"append_{start}", (base, gas_pathway), start, "rows.append_selected_row",
            {**common,"selector_column":"gas_state","selector_value":"CO2_H2","literal_values":{"Adsorbate":"CO2(g)+H2(g)","state_order":0},"position":"start"},
            "Append CO2/H2 start row",
        )
        edges[f"append_{methanol}"] = TransformationEdge(
            f"append_{methanol}", (start, gas_pathway), methanol, "rows.append_selected_row",
            {**common,"selector_column":"gas_state","selector_value":"H3COH_H2O","literal_values":{"Adsorbate":"H3COH(g) + H2O","state_order":6},"position":"end"},
            "Append methanol formation row",
        )
        edges[f"append_{final}"] = TransformationEdge(
            f"append_{final}", (methanol, gas_pathway), final, "rows.append_selected_row",
            {**common,"selector_column":"gas_state","selector_value":"CO2_H2","literal_values":{"Adsorbate":"CO2(g)+H2(g)","state_order":7},"position":"end"},
            "Append CO2/H2 return row",
        )
        pathway_nodes[surface] = base
        return base

    for position, (slug, (title, alloy_surface, metal_surface)) in enumerate(metal_comparisons.items()):
        alloy_path = pathway_node(alloy_surface, position * 2)
        metal_path = pathway_node(metal_surface, position * 2 + 1)
        difference_node = f"{slug}_minus_pure_metal_reaction_energies"
        nodes[difference_node] = DataFrameNode(
            difference_node, f"Reaction-free-energy difference · {title}", 10800, 620 + position * 120
        )
        edges[f"calculate_{difference_node}"] = TransformationEdge(
            f"calculate_{difference_node}", (alloy_path, metal_path), difference_node,
            "rows.matched_difference",
            {"on":["Adsorbate", "state_order"], "left_value":"Reaction energy", "right_value":"Reaction energy", "output":"Reaction energy"},
            f"Calculate matched {title} reaction-free-energy differences",
        )
        difference_start = f"{difference_node}_with_start"
        difference_methanol = f"{difference_node}_with_methanol"
        nodes[difference_start] = DataFrameNode(
            difference_start, f"Difference + CO2/H2 start · {title}", 10900, 620 + position * 120
        )
        nodes[difference_methanol] = DataFrameNode(
            difference_methanol, f"Difference + methanol energy · {title}", 11000, 620 + position * 120
        )
        difference_common = {"column_mapping":{"Reaction energy":"Reaction energy"}}
        edges[f"append_{difference_start}"] = TransformationEdge(
            f"append_{difference_start}", (difference_node, gas_pathway), difference_start,
            "rows.append_selected_row",
            {**difference_common,"selector_column":"gas_state","selector_value":"CO2_H2","literal_values":{"Adsorbate":"CO2(g)+H2(g)","state_order":0},"position":"start"},
            "Append zero-energy CO2/H2 start after alloy-minus-metal subtraction",
        )
        edges[f"append_{difference_methanol}"] = TransformationEdge(
            f"append_{difference_methanol}", (difference_start, gas_pathway), difference_methanol,
            "rows.append_selected_row",
            {**difference_common,"selector_column":"gas_state","selector_value":"H3COH_H2O","literal_values":{"Adsorbate":"H3COH(g) + H2O","state_order":6},"position":"end"},
            "Append absolute methanol-plus-water formation energy",
        )
        waterfall_node = f"{difference_node}_waterfall_values"
        nodes[waterfall_node] = DataFrameNode(
            waterfall_node, f"Plotly waterfall values · {title}", 11100, 620 + position * 120
        )
        edges[f"prepare_{waterfall_node}"] = TransformationEdge(
            f"prepare_{waterfall_node}", (difference_methanol,), waterfall_node,
            "plot.prepare_waterfall_levels",
            {"x_column":"Adsorbate", "level_column":"Reaction energy"},
            "Materialize Plotly x, y, measure, and level columns",
        )
        graph_id = f"graph_{slug}_vs_pure_metal_waterfall"
        nodes[graph_id] = DataFrameNode(graph_id, f"Waterfall · {title}", 11400, 620 + position * 120)
        edges[f"save_{graph_id}"] = TransformationEdge(
            f"save_{graph_id}", (waterfall_node,), graph_id,
            "view.saved_graph",
            {"graph_type":"waterfall","config_version":3,"config":{
                "x_column":"waterfall_x", "y_column":"waterfall_y", "measure_column":"waterfall_measure",
                "column_bindings":{"text":"waterfall_text"},
                "trace_kwargs":{"name":title, "base":0, "textposition":"outside"},
                "layout_kwargs":{"title":f"{title} · reaction-free-energy difference", "xaxis":{"title":{"text":"Adsorbate state","font":{"size":19}}}, "yaxis":{"title":{"text":"Adsorbate","font":{"size":19}}}, "template":"plotly_white", "width":1100, "height":700},
                "export_name":f"{slug}_vs_pure_metal_adsorption_waterfall.pdf",
            }},
            f"Saved paired reaction pathways: {title}",
        )
        profile_graphs.append({"cohort":f"{slug}_vs_pure_metal","source_nodes":[waterfall_node],"graph_nodes":[graph_id],"graph_types":["waterfall"]})

    for position, (state, slug) in enumerate(STATE_SLUGS.items()):
        node_id = f"adsorbate_{slug}_all_calculations"
        comparison_graph_id = f"graph_adsorbate_{slug}_comparison"
        x = 15000 + (position % 2) * 900
        y = 120 + (position // 2) * 230
        nodes[node_id] = DataFrameNode(node_id, f"All calculations · {state}", x, y)
        nodes[comparison_graph_id] = DataFrameNode(
            comparison_graph_id, f"Bars · all {state}", x + 420, y
        )
        bar_code = (
            "def transform(df):\n"
            "    from onepiece.adsorbate_workspace import prepare_adsorbate_calculation_bars\n"
            f"    return prepare_adsorbate_calculation_bars(df, reaction_state={state!r}, "
            "maximum_surfaces_per_panel=4)\n"
        )
        edges[f"prepare_{node_id}"] = TransformationEdge(
            f"prepare_{node_id}", (adsorption_labeled,), node_id,
            "python.function", {"code": bar_code},
            f"Prepare every valid {state} calculation in geometry-safe panels",
        )
        edges[f"save_{comparison_graph_id}"] = TransformationEdge(
            f"save_{comparison_graph_id}", (node_id,), comparison_graph_id,
            "view.saved_graph",
            {
                "graph_type": "adsorbate_comparison",
                "config_version": 2,
                "config": {
                    "node_id": node_id,
                    "title": f"Minimum {state} adsorption free energies · geometry-equivalent panels",
                    "energy_column": PLOT_FREE_ENERGY_COLUMN,
                    "series_column": "surface_label",
                    "export_name": f"adsorbate_{slug}_comparison.pdf",
                    "font_sizes": {
                        "title": 16,
                        "plot_labels": 11,
                        "legend": 10,
                        "ticks": 10,
                        "axis_labels": 12,
                    },
                },
            },
            "Saved all-calculation geometry-panel bar chart",
        )
        adsorbate_graphs.append(
            {
                "state": state,
                "source_node": node_id,
                "graph_nodes": [comparison_graph_id],
                "graph_types": ["adsorbate_comparison"],
            }
        )
    declaration = graph_to_dict(nodes, edges)
    migration = migrate_v1_graph(declaration)
    if migration.blocked_edges:
        raise ValueError(f"Unregistered operations remain: {list(migration.blocked_edges)}")
    graph = _graph_paths_only(
        migration.graph,
        retained_nodes=("all_data__atomic_frame",),
    )
    registry = onepiece_operation_registry()
    graph.validate(registry)
    executor = DataFrameExecutor(registry)
    executor.set_root("all_data", root)
    executor.execute_all(graph)

    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    data = target.with_suffix(".h5")
    frames = {node_id: pd.DataFrame(frame) for node_id, frame in executor.frames.items()}
    _write_snapshot_hdf(data, frames)
    root_fingerprints = {"all_data": dataframe_snapshot_fingerprint(frames["all_data"])}
    payload = {
        "format": "onepiece-dataframe-workbench-v2",
        "nodes": [asdict(node) for node in graph.nodes.values()],
        "edges": [asdict(edge) for edge in graph.edges.values()],
        "views": [asdict(view) for view in graph.views.values()],
        "snapshot_nodes": ["all_data"],
        "materialized_nodes": [node_id for node_id in graph.nodes if node_id != "all_data"],
        "materialization_fingerprint": materialization_fingerprint(graph, registry),
        "root_fingerprints": root_fingerprints,
        "materialization_keys": materialization_keys(graph, registry, root_fingerprints),
        "materialization_policy": "run_all_graphs_per_node_cache_v1",
        "data_file": data.name,
        "data_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "generator": "scripts/create_adsorbate_reaction_workbench.py",
        "asset_metadata": {"source":str(source.resolve()),"source_key":"df","temperature_K":temperature_K,"source_rows":len(root),"source_columns":list(SOURCE_COLUMNS),"reaction_reference_zero":"CO2(g) + 3 H2(g) + *","entropy_policy":"adsorbate and gas rows require strict thermochemistry; no adsorbate E fallback and no zero fill","clean_surface_energy_policy":"use strict G when available, otherwise explicitly recorded electronic_E_clean_slab cancellation approximation","clean_surface_rule":"unique nearest Path ancestor classified as surface","calculation_exclusions":["CI","COPT","Ovac","H_min_distance","Ox surface oxygen","GaO3 surface modifier"],"adsorbate_natoms":DEFAULT_ADSORBATE_NATOMS,"multiplicity_policy":"C/H/O row-minus-reference ratios must be equal positive integers","maximum_reasonable_adsE_eV":-10.0,"reaction_energy_range_eV":[-10.0,10.0],"alloy_comparison_limit":4,"geometry_rule":"one hkl, supercell, and alloy type per adsorbate subplot; split after four surfaces","alloy_cohorts":COHORT_SPECS,"graph_policy":"only DataFrame paths required by saved views are retained; views consume prepared terminal DataFrames as-is","saved_profile_graphs":profile_graphs,"saved_adsorbate_graphs":adsorbate_graphs},
        "asset_summary": {"dataframe_nodes":len(graph.nodes),"operations":len(graph.edges),"saved_views":len(graph.views),"materialized_frames":len(frames)},
    }
    target.write_text(json.dumps(payload,indent=2),encoding="utf-8")
    return {"source_rows":len(root),"nodes":len(graph.nodes),"edges":len(graph.edges),"views":len(graph.views)}

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--temperature-k", type=float, default=500.0)
    args = parser.parse_args()
    print(build_workspace(args.source, args.target, args.temperature_k))


if __name__ == "__main__":
    main()
