"""Create the four-alloy OnePiece Studio DataFrame workspace."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from onepiece_studio.desktop_project import _write_snapshot_hdf

from onepiece.alloy_energies import (
    OXIDE_RESERVOIR_COLUMNS,
    SURFACE_REFERENCE_COLUMNS,
    add_surface_reference_columns,
    elemental_energy_row_from_smallest_bulk_and_gases,
    elemental_reservoir_table_from_rows,
    evaluate_symbolic_column,
    oxide_reservoir_table_from_rows,
    pure_cluster_reference_table,
)
from onepiece.ase_analysis import LAYER_COUNT_DEFAULT_PARAMETERS
from onepiece.dataframe_graph import (
    DataFrameNode,
    TransformationEdge,
    execute_operation,
    graph_to_dict,
)
from onepiece.dftdataframe_import import drop_redundant_calculation_path_columns
from onepiece.sources import read_dataset_path
from onepiece.workspace_columns import canonicalize_alloy_workspace_columns

ELEMENT_COLUMNS = ("Al", "C", "Ca", "Cu", "Ga", "H", "K", "Mg", "N", "Na", "Ni", "O", "Zn")
ALLOWED_METALS = ("Cu", "Ni", "Zn", "Ga")
ALLOY_PAIRS = {
    "CuZn": ("Cu", "Zn"),
    "NiZn": ("Ni", "Zn"),
    "CuGa": ("Cu", "Ga"),
    "NiGa": ("Ni", "Ga"),
}
SURFACE_FACETS = {
    "111": "Path.str.contains('/111/', case=False, regex=False)",
    "211": (
        "Path.str.contains('/211/', case=False, regex=False) "
        "or Path.str.contains('/211_hk/', case=False, regex=False)"
    ),
    "100": "Path.str.contains('/100/', case=False, regex=False)",
    "110": "Path.str.contains('/110/', case=False, regex=False)",
}
CATEGORIES = {
    "bulk": {
        "label": "Bulk",
        "expression": (
            "Path.str.contains('/bulk', case=False, regex=False) "
            "and not Path.str.contains('/cluster/', case=False, regex=False) "
            "and not Path.str.contains('/slabs/', case=False, regex=False) "
            "and not Path.str.contains('/symmetricslab/', case=False, regex=False)"
        ),
        "definition": "Bulk paths, excluding cluster and surface path families",
    },
    "cluster": {
        "label": "Clusters",
        "expression": "Path.str.contains('/cluster/', case=False, regex=False)",
        "definition": "Paths in a /cluster/ calculation family",
    },
    "surfaces": {
        "label": "Surfaces",
        "expression": (
            "Path.str.contains('/slabs/', case=False, regex=False) "
            "or Path.str.contains('/symmetricslab/', case=False, regex=False)"
        ),
        "definition": "Paths in /slabs/ or /symmetricslab/ calculation families",
    },
}
ANALYSIS_COLUMNS = (
    "Name",
    "Formula",
    "E",
    "fmax",
    "natoms",
    "Cu",
    "Ni",
    "Zn",
    "Ga",
    "Path",
    "struc",
    "ka",
    "kb",
    "kc",
)
FREE_ENERGY_ANALYSIS_COLUMNS = (*ANALYSIS_COLUMNS, "Free_G")
CHARGE_INPUT_COLUMNS = (
    "integrated_electron_populations",
    "charge_source_used",
)
THERMOCHEMISTRY_INPUT_COLUMNS = ("S_trans", "S_rot", "S_vib")
PROCESSING_COLUMNS = (
    *ANALYSIS_COLUMNS,
    *CHARGE_INPUT_COLUMNS,
    *THERMOCHEMISTRY_INPUT_COLUMNS,
)
WORKSPACE_SOURCE_COLUMNS = tuple(
    dict.fromkeys((*PROCESSING_COLUMNS, *ELEMENT_COLUMNS))
)
REQUIRED_SOURCE_COLUMNS = tuple(
    dict.fromkeys(
        (
            *(column for column in ANALYSIS_COLUMNS if column not in {"ka", "kb", "kc"}),
            *ELEMENT_COLUMNS,
        )
    )
)
FILTER_DISPLAY_COLUMNS = (
    "Name",
    "Formula",
    "E",
    "Cu",
    "Ni",
    "Zn",
    "Ga",
    "Al",
    "C",
    "Ca",
    "H",
    "K",
    "Mg",
    "N",
    "Na",
    "O",
    "Path",
)
LAYER_COUNT_PARAMETERS = {
    **LAYER_COUNT_DEFAULT_PARAMETERS,
}
FACET_LAYER_MAX_CLUSTERS = {"111": 12, "211": 9, "100": 11, "110": 12}
LAYOUT_X = {
    "root": 80,
    "allowed": 500,
    "analysis": 920,
    "category": 2180,
    "alloy": 3020,
    "descriptor_1": 3440,
    "descriptor_2": 3860,
    "descriptor_3": 4280,
    "descriptor_4": 4700,
    "terminal": 5120,
    "surface_result": 5540,
}
GLOBAL_GCN_PARAMETERS = {
    "structure_column": "struc",
    "cutoff": 3.0,
    "cutoff_scale": 1.2,
    "skin": 0.0,
    "max_coordination": 12.0,
    "column_template": "average_{element}_GCN",
}
GLOBAL_BADER_PARAMETERS = {
    "structure_column": "struc",
    "population_column": "integrated_electron_populations",
    "source_column": "charge_source_used",
    "required_source": "acf",
    "valence_electrons": {
        "Al": 3.0,
        "C": 4.0,
        "Ca": 8.0,
        "Cu": 11.0,
        "Ga": 3.0,
        "H": 1.0,
        "K": 7.0,
        "Mg": 2.0,
        "N": 5.0,
        "Na": 1.0,
        "Ni": 10.0,
        "O": 6.0,
        "Zn": 12.0,
    },
    "column_template": "average_{element}_Bader_charge_e",
}
BULK_REFERENCE_NAMES = {
    "Cu": "Cu-bulk-Cu32",
    "Ni": "Ni-bulk-spin-bulk-ISIF7-notcubic",
    "Zn": "Zn-bulk",
    "Ga": "Ga-bulk-nospin-fcc",
}
OXIDE_REFERENCE_DEFINITIONS = {
    "Zn": {"name": "ZnO-bulk", "modifier_atoms": 1, "oxygen_atoms": 1},
    "Ga": {
        "name": "Ga2O3-bulk-mp-886",
        "modifier_atoms": 2,
        "oxygen_atoms": 3,
    },
}
SURFACE_ALLOYING_SYMBOLIC_COLUMN = "surface_alloying_energy_symbolic_eV_per_modifier"
SURFACE_ALLOYING_SYMBOLIC_AREA_COLUMN = "surface_alloying_energy_symbolic_eV_per_A2"
SURFACE_ALLOYING_EVALUATED_COLUMN = (
    "surface_alloying_energy_H2O_H2_eV_per_modifier"
)
SURFACE_ALLOYING_FREE_G_COLUMN = (
    "surface_alloying_free_energy_symbolic_eV_per_modifier"
)
SURFACE_ALLOYING_FREE_G_T0_COLUMN = (
    "surface_alloying_free_energy_T0_eV_per_modifier"
)
SURFACE_ALLOYING_PYTHON_CODE = '''def transform(calculations, elemental_reservoirs, oxide_reservoirs):
    import numpy as np
    import sympy as sp

    result = calculations.copy()
    mu_O = sp.Symbol("mu_O")
    chemical_potentials = {
        str(row["species"]): float(row["energy_eV_per_atom"])
        for _, row in elemental_reservoirs.iterrows()
    }
    for _, row in oxide_reservoirs.iterrows():
        modifier = str(row["modifier"])
        a = float(row["modifier_atoms_per_formula"])
        b = float(row["oxygen_atoms_per_formula"])
        chemical_potentials[modifier] = (
            sp.Float(row["oxide_energy_eV_per_formula"]) - sp.Float(b) * mu_O
        ) / sp.Float(a)

    references = {}
    for _, row in calculations.iterrows():
        references.setdefault(str(row["Name"]), row)

    values = []
    per_area_values = []
    for _, row in calculations.iterrows():
        reference = references.get(str(row["surface_reference_name"]))
        modifier_count = float(row["Ga"] + row["Zn"])
        if reference is None or modifier_count <= 0:
            values.append(np.nan)
            per_area_values.append(np.nan)
            continue
        value = sp.Float(float(row["E"]) - float(reference["E"]))
        valid = True
        for element in ("Cu", "Ni", "Zn", "Ga"):
            delta = float(row[element]) - float(reference[element])
            if not np.isclose(delta, 0.0):
                if element not in chemical_potentials:
                    valid = False
                    break
                value -= sp.Float(delta) * chemical_potentials[element]
        if valid:
            structure = row.get("struc")
            try:
                area = float(np.linalg.norm(np.cross(
                    structure.cell.array[0], structure.cell.array[1]
                )))
            except (AttributeError, TypeError, ValueError, IndexError):
                area = float("nan")
            values.append(value / sp.Float(modifier_count))
            per_area_values.append(
                value / sp.Float(area) if np.isfinite(area) and area > 0 else np.nan
            )
        else:
            values.append(np.nan)
            per_area_values.append(np.nan)

    result["surface_alloying_energy_symbolic_eV_per_modifier"] = values
    result["surface_alloying_energy_symbolic_eV_per_A2"] = per_area_values
    return result
'''

SURFACE_ALLOYING_FREE_G_PYTHON_CODE = '''def transform(calculations, elemental_reservoirs, oxide_reservoirs, gas_free_energies):
    import numpy as np
    import sympy as sp

    result = calculations.copy()
    chemical_potentials = {
        str(row["species"]): sp.Float(row["energy_eV_per_atom"])
        for _, row in elemental_reservoirs.iterrows()
    }
    gas_lookup = {
        str(row["Name"]): row["Free_G"] for _, row in gas_free_energies.iterrows()
    }
    mu_O = sp.sympify(gas_lookup["gasphases-H2O"]) - sp.sympify(
        gas_lookup["gasphases-H2"]
    )
    for _, row in oxide_reservoirs.iterrows():
        modifier = str(row["modifier"])
        a = sp.Float(row["modifier_atoms_per_formula"])
        b = sp.Float(row["oxygen_atoms_per_formula"])
        chemical_potentials[modifier] = (
            sp.Float(row["oxide_energy_eV_per_formula"]) - b * mu_O
        ) / a

    references = {}
    for _, row in calculations.iterrows():
        references.setdefault(str(row["Name"]), row)

    values = []
    for _, row in calculations.iterrows():
        reference = references.get(str(row["surface_reference_name"]))
        modifier_count = float(row["Ga"] + row["Zn"])
        row_free_g = row.get("Free_G")
        reference_free_g = None if reference is None else reference.get("Free_G")
        if (
            reference is None
            or modifier_count <= 0
            or not isinstance(row_free_g, sp.Basic)
            or not isinstance(reference_free_g, sp.Basic)
        ):
            values.append(np.nan)
            continue
        value = sp.sympify(row_free_g) - sp.sympify(reference_free_g)
        valid = True
        for element in ("Cu", "Ni", "Zn", "Ga"):
            delta = float(row[element]) - float(reference[element])
            if not np.isclose(delta, 0.0):
                if element not in chemical_potentials:
                    valid = False
                    break
                value -= sp.Float(delta) * chemical_potentials[element]
        values.append(sp.simplify(value / sp.Float(modifier_count)) if valid else np.nan)

    result["surface_alloying_free_energy_symbolic_eV_per_modifier"] = values
    return result
'''


def _positive(column: str) -> str:
    return f"{column}.fillna(0) > 0"


def _zero(column: str) -> str:
    return f"{column}.fillna(0) == 0"


def allowed_only_expression() -> str:
    present = " + ".join(f"{column}.fillna(0)" for column in ALLOWED_METALS)
    disallowed = [column for column in ELEMENT_COLUMNS if column not in ALLOWED_METALS]
    return " and ".join(
        [
            f"({present}) > 0",
            *(_zero(column) for column in disallowed),
            "not Name.str.contains('XANES', case=False, regex=False, na=False)",
        ]
    )


def alloy_expression(first: str, second: str) -> str:
    absent = [column for column in ALLOWED_METALS if column not in {first, second}]
    return " and ".join(
        [_positive(first), _positive(second), *(_zero(column) for column in absent)]
    )


def build_workspace(source: Path, target: Path) -> dict[str, int]:
    frame = drop_redundant_calculation_path_columns(read_dataset_path(source, key="df"))
    missing = sorted(set(REQUIRED_SOURCE_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Source is missing required workspace columns: {missing}")
    for column in (*CHARGE_INPUT_COLUMNS, *THERMOCHEMISTRY_INPUT_COLUMNS):
        if column not in frame.columns:
            frame[column] = None
    frame = frame.loc[
        :, [column for column in WORKSPACE_SOURCE_COLUMNS if column in frame.columns]
    ].copy()

    nodes = {
        "all_data": DataFrameNode(
            "all_data",
            "All Chapter 3 calculations",
            LAYOUT_X["root"],
            230,
            f"Materialized from {source.resolve()} key /df",
            FILTER_DISPLAY_COLUMNS,
        ),
        "allowed_metals": DataFrameNode(
            "allowed_metals",
            "Only Cu, Ni, Zn or Ga",
            LAYOUT_X["allowed"],
            230,
            "At least one allowed metal; every other materialized element count is zero",
            FILTER_DISPLAY_COLUMNS,
        ),
        "analysis_columns": DataFrameNode(
            "analysis_columns",
            "Alloy analysis columns",
            LAYOUT_X["analysis"],
            230,
            "Purposeful scientific, provenance, and structure columns for this workflow",
            ANALYSIS_COLUMNS,
        ),
        "gas_phases": DataFrameNode(
            "gas_phases",
            "Gas phases",
            LAYOUT_X["allowed"],
            0,
            "Gas-phase rows selected with the OnePiece thermochemistry classifier",
            ("Name", "Formula", "E", "Path"),
        ),
        "gas_free_energy": DataFrameNode(
            "gas_free_energy",
            "Gas phases + Free_G",
            LAYOUT_X["analysis"],
            0,
            "Symbolic gas free energy Free_G = E - T*(S_trans + S_rot + S_vib)",
            ("Name", "Formula", "E", "Free_G", "Path"),
        ),
        "analysis_free_g": DataFrameNode(
            "analysis_free_g",
            "Alloy analysis + adsorption Free_G",
            LAYOUT_X["analysis"],
            110,
            "Symbolic adsorption free energy Free_G = E - T*S_vib",
            (*ANALYSIS_COLUMNS, "Free_G"),
        ),
        "analysis_free_g_with_gases": DataFrameNode(
            "analysis_free_g_with_gases",
            "Analyzed rows + gas Free_G rows",
            1130,
            110,
            "Adsorption and gas rows combined after their respective Free_G operations",
        ),
        "analysis_free_g_gcn": DataFrameNode(
            "analysis_free_g_gcn",
            "Alloy analysis + Free_G + average GCN",
            1340,
            110,
            "Average generalized coordination number for each present element",
        ),
        "analysis_free_g_gcn_bader": DataFrameNode(
            "analysis_free_g_gcn_bader",
            "Alloy analysis + Free_G + GCN + Bader",
            1760,
            110,
            "Average ACF-derived Bader charge for each present element",
        ),
    }
    edges: dict[str, TransformationEdge] = {}
    frames = {"all_data": frame}

    allowed_parameters = {"expression": allowed_only_expression()}
    allowed, _ = execute_operation("rows.filter", [frame], allowed_parameters)
    frames["allowed_metals"] = allowed
    edges["filter_allowed_metals"] = TransformationEdge(
        "filter_allowed_metals",
        ("all_data",),
        "allowed_metals",
        "rows.filter",
        allowed_parameters,
        "Keep Cu/Ni/Zn/Ga rows; exclude XANES",
    )

    select_parameters = {
        "keep": [column for column in PROCESSING_COLUMNS if column in allowed.columns]
    }
    analysis, _ = execute_operation("columns.select", [allowed], select_parameters)
    frames["analysis_columns"] = analysis
    edges["select_analysis_columns"] = TransformationEdge(
        "select_analysis_columns",
        ("allowed_metals",),
        "analysis_columns",
        "columns.select",
        select_parameters,
        "Select analysis columns",
    )

    gas_parameters: dict[str, object] = {}
    gas_phases, _ = execute_operation(
        "rows.filter_gas_phases", [frame], gas_parameters
    )
    frames["gas_phases"] = gas_phases
    edges["filter_gas_phases"] = TransformationEdge(
        "filter_gas_phases",
        ("all_data",),
        "gas_phases",
        "rows.filter_gas_phases",
        gas_parameters,
        "Filter gas phases",
    )
    gas_free_parameters = {
        "energy_column": "E",
        "entropy_columns": ["S_trans", "S_rot", "S_vib"],
        "output_column": "Free_G",
        "overwrite": False,
    }
    gas_free_energy, _ = execute_operation(
        "thermochemistry.gas_free_energy", [gas_phases], gas_free_parameters
    )
    frames["gas_free_energy"] = gas_free_energy
    edges["calculate_gas_free_energy"] = TransformationEdge(
        "calculate_gas_free_energy",
        ("gas_phases",),
        "gas_free_energy",
        "thermochemistry.gas_free_energy",
        gas_free_parameters,
        "Calculate gas free energy",
    )
    exact_gas_rows = {
        name: frame.loc[frame["Name"].astype(str).eq(name)].iloc[0]
        for name in ("gasphases-H2", "gasphases-H2O")
        if len(frame.loc[frame["Name"].astype(str).eq(name)]) == 1
    }
    if set(exact_gas_rows) != {"gasphases-H2", "gasphases-H2O"}:
        raise ValueError(
            "The workspace requires exactly named gasphases-H2 and gasphases-H2O rows"
        )
    mu_o_electronic = float(exact_gas_rows["gasphases-H2O"]["E"]) - float(
        exact_gas_rows["gasphases-H2"]["E"]
    )
    adsorption_free_parameters = {
        "energy_column": "E",
        "entropy_column": "S_vib",
        "output_column": "Free_G",
        "overwrite": False,
        "missing_entropy_policy": "zero",
    }
    analysis_free_g, _ = execute_operation(
        "thermochemistry.adsorption_free_energy",
        [analysis],
        adsorption_free_parameters,
    )
    frames["analysis_free_g"] = analysis_free_g
    edges["calculate_adsorption_free_energy"] = TransformationEdge(
        "calculate_adsorption_free_energy",
        ("analysis_columns",),
        "analysis_free_g",
        "thermochemistry.adsorption_free_energy",
        adsorption_free_parameters,
        "Calculate adsorption free energy",
    )
    analysis_free_g_with_gases, _ = execute_operation(
        "frames.concat",
        [analysis_free_g, gas_free_energy],
        {"axis": 0, "ignore_index": True, "join": "outer", "drop_duplicate_names": True},
    )
    frames["analysis_free_g_with_gases"] = analysis_free_g_with_gases
    edges["combine_free_energy_rows"] = TransformationEdge(
        "combine_free_energy_rows",
        ("analysis_free_g", "gas_free_energy"),
        "analysis_free_g_with_gases",
        "frames.concat",
        {"axis": 0, "ignore_index": True, "join": "outer", "drop_duplicate_names": True},
        "Combine adsorption and gas Free_G rows",
    )
    analysis_gcn, _ = execute_operation(
        "structures.element_average_gcn",
        [analysis_free_g_with_gases],
        GLOBAL_GCN_PARAMETERS,
    )
    global_gcn_columns = tuple(
        column
        for column in analysis_gcn.columns
        if str(column).startswith("average_") and str(column).endswith("_GCN")
    )
    nodes["analysis_free_g_gcn"] = replace(
        nodes["analysis_free_g_gcn"],
        display_columns=(*FREE_ENERGY_ANALYSIS_COLUMNS, *global_gcn_columns),
    )
    frames["analysis_free_g_gcn"] = analysis_gcn
    edges["calculate_analysis_average_gcn"] = TransformationEdge(
        "calculate_analysis_average_gcn",
        ("analysis_free_g_with_gases",),
        "analysis_free_g_gcn",
        "structures.element_average_gcn",
        GLOBAL_GCN_PARAMETERS,
        "Calculate average GCN by element",
    )
    analysis_bader, _ = execute_operation(
        "charges.element_average_bader",
        [analysis_gcn],
        GLOBAL_BADER_PARAMETERS,
    )
    global_bader_columns = tuple(
        column
        for column in analysis_bader.columns
        if str(column).startswith("average_")
        and str(column).endswith("_Bader_charge_e")
    )
    nodes["analysis_free_g_gcn_bader"] = replace(
        nodes["analysis_free_g_gcn_bader"],
        display_columns=(
            *FREE_ENERGY_ANALYSIS_COLUMNS,
            *global_gcn_columns,
            *global_bader_columns,
        ),
    )
    frames["analysis_free_g_gcn_bader"] = analysis_bader
    edges["calculate_analysis_average_bader"] = TransformationEdge(
        "calculate_analysis_average_bader",
        ("analysis_free_g_gcn",),
        "analysis_free_g_gcn_bader",
        "charges.element_average_bader",
        GLOBAL_BADER_PARAMETERS,
        "Calculate average Bader charge by element",
    )

    reservoirs = elemental_reservoir_table_from_rows(
        analysis, BULK_REFERENCE_NAMES
    )
    oxide_reservoirs = oxide_reservoir_table_from_rows(
        frame, OXIDE_REFERENCE_DEFINITIONS
    )
    elemental_energies = elemental_energy_row_from_smallest_bulk_and_gases(
        analysis_bader
    )
    nodes["elemental_energies"] = DataFrameNode(
        "elemental_energies",
        "Elemental energies",
        LAYOUT_X["allowed"],
        -700,
        "Smallest pure bulk references; H=E(H2)/2 and O=E(H2O)-E(H2)",
        tuple(elemental_energies.columns),
    )
    frames["elemental_energies"] = elemental_energies
    edges["create_elemental_energies"] = TransformationEdge(
        "create_elemental_energies",
        ("analysis_free_g_gcn_bader",),
        "elemental_energies",
        "references.elemental_energies",
        {
            "metals": ["Cu", "Ni", "Ga", "Zn"],
            "energy_column": "E",
            "h2_name": "gasphases-H2",
            "h2o_name": "gasphases-H2O",
            "element_rules": {
                metal: {
                    "operation": "divide_smallest_bulk",
                    "element": metal,
                    **({} if metal == "Ni" else {"divisor": 4}),
                }
                for metal in ("Cu", "Ni", "Ga", "Zn")
            }
            | {
                "H": {
                    "operation": "divide_named",
                    "name": "gasphases-H2",
                    "divisor": 2,
                },
                "O": {
                    "operation": "subtract_named",
                    "minuend": "gasphases-H2O",
                    "subtrahend": "gasphases-H2",
                },
            },
        },
        "Create numeric elemental energy table",
    )

    category_y = {"bulk": 260, "cluster": 1250, "surfaces": 3500}
    compact_terminal_offsets = (-195, -65, 65, 195)
    cluster_terminal_offsets = (-360, -120, 120, 360)
    surface_terminal_offsets = (-900, -300, 300, 900)
    facet_offsets = (-165, -55, 55, 165)
    for category_id, category in CATEGORIES.items():
        y = category_y[category_id]
        terminal_offsets = (
            surface_terminal_offsets
            if category_id == "surfaces"
            else cluster_terminal_offsets
            if category_id == "cluster"
            else compact_terminal_offsets
        )
        nodes[category_id] = DataFrameNode(
            category_id,
            str(category["label"]),
            LAYOUT_X["category"],
            y,
            str(category["definition"]),
            (
                *FREE_ENERGY_ANALYSIS_COLUMNS,
                *global_gcn_columns,
                *global_bader_columns,
            ),
        )
        category_parameters = {"expression": str(category["expression"])}
        category_frame, _ = execute_operation(
            "rows.filter", [analysis_bader], category_parameters
        )
        frames[category_id] = category_frame
        edges[f"classify_{category_id}"] = TransformationEdge(
            f"classify_{category_id}",
            ("analysis_free_g_gcn_bader",),
            category_id,
            "rows.filter",
            category_parameters,
            f"Keep {str(category['label']).lower()}",
        )

        free_g_node_id = f"{category_id}_free_g"
        free_g_parameters = {
            "energy_column": "E",
            "entropy_column": "S_vib",
            "output_column": "Free_G",
            "overwrite": True,
            "missing_entropy_policy": "zero",
        }
        category_free_g, _ = execute_operation(
            "thermochemistry.adsorption_free_energy",
            [category_frame],
            free_g_parameters,
        )
        nodes[free_g_node_id] = DataFrameNode(
            free_g_node_id,
            f"{category['label']} + Free_G",
            LAYOUT_X["category"] + 420,
            y,
            "Symbolic Free_G = E - T*S_vib for this calculation family",
            (
                *FREE_ENERGY_ANALYSIS_COLUMNS,
                *global_gcn_columns,
                *global_bader_columns,
            ),
        )
        frames[free_g_node_id] = category_free_g
        edges[f"calculate_{category_id}_free_g"] = TransformationEdge(
            f"calculate_{category_id}_free_g",
            (category_id,),
            free_g_node_id,
            "thermochemistry.adsorption_free_energy",
            free_g_parameters,
            f"Calculate {str(category['label']).lower()} Free_G from E and S_vib",
        )

        branch_source_id = free_g_node_id
        branch_frame = category_free_g
        branch_columns = (
            *FREE_ENERGY_ANALYSIS_COLUMNS,
            *global_gcn_columns,
            *global_bader_columns,
        )
        alloy_x = LAYOUT_X["alloy"]
        facet_x = LAYOUT_X["descriptor_4"]
        if category_id == "surfaces":
            reference_node_id = "surfaces_with_references"
            reference_parameters = {
                "name_column": "Name",
            }
            branch_frame = add_surface_reference_columns(
                branch_frame,
                name_column="Name",
            )
            branch_columns = (
                *FREE_ENERGY_ANALYSIS_COLUMNS,
                *global_gcn_columns,
                *global_bader_columns,
                *SURFACE_REFERENCE_COLUMNS,
            )
            nodes[reference_node_id] = DataFrameNode(
                reference_node_id,
                "Surfaces + clean-reference names",
                LAYOUT_X["alloy"],
                y,
                "Clean slab references reconstructed and matched from materialized Name values",
                branch_columns,
            )
            frames[reference_node_id] = branch_frame
            edges["assign_surface_references"] = TransformationEdge(
                "assign_surface_references",
                ("surfaces_free_g",),
                reference_node_id,
                "references.surface_names",
                reference_parameters,
                "Assign clean surface references from Name",
            )

            symbolic_parameters = {"code": SURFACE_ALLOYING_PYTHON_CODE}
            symbolic_frame, _ = execute_operation(
                "python.function",
                [branch_frame, reservoirs, oxide_reservoirs],
                symbolic_parameters,
            )
            symbolic_node_id = "surfaces_with_symbolic_alloying_energy"
            symbolic_columns = (
                *branch_columns,
                SURFACE_ALLOYING_SYMBOLIC_COLUMN,
                SURFACE_ALLOYING_SYMBOLIC_AREA_COLUMN,
            )
            nodes[symbolic_node_id] = DataFrameNode(
                symbolic_node_id,
                "Surfaces + symbolic alloying energy",
                LAYOUT_X["descriptor_1"],
                y,
                "Editable Python edge: atom-balanced alloying energy per (Ga + Zn) with symbolic mu_O",
                symbolic_columns,
            )
            frames[symbolic_node_id] = symbolic_frame
            edges["calculate_surface_alloying_energy"] = TransformationEdge(
                "calculate_surface_alloying_energy",
                (reference_node_id, "elemental_reservoirs", "oxide_reservoirs"),
                symbolic_node_id,
                "python.function",
                symbolic_parameters,
                "Python: calculate atom-balanced surface alloying energy per (Ga + Zn)",
            )

            evaluated_parameters = {
                "input_column": SURFACE_ALLOYING_SYMBOLIC_COLUMN,
                "symbol": "mu_O",
                "value": mu_o_electronic,
                "output_column": SURFACE_ALLOYING_EVALUATED_COLUMN,
                "round_decimals": 3,
            }
            branch_frame = evaluate_symbolic_column(
                symbolic_frame, **evaluated_parameters
            )
            branch_source_id = "surfaces_with_alloying_energy_H2O_H2"
            branch_columns = (*symbolic_columns, SURFACE_ALLOYING_EVALUATED_COLUMN)
            nodes[branch_source_id] = DataFrameNode(
                branch_source_id,
                "Surfaces + H2O/H2 alloying energy",
                LAYOUT_X["descriptor_2"],
                y,
                "Electronic alloying energy using mu_O = E(H2O) - E(H2)",
                branch_columns,
            )
            frames[branch_source_id] = branch_frame
            edges["evaluate_surface_alloying_energy_H2O_H2"] = TransformationEdge(
                "evaluate_surface_alloying_energy_H2O_H2",
                (symbolic_node_id,),
                branch_source_id,
                "expressions.evaluate_symbol",
                evaluated_parameters,
                "Evaluate surface alloying energy with H2O/H2",
            )

            free_alloy_parameters = {
                "quantity_column": "Free_G",
                "reference_name_column": "surface_reference_name",
                "count_columns": {element: element for element in ALLOWED_METALS},
                "modifier_columns": ["Zn", "Ga"],
                "output_column": SURFACE_ALLOYING_FREE_G_COLUMN,
                "per_area_output_column": (
                    "surface_alloying_free_energy_symbolic_eV_per_A2"
                ),
                "phase_expression_output_column": "phase_expression",
                "structure_column": "struc",
            }
            branch_frame, _ = execute_operation(
                "energy.reference_alloy_free_energy",
                [branch_frame, elemental_energies],
                free_alloy_parameters,
            )
            free_alloy_node_id = "surfaces_with_alloying_free_energy"
            branch_columns = (
                *branch_columns,
                SURFACE_ALLOYING_FREE_G_COLUMN,
                "surface_alloying_free_energy_symbolic_eV_per_A2",
                "phase_expression",
                "phase_expression_unit",
            )
            nodes[free_alloy_node_id] = DataFrameNode(
                free_alloy_node_id,
                "Surfaces + alloying free energy",
                LAYOUT_X["descriptor_2"] + 210,
                y,
                "Reference-delta Free_G using elemental-information rows",
                branch_columns,
            )
            frames[free_alloy_node_id] = branch_frame
            edges["calculate_surface_alloying_free_energy"] = TransformationEdge(
                "calculate_surface_alloying_free_energy",
                (branch_source_id, "elemental_energies"),
                free_alloy_node_id,
                "energy.reference_alloy_free_energy",
                free_alloy_parameters,
                "Calculate surface alloying free energy from elemental rows",
            )
            branch_source_id = free_alloy_node_id

            alloy_x = LAYOUT_X["descriptor_3"]
            facet_x = LAYOUT_X["descriptor_4"]

        for (alloy, (first, second)), offset in zip(
            ALLOY_PAIRS.items(), terminal_offsets, strict=True
        ):
            node_id = f"{category_id}_{alloy.lower()}"
            nodes[node_id] = DataFrameNode(
                node_id,
                f"{category['label']} · {alloy}",
                alloy_x,
                y + offset,
                (
                    f"{category['label']} rows containing both {first} and {second}, "
                    "with the other allowed metals absent"
                ),
                branch_columns,
            )
            parameters = {"expression": alloy_expression(first, second)}
            result, _ = execute_operation(
                "rows.filter", [branch_frame], parameters
            )
            frames[node_id] = result
            edges[f"split_{node_id}"] = TransformationEdge(
                f"split_{node_id}",
                (branch_source_id,),
                node_id,
                "rows.filter",
                parameters,
                f"Split {category['label']} into {alloy}",
            )

            if category_id == "surfaces":
                for facet_offset, (facet, expression) in zip(
                    facet_offsets, SURFACE_FACETS.items(), strict=True
                ):
                    facet_node_id = f"{node_id}_{facet}"
                    nodes[facet_node_id] = DataFrameNode(
                        facet_node_id,
                        f"Surfaces · {alloy} · {facet}",
                        facet_x,
                        y + offset + facet_offset,
                        (
                            f"{alloy} surface rows in the {facet} facet family"
                            + (" (including 211_hk)" if facet == "211" else "")
                        ),
                        branch_columns,
                    )
                    facet_parameters = {"expression": expression}
                    facet_frame, _ = execute_operation(
                        "rows.filter", [result], facet_parameters
                    )
                    frames[facet_node_id] = facet_frame
                    edges[f"filter_{facet_node_id}"] = TransformationEdge(
                        f"filter_{facet_node_id}",
                        (node_id,),
                        facet_node_id,
                        "rows.filter",
                        facet_parameters,
                        f"Keep {facet} facets",
                    )
                    layer_node_id = f"{facet_node_id}_layers"
                    layer_parameters = {
                        **LAYER_COUNT_PARAMETERS,
                        "max_clusters": FACET_LAYER_MAX_CLUSTERS[facet],
                    }
                    layer_frame, _ = execute_operation(
                        "structures.layer_count", [facet_frame], layer_parameters
                    )
                    nodes[layer_node_id] = DataFrameNode(
                        layer_node_id,
                        f"Surfaces · {alloy} · {facet} · layers",
                        LAYOUT_X["terminal"],
                        y + offset + facet_offset,
                        (
                            "Facet-specific atomic z-layer count from a matching cell-size "
                            "label, with KMeans/KneeLocator fallback "
                            f"(max_clusters={FACET_LAYER_MAX_CLUSTERS[facet]})"
                        ),
                        (*branch_columns, "layer_count"),
                    )
                    frames[layer_node_id] = layer_frame
                    edges[f"count_layers_{alloy.lower()}_{facet}"] = TransformationEdge(
                        f"count_layers_{alloy.lower()}_{facet}",
                        (facet_node_id,),
                        layer_node_id,
                        "structures.layer_count",
                        layer_parameters,
                        f"Count {facet} slab layers",
                    )

                    modifier = second
                    denominator = (
                        "(natoms / layer_count / 3)"
                        if facet == "211"
                        else "(natoms / layer_count)"
                    )
                    calculation_parameters = {
                        "expressions": {
                            "alloy_percent": (
                                f"({modifier} / {denominator} * 100).round(1)"
                            ),
                            "alloy_fraction": f"{modifier} / {denominator}",
                            "alloy_system": repr(alloy),
                            "alloy_facet": repr(facet),
                            "host_element": repr(first),
                            "modifier_element": repr(modifier),
                            "alloy_energy_reference_scheme": repr(
                                "pure host and modifier bulk metals"
                            ),
                            "alloy_composition_model_eligible": (
                                "(alloy_fraction > 0) & (alloy_fraction <= 1) & "
                                "Name.str.contains('-surface-', regex=False, na=False)"
                            ),
                        }
                    }
                    result_node_id = f"{facet_node_id}_alloy_percent"
                    result_frame, _ = execute_operation(
                        "columns.calculate", [layer_frame], calculation_parameters
                    )
                    nodes[result_node_id] = DataFrameNode(
                        result_node_id,
                        f"Surfaces · {alloy} · {facet} · alloy percent",
                        LAYOUT_X["surface_result"],
                        y + offset + facet_offset,
                        (
                            "Model-ready alloy composition and explicit metal-reference "
                            "metadata calculated after facet-specific layer counting"
                        ),
                        (
                            *branch_columns,
                            "layer_count",
                            "alloy_percent",
                            "alloy_fraction",
                            "alloy_system",
                            "alloy_facet",
                            "host_element",
                            "modifier_element",
                            "alloy_energy_reference_scheme",
                            "alloy_composition_model_eligible",
                        ),
                    )
                    frames[result_node_id] = result_frame
                    edges[
                        f"calculate_alloy_percent_{alloy.lower()}_{facet}"
                    ] = TransformationEdge(
                        f"calculate_alloy_percent_{alloy.lower()}_{facet}",
                        (layer_node_id,),
                        result_node_id,
                        "columns.calculate",
                        calculation_parameters,
                        f"Calculate {alloy} {facet} alloy percent",
                    )

    nodes["elemental_reservoirs"] = DataFrameNode(
        "elemental_reservoirs",
        "Declared elemental bulk references",
        LAYOUT_X["category"],
        620,
        "Audited Chapter 3 elemental energies with exact source-row provenance",
        tuple(str(column) for column in reservoirs.columns),
    )
    frames["elemental_reservoirs"] = reservoirs
    edges["select_elemental_reservoirs"] = TransformationEdge(
        "select_elemental_reservoirs",
        ("bulk",),
        "elemental_reservoirs",
        "references.elemental_reservoirs",
        {
            "reference_names": dict(BULK_REFERENCE_NAMES),
            "energy_column": "E",
            "atom_count_column": "natoms",
            "energy_basis": "electronic_E",
        },
        "Select declared elemental bulk references",
    )

    nodes["oxide_reservoirs"] = DataFrameNode(
        "oxide_reservoirs",
        "Declared ZnO and Ga2O3 references",
        LAYOUT_X["category"],
        730,
        "Exact oxide rows normalized to one ZnO or Ga2O3 formula unit",
        OXIDE_RESERVOIR_COLUMNS,
    )
    frames["oxide_reservoirs"] = oxide_reservoirs
    edges["select_oxide_reservoirs"] = TransformationEdge(
        "select_oxide_reservoirs",
        ("all_data",),
        "oxide_reservoirs",
        "references.oxide_reservoirs",
        {
            "reference_definitions": OXIDE_REFERENCE_DEFINITIONS,
            "name_column": "Name",
            "energy_column": "E",
            "oxygen_column": "O",
            "energy_basis": "electronic_E",
        },
        "Select declared ZnO and Ga2O3 references",
    )

    cluster_references = pure_cluster_reference_table(frames["cluster_free_g"])
    nodes["cluster_host_references"] = DataFrameNode(
        "cluster_host_references",
        "Pure Cu/Ni cluster references",
        LAYOUT_X["category"],
        1950,
        "Materialized pure-host cluster candidates; matching requires atom count and polarization",
        ("Name", "Formula", "E", "natoms", "Cu", "Ni", "Path"),
    )
    frames["cluster_host_references"] = cluster_references
    edges["select_cluster_host_references"] = TransformationEdge(
        "select_cluster_host_references",
        ("cluster_free_g",),
        "cluster_host_references",
        "references.pure_cluster_candidates",
        {"hosts": ["Cu", "Ni"]},
        "Select pure Cu/Ni cluster references",
    )

    for alloy_index, (alloy, (host, modifier)) in enumerate(ALLOY_PAIRS.items()):
        offset = compact_terminal_offsets[alloy_index]
        bulk_source = f"bulk_{alloy.lower()}"
        bulk_target = f"{bulk_source}_formation"
        bulk_parameters = {
            "energy_column": "E",
            "count_columns": {element: element for element in ALLOWED_METALS},
            "output_column": "formation_energy_per_atom_eV",
            "energy_basis": "electronic_E",
            "round_decimals": 3,
            "per_volume_output_column": "phase_expression",
            "volume_column": "volume",
            "structure_column": "struc",
        }
        bulk_result, _ = execute_operation(
            "energy.bulk_alloy_formation",
            [frames[bulk_source], reservoirs],
            bulk_parameters,
        )
        nodes[bulk_target] = DataFrameNode(
            bulk_target,
            f"Bulk · {alloy} · formation energy",
            LAYOUT_X["descriptor_1"],
            category_y["bulk"] + offset,
            "Elemental-reference formation energy per atom",
            (*ANALYSIS_COLUMNS, "formation_energy_per_atom_eV", "phase_expression", "phase_expression_unit", "elemental_reference_names"),
        )
        frames[bulk_target] = bulk_result
        edges[f"calculate_{bulk_target}"] = TransformationEdge(
            f"calculate_{bulk_target}",
            (bulk_source, "elemental_reservoirs"),
            bulk_target,
            "energy.bulk_alloy_formation",
            bulk_parameters,
            f"Calculate {alloy} bulk formation per atom",
        )
        bulk_free_parameters = {
            "quantity_column": "Free_G",
            "count_columns": {element: element for element in ALLOWED_METALS},
            "output_column": "formation_free_energy_per_atom_eV",
            "per_volume_output_column": "phase_expression",
            "volume_column": "volume",
            "structure_column": "struc",
            "pressure_modifier_column": modifier,
            "pressure_oxygen_per_modifier": 1.0 if modifier == "Zn" else 1.5,
            "temperature_symbol": "T",
            "pressure_ratio_symbol": "p_H2_over_p_H2O",
        }
        bulk_free_result, _ = execute_operation(
            "energy.bulk_alloy_free_energy",
            [bulk_result, elemental_energies],
            bulk_free_parameters,
        )
        bulk_free_target = f"{bulk_target}_free_energy"
        nodes[bulk_free_target] = DataFrameNode(
            bulk_free_target,
            f"Bulk · {alloy} · formation free energy",
            LAYOUT_X["descriptor_2"],
            category_y["bulk"] + offset,
            "Symbolic elemental-reference formation Free_G per atom",
            (*nodes[bulk_target].display_columns, "formation_free_energy_per_atom_eV", "phase_expression", "phase_expression_unit"),
        )
        frames[bulk_free_target] = bulk_free_result
        edges[f"calculate_{bulk_free_target}"] = TransformationEdge(
            f"calculate_{bulk_free_target}",
            (bulk_target, "elemental_energies"),
            bulk_free_target,
            "energy.bulk_alloy_free_energy",
            bulk_free_parameters,
            f"Calculate {alloy} bulk formation free energy",
        )

        offset = cluster_terminal_offsets[alloy_index]
        cluster_source = f"cluster_{alloy.lower()}"
        cluster_target = f"{cluster_source}_formation"
        gcn_columns = global_gcn_columns
        bader_columns = global_bader_columns
        descriptor_target = cluster_source
        descriptor_result = frames[cluster_source]
        magnetization_columns: tuple[str, ...] = ()
        if host == "Ni":
            cluster_magnetization_target = f"{cluster_source}_magnetization"
            magnetization_parameters = {
                "structure_column": "struc",
                "column_template": "average_{element}_magnetic_moment_muB",
            }
            descriptor_result, _ = execute_operation(
                "magnetism.element_average",
                [descriptor_result],
                magnetization_parameters,
            )
            magnetization_columns = tuple(
                column
                for column in descriptor_result.columns
                if str(column).startswith("average_")
                and str(column).endswith("_magnetic_moment_muB")
            )
            nodes[cluster_magnetization_target] = DataFrameNode(
                cluster_magnetization_target,
                f"Clusters · {alloy} · element magnetization",
                LAYOUT_X["descriptor_1"],
                category_y["cluster"] + offset,
                "Mean atomic magnetic moment for each element",
                (
                    *ANALYSIS_COLUMNS,
                    *gcn_columns,
                    *bader_columns,
                    *magnetization_columns,
                ),
            )
            frames[cluster_magnetization_target] = descriptor_result
            edges[f"calculate_{cluster_source}_magnetization"] = TransformationEdge(
                f"calculate_{cluster_source}_magnetization",
                (cluster_source,),
                cluster_magnetization_target,
                "magnetism.element_average",
                magnetization_parameters,
                f"Calculate {alloy} average magnetization by element",
            )
            descriptor_target = cluster_magnetization_target
        cluster_parameters = {
            "host": host,
            "modifier": modifier,
            "energy_column": "E",
            "output_column": "cluster_alloy_formation_energy_eV",
            "energy_basis": "electronic_E",
            "round_decimals": 3,
        }
        cluster_result, _ = execute_operation(
            "energy.cluster_alloy_formation",
            [descriptor_result, cluster_references, reservoirs],
            cluster_parameters,
        )
        formation_x = (
            LAYOUT_X["descriptor_2"] if host == "Ni" else LAYOUT_X["descriptor_1"]
        )
        formation_columns = (
            *ANALYSIS_COLUMNS,
            *gcn_columns,
            *bader_columns,
            *magnetization_columns,
            "cluster_reference_name",
            "cluster_reference_status",
            "cluster_alloy_formation_energy_eV",
            "cluster_alloy_formation_energy_eV_per_atom",
            "cluster_alloy_formation_energy_eV_per_modifier",
        )
        nodes[cluster_target] = DataFrameNode(
            cluster_target,
            f"Clusters · {alloy} · formation energy",
            formation_x,
            category_y["cluster"] + offset,
            "Exact pure-host-cluster reference and substitution formation energies",
            formation_columns,
        )
        frames[cluster_target] = cluster_result
        edges[f"calculate_{cluster_target}"] = TransformationEdge(
            f"calculate_{cluster_target}",
            (descriptor_target, "cluster_host_references", "elemental_reservoirs"),
            cluster_target,
            "energy.cluster_alloy_formation",
            cluster_parameters,
            f"Calculate {alloy} cluster formation",
        )
        cluster_free_parameters = {
            "quantity_column": "Free_G",
            "reference_name_column": "cluster_reference_name",
            "count_columns": {element: element for element in ALLOWED_METALS},
            "modifier_columns": [modifier],
            "output_column": "cluster_alloying_free_energy_eV_per_modifier",
        }
        cluster_free_result, _ = execute_operation(
            "energy.reference_alloy_free_energy",
            [cluster_result, cluster_references, elemental_energies],
            cluster_free_parameters,
        )
        cluster_free_target = f"{cluster_target}_free_energy"
        free_formation_columns = (
            *formation_columns,
            "cluster_alloying_free_energy_eV_per_modifier",
        )
        nodes[cluster_free_target] = DataFrameNode(
            cluster_free_target,
            f"Clusters · {alloy} · alloying free energy",
            formation_x + 420,
            category_y["cluster"] + offset,
            "Reference-delta Free_G using exact pure-host clusters and elemental rows",
            free_formation_columns,
        )
        frames[cluster_free_target] = cluster_free_result
        edges[f"calculate_{cluster_free_target}"] = TransformationEdge(
            f"calculate_{cluster_free_target}",
            (cluster_target, "cluster_host_references", "elemental_energies"),
            cluster_free_target,
            "energy.reference_alloy_free_energy",
            cluster_free_parameters,
            f"Calculate {alloy} cluster alloying free energy",
        )
        for atom_count, y_shift in ((147, -55), (309, 55)):
            size_target = f"{cluster_target}_{atom_count}_atoms"
            size_parameters = {"expression": f"natoms == {atom_count}"}
            size_result, _ = execute_operation(
                "rows.filter",
                [cluster_free_result],
                size_parameters,
            )
            nodes[size_target] = DataFrameNode(
                size_target,
                f"Clusters · {alloy} · {atom_count} atoms",
                formation_x + 840,
                category_y["cluster"] + offset + y_shift,
                f"{alloy} cluster calculations with exactly {atom_count} atoms",
                free_formation_columns,
            )
            frames[size_target] = size_result
            edges[f"filter_{cluster_source}_{atom_count}_atoms"] = TransformationEdge(
                f"filter_{cluster_source}_{atom_count}_atoms",
                (cluster_free_target,),
                size_target,
                "rows.filter",
                size_parameters,
                f"Keep {alloy} clusters with {atom_count} atoms",
            )

    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    data_path = target.with_suffix(".h5")
    snapshot_frames = {"all_data": frame}
    _write_snapshot_hdf(data_path, snapshot_frames)
    payload = graph_to_dict(nodes, edges)
    classified_count = sum(len(frames[name]) for name in CATEGORIES)
    payload.update(
        {
            "selected_node": "all_data",
            "data_file": data_path.name,
            "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
            "snapshot_nodes": ["all_data"],
            "materialization_policy": "roots_only_run_all",
            "asset_metadata": {
                "generator": "scripts/create_four_alloy_workbench.py",
                "source": str(source.resolve()),
                "source_key": "df",
                "element_columns": list(ELEMENT_COLUMNS),
                "allowed_metals": list(ALLOWED_METALS),
                "excluded_name_substrings": ["XANES"],
                "analysis_columns": list(ANALYSIS_COLUMNS),
                "source_columns": list(WORKSPACE_SOURCE_COLUMNS),
                "surface_facets": dict(SURFACE_FACETS),
                "surface_layer_count": {
                    "shared_parameters": dict(LAYER_COUNT_PARAMETERS),
                    "max_clusters_by_facet": dict(FACET_LAYER_MAX_CLUSTERS),
                },
                "bulk_elemental_references": dict(BULK_REFERENCE_NAMES),
                "oxide_references": dict(OXIDE_REFERENCE_DEFINITIONS),
                "cluster_reference_rule": (
                    "Cu-alloy clusters use the corresponding pure Cu cluster and "
                    "Ni-alloy clusters use the corresponding pure Ni calculation, "
                    "with matching natoms and polarization; "
                    "missing or ambiguous matches remain uncalculated"
                ),
                "final_energy_rounding": {
                    "decimals": 3,
                    "resolution_eV": 0.001,
                    "rule": (
                        "round only final numerical energy results after calculations "
                        "from full-precision inputs; never round intermediate values"
                    ),
                },
                "solid_free_energy_rule": {
                    "expression": "Free_G = E - T*S_vib",
                    "missing_entropy_policy": "Free_G = E when S_vib is missing",
                    "applied_to": ["bulk", "cluster", "surfaces"],
                },
                "alloying_free_energy_rule": (
                    "subtract the matched calculation-reference Free_G and every "
                    "delta-element count times that element's Free_G from the "
                    "row-oriented elemental-information node; bulk formation is "
                    "normalized per atom and cluster/surface alloying is normalized "
                    "per modifier"
                ),
                "surface_reference_rule": (
                    "before the four binary-alloy splits, locate the final 'slabs' "
                    "token in each materialized Name, use its preceding host, following "
                    "facet, and first subsequent NxMxL size to reconstruct "
                    "<host>-slabs-<facet>-clean-<size>; use the materialized row with "
                    "that exact Name "
                    "inside the materialized surface table"
                ),
                "surface_alloying_energy_rule": (
                    "E_row - E_reference - sum((n_row - n_reference)*mu_element) "
                    "over Cu, Ni, Zn, and Ga; "
                    "Zn uses ZnO-bulk, Ga uses Ga2O3-bulk-mp-886, and a second "
                    "edge evaluates the saved symbolic expression with "
                    "mu_O = E(H2O) - E(H2)"
                ),
                "categories": {
                    name: {
                        "label": values["label"],
                        "expression": values["expression"],
                        "definition": values["definition"],
                    }
                    for name, values in CATEGORIES.items()
                },
                "unclassified_allowed_rows": len(analysis) - classified_count,
                "definition": (
                    "Allowed-only rows contain at least one of Cu/Ni/Zn/Ga and zero "
                    "atoms of every other materialized element. The selected table is "
                    "split into disjoint bulk, cluster, and surface path families before "
                    "surface clean-reference names are reconstructed and matched. One "
                    "atom-balanced symbolic "
                    "oxide-buffered alloying energy and its H2O/H2 numerical slice are then "
                    "added before each family is split into exact binary-alloy branches. "
                    "Alloy branches "
                    "contain both named elements and zero atoms of the other allowed metals. "
                    "Each surface-alloy branch is filtered into 111, 211, 100, and "
                    "110 facet families; 211 includes both 211 and 211_hk paths. "
                    "Each of those 16 facet branches then receives its own configurable "
                    "atomic layer_count edge followed by its own alloy_percent edge."
                ),
                "row_counts": {name: len(value) for name, value in frames.items()},
                "free_energy_non_null_rows": {
                    name: int(value["Free_G"].notna().sum())
                    for name, value in frames.items()
                    if name in {"bulk_free_g", "cluster_free_g", "surfaces_free_g"}
                },
                "alloying_free_energy_non_null_rows": {
                    name: int(value[column].notna().sum())
                    for name, value in frames.items()
                    for column in (
                        "formation_free_energy_per_atom_eV",
                        "cluster_alloying_free_energy_eV_per_modifier",
                        SURFACE_ALLOYING_FREE_G_COLUMN,
                    )
                    if column in value.columns
                },
            },
        }
    )
    canonicalize_alloy_workspace_columns(payload, scheme="oxide_buffered")
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {name: len(value) for name, value in frames.items()}


def rebuild_existing_workspace(source: Path, target: Path) -> dict[str, int]:
    """Re-evaluate every saved edge without discarding user-added branches."""
    target = target.expanduser().resolve()
    source = source.expanduser().resolve()
    payload = json.loads(target.read_text(encoding="utf-8"))
    if payload.get("format") != "onepiece-dataframe-workbench-v1":
        raise ValueError(f"Not a OnePiece DataFrame Workbench project: {target}")

    _upgrade_elemental_information_graph(payload)

    node_ids = {str(item["id"]) for item in payload.get("nodes", ())}
    edges = {
        str(item["id"]): TransformationEdge(
            **{**item, "source_nodes": tuple(item["source_nodes"])}
        )
        for item in payload.get("edges", ())
    }
    produced_nodes = {edge.target_node for edge in edges.values()}
    root_nodes = node_ids - produced_nodes
    if root_nodes != {"all_data"}:
        raise ValueError(
            "Existing four-alloy workspace must have exactly the 'all_data' root; "
            f"found {sorted(root_nodes)}"
        )

    source_frame = drop_redundant_calculation_path_columns(
        read_dataset_path(source, key="df")
    )
    missing = sorted(set(REQUIRED_SOURCE_COLUMNS) - set(source_frame.columns))
    if missing:
        raise ValueError(f"Source is missing required workspace columns: {missing}")
    for column in (*CHARGE_INPUT_COLUMNS, *THERMOCHEMISTRY_INPUT_COLUMNS):
        if column not in source_frame.columns:
            source_frame[column] = None
    source_frame = source_frame.loc[
        :, [column for column in WORKSPACE_SOURCE_COLUMNS if column in source_frame.columns]
    ].copy()
    frames = {"all_data": source_frame}
    pending = dict(edges)
    while pending:
        progressed = False
        for edge_id, edge in tuple(pending.items()):
            if not all(node_id in frames for node_id in edge.source_nodes):
                continue
            result, _summary = execute_operation(
                edge.operation,
                [frames[node_id] for node_id in edge.source_nodes],
                edge.parameters,
            )
            frames[edge.target_node] = result
            del pending[edge_id]
            progressed = True
        if not progressed:
            missing = {
                edge_id: sorted(set(edge.source_nodes) - set(frames))
                for edge_id, edge in pending.items()
            }
            raise ValueError(f"Workspace has missing inputs or a cycle: {missing}")

    missing_nodes = sorted(node_ids - set(frames))
    if missing_nodes:
        raise ValueError(f"Workspace contains unevaluated nodes: {missing_nodes}")

    elemental_frame = frames.get("elemental_energies")
    if elemental_frame is not None:
        for node in payload.get("nodes", ()):
            if node.get("id") == "elemental_energies":
                node["display_columns"] = list(elemental_frame.columns)
                break

    data_path = target.parent / str(payload.get("data_file", target.with_suffix(".h5").name))
    with NamedTemporaryFile(
        prefix=f".{data_path.name}.", suffix=".tmp", dir=data_path.parent, delete=False
    ) as handle:
        temporary_hdf = Path(handle.name)
    with NamedTemporaryFile(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent, delete=False
    ) as handle:
        temporary_json = Path(handle.name)
    try:
        _write_snapshot_hdf(temporary_hdf, {"all_data": source_frame})
        payload["data_file"] = data_path.name
        payload["data_sha256"] = hashlib.sha256(temporary_hdf.read_bytes()).hexdigest()
        payload["snapshot_nodes"] = ["all_data"]
        payload["materialization_policy"] = "roots_only_run_all"
        asset_metadata = payload.get("asset_metadata")
        if isinstance(asset_metadata, dict):
            asset_metadata["source"] = str(source)
            asset_metadata["cluster_reference_rule"] = (
                "Cu-alloy clusters use the corresponding pure Cu cluster and "
                "Ni-alloy clusters use the corresponding pure Ni calculation, "
                "with matching natoms and polarization; missing or ambiguous "
                "matches remain uncalculated"
            )
            asset_metadata["final_energy_rounding"] = {
                "decimals": 3,
                "resolution_eV": 0.001,
                "rule": (
                    "round only final numerical energy results after calculations "
                    "from full-precision inputs; never round intermediate values"
                ),
            }
            asset_metadata["row_counts"] = {
                name: len(value) for name, value in frames.items()
            }
            asset_metadata["elemental_information_rule"] = (
                "retain Name plus arithmetic-compatible numeric/SymPy columns; "
                "Ni uses the smallest pure bulk row divided by its actual Ni "
                "count; Cu/Ga/Zn use their declared divisors, "
                "H uses gasphases-H2 divided by two, and O uses "
                "gasphases-H2O minus gasphases-H2"
            )
        temporary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary_hdf.replace(data_path)
        temporary_json.replace(target)
    finally:
        temporary_hdf.unlink(missing_ok=True)
        temporary_json.unlink(missing_ok=True)
    return {name: len(value) for name, value in frames.items()}


def _upgrade_elemental_information_graph(payload: dict[str, object]) -> None:
    """Migrate an existing graph to analyzed row-oriented elemental data."""
    nodes = payload.get("nodes")
    edges = payload.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ValueError("Workspace nodes and edges must be lists")

    node_by_id = {str(node.get("id")): node for node in nodes if isinstance(node, dict)}
    if "analysis_free_g_with_gases" not in node_by_id:
        nodes.append(
            {
                "id": "analysis_free_g_with_gases",
                "name": "Analyzed rows + gas Free_G rows",
                "x": 1130,
                "y": 110,
                "description": (
                    "Adsorption and gas rows combined after their respective "
                    "Free_G operations"
                ),
                "display_columns": [],
            }
        )

    edge_by_id = {str(edge.get("id")): edge for edge in edges if isinstance(edge, dict)}
    if "combine_free_energy_rows" not in edge_by_id:
        combined_edge = {
            "id": "combine_free_energy_rows",
            "source_nodes": ["analysis_free_g", "gas_free_energy"],
            "target_node": "analysis_free_g_with_gases",
            "operation": "frames.concat",
            "parameters": {"axis": 0, "ignore_index": True, "join": "outer", "drop_duplicate_names": True},
            "label": "Combine adsorption and gas Free_G rows",
        }
        edges.append(combined_edge)
        edge_by_id["combine_free_energy_rows"] = combined_edge

    gcn_edge = edge_by_id.get("calculate_analysis_average_gcn")
    if not isinstance(gcn_edge, dict):
        raise ValueError("Workspace lacks calculate_analysis_average_gcn")
    gcn_edge["source_nodes"] = ["analysis_free_g_with_gases"]

    elemental_edge = edge_by_id.get("create_elemental_energies")
    if not isinstance(elemental_edge, dict):
        raise ValueError("Workspace lacks create_elemental_energies")
    elemental_edge["source_nodes"] = ["analysis_free_g_gcn_bader"]
    elemental_edge["label"] = "Create row-oriented elemental information"
    elemental_edge["parameters"] = {
        "metals": ["Cu", "Ni", "Ga", "Zn"],
        "energy_column": "E",
        "name_column": "Name",
        "path_column": "Path",
        "atom_count_column": "natoms",
        "element_rules": {
            metal: {
                "operation": "divide_smallest_bulk",
                "element": metal,
                **({} if metal == "Ni" else {"divisor": 4}),
            }
            for metal in ("Cu", "Ni", "Ga", "Zn")
        }
        | {
            "H": {
                "operation": "divide_named",
                "name": "gasphases-H2",
                "divisor": 2,
            },
            "O": {
                "operation": "subtract_named",
                "minuend": "gasphases-H2O",
                "subtrahend": "gasphases-H2",
            },
        },
    }

    elemental_node = node_by_id.get("elemental_energies")
    if isinstance(elemental_node, dict):
        elemental_node["description"] = (
            "Arithmetic columns from elemental reference rows: Ni normalized by "
            "its selected row atom count, other metals by the declared divisor, "
            "H2 / 2, and H2O - H2"
        )

    surface_free_edge = edge_by_id.get("calculate_surface_alloying_free_energy")
    if isinstance(surface_free_edge, dict):
        surface_free_edge.setdefault("parameters", {})[
            "per_area_output_column"
        ] = "surface_alloying_free_energy_symbolic_eV_per_A2"
        surface_free_edge["parameters"][
            "phase_expression_output_column"
        ] = "phase_expression"
        surface_free_edge["parameters"]["structure_column"] = "struc"
    surface_free_node = node_by_id.get("surfaces_with_alloying_free_energy")
    if isinstance(surface_free_node, dict):
        columns = list(surface_free_node.get("display_columns", []))
        per_area_column = "surface_alloying_free_energy_symbolic_eV_per_A2"
        if per_area_column not in columns:
            columns.append(per_area_column)
        for column in ("phase_expression", "phase_expression_unit"):
            if column not in columns:
                columns.append(column)
        surface_free_node["display_columns"] = columns

    for edge in edges:
        if not isinstance(edge, dict) or edge.get("operation") not in {
            "energy.bulk_alloy_formation",
            "energy.bulk_alloy_free_energy",
        }:
            continue
        parameters = edge.setdefault("parameters", {})
        parameters["per_volume_output_column"] = "phase_expression"
        parameters["volume_column"] = "volume"
        parameters["structure_column"] = "struc"
        if edge.get("operation") == "energy.bulk_alloy_free_energy":
            edge_id = str(edge.get("id", "")).lower()
            modifier = "Zn" if "cuzn" in edge_id or "nizn" in edge_id else "Ga"
            parameters["pressure_modifier_column"] = modifier
            parameters["pressure_oxygen_per_modifier"] = (
                1.0 if modifier == "Zn" else 1.5
            )
            parameters["temperature_symbol"] = "T"
            parameters["pressure_ratio_symbol"] = "p_H2_over_p_H2O"
        target_node = node_by_id.get(str(edge.get("target_node")))
        if isinstance(target_node, dict):
            columns = list(target_node.get("display_columns", []))
            for column in ("phase_expression", "phase_expression_unit"):
                if column not in columns:
                    columns.append(column)
            target_node["display_columns"] = columns

    surface_energy_edge = edge_by_id.get("calculate_surface_alloying_energy")
    if isinstance(surface_energy_edge, dict) and surface_energy_edge.get(
        "operation"
    ) == "python.function":
        surface_energy_edge["parameters"] = {"code": SURFACE_ALLOYING_PYTHON_CODE}
    surface_energy_node = node_by_id.get("surfaces_with_symbolic_alloying_energy")
    if isinstance(surface_energy_node, dict):
        columns = list(surface_energy_node.get("display_columns", []))
        if SURFACE_ALLOYING_SYMBOLIC_AREA_COLUMN not in columns:
            columns.append(SURFACE_ALLOYING_SYMBOLIC_AREA_COLUMN)
        surface_energy_node["display_columns"] = columns


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument(
        "--rebuild-existing",
        action="store_true",
        help="Re-run every edge in an existing workspace and preserve user-added branches",
    )
    args = parser.parse_args()
    counts = (
        rebuild_existing_workspace(args.source, args.target)
        if args.rebuild_existing
        else build_workspace(args.source, args.target)
    )
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
