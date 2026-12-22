from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp

from onepiece.dftdataframe_import import enrich_crawled_frame
from onepiece.nodes.python_transform import execute_python_transform
from onepiece.nodes.registry import NodeRegistry
from onepiece.nodes.specs import (
    NodeDiagnostic,
    NodeResult,
    NodeSpec,
    ParameterSpec,
    PortSpec,
    SemanticFieldSpec,
    TableContractSpec,
)
from onepiece.oxide_buffered_assets import OxideBufferedSystem, build_oxide_buffered_input_assets
from onepiece.phase_diagrams import surface_alloy_comparability_rules_for_preset
from onepiece.provenance import dataframe_operation_metadata
from onepiece.row_identity import (
    ROW_IDENTITY_STATUS_COLUMN,
    ROW_UID_COLUMN,
    add_stable_row_identity,
)
from onepiece.thermo import add_symbolic_gibbs_free_energy
from onepiece.workflows.engine import apply_operation


def builtin_node_registry() -> NodeRegistry:
    return NodeRegistry(
        (
            NodeSpec(
                kind="source.dataframe",
                version=1,
                inputs=(),
                outputs=(PortSpec("table"),),
                parameters=(ParameterSpec("dataset_id", "string", required=True),),
                handler=_source_dataframe,
            ),
            NodeSpec(
                kind="source.reservoirs",
                version=1,
                inputs=(),
                outputs=(PortSpec("reservoirs"),),
                parameters=(
                    ParameterSpec("values", "json", default={}),
                    ParameterSpec("energy_basis", "string", default="electronic_E"),
                    ParameterSpec("unit", "string", default="eV"),
                ),
                handler=_declared_reservoirs,
            ),
            NodeSpec(
                kind="table.filter_split",
                version=1,
                inputs=(PortSpec("table"),),
                outputs=(PortSpec("selected"), PortSpec("rejected")),
                parameters=(
                    ParameterSpec("column", "column", required=True),
                    ParameterSpec("operator", "enum", required=True),
                    ParameterSpec("value", "any", default=None),
                ),
                handler=_filter_split,
            ),
            NodeSpec(
                kind="table.select_columns",
                version=1,
                inputs=(PortSpec("table"),),
                outputs=(PortSpec("table"),),
                parameters=(ParameterSpec("columns", "columns", required=True),),
                handler=_select_columns,
            ),
            NodeSpec(
                kind="table.formula",
                version=1,
                inputs=(PortSpec("table"),),
                outputs=(PortSpec("table"),),
                parameters=(
                    ParameterSpec("expression", "expression", required=True),
                    ParameterSpec("new_column", "string", required=True),
                ),
                handler=_formula,
            ),
            NodeSpec(
                kind="table.python_transform",
                version=1,
                inputs=(PortSpec("table"),),
                outputs=(PortSpec("table"),),
                parameters=(
                    ParameterSpec("code", "python", required=True),
                    ParameterSpec("label", "string", required=True, default="Python transform"),
                    ParameterSpec(
                        "execution_policy",
                        "enum",
                        default="manual_trusted",
                        choices=("manual_trusted",),
                    ),
                    ParameterSpec("approved_code_sha256", "string", default=""),
                ),
                handler=_python_transform,
            ),
            NodeSpec(
                kind="workflow.oxide_buffered_inputs",
                version=1,
                inputs=(PortSpec("table"),),
                outputs=(
                    PortSpec("bulk"),
                    PortSpec("surfaces"),
                    PortSpec("adsorption"),
                    PortSpec("references"),
                    PortSpec("chemical_potentials"),
                    PortSpec("audit"),
                ),
                parameters=(
                    ParameterSpec("label", "string", default="CuGa"),
                    ParameterSpec("host", "string", default="Cu"),
                    ParameterSpec("modifier", "string", default="Ga"),
                    ParameterSpec("oxide_name", "string", default="Ga2O3-bulk-mp-886"),
                    ParameterSpec("oxide_formula_unit", "json", default={"Ga": 2, "O": 3}),
                    ParameterSpec("temperature_K", "float", default=500.0),
                    ParameterSpec("fmax_threshold_eV_per_A", "float", default=0.05),
                    ParameterSpec("dmu_O_grid_points", "integer", default=301),
                    ParameterSpec("facets", "json", default=["111", "100", "211", "110"]),
                    ParameterSpec("surface_curation", "enum", default="strict", choices=("strict", "minimal")),
                    ParameterSpec("drop_plain_211_when_211_hk_exists", "json", default=True),
                ),
                handler=_oxide_buffered_inputs,
            ),
            NodeSpec(
                kind="workflow.classify_enrich",
                version=1,
                inputs=(PortSpec("table"),),
                outputs=(PortSpec("table"),),
                parameters=(
                    ParameterSpec("workflow_config", "json", default={}),
                ),
                handler=_classify_enrich,
            ),
            NodeSpec(
                kind="table.rename_columns",
                version=1,
                inputs=(PortSpec("table"),),
                outputs=(PortSpec("table"),),
                parameters=(ParameterSpec("renames", "json", required=True, default={}),),
                handler=_rename_columns,
            ),
            NodeSpec(
                kind="descriptor.ase_basic",
                version=1,
                inputs=(PortSpec("table"),),
                outputs=(PortSpec("table"),),
                parameters=(ParameterSpec("structure_column", "column", required=True),),
                handler=_ase_basic_descriptors,
                table_contracts=(
                    TableContractSpec(
                        "table",
                        "Calculations",
                        (SemanticFieldSpec("structure", "ASE Atoms object", "ase.Atoms"),),
                    ),
                ),
            ),
            NodeSpec(
                kind="energy.linear_combination",
                version=1,
                inputs=(PortSpec("table"),),
                outputs=(PortSpec("table"),),
                parameters=(
                    ParameterSpec("terms", "json", required=True, default={}),
                    ParameterSpec("constant", "float", default=0.0),
                    ParameterSpec(
                        "output_column", "string", required=True, default="energy_result"
                    ),
                ),
                handler=_linear_energy,
                table_contracts=(
                    TableContractSpec(
                        "table",
                        "Energy states",
                        (
                            SemanticFieldSpec(
                                "energy_terms",
                                "Energy columns",
                                "number",
                                unit="eV",
                                grain="per_row",
                            ),
                        ),
                    ),
                ),
            ),
            NodeSpec(
                kind="energy.formation",
                version=1,
                inputs=(PortSpec("table"),),
                outputs=(PortSpec("table"),),
                parameters=(
                    ParameterSpec("energy_column", "column", required=True),
                    ParameterSpec("count_columns", "json", required=True, default={}),
                    ParameterSpec("reference_energies", "json", required=True, default={}),
                    ParameterSpec(
                        "normalization", "enum", default="total", choices=("total", "per_atom")
                    ),
                    ParameterSpec("output_column", "string", default="formation_energy"),
                ),
                handler=_formation_energy,
                table_contracts=(
                    TableContractSpec(
                        "table",
                        "Products",
                        (
                            SemanticFieldSpec("energy", "Calculated energy", "number", unit="eV"),
                            SemanticFieldSpec("element_counts", "Element-count columns", "mapping"),
                        ),
                    ),
                ),
            ),
            NodeSpec(
                kind="energy.alloy_formation",
                version=1,
                inputs=(PortSpec("calculations"), PortSpec("reservoirs")),
                outputs=(PortSpec("table"),),
                parameters=(
                    ParameterSpec("energy_column", "column", required=True),
                    ParameterSpec("count_columns", "json", required=True, default={}),
                    ParameterSpec(
                        "normalization",
                        "enum",
                        default="per_atom",
                        choices=("total", "per_atom", "per_modifier"),
                    ),
                    ParameterSpec("modifier_species", "string", default=""),
                    ParameterSpec("output_column", "string", default="alloy_formation_energy"),
                    ParameterSpec("energy_basis", "string", default="electronic_E"),
                    ParameterSpec(
                        "missing_reservoir_policy",
                        "enum",
                        default="mark",
                        choices=("mark", "error"),
                    ),
                ),
                handler=_alloy_formation_with_reservoirs,
            ),
            NodeSpec(
                kind="energy.adsorption",
                version=1,
                inputs=(PortSpec("calculations"), PortSpec("reservoirs")),
                outputs=(PortSpec("table"),),
                parameters=(
                    ParameterSpec("energy_column", "column", required=True),
                    ParameterSpec("surface_reference_column", "column", required=True),
                    ParameterSpec("stoichiometry", "json", required=True, default={}),
                    ParameterSpec("output_column", "string", default="adsorption_energy"),
                    ParameterSpec("energy_basis", "string", default="electronic_E"),
                    ParameterSpec(
                        "missing_reservoir_policy",
                        "enum",
                        default="mark",
                        choices=("mark", "error"),
                    ),
                ),
                handler=_adsorption_with_reservoirs,
            ),
            NodeSpec(
                kind="energy.reaction",
                version=1,
                inputs=(PortSpec("table"),),
                outputs=(PortSpec("table"),),
                parameters=(
                    ParameterSpec("terms", "json", required=True, default={}),
                    ParameterSpec("constant", "float", default=0.0),
                    ParameterSpec("output_column", "string", default="reaction_energy"),
                    ParameterSpec("energy_basis", "string", default="electronic_E"),
                    ParameterSpec("reference_scheme", "string", required=True, default="declared"),
                ),
                handler=_reaction_energy,
            ),
            NodeSpec(
                kind="thermo.gibbs",
                version=1,
                inputs=(PortSpec("table"),),
                outputs=(PortSpec("table"),),
                parameters=(
                    ParameterSpec("energy_column", "column", required=True, default="E"),
                    ParameterSpec(
                        "thermo_model",
                        "enum",
                        default="adsorbate",
                        choices=("gas", "adsorbate"),
                    ),
                    ParameterSpec("temperature", "any", default=""),
                    ParameterSpec("output_column", "string", default="free_energy"),
                ),
                handler=_gibbs_free_energy,
            ),
            NodeSpec(
                kind="energy.surface_alloy",
                version=2,
                inputs=(PortSpec("calculations"), PortSpec("reservoirs")),
                outputs=(PortSpec("table"),),
                parameters=(
                    ParameterSpec("energy_column", "column", required=True),
                    ParameterSpec("name_column", "column", default="Name"),
                    ParameterSpec(
                        "reference_name_column",
                        "column",
                        required=True,
                        default="surface_reference_name",
                    ),
                    ParameterSpec(
                        "count_columns",
                        "json",
                        required=True,
                        default={"Cu": "Cu", "Ni": "Ni", "Zn": "Zn", "Ga": "Ga"},
                    ),
                    ParameterSpec(
                        "output_column", "string", default="surface_alloy_formation_energy"
                    ),
                    ParameterSpec("energy_basis", "string", default="electronic_E"),
                    ParameterSpec(
                        "missing_reservoir_policy",
                        "enum",
                        default="mark",
                        choices=("mark", "error"),
                    ),
                ),
                handler=_surface_alloy_formation,
            ),
        )
    )


def _source_dataframe(inputs: Mapping[str, Any], parameters: Mapping[str, Any]) -> NodeResult:
    frame = inputs.get("__source__")
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("source.dataframe requires an injected pandas DataFrame")
    identity_candidates = {
        "calculation_id",
        "relative_path",
        "Path",
        "path",
        "source_path",
        "source_hdf",
        "Name",
    }
    identity_frame = frame
    generated_index_identity = not identity_candidates.intersection(frame.columns)
    if generated_index_identity:
        identity_frame = frame.copy()
        identity_frame["calculation_id"] = [f"source-index:{value}" for value in frame.index]
    identified, report = add_stable_row_identity(
        identity_frame, dataset_id=str(parameters["dataset_id"])
    )
    diagnostics: tuple[NodeDiagnostic, ...] = ()
    if report.ambiguous_count:
        ambiguous = identified.loc[
            identified[ROW_IDENTITY_STATUS_COLUMN].eq("ambiguous_duplicate"), ROW_UID_COLUMN
        ].astype(str)
        diagnostics = (
            NodeDiagnostic(
                severity="warning",
                code="ambiguous_duplicate_row_identity",
                message=(
                    f"{report.ambiguous_count} rows are indistinguishable by available source identity columns"
                ),
                row_uids=tuple(ambiguous),
            ),
        )
    return NodeResult(
        outputs={"table": identified},
        diagnostics=diagnostics,
        operation_metadata={
            "input_row_count": len(frame),
            "output_row_count": len(identified),
            "identity_source_columns": list(report.source_columns),
            "generated_index_identity": generated_index_identity,
        },
    )


def _declared_reservoirs(inputs: Mapping[str, Any], parameters: Mapping[str, Any]) -> NodeResult:
    values = _mapping_parameter(parameters, "values")
    basis = str(parameters.get("energy_basis", "electronic_E"))
    unit = str(parameters.get("unit", "eV"))
    rows = []
    diagnostics: list[NodeDiagnostic] = []
    for species, value in values.items():
        numeric = pd.to_numeric(value, errors="coerce")
        status = "defined" if pd.notna(numeric) else "invalid_energy"
        if status != "defined":
            diagnostics.append(
                NodeDiagnostic(
                    "warning",
                    "invalid_reservoir_energy",
                    f"Reservoir {species!r} has no finite energy",
                )
            )
        rows.append(
            {
                "species": str(species),
                "energy": float(numeric) if pd.notna(numeric) else float("nan"),
                "energy_basis": basis,
                "unit": unit,
                "status": status,
            }
        )
    table = pd.DataFrame(
        rows,
        columns=("species", "energy", "energy_basis", "unit", "status"),
    )
    if table.empty:
        diagnostics.append(
            NodeDiagnostic(
                "warning",
                "reservoirs_not_defined",
                "No reservoirs are defined yet; connected recipes will mark affected rows incomplete",
            )
        )
    return NodeResult(
        outputs={"reservoirs": table},
        diagnostics=tuple(diagnostics),
        operation_metadata={
            "reservoir_count": int(len(table)),
            "energy_basis": basis,
            "unit": unit,
        },
    )
def _filter_split(inputs: Mapping[str, Any], parameters: Mapping[str, Any]) -> NodeResult:
    frame = _table_input(inputs)
    marker = _temporary_column(frame, "__onepiece_filter_match__")
    flagged = apply_operation(
        frame,
        {
            "kind": "flag_filter",
            "column": parameters["column"],
            "operator": parameters["operator"],
            "value": parameters.get("value"),
            "new_column": marker,
        },
    )
    selected = flagged.loc[flagged[marker]].drop(columns=[marker])
    rejected = flagged.loc[~flagged[marker]].drop(columns=[marker])
    return NodeResult(
        outputs={"selected": selected.copy(), "rejected": rejected.copy()},
        operation_metadata={
            "input_row_count": len(frame),
            "selected_row_count": len(selected),
            "rejected_row_count": len(rejected),
            "used_columns": [str(parameters["column"])],
        },
    )


def _select_columns(inputs: Mapping[str, Any], parameters: Mapping[str, Any]) -> NodeResult:
    frame = _table_input(inputs)
    requested = [str(column) for column in parameters["columns"]]
    missing = [column for column in requested if column not in frame.columns]
    if missing:
        raise ValueError(f"Columns not found: {missing}")
    identity_columns = [
        column for column in (ROW_UID_COLUMN, ROW_IDENTITY_STATUS_COLUMN) if column in frame.columns
    ]
    selected = list(dict.fromkeys([*identity_columns, *requested]))
    result = frame.loc[:, selected].copy()
    return NodeResult(
        outputs={"table": result},
        operation_metadata=dataframe_operation_metadata(frame, result, used_columns=requested),
    )


def _formula(inputs: Mapping[str, Any], parameters: Mapping[str, Any]) -> NodeResult:
    frame = _table_input(inputs)
    result = apply_operation(
        frame,
        {
            "kind": "derive_expression",
            "expression": parameters["expression"],
            "new_column": parameters["new_column"],
        },
    )
    return NodeResult(
        outputs={"table": result},
        operation_metadata=dataframe_operation_metadata(frame, result),
    )


def _python_transform(inputs: Mapping[str, Any], parameters: Mapping[str, Any]) -> NodeResult:
    frame = _table_input(inputs)
    transformed = execute_python_transform(
        frame,
        str(parameters["code"]),
        approved_code_sha256=str(parameters.get("approved_code_sha256", "")),
    )
    return NodeResult(outputs={"table": transformed.result}, operation_metadata=transformed.metadata)


def _rename_columns(inputs: Mapping[str, Any], parameters: Mapping[str, Any]) -> NodeResult:
    frame = _table_input(inputs)
    renames = _mapping_parameter(parameters, "renames")
    missing = sorted(str(column) for column in renames if str(column) not in frame.columns)
    if missing:
        raise ValueError(f"Columns not found for rename: {missing}")
    target_names = [str(value) for value in renames.values()]
    if any(not value.strip() for value in target_names):
        raise ValueError("Renamed columns cannot be empty")
    untouched = set(frame.columns).difference(map(str, renames))
    collisions = sorted(untouched.intersection(target_names))
    if collisions or len(set(target_names)) != len(target_names):
        raise ValueError(f"Column rename would create duplicates: {collisions or target_names}")
    result = frame.rename(columns={str(key): str(value) for key, value in renames.items()})
    return NodeResult(
        outputs={"table": result},
        operation_metadata=dataframe_operation_metadata(
            frame,
            result,
            used_columns=[str(column) for column in renames],
        )
        | {"renamed_columns": {str(key): str(value) for key, value in renames.items()}},
    )


def _classify_enrich(inputs: Mapping[str, Any], parameters: Mapping[str, Any]) -> NodeResult:
    frame = _table_input(inputs)
    config = _mapping_parameter(parameters, "workflow_config")
    result = enrich_crawled_frame(frame, config=config)
    return NodeResult(
        outputs={"table": result},
        operation_metadata=dataframe_operation_metadata(
            frame,
            result,
            used_columns=[
                column
                for column in ("Name", "Path", "relative_path", "struc", "CONTCAR", "Formula")
                if column in frame.columns
            ],
        )
        | {
            "operation": "classify_and_enrich",
            "workflow_config": dict(config),
            "inferred_columns": [
                "adsorbate",
                "record_kind",
                "workflow_system",
                "workflow_facet",
            ],
        },
    )


def _ase_basic_descriptors(inputs: Mapping[str, Any], parameters: Mapping[str, Any]) -> NodeResult:
    frame = _table_input(inputs)
    column = str(parameters["structure_column"])
    if column not in frame.columns:
        raise ValueError(f"Structure column not found: {column}")
    result = frame.copy()
    structures = result[column]
    result["ase_formula"] = structures.map(
        lambda atoms: atoms.get_chemical_formula() if _is_atoms(atoms) else None
    )
    result["ase_natoms"] = structures.map(
        lambda atoms: len(atoms) if _is_atoms(atoms) else float("nan")
    )
    result["ase_volume_A3"] = structures.map(
        lambda atoms: (
            float(atoms.get_volume()) if _is_atoms(atoms) and any(atoms.pbc) else float("nan")
        )
    )
    elements = sorted(
        {
            symbol
            for atoms in structures
            if _is_atoms(atoms)
            for symbol in atoms.get_chemical_symbols()
        }
    )
    for element in elements:
        result[f"ase_count_{element}"] = structures.map(
            lambda atoms, symbol=element: (
                atoms.get_chemical_symbols().count(symbol) if _is_atoms(atoms) else float("nan")
            )
        )
    invalid = int(structures.map(lambda value: not _is_atoms(value)).sum())
    diagnostics = (
        (
            NodeDiagnostic(
                "warning", "missing_ase_structure", f"{invalid} rows have no ASE Atoms value"
            ),
        )
        if invalid
        else ()
    )
    return NodeResult(
        outputs={"table": result},
        diagnostics=diagnostics,
        operation_metadata=dataframe_operation_metadata(frame, result, used_columns=[column])
        | {"invalid_structure_rows": invalid},
    )


def _linear_energy(inputs: Mapping[str, Any], parameters: Mapping[str, Any]) -> NodeResult:
    frame = _table_input(inputs)
    terms = _mapping_parameter(parameters, "terms")
    if not terms:
        raise ValueError("At least one energy term is required")
    columns = [str(column) for column in terms]
    _require_numeric_columns(frame, columns)
    value = pd.Series(float(parameters.get("constant", 0.0)), index=frame.index, dtype=float)
    for column, coefficient in terms.items():
        value = value + pd.to_numeric(frame[str(column)], errors="coerce") * float(coefficient)
    output = str(parameters["output_column"])
    result = frame.copy()
    result[output] = value
    return NodeResult(
        outputs={"table": result},
        operation_metadata=dataframe_operation_metadata(frame, result, used_columns=columns)
        | {"energy_terms": {str(key): float(value) for key, value in terms.items()}, "unit": "eV"},
    )


def _formation_energy(inputs: Mapping[str, Any], parameters: Mapping[str, Any]) -> NodeResult:
    frame = _table_input(inputs)
    energy_column = str(parameters["energy_column"])
    count_columns = _mapping_parameter(parameters, "count_columns")
    references = _mapping_parameter(parameters, "reference_energies")
    if set(count_columns) != set(references):
        raise ValueError("count_columns and reference_energies must define the same species")
    used = [energy_column, *(str(column) for column in count_columns.values())]
    _require_numeric_columns(frame, used)
    value = pd.to_numeric(frame[energy_column], errors="coerce").astype(float)
    total_count = pd.Series(0.0, index=frame.index)
    for species, count_column in count_columns.items():
        count = pd.to_numeric(frame[str(count_column)], errors="coerce")
        value = value - count * float(references[species])
        total_count = total_count + count
    if parameters.get("normalization") == "per_atom":
        value = value / total_count.where(total_count.ne(0))
    output = str(parameters.get("output_column", "formation_energy"))
    result = frame.copy()
    result[output] = value
    return NodeResult(
        outputs={"table": result},
        operation_metadata=dataframe_operation_metadata(frame, result, used_columns=used)
        | {
            "reference_species": list(count_columns),
            "normalization": parameters.get("normalization", "total"),
            "unit": "eV" if parameters.get("normalization") == "total" else "eV/atom",
        },
    )


def _alloy_formation_with_reservoirs(
    inputs: Mapping[str, Any], parameters: Mapping[str, Any]
) -> NodeResult:
    frame = _named_table_input(inputs, "calculations")
    reservoirs = _named_table_input(inputs, "reservoirs")
    energy_column = str(parameters["energy_column"])
    count_columns = _mapping_parameter(parameters, "count_columns")
    used = [energy_column, *(str(column) for column in count_columns.values())]
    _require_numeric_columns(frame, used)
    reservoir_values, reservoir_basis = _reservoir_values(reservoirs)
    expected_basis = str(parameters.get("energy_basis", "electronic_E"))
    basis_mismatch = bool(reservoir_basis and reservoir_basis != {expected_basis})
    missing = sorted(str(species) for species in count_columns if species not in reservoir_values)
    if (missing or basis_mismatch) and parameters.get("missing_reservoir_policy") == "error":
        detail = f"missing reservoirs: {missing}" if missing else "reservoir energy basis mismatch"
        raise ValueError(detail)

    value = pd.to_numeric(frame[energy_column], errors="coerce").astype(float)
    total_count = pd.Series(0.0, index=frame.index)
    modifier_count = pd.Series(0.0, index=frame.index)
    modifier_species = str(parameters.get("modifier_species", ""))
    row_missing = pd.Series("", index=frame.index, dtype=object)
    for species, count_column in count_columns.items():
        count = pd.to_numeric(frame[str(count_column)], errors="coerce")
        total_count += count.fillna(0.0)
        if str(species) == modifier_species:
            modifier_count = count.fillna(0.0)
        if species in reservoir_values:
            value = value - count * reservoir_values[species]
        else:
            affected = count.fillna(0.0).ne(0.0)
            row_missing.loc[affected] = row_missing.loc[affected].map(
                lambda current, name=str(species): ";".join(filter(None, (current, name)))
            )
    normalization = str(parameters.get("normalization", "per_atom"))
    if normalization == "per_atom":
        value = value / total_count.where(total_count.ne(0.0))
    elif normalization == "per_modifier":
        value = value / modifier_count.where(modifier_count.ne(0.0))
    status = pd.Series("ok", index=frame.index, dtype=object)
    status.loc[row_missing.ne("")] = "missing_reservoir"
    if basis_mismatch:
        status[:] = "incompatible_energy_basis"
    value.loc[status.ne("ok")] = float("nan")
    output = str(parameters.get("output_column", "alloy_formation_energy"))
    result = frame.copy()
    result[output] = value
    result[f"{output}_status"] = status
    result[f"{output}_missing_reservoirs"] = row_missing
    diagnostics = _reservoir_diagnostics(missing, basis_mismatch, expected_basis, reservoir_basis)
    return NodeResult(
        outputs={"table": result},
        diagnostics=diagnostics,
        operation_metadata=dataframe_operation_metadata(frame, result, used_columns=used)
        | {
            "energy_basis": expected_basis,
            "normalization": normalization,
            "reservoir_species": sorted(reservoir_values),
            "missing_reservoirs": missing,
            "incomplete_rows": int(status.ne("ok").sum()),
        },
    )


def _adsorption_with_reservoirs(
    inputs: Mapping[str, Any], parameters: Mapping[str, Any]
) -> NodeResult:
    frame = _named_table_input(inputs, "calculations")
    reservoirs = _named_table_input(inputs, "reservoirs")
    energy_column = str(parameters["energy_column"])
    surface_column = str(parameters["surface_reference_column"])
    stoichiometry = _mapping_parameter(parameters, "stoichiometry")
    used = [energy_column, surface_column]
    for source in stoichiometry.values():
        if isinstance(source, str):
            used.append(source)
    _require_numeric_columns(frame, used)
    reservoir_values, reservoir_basis = _reservoir_values(reservoirs)
    expected_basis = str(parameters.get("energy_basis", "electronic_E"))
    basis_mismatch = bool(reservoir_basis and reservoir_basis != {expected_basis})
    missing = sorted(str(species) for species in stoichiometry if species not in reservoir_values)
    if (missing or basis_mismatch) and parameters.get("missing_reservoir_policy") == "error":
        detail = f"missing reservoirs: {missing}" if missing else "reservoir energy basis mismatch"
        raise ValueError(detail)

    value = pd.to_numeric(frame[energy_column], errors="coerce") - pd.to_numeric(
        frame[surface_column], errors="coerce"
    )
    row_missing = pd.Series("", index=frame.index, dtype=object)
    for species, source in stoichiometry.items():
        count = (
            pd.to_numeric(frame[str(source)], errors="coerce")
            if isinstance(source, str)
            else pd.Series(float(source), index=frame.index)
        )
        if species in reservoir_values:
            value = value - count * reservoir_values[species]
        else:
            affected = count.fillna(0.0).ne(0.0)
            row_missing.loc[affected] = row_missing.loc[affected].map(
                lambda current, name=str(species): ";".join(filter(None, (current, name)))
            )
    status = pd.Series("ok", index=frame.index, dtype=object)
    status.loc[row_missing.ne("")] = "missing_reservoir"
    if basis_mismatch:
        status[:] = "incompatible_energy_basis"
    value.loc[status.ne("ok")] = float("nan")
    output = str(parameters.get("output_column", "adsorption_energy"))
    result = frame.copy()
    result[output] = value
    result[f"{output}_status"] = status
    result[f"{output}_missing_reservoirs"] = row_missing
    diagnostics = _reservoir_diagnostics(missing, basis_mismatch, expected_basis, reservoir_basis)
    return NodeResult(
        outputs={"table": result},
        diagnostics=diagnostics,
        operation_metadata=dataframe_operation_metadata(frame, result, used_columns=used)
        | {
            "energy_basis": expected_basis,
            "reservoir_species": sorted(reservoir_values),
            "missing_reservoirs": missing,
            "incomplete_rows": int(status.ne("ok").sum()),
        },
    )


def _reaction_energy(inputs: Mapping[str, Any], parameters: Mapping[str, Any]) -> NodeResult:
    frame = _table_input(inputs)
    terms = _mapping_parameter(parameters, "terms")
    if not terms:
        raise ValueError("Reaction energy requires at least one state-energy term")
    used = [str(column) for column in terms]
    _require_numeric_columns(frame, used)
    value = pd.Series(float(parameters.get("constant", 0.0)), index=frame.index, dtype=float)
    for column, coefficient in terms.items():
        value += pd.to_numeric(frame[str(column)], errors="coerce") * float(coefficient)
    output = str(parameters.get("output_column", "reaction_energy"))
    result = frame.copy()
    result[output] = value
    result[f"{output}_status"] = value.map(lambda item: "ok" if pd.notna(item) else "invalid_input")
    return NodeResult(
        outputs={"table": result},
        operation_metadata=dataframe_operation_metadata(frame, result, used_columns=used)
        | {
            "operation": "reaction_energy",
            "stoichiometric_terms": {str(key): float(value) for key, value in terms.items()},
            "energy_basis": str(parameters.get("energy_basis", "electronic_E")),
            "reference_scheme": str(parameters.get("reference_scheme", "declared")),
            "incomplete_rows": int(result[f"{output}_status"].ne("ok").sum()),
        },
    )


def _gibbs_free_energy(inputs: Mapping[str, Any], parameters: Mapping[str, Any]) -> NodeResult:
    frame = _table_input(inputs)
    energy_column = str(parameters.get("energy_column", "E"))
    if energy_column not in frame.columns:
        raise ValueError(f"Energy column not found: {energy_column}")
    result = add_symbolic_gibbs_free_energy(frame, energy_column=energy_column)
    model = str(parameters.get("thermo_model", "adsorbate"))
    expression_column = "G_gas_T" if model == "gas" else "G_adsorbate_T"
    missing_column = "G_gas_missing_terms" if model == "gas" else "G_adsorbate_missing_terms"
    temperature = parameters.get("temperature", "")
    output = str(parameters.get("output_column", "free_energy"))
    if temperature in (None, ""):
        result[output] = result[expression_column]
    else:
        numeric_temperature = float(temperature)
        additive_columns = (
            (energy_column, "E_ZPE", "Cv_trans", "Cv_rot", "Cv_vib")
            if model == "gas"
            else (energy_column, "E_ZPE", "Cv_vib")
        )
        entropy_columns = (
            ("S_trans", "S_rot", "S_vib") if model == "gas" else ("S_vib",)
        )
        additive = sum(
            (
                pd.to_numeric(
                    result[column]
                    if column in result
                    else pd.Series(float("nan"), index=result.index),
                    errors="coerce",
                )
                for column in additive_columns
            ),
            start=pd.Series(0.0, index=result.index),
        )
        entropy = sum(
            (
                pd.to_numeric(
                    result[column]
                    if column in result
                    else pd.Series(float("nan"), index=result.index),
                    errors="coerce",
                )
                for column in entropy_columns
            ),
            start=pd.Series(0.0, index=result.index),
        )
        result[output] = (additive - numeric_temperature * entropy).where(
            result[missing_column].eq("")
        )
    result[f"{output}_status"] = result[missing_column].map(
        lambda missing: "ok" if not str(missing) else "missing_thermochemistry"
    )
    missing_rows = int(result[f"{output}_status"].ne("ok").sum())
    diagnostics = (
        (
            NodeDiagnostic(
                "warning",
                "missing_thermochemistry",
                f"{missing_rows} rows lack terms required by the {model} thermochemistry model",
            ),
        )
        if missing_rows
        else ()
    )
    return NodeResult(
        outputs={"table": result},
        diagnostics=diagnostics,
        operation_metadata=dataframe_operation_metadata(
            frame,
            result,
            used_columns=[
                energy_column,
                "E_ZPE",
                *(("Cv_trans", "Cv_rot", "Cv_vib", "S_trans", "S_rot", "S_vib")
                  if model == "gas" else ("Cv_vib", "S_vib")),
            ],
        )
        | {
            "operation": "gibbs_free_energy",
            "thermo_model": model,
            "temperature": temperature if temperature not in (None, "") else "symbolic_T",
            "incomplete_rows": missing_rows,
        },
    )


def _surface_alloy_formation(
    inputs: Mapping[str, Any], parameters: Mapping[str, Any]
) -> NodeResult:
    frame = _named_table_input(inputs, "calculations")
    reservoirs = _named_table_input(inputs, "reservoirs")
    energy_column = str(parameters["energy_column"])
    name_column = str(parameters.get("name_column", "Name"))
    reference_name_column = str(
        parameters.get("reference_name_column", "surface_reference_name")
    )
    count_columns = _mapping_parameter(parameters, "count_columns")
    used = [energy_column, name_column, reference_name_column]
    used.extend(str(column) for column in count_columns.values())
    _require_numeric_columns(
        frame, [energy_column, *(str(column) for column in count_columns.values())]
    )
    for column in (name_column, reference_name_column):
        if column not in frame:
            raise KeyError(f"Missing required column: {column}")
    reservoir_values, reservoir_basis = _reservoir_values(reservoirs)
    expected_basis = str(parameters.get("energy_basis", "electronic_E"))
    basis_mismatch = bool(reservoir_basis and reservoir_basis != {expected_basis})
    references: dict[str, pd.Series] = {}
    for _, reference in frame.iterrows():
        references.setdefault(str(reference.get(name_column, "")), reference)
    value = pd.Series(float("nan"), index=frame.index, dtype=float)
    missing_species: set[str] = set()
    missing_references = 0
    invalid_rows = 0
    for index, row in frame.iterrows():
        reference = references.get(str(row.get(reference_name_column, "")))
        if reference is None:
            missing_references += 1
            continue
        row_energy = pd.to_numeric(pd.Series([row.get(energy_column)]), errors="coerce").iloc[0]
        reference_energy = pd.to_numeric(
            pd.Series([reference.get(energy_column)]), errors="coerce"
        ).iloc[0]
        candidate = float(row_energy - reference_energy)
        valid = bool(np.isfinite(row_energy) and np.isfinite(reference_energy))
        for species, column in count_columns.items():
            row_count = pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
            reference_count = pd.to_numeric(
                pd.Series([reference.get(column)]), errors="coerce"
            ).iloc[0]
            delta = row_count - reference_count
            if not np.isfinite(delta):
                valid = False
            elif not np.isclose(delta, 0.0):
                if species not in reservoir_values:
                    missing_species.add(str(species))
                    valid = False
                else:
                    candidate -= float(delta) * reservoir_values[str(species)]
        if valid and not basis_mismatch:
            value.at[index] = candidate
        else:
            invalid_rows += 1
    missing = sorted(missing_species)
    if (missing or missing_references or basis_mismatch) and parameters.get(
        "missing_reservoir_policy"
    ) == "error":
        if missing:
            raise ValueError(f"missing reservoirs: {missing}")
        if missing_references:
            raise ValueError(f"missing surface references: {missing_references}")
        raise ValueError("reservoir energy basis mismatch")
    output = str(parameters.get("output_column", "surface_alloy_formation_energy"))
    result = frame.copy()
    result[output] = value
    diagnostics = list(
        _reservoir_diagnostics(missing, basis_mismatch, expected_basis, reservoir_basis)
    )
    if missing_references:
        diagnostics.append(
            NodeDiagnostic(
                "warning",
                "missing_surface_reference",
                f"{missing_references} rows did not match a reference calculation",
            )
        )
    return NodeResult(
        outputs={"table": result},
        diagnostics=tuple(diagnostics),
        operation_metadata=dataframe_operation_metadata(frame, result, used_columns=used)
        | {
            "operation": "surface_alloy_formation_energy",
            "energy_basis": expected_basis,
            "missing_reference_rows": missing_references,
            "invalid_rows": invalid_rows,
            "balanced_species": sorted(str(species) for species in count_columns),
            "reservoir_species": sorted(reservoir_values),
            "missing_reservoirs": missing,
            "incomplete_rows": int(value.isna().sum()),
        },
    )
def _oxide_buffered_inputs(
    inputs: Mapping[str, Any], parameters: Mapping[str, Any]
) -> NodeResult:
    frame = _table_input(inputs)
    formula = _mapping_parameter(parameters, "oxide_formula_unit")
    rules = replace(
        surface_alloy_comparability_rules_for_preset(
            str(parameters.get("surface_curation", "strict"))
        ),
        drop_unqualified_hkl_when_preferred_variant_present=bool(
            parameters.get("drop_plain_211_when_211_hk_exists", True)
        ),
    )
    assets = build_oxide_buffered_input_assets(
        frame,
        system=OxideBufferedSystem(
            label=str(parameters.get("label", "")),
            host=str(parameters.get("host", "")),
            modifier=str(parameters.get("modifier", "")),
            oxide_name=str(parameters.get("oxide_name", "")),
            oxide_formula_unit={str(key): int(value) for key, value in formula.items()},
        ),
        temperature_K=float(parameters.get("temperature_K", 500.0)),
        fmax_threshold_eV_per_A=float(parameters.get("fmax_threshold_eV_per_A", 0.05)),
        dmu_O_grid_points=int(parameters.get("dmu_O_grid_points", 301)),
        facets=tuple(str(value) for value in parameters.get("facets", ())),
        comparability_rules=rules,
    )
    return NodeResult(
        outputs={
            "bulk": assets.bulk_formation_inputs,
            "surfaces": assets.clean_surface_grand_potential_inputs,
            "adsorption": assets.adsorption_grand_potential_inputs,
            "references": assets.reference_states,
            "chemical_potentials": assets.oxide_buffered_mu_scan,
            "audit": assets.exclusion_ledger,
        },
        operation_metadata=assets.metadata,
    )


def _table_input(inputs: Mapping[str, Any]) -> pd.DataFrame:
    frame = inputs.get("table")
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Node requires a pandas DataFrame on input port 'table'")
    return frame


def _named_table_input(inputs: Mapping[str, Any], name: str) -> pd.DataFrame:
    frame = inputs.get(name)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"Node requires a pandas DataFrame on input port {name!r}")
    return frame


def _count_series(frame: pd.DataFrame, source: Any) -> pd.Series:
    if isinstance(source, str):
        if not source:
            return pd.Series(float("nan"), index=frame.index, dtype=float)
        if source not in frame.columns:
            raise ValueError(f"Count column not found: {source}")
        return pd.to_numeric(frame[source], errors="coerce")
    try:
        value = float(source)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Count source must be a column name or number, got {source!r}") from exc
    return pd.Series(value, index=frame.index, dtype=float)


def _evaluate_temperature_expression(expression: Any, temperature: float) -> float:
    try:
        evaluated = sp.sympify(expression).subs(sp.Symbol("T", positive=True), float(temperature))
        if getattr(evaluated, "free_symbols", set()):
            return float("nan")
        return float(evaluated)
    except (TypeError, ValueError, sp.SympifyError):
        return float("nan")


def _reservoir_values(reservoirs: pd.DataFrame) -> tuple[dict[str, float], set[str]]:
    required = {"species", "energy", "energy_basis"}
    missing_columns = sorted(required.difference(reservoirs.columns))
    if missing_columns:
        raise ValueError(f"Reservoir table is missing columns: {missing_columns}")
    active = reservoirs.copy()
    active["energy"] = pd.to_numeric(active["energy"], errors="coerce")
    active = active.loc[active["energy"].notna()]
    duplicate = active["species"].astype(str).duplicated(keep=False)
    if duplicate.any():
        names = sorted(active.loc[duplicate, "species"].astype(str).unique())
        raise ValueError(f"Reservoir species must be unique: {names}")
    values = dict(zip(active["species"].astype(str), active["energy"].astype(float), strict=True))
    basis = set(active["energy_basis"].dropna().astype(str))
    return values, basis


def _reservoir_diagnostics(
    missing: list[str],
    basis_mismatch: bool,
    expected_basis: str,
    actual_basis: set[str],
) -> tuple[NodeDiagnostic, ...]:
    diagnostics: list[NodeDiagnostic] = []
    if missing:
        diagnostics.append(
            NodeDiagnostic(
                "warning",
                "missing_reservoir",
                "Reservoirs are not defined yet: " + ", ".join(missing),
            )
        )
    if basis_mismatch:
        diagnostics.append(
            NodeDiagnostic(
                "error",
                "incompatible_reservoir_energy_basis",
                f"Recipe expects {expected_basis!r}, reservoir table declares {sorted(actual_basis)!r}",
            )
        )
    return tuple(diagnostics)


def _temporary_column(frame: pd.DataFrame, base: str) -> str:
    candidate = base
    suffix = 1
    while candidate in frame.columns:
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def _mapping_parameter(parameters: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = parameters.get(name, {})
    if not isinstance(value, Mapping):
        raise TypeError(f"Parameter {name!r} must be a JSON object")
    return value


def _require_numeric_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Required columns not found: {missing}")
    invalid = [
        column
        for column in columns
        if pd.to_numeric(frame[column], errors="coerce").notna().sum() == 0
    ]
    if invalid:
        raise ValueError(f"Columns contain no numeric values: {invalid}")


def _is_atoms(value: Any) -> bool:
    return hasattr(value, "get_chemical_symbols") and hasattr(value, "get_chemical_formula")
