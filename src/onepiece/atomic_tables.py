from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from ase import Atoms

from onepiece.ase_analysis import centeroflayer
from onepiece.row_identity import ROW_UID_COLUMN, add_stable_row_identity
from onepiece.vasp import add_atomic_charge_descriptors
from onepiece.workspace import OperationDiagnostic, TableOperationResult

ATOMIC_ROW_UID = "row_uid"
ATOMIC_INDEX = "atom_index"


def ensure_calculation_row_identity(
    frame: pd.DataFrame, *, dataset_id: str
) -> tuple[pd.DataFrame, tuple[OperationDiagnostic, ...]]:
    if ROW_UID_COLUMN in frame.columns:
        result = frame.copy()
        invalid = result[ROW_UID_COLUMN].isna() | result[ROW_UID_COLUMN].astype(str).eq("")
        if invalid.any():
            raise ValueError(f"{int(invalid.sum())} calculation rows have no stable row identity")
        if result[ROW_UID_COLUMN].duplicated().any():
            raise ValueError("Calculation row identities must be unique")
        return result, ()
    result, report = add_stable_row_identity(frame, dataset_id=dataset_id)
    diagnostics = (
        OperationDiagnostic(
            "warning",
            "ambiguous_calculation_identity",
            f"{report.ambiguous_count} rows have duplicate source identity material",
        ),
    ) if report.ambiguous_count else ()
    return result, diagnostics


def build_atomic_table(
    calculations: pd.DataFrame,
    *,
    dataset_id: str,
    structure_column: str = "struc",
    include_layers: bool = True,
    allow_initial_magnetic_moments: bool = False,
) -> TableOperationResult:
    """Expand every readable structure to an all-atoms MultiIndex table."""
    identified, identity_diagnostics = ensure_calculation_row_identity(
        calculations, dataset_id=dataset_id
    )
    if structure_column not in identified.columns:
        raise ValueError(f"Structure column not found: {structure_column}")
    rows: list[dict[str, Any]] = []
    diagnostics = list(identity_diagnostics)
    for _, calculation in identified.iterrows():
        row_uid = str(calculation[ROW_UID_COLUMN])
        atoms = calculation.get(structure_column)
        source_path = _optional_text(calculation.get("Path"))
        if not isinstance(atoms, Atoms):
            diagnostics.append(
                OperationDiagnostic(
                    "warning",
                    "missing_structure",
                    "Atomic table row could not be created because no ASE Atoms object is available",
                    row_uid=row_uid,
                    source_path=source_path,
                )
            )
            continue
        positions = np.asarray(atoms.positions, dtype=float)
        scaled = _scaled_positions(atoms)
        fixed = _fixed_atom_indices(atoms)
        layers = (
            centeroflayer(atoms)[0]
            if include_layers and len(atoms)
            else np.array([], dtype=int)
        )
        arrays = _atomic_arrays(
            calculation,
            atoms,
            allow_initial_magnetic_moments=allow_initial_magnetic_moments,
        )
        for atom_index, element in enumerate(atoms.get_chemical_symbols()):
            row = {
                ATOMIC_ROW_UID: row_uid,
                ATOMIC_INDEX: atom_index,
                "calculation_name": _calculation_name(calculation),
                "source_path": source_path,
                "element": element,
                "x": float(positions[atom_index, 0]),
                "y": float(positions[atom_index, 1]),
                "z": float(positions[atom_index, 2]),
                "scaled_x": float(scaled[atom_index, 0]),
                "scaled_y": float(scaled[atom_index, 1]),
                "scaled_z": float(scaled[atom_index, 2]),
                "tag": int(atoms.get_tags()[atom_index]),
                "is_fixed": atom_index in fixed,
                "layer_index": int(layers[atom_index]) if len(layers) == len(atoms) else pd.NA,
                "integrated_electron_population": _array_value(arrays["populations"], atom_index),
                "valence_reference_electrons": _array_value(arrays["valence"], atom_index),
                "atomic_charge_e": _array_value(arrays["charges"], atom_index),
                "charge_source": calculation.get("charge_source_used"),
                "charge_status": arrays["charge_status"],
                "charge_issue": arrays["charge_issue"],
                "atomic_magnetic_moment_muB": _array_value(arrays["moments"], atom_index),
                "magnetic_moment_source": arrays["moment_source"],
                "magnetic_status": arrays["magnetic_status"],
                "magnetic_issue": arrays["magnetic_issue"],
            }
            rows.append(row)
        diagnostics.extend(
            _array_diagnostics(
                calculation,
                atoms,
                row_uid,
                source_path,
                allow_initial_magnetic_moments=allow_initial_magnetic_moments,
            )
        )
    table = pd.DataFrame(rows, columns=_atomic_columns())
    table = table.set_index([ATOMIC_ROW_UID, ATOMIC_INDEX], drop=False)
    return TableOperationResult(
        tables={"atoms": table, "calculations": identified},
        diagnostics=tuple(diagnostics),
        metadata={
            "operation": "build_atomic_table",
            "input_calculation_rows": len(calculations),
            "output_atomic_rows": len(table),
            "calculations_without_structures": sum(item.code == "missing_structure" for item in diagnostics),
            "structure_column": structure_column,
            "allow_initial_magnetic_moments": allow_initial_magnetic_moments,
            "table_kinds": {"atoms": "atoms", "calculations": "calculations"},
        },
    )


def derive_atomic_properties(
    calculations: pd.DataFrame,
    *,
    dataset_id: str,
    structure_column: str = "struc",
    read_charges: bool = True,
    charge_source: str = "acf",
    calculation_path_column: str = "Path",
    acf_path_column: str = "",
    chgcar_path_column: str = "",
    evaluation_mode: bool | None = None,
    allow_initial_magnetic_moments: bool = False,
) -> TableOperationResult:
    """Materialize charge data, then return calculation- and atom-grain tables."""
    identified, identity_diagnostics = ensure_calculation_row_identity(
        calculations, dataset_id=dataset_id
    )
    enriched = identified
    if read_charges:
        enriched = add_atomic_charge_descriptors(
            enriched,
            charge_source=charge_source,
            acf_path_column=acf_path_column,
            chgcar_path_column=chgcar_path_column,
            calculation_path_column=calculation_path_column,
            structure_column=structure_column,
            evaluation_mode=evaluation_mode,
        )
    atomic = build_atomic_table(
        enriched,
        dataset_id=dataset_id,
        structure_column=structure_column,
        allow_initial_magnetic_moments=allow_initial_magnetic_moments,
    )
    diagnostics = list(identity_diagnostics) + list(atomic.diagnostics)
    for _, row in enriched.iterrows():
        error = row.get("charge_read_error")
        if isinstance(error, str) and error:
            diagnostics.append(
                OperationDiagnostic(
                    "warning",
                    "charge_read_error",
                    error,
                    row_uid=str(row[ROW_UID_COLUMN]),
                    source_path=_optional_text(row.get(calculation_path_column)),
                )
            )
    metadata = dict(atomic.metadata) | {
        "operation": "derive_atomic_properties",
        "charge_source": charge_source,
        "charge_rows_ok": int(atomic.tables["atoms"]["atomic_charge_e"].notna().sum()),
        "magnetic_rows_ok": int(
            atomic.tables["atoms"]["atomic_magnetic_moment_muB"].notna().sum()
        ),
    }
    return TableOperationResult(
        tables={"calculations": enriched, "atoms": atomic.tables["atoms"]},
        diagnostics=tuple(diagnostics),
        metadata=metadata,
    )


def aggregate_atomic_properties(atoms: pd.DataFrame) -> pd.DataFrame:
    _require_atomic_index(atoms)
    grouped = atoms.groupby(level=ATOMIC_ROW_UID, sort=False)
    summary = grouped.agg(
        atom_count=("element", "size"),
        atoms_with_charge=("atomic_charge_e", "count"),
        total_atomic_charge_e=("atomic_charge_e", lambda values: values.sum(min_count=1)),
        atoms_with_magnetic_moment=("atomic_magnetic_moment_muB", "count"),
        total_magnetic_moment_muB=(
            "atomic_magnetic_moment_muB",
            lambda values: values.sum(min_count=1),
        ),
    )
    return summary


def compare_atomic_reference(
    atoms: pd.DataFrame,
    *,
    reference_by_row_uid: Mapping[str, str],
) -> TableOperationResult:
    """Compare atoms by validated element and atom index against explicit references."""
    _require_atomic_index(atoms)
    result = atoms.copy()
    result["reference_row_uid"] = None
    result["reference_match_status"] = "reference_not_declared"
    result["delta_atomic_charge_e"] = np.nan
    result["delta_atomic_magnetic_moment_muB"] = np.nan
    diagnostics: list[OperationDiagnostic] = []
    for row_uid, reference_uid in reference_by_row_uid.items():
        if row_uid not in result.index.get_level_values(ATOMIC_ROW_UID):
            diagnostics.append(OperationDiagnostic("warning", "target_not_found", f"Target {row_uid!r} is absent", row_uid=row_uid))
            continue
        if reference_uid not in result.index.get_level_values(ATOMIC_ROW_UID):
            diagnostics.append(OperationDiagnostic("warning", "reference_not_found", f"Reference {reference_uid!r} is absent", row_uid=row_uid))
            continue
        target = result.xs(row_uid, level=ATOMIC_ROW_UID, drop_level=False)
        reference = result.xs(reference_uid, level=ATOMIC_ROW_UID, drop_level=False)
        reference_by_index = reference.set_index(ATOMIC_INDEX, drop=False)
        for index, target_row in target.iterrows():
            atom_index = int(target_row[ATOMIC_INDEX])
            result.at[index, "reference_row_uid"] = reference_uid
            if atom_index not in reference_by_index.index:
                result.at[index, "reference_match_status"] = "reference_atom_missing"
                continue
            reference_row = reference_by_index.loc[atom_index]
            if str(reference_row["element"]) != str(target_row["element"]):
                result.at[index, "reference_match_status"] = "element_mismatch"
                continue
            result.at[index, "reference_match_status"] = "matched_by_index_and_element"
            result.at[index, "delta_atomic_charge_e"] = _difference(target_row["atomic_charge_e"], reference_row["atomic_charge_e"])
            result.at[index, "delta_atomic_magnetic_moment_muB"] = _difference(target_row["atomic_magnetic_moment_muB"], reference_row["atomic_magnetic_moment_muB"])
    return TableOperationResult(
        tables={"atoms": result},
        diagnostics=tuple(diagnostics),
        metadata={"operation": "compare_atomic_reference", "reference_count": len(reference_by_row_uid), "table_kinds": {"atoms": "atoms"}},
    )


def _atomic_arrays(
    row: pd.Series,
    atoms: Atoms,
    *,
    allow_initial_magnetic_moments: bool = False,
) -> dict[str, Any]:
    populations = _numeric_array(row.get("integrated_electron_populations"))
    charges = _numeric_array(row.get("atomic_charges"))
    moments = _numeric_array(row.get("atomic_magnetic_moments"))
    moment_source = row.get("magnetic_moment_source")
    if moments is None:
        keys = ("magmoms", "initial_magmoms") if allow_initial_magnetic_moments else ("magmoms",)
        for key in keys:
            candidate = _numeric_array(getattr(atoms, "arrays", {}).get(key))
            if candidate is not None and len(candidate) == len(atoms):
                moments = candidate
                moment_source = "ase_final_array" if key == "magmoms" else "ase_initial_array"
                break
    charge_issue = _length_issue(populations, charges, len(atoms))
    magnetic_issue = _single_length_issue(moments, len(atoms), "magnetic moment")
    if populations is not None and len(populations) != len(atoms):
        populations = None
    if charges is not None and len(charges) != len(atoms):
        charges = None
    if moments is not None and len(moments) != len(atoms):
        moments = None
    valence = populations + charges if populations is not None and charges is not None else None
    return {
        "populations": populations,
        "charges": charges,
        "valence": valence,
        "moments": moments,
        "charge_status": "available" if charges is not None and not charge_issue else ("population_only" if populations is not None and charges is None else "unavailable"),
        "charge_issue": charge_issue or row.get("charge_read_error") or "",
        "moment_source": moment_source,
        "magnetic_status": "available" if moments is not None and not magnetic_issue else "unavailable",
        "magnetic_issue": magnetic_issue,
    }


def _array_diagnostics(
    row: pd.Series,
    atoms: Atoms,
    row_uid: str,
    source_path: str | None,
    *,
    allow_initial_magnetic_moments: bool = False,
) -> list[OperationDiagnostic]:
    arrays = _atomic_arrays(
        row,
        atoms,
        allow_initial_magnetic_moments=allow_initial_magnetic_moments,
    )
    diagnostics = []
    if arrays["charge_issue"]:
        diagnostics.append(OperationDiagnostic("warning", "atomic_charge_incomplete", str(arrays["charge_issue"]), row_uid=row_uid, source_path=source_path))
    if arrays["magnetic_issue"]:
        diagnostics.append(OperationDiagnostic("warning", "atomic_magnetism_incomplete", str(arrays["magnetic_issue"]), row_uid=row_uid, source_path=source_path))
    return diagnostics


def _atomic_columns() -> list[str]:
    return [ATOMIC_ROW_UID, ATOMIC_INDEX, "calculation_name", "source_path", "element", "x", "y", "z", "scaled_x", "scaled_y", "scaled_z", "tag", "is_fixed", "layer_index", "integrated_electron_population", "valence_reference_electrons", "atomic_charge_e", "charge_source", "charge_status", "charge_issue", "atomic_magnetic_moment_muB", "magnetic_moment_source", "magnetic_status", "magnetic_issue"]


def _numeric_array(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    try:
        array = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    return array


def _array_value(array: np.ndarray | None, index: int) -> float:
    return float(array[index]) if array is not None and index < len(array) else float("nan")


def _length_issue(populations: np.ndarray | None, charges: np.ndarray | None, expected: int) -> str:
    issues = []
    if populations is not None and len(populations) != expected:
        issues.append(f"electron population length {len(populations)} != atom count {expected}")
    if charges is not None and len(charges) != expected:
        issues.append(f"charge length {len(charges)} != atom count {expected}")
    return "; ".join(issues)


def _single_length_issue(values: np.ndarray | None, expected: int, label: str) -> str:
    return f"{label} length {len(values)} != atom count {expected}" if values is not None and len(values) != expected else ""


def _scaled_positions(atoms: Atoms) -> np.ndarray:
    try:
        return np.asarray(atoms.get_scaled_positions(wrap=False), dtype=float)
    except (ValueError, np.linalg.LinAlgError):
        return np.full((len(atoms), 3), np.nan)


def _fixed_atom_indices(atoms: Atoms) -> set[int]:
    indices: set[int] = set()
    for constraint in atoms.constraints:
        try:
            indices.update(int(value) for value in constraint.get_indices())
        except (AttributeError, TypeError):
            continue
    return indices


def _calculation_name(row: pd.Series) -> str:
    for column in ("Name", "calculation_name", "Path"):
        value = row.get(column)
        if value is not None and str(value):
            return str(value)
    return ""


def _optional_text(value: Any) -> str | None:
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


def _require_atomic_index(atoms: pd.DataFrame) -> None:
    if not isinstance(atoms.index, pd.MultiIndex) or atoms.index.names != [ATOMIC_ROW_UID, ATOMIC_INDEX]:
        raise ValueError("Atomic table must use MultiIndex ('row_uid', 'atom_index')")
    if not atoms.index.is_unique:
        raise ValueError("Atomic table index must be unique")


def _difference(left: Any, right: Any) -> float:
    left_number = pd.to_numeric(left, errors="coerce")
    right_number = pd.to_numeric(right, errors="coerce")
    return float(left_number - right_number) if pd.notna(left_number) and pd.notna(right_number) else float("nan")
