"""Export a materialized workflow node as a portable calculation bundle."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms
from ase.io import write

from onepiece.dftdataframe_import import (
    Frequency,
    InputParameters,
    read_kpoints_parameters,
)
from onepiece.row_identity import ROW_LINEAGE_COLUMN, ROW_UID_COLUMN


@dataclass(frozen=True, slots=True)
class NodeExportResult:
    """Summary of one calculation-bundle export."""

    output_directory: str
    table_file: str
    manifest_file: str
    source_row_count: int
    row_count: int
    excluded_non_pure_count: int
    contcar_count: int
    missing_path_count: int
    missing_incar_count: int
    missing_structure_count: int


@dataclass(frozen=True, slots=True)
class StructureImageExportResult:
    output_directory: str
    row_count: int
    image_count: int
    missing_structure_count: int
    failed_count: int


class ImpureCalculationRowsError(ValueError):
    """Raised when derived rows are present in a calculation-data export."""

    def __init__(self, rows: tuple[dict[str, object], ...]) -> None:
        self.rows = rows
        preview = []
        for row in rows[:20]:
            source = row.get("source_node")
            location = f"{source}:" if source else ""
            preview.append(
                f"{location}row {row['row']} — Name={row['Name']!r}, E={row['E']!r}"
            )
        suffix = "" if len(rows) <= 20 else f"\n… and {len(rows) - 20} more"
        super().__init__(
            f"{len(rows)} row(s) are not pure calculations because their exact Name and "
            "total E do not exist in the highest parent DataFrame:\n"
            + "\n".join(preview)
            + suffix
        )


def resolve_calculation_lineage(
    frame: pd.DataFrame, authority_frame: pd.DataFrame
) -> pd.DataFrame:
    """Resolve hidden transitive row UIDs to unique root calculation rows."""

    if ROW_LINEAGE_COLUMN not in frame or ROW_UID_COLUMN not in authority_frame:
        return pd.DataFrame(frame).copy()
    requested: list[str] = []
    for value in frame[ROW_LINEAGE_COLUMN]:
        if isinstance(value, str):
            requested.append(value)
        elif isinstance(value, (list, tuple, set, np.ndarray)):
            requested.extend(map(str, value))
    requested = list(dict.fromkeys(requested))
    if not requested:
        return pd.DataFrame(frame).copy()
    authority = pd.DataFrame(authority_frame).drop_duplicates(ROW_UID_COLUMN).set_index(
        ROW_UID_COLUMN, drop=False
    )
    missing = [uid for uid in requested if uid not in authority.index]
    if missing:
        raise ValueError(
            f"Calculation lineage references {len(missing)} row(s) absent from its highest "
            f"parent DataFrame: {missing[:20]}"
        )
    return authority.loc[requested].reset_index(drop=True)


def _safe_name(value: object, position: int) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "")).strip("._")
    return text or f"row_{position + 1}"


def _json_value(value: object) -> object:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, (float, np.floating)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple, dict)):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _csv_value(value: object) -> object:
    normalized = _json_value(value)
    if isinstance(normalized, (list, tuple, dict)):
        return json.dumps(normalized, ensure_ascii=False, sort_keys=True)
    return normalized


def _frequency_csv(values: object) -> str | None:
    if not isinstance(values, list) or not values:
        return None
    serialized: list[float | str] = []
    for value in values:
        if isinstance(value, complex) and value.imag != 0:
            serialized.append(f"{value.imag:g}i")
        else:
            serialized.append(float(np.real(value)))
    return json.dumps(serialized, ensure_ascii=False)


def _structure(row: Mapping[str, object]) -> Atoms | None:
    for column in ("struc", "CONTCAR", "structure", "atoms", "Atoms"):
        candidate = row.get(column)
        if isinstance(candidate, Atoms):
            return candidate
    return None


def _pure_calculation_rows(
    frame: pd.DataFrame, authority_frame: pd.DataFrame
) -> tuple[pd.DataFrame, tuple[dict[str, object], ...]]:
    """Resolve rows to exact ``(Name, E)`` matches in the first/root node."""

    required = {"Name", "E"}
    missing_frame = required.difference(frame.columns)
    missing_authority = required.difference(authority_frame.columns)
    if missing_frame:
        raise ValueError(
            "Calculation export requires Name and E columns; missing from selected "
            f"node: {sorted(missing_frame)}"
        )
    if missing_authority:
        raise ValueError(
            "Calculation export authority requires Name and E columns; missing: "
            f"{sorted(missing_authority)}"
        )

    authority = pd.DataFrame(authority_frame).copy()
    authority["__export_name"] = authority["Name"].astype(str)
    authority["__export_energy"] = pd.to_numeric(authority["E"], errors="coerce")
    authority = authority.loc[authority["__export_energy"].notna()]
    authority = authority.drop_duplicates(["__export_name", "__export_energy"], keep="first")
    lookup = {
        (str(row["__export_name"]), float(row["__export_energy"])): row
        for _, row in authority.iterrows()
    }
    selected: list[pd.Series] = []
    rejected: list[dict[str, object]] = []
    for position, (_, row) in enumerate(frame.iterrows(), start=1):
        energy = pd.to_numeric(pd.Series([row.get("E")]), errors="coerce").iloc[0]
        authority_row = (
            None
            if pd.isna(energy)
            else lookup.get((str(row.get("Name")), float(energy)))
        )
        if authority_row is not None:
            selected.append(authority_row)
        else:
            rejected.append(
                {
                    "row": position,
                    "source_node": row.get("graph_source_node"),
                    "Name": _json_value(row.get("Name")),
                    "E": _json_value(row.get("E")),
                }
            )
    cleaned = pd.DataFrame(selected)
    if not cleaned.empty:
        cleaned = cleaned.drop(columns=["__export_name", "__export_energy"])
        cleaned = cleaned.reset_index(drop=True)
    else:
        cleaned = pd.DataFrame(columns=authority_frame.columns)
    return cleaned, tuple(rejected)


def export_node_structure_images(
    frame: pd.DataFrame,
    output_directory: str | Path,
    *,
    rotation_x: float = 0.0,
    rotation_y: float = 0.0,
    rotation_z: float = 0.0,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> StructureImageExportResult:
    """Export one ASE PNG for every structure in a materialized node."""

    output = Path(output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    rotation = f"{float(rotation_x):g}x,{float(rotation_y):g}y,{float(rotation_z):g}z"
    image_count = missing_count = failed_count = 0
    used_names: dict[str, int] = {}
    total = len(frame)
    for position, (_, row) in enumerate(frame.iterrows(), start=1):
        atoms = _structure(row)
        name = _safe_name(row.get("Name"), position - 1)
        occurrence = used_names.get(name, 0) + 1
        used_names[name] = occurrence
        filename = f"{name}.png" if occurrence == 1 else f"{name}_{occurrence}.png"
        if atoms is None:
            missing_count += 1
        else:
            try:
                write(
                    output / filename,
                    atoms.copy(),
                    format="png",
                    rotation=rotation,
                    show_unit_cell=2,
                )
                image_count += 1
            except Exception:
                failed_count += 1
        if progress_callback is not None:
            progress_callback(position, total, filename)
    return StructureImageExportResult(
        output_directory=str(output),
        row_count=total,
        image_count=image_count,
        missing_structure_count=missing_count,
        failed_count=failed_count,
    )


def export_node_calculation_bundle(
    frame: pd.DataFrame,
    output_directory: str | Path,
    *,
    node_id: str | None = None,
    authority_frame: pd.DataFrame | None = None,
    reject_non_pure: bool = False,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> NodeExportResult:
    """Export table data, VASP inputs, raw modes, and ``Name_CONTCAR`` files."""

    source_row_count = len(frame)
    excluded_non_pure_count = 0
    if authority_frame is not None:
        frame, rejected_rows = _pure_calculation_rows(frame, authority_frame)
        excluded_non_pure_count = len(rejected_rows)
        if reject_non_pure and rejected_rows:
            raise ImpureCalculationRowsError(rejected_rows)

    output = Path(output_directory).expanduser().resolve()
    structures_directory = output / "structures"
    structures_directory.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    used_names: dict[str, int] = {}
    contcar_count = 0
    missing_path_count = 0
    missing_incar_count = 0
    missing_structure_count = 0
    total = len(frame)

    for position, (_index, series) in enumerate(frame.iterrows()):
        row = series.to_dict()
        name = _safe_name(row.get("Name"), position)
        used_names[name] = used_names.get(name, 0) + 1
        file_stem = name if used_names[name] == 1 else f"{name}__{used_names[name]}"
        path_value = row.get("Path")
        calculation_path = (
            Path(str(path_value)).expanduser()
            if path_value is not None and not pd.isna(path_value)
            else None
        )
        if calculation_path is None:
            missing_path_count += 1

        parameters = InputParameters(series)
        if not parameters:
            missing_incar_count += 1
        kpoints = read_kpoints_parameters(calculation_path) if calculation_path else {}
        frequency_frame = pd.DataFrame([row])
        Frequency(frequency_frame, sliced=slice(None), column="__raw_frequencies")
        frequencies = frequency_frame.iloc[0]["__raw_frequencies"]
        atoms = _structure(row)
        contcar_name: str | None = None
        if atoms is None:
            missing_structure_count += 1
        else:
            contcar_name = f"{file_stem}_CONTCAR"
            write(
                structures_directory / contcar_name,
                atoms,
                format="vasp",
                direct=True,
                vasp5=True,
                sort=False,
            )
            contcar_count += 1

        zab_vdw = parameters.get("ZAB_VDW")
        record = {
            "Name": row.get("Name"),
            "E": _csv_value(row.get("E")),
            "BEEF_vdW_value": _csv_value(zab_vdw),
            "k_points": _csv_value(kpoints.get("grid")),
            "cutoff_energy_eV": _csv_value(parameters.get("ENCUT")),
            "vibrational_frequencies_cm1_raw": _frequency_csv(frequencies),
            "CONTCAR": (
                f"structures/{contcar_name}" if contcar_name is not None else None
            ),
        }
        records.append(record)
        if progress_callback is not None:
            progress_callback(position + 1, total, name)

    table_path = output / "node_export.csv"
    exported = pd.DataFrame.from_records(records)
    if exported.empty:
        exported = pd.DataFrame(
            columns=[
                "Name",
                "E",
                "BEEF_vdW_value",
                "k_points",
                "cutoff_energy_eV",
                "CONTCAR",
            ]
        )
    elif not exported["vibrational_frequencies_cm1_raw"].notna().any():
        exported = exported.drop(columns=["vibrational_frequencies_cm1_raw"])
    exported.to_csv(table_path, index=False, sep="\t")
    result = NodeExportResult(
        output_directory=str(output),
        table_file=table_path.name,
        manifest_file="manifest.json",
        source_row_count=source_row_count,
        row_count=total,
        excluded_non_pure_count=excluded_non_pure_count,
        contcar_count=contcar_count,
        missing_path_count=missing_path_count,
        missing_incar_count=missing_incar_count,
        missing_structure_count=missing_structure_count,
    )
    manifest = {
        "format": "onepiece-node-calculation-export-v1",
        "node_id": node_id,
        **asdict(result),
        "structure_naming": "Name_CONTCAR; duplicate Names receive __2, __3, ...",
        "input_reader": "onepiece.dftdataframe_import.InputParameters",
        "table_columns": list(exported.columns),
        "table_delimiter": "tab",
        "pure_calculation_lock": {
            "enabled": authority_frame is not None,
            "authority": "first/root node",
            "rule": "Name and total E must match exactly",
        },
        "beef_vdw_value_source": "INCAR ZAB_VDW",
    }
    (output / result.manifest_file).write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return result
