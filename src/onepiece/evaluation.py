"""HDF-only evaluation contracts for OnePiece dataframes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from onepiece.sources import read_hdf_path

DEFAULT_EVALUATION_CAPABILITIES = ("base",)
EVALUATION_HDF_SCHEMA_VERSION = "onepiece.evaluation_hdf.v1"
EVALUATION_HDF_MANIFEST_KEY = "manifest"

EVALUATION_CAPABILITY_REQUIREMENTS: dict[str, dict[str, object]] = {
    "base": {
        "columns": (
            "Name",
            "E",
            "Formula",
            "Path",
            "relative_path",
            "source_hdf",
            "source_row",
            "crawl_label",
            "evaluation_status",
            "evaluation_filter_reasons",
        ),
        "any_columns": {},
    },
    "structures": {
        "columns": (),
        "any_columns": {
            "structure": ("struc", "CONTCAR", "structure", "atoms"),
        },
    },
    "file_status": {
        "columns": (
            "has_final_traj",
            "has_contcar",
            "has_outcar",
            "has_acf",
            "has_chgcar",
            "has_doscar",
            "has_potcar",
        ),
        "any_columns": {},
    },
    "thermochemistry": {
        "columns": (
            "entropy_data_available",
            "E_ZPE",
            "Cv_trans",
            "Cv_rot",
            "Cv_vib",
            "S_trans",
            "S_rot",
            "S_vib",
        ),
        "any_columns": {},
    },
    "gas_thermochemistry": {
        "columns": (
            "E_ZPE",
            "Cv_trans",
            "Cv_rot",
            "Cv_vib",
            "S_trans",
            "S_rot",
            "S_vib",
        ),
        "any_columns": {},
    },
    "vasp_inputs": {
        "columns": (
            "input_encut",
            "input_ismear",
            "input_sigma",
            "input_ispin",
            "input_kpoints_grid",
        ),
        "any_columns": {},
    },
    "surface_comparability": {
        "columns": (
            "fmax",
            "a",
            "b",
            "gamma",
            "input_kpoints_grid",
            "has_outcar",
            "has_contcar",
        ),
        "any_columns": {},
    },
    "oxide_buffered_inputs": {
        "columns": (
            "fmax",
            "a",
            "b",
            "gamma",
            "input_kpoints_grid",
            "has_outcar",
            "has_contcar",
            "E_ZPE",
            "Cv_trans",
            "Cv_rot",
            "Cv_vib",
            "S_trans",
            "S_rot",
            "S_vib",
        ),
        "any_columns": {},
    },
    "electronic_summary": {
        "columns": (
            "chgcar_read_ok",
            "doscar_read_ok",
        ),
        "any_columns": {},
    },
    "charges": {
        "columns": (
            "integrated_electron_populations",
            "atomic_charges",
            "charge_source_used",
        ),
        "any_columns": {},
    },
    "classification": {
        "columns": (
            "record_kind",
            "workflow_system",
            "workflow_facet",
        ),
        "any_columns": {},
    },
    "surface_geometry": {
        "columns": (
            "a",
            "b",
            "gamma",
        ),
        "any_columns": {},
    },
}


def read_evaluation_hdf(
    path: str | Path,
    *,
    key: str = "df",
    capabilities: Sequence[str] | None = None,
    strict: bool = True,
    require_contract: bool = True,
) -> pd.DataFrame:
    """Read an evaluation HDF and validate that it is self-contained.

    ``Path`` columns in an evaluation frame are provenance strings only. This
    reader never uses them to recover missing structures, thermochemistry,
    charges, DOS, or file-status data.

    .. code-block:: python

       frame = read_evaluation_hdf("evaluation.hdf", capabilities=("base",))
    """
    source = Path(path).expanduser()
    frame = read_hdf_path(source, key=key)
    report = validate_evaluation_frame(frame, capabilities=capabilities)
    errors: list[str] = []
    if not evaluation_validation_passed(report):
        errors.append(format_evaluation_validation_errors(report, source=source))
    contract = read_evaluation_hdf_contract(source, required=require_contract)
    if contract is not None:
        errors.extend(validate_evaluation_hdf_contract(frame, contract, key=key))
    if strict and errors:
        raise ValueError(" ".join(errors))
    frame.attrs["onepiece_evaluation_hdf"] = str(source)
    frame.attrs["onepiece_evaluation_hdf_key"] = key
    frame.attrs["onepiece_evaluation_validation"] = report.to_dict(orient="records")
    frame.attrs["onepiece_evaluation_contract"] = contract or {}
    return frame


def evaluation_schema_fingerprint(frame: pd.DataFrame) -> str:
    """Return a deterministic fingerprint of ordered columns and dtypes."""
    schema = [
        {"name": str(column), "dtype": str(frame[column].dtype)}
        for column in frame.columns
    ]
    payload = json.dumps(schema, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def evaluation_hdf_contract(
    frame: pd.DataFrame,
    *,
    key: str = "df",
    capabilities: Sequence[str] | None = None,
) -> dict[str, object]:
    """Build the strict, JSON-serializable contract for an evaluation HDF."""
    declared_capabilities = (
        tuple(capabilities)
        if capabilities is not None
        else available_evaluation_capabilities(frame)
    )
    return {
        "schema_version": EVALUATION_HDF_SCHEMA_VERSION,
        "hdf_key": str(key),
        "rows": int(len(frame)),
        "columns": [str(column) for column in frame.columns],
        "column_dtypes": {
            str(column): str(frame[column].dtype)
            for column in frame.columns
        },
        "capabilities": [str(capability) for capability in declared_capabilities],
        "schema_fingerprint": evaluation_schema_fingerprint(frame),
    }


def available_evaluation_capabilities(frame: pd.DataFrame) -> tuple[str, ...]:
    """Return capabilities whose materialized-column requirements all pass."""
    available: list[str] = []
    for capability in EVALUATION_CAPABILITY_REQUIREMENTS:
        report = validate_evaluation_frame(frame, capabilities=(capability,))
        if evaluation_validation_passed(report):
            available.append(capability)
    return tuple(available)


def read_evaluation_hdf_contract(
    path: str | Path,
    *,
    required: bool = True,
) -> dict[str, object] | None:
    """Read the canonical contract from the evaluation HDF manifest table."""
    source = Path(path).expanduser()
    try:
        manifest = pd.read_hdf(source, key=EVALUATION_HDF_MANIFEST_KEY)
    except (KeyError, ValueError):
        if required:
            raise ValueError(
                f"Evaluation HDF has no {EVALUATION_HDF_MANIFEST_KEY!r} contract key: {source}"
            ) from None
        return None
    if manifest.empty or "manifest_json" not in manifest.columns:
        if required:
            raise ValueError(
                f"Evaluation HDF manifest must contain one manifest_json value: {source}"
            )
        return None
    try:
        payload = json.loads(str(manifest.iloc[0]["manifest_json"]))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"Evaluation HDF manifest_json is invalid: {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Evaluation HDF manifest_json must decode to an object: {source}")
    return payload


def validate_evaluation_hdf_contract(
    frame: pd.DataFrame,
    contract: dict[str, object],
    *,
    key: str = "df",
) -> list[str]:
    """Return reproducibility-contract errors for a loaded evaluation frame."""
    errors: list[str] = []
    if contract.get("schema_version") != EVALUATION_HDF_SCHEMA_VERSION:
        errors.append(
            "Evaluation HDF schema_version must be "
            f"{EVALUATION_HDF_SCHEMA_VERSION!r}, got {contract.get('schema_version')!r}."
        )
    if contract.get("hdf_key") != str(key):
        errors.append(
            f"Evaluation HDF contract declares key {contract.get('hdf_key')!r}, requested {key!r}."
        )
    if contract.get("rows") != int(len(frame)):
        errors.append(
            f"Evaluation HDF contract declares {contract.get('rows')!r} rows, loaded {len(frame)}."
        )
    columns = [str(column) for column in frame.columns]
    if contract.get("columns") != columns:
        errors.append("Evaluation HDF ordered columns do not match the manifest contract.")
    dtypes = {str(column): str(frame[column].dtype) for column in frame.columns}
    if contract.get("column_dtypes") != dtypes:
        errors.append("Evaluation HDF column dtypes do not match the manifest contract.")
    fingerprint = evaluation_schema_fingerprint(frame)
    if contract.get("schema_fingerprint") != fingerprint:
        errors.append("Evaluation HDF schema fingerprint does not match the loaded dataframe.")
    declared = contract.get("capabilities")
    if not isinstance(declared, list):
        errors.append("Evaluation HDF contract must declare a capabilities list.")
    else:
        unknown = sorted(set(map(str, declared)).difference(EVALUATION_CAPABILITY_REQUIREMENTS))
        if unknown:
            errors.append(f"Evaluation HDF contract declares unknown capabilities: {unknown}.")
        for capability in declared:
            if str(capability) not in EVALUATION_CAPABILITY_REQUIREMENTS:
                continue
            report = validate_evaluation_frame(frame, capabilities=(str(capability),))
            if not evaluation_validation_passed(report):
                errors.append(
                    f"Evaluation HDF declares capability {capability!r} but its columns are incomplete."
                )
    return errors


def validate_evaluation_frame(
    frame: pd.DataFrame,
    *,
    capabilities: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return a validation report for a self-contained evaluation dataframe.

    .. code-block:: python

       report = validate_evaluation_frame(frame, capabilities=("base", "charges"))
    """
    requested = _normalize_capabilities(capabilities)
    columns = set(str(column) for column in frame.columns)
    rows: list[dict[str, object]] = []

    for capability in requested:
        requirement = EVALUATION_CAPABILITY_REQUIREMENTS[capability]
        required_columns = tuple(str(column) for column in requirement.get("columns", ()))
        missing = tuple(column for column in required_columns if column not in columns)
        rows.append(
            {
                "capability": capability,
                "requirement": "required_columns",
                "status": "missing" if missing else "ok",
                "missing_columns": missing,
                "available_columns": tuple(column for column in required_columns if column in columns),
            }
        )
        any_columns = dict(requirement.get("any_columns", {}))
        for label, alternatives in any_columns.items():
            alternatives = tuple(str(column) for column in alternatives)
            available = tuple(column for column in alternatives if column in columns)
            rows.append(
                {
                    "capability": capability,
                    "requirement": f"any:{label}",
                    "status": "ok" if available else "missing",
                    "missing_columns": () if available else alternatives,
                    "available_columns": available,
                }
            )

    return pd.DataFrame(
        rows,
        columns=[
            "capability",
            "requirement",
            "status",
            "missing_columns",
            "available_columns",
        ],
    )


def evaluation_validation_passed(report: pd.DataFrame) -> bool:
    """Return ``True`` when every validation requirement is satisfied."""
    if report.empty or "status" not in report.columns:
        return True
    return bool(report["status"].astype(str).eq("ok").all())


def format_evaluation_validation_errors(
    report: pd.DataFrame,
    *,
    source: str | Path | None = None,
) -> str:
    """Format missing evaluation-HDF requirements for exception messages."""
    failures = report.loc[~report["status"].astype(str).eq("ok")].copy()
    prefix = "Evaluation HDF is not self-contained"
    if source is not None:
        prefix = f"{prefix}: {source}"
    if failures.empty:
        return prefix

    pieces = []
    for _, row in failures.iterrows():
        missing = ", ".join(str(column) for column in row.get("missing_columns", ()))
        pieces.append(f"{row['capability']} {row['requirement']} missing {missing}")
    return f"{prefix}. " + "; ".join(pieces)


def require_materialized_columns(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    operation: str,
) -> None:
    """Raise when an evaluation operation would need original calculation files."""
    missing = [str(column) for column in columns if str(column) not in frame.columns]
    if not missing:
        return
    raise ValueError(
        f"{operation} cannot read original calculation folders in evaluation mode. "
        f"Missing materialized columns: {', '.join(missing)}"
    )


def is_evaluation_frame(frame: pd.DataFrame) -> bool:
    """Return whether the frame was loaded through :func:`read_evaluation_hdf`."""
    return bool(frame.attrs.get("onepiece_evaluation_hdf"))


def _normalize_capabilities(capabilities: Sequence[str] | None) -> tuple[str, ...]:
    requested = tuple(capabilities or DEFAULT_EVALUATION_CAPABILITIES)
    unknown = [capability for capability in requested if capability not in EVALUATION_CAPABILITY_REQUIREMENTS]
    if unknown:
        known = ", ".join(sorted(EVALUATION_CAPABILITY_REQUIREMENTS))
        raise ValueError(f"Unknown evaluation capability {unknown!r}. Known capabilities: {known}")
    return requested
