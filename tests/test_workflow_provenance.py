from __future__ import annotations

import math

import pandas as pd

from onepiece.calculation_frame import CalculationFrame
from onepiece.provenance import WORKFLOW_AUDIT_ATTR
from onepiece.workflows import apply_operations


def test_apply_operations_records_audit_log_for_successful_steps() -> None:
    frame = pd.DataFrame({"Name": ["row-a", "row-b"], "E": [1.0, 2.0]})
    result = apply_operations(
        frame,
        [
            {
                "kind": "derive_scalar",
                "label": "Shift energy",
                "left": "E",
                "operator": "+",
                "scalar": 0.5,
                "new_column": "E_shifted",
            }
        ],
    )

    assert result.messages == []
    assert result.dataframe["E_shifted"].tolist() == [1.5, 2.5]
    assert len(result.audit_log) == 1
    activity = result.audit_log[0]
    assert activity["kind"] == "derive_scalar"
    assert activity["label"] == "Shift energy"
    assert activity["status"] == "ok"
    assert activity["row_count_before"] == 2
    assert activity["row_count_after"] == 2
    assert activity["input_row_count"] == 2
    assert activity["output_row_count"] == 2
    assert activity["filtered_row_count"] == 0
    assert activity["used_columns"] == ["E"]
    assert activity["added_columns"] == ["E_shifted"]
    assert activity["inputs"] == ["dataframe:step-0"]
    assert activity["outputs"] == ["dataframe:step-1"]
    assert result.dataframe.attrs[WORKFLOW_AUDIT_ATTR] == result.audit_log


def test_apply_operations_records_failed_steps_without_losing_dataframe() -> None:
    frame = pd.DataFrame({"Name": ["row-a"], "E": [1.0]})
    result = apply_operations(
        frame,
        [
            {
                "kind": "derive_scalar",
                "label": "Broken step",
                "left": "missing_column",
                "operator": "+",
                "scalar": 0.5,
                "new_column": "bad",
            }
        ],
    )

    assert "bad" not in result.dataframe.columns
    assert len(result.messages) == 1
    assert result.audit_log[0]["status"] == "failed"
    assert "Broken step" in result.audit_log[0]["error"]
    assert result.audit_log[0]["row_count_after"] == 1
    assert result.audit_log[0]["missing_input_columns"] == ["missing_column"]


def test_apply_operations_records_filtered_rows_and_reason() -> None:
    frame = pd.DataFrame({"Name": ["row-a", "row-b", "row-c"], "E": [1.0, 2.0, 3.0]})
    result = apply_operations(
        frame,
        [
            {
                "kind": "filter",
                "label": "Keep low energies",
                "column": "E",
                "operator": "<=",
                "value": 2.0,
            }
        ],
    )

    assert result.dataframe["Name"].tolist() == ["row-a", "row-b"]
    activity = result.audit_log[0]
    assert activity["used_columns"] == ["E"]
    assert activity["filtered_row_count"] == 1
    assert activity["removed_row_count"] == 1
    assert activity["row_filter_reason"] == "Keep low energies"
    assert activity["removed_rows"] == [{"index": 2, "Name": "row-c"}]


def test_apply_operations_records_gibbs_thermochemistry_columns() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["gasphases-CO", "Cu-211-CO-top"],
            "Formula": ["CO", "Cu4CO"],
            "record_class": ["gas_reference", "adsorbate"],
            "E": [-14.1, -54.6],
            "E_ZPE": [0.13, 0.18],
            "Cv_trans": [0.04, math.nan],
            "Cv_rot": [0.03, math.nan],
            "Cv_vib": [0.02, 0.08],
            "S_trans": [0.0014, math.nan],
            "S_rot": [0.0005, math.nan],
            "S_vib": [0.0001, 0.0001],
        }
    )
    result = apply_operations(
        frame,
        [
            {
                "kind": "derive_gibbs_free_energy",
                "label": "Construct G from DFT energy and thermochemistry",
                "temperature": 523.15,
            }
        ],
    )

    activity = result.audit_log[0]
    assert {"E", "E_ZPE", "Cv_trans", "Cv_rot", "Cv_vib", "S_trans", "S_rot", "S_vib"}.issubset(
        activity["used_columns"]
    )
    assert "record_class" in activity["used_columns"]
    assert "Formula" in activity["used_columns"]
    assert {"G", "free_energy_expression"}.issubset(activity["added_columns"])


def test_calculation_frame_audit_records_operation_metadata() -> None:
    frame = pd.DataFrame(
        {
            "Name": ["Cu-111-clean"],
            "Path": ["/tmp/Cu-111-clean"],
            "Formula": ["Cu4"],
            "E": [-10.0],
        }
    )
    calculation = CalculationFrame(frame).assign_surface_references()

    activity = calculation.audit_log[0]
    assert activity["step"] == "assign_surface_references"
    assert activity["input_row_count"] == 1
    assert activity["output_row_count"] == 1
    assert "Name" in activity["used_columns"]
    assert "surface_ref_name" in activity["added_columns"]
