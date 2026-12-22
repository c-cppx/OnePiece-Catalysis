"""Tkinter coverage for the table stages of the Chapter 3 phase workflows.

The transformations mirror the declared operations in:

- OnePieceApplications/scripts/thesis_workflow/01_materialize_oxide_buffered_inputs.py
- OnePieceApplications/scripts/thesis_workflow/02_alloy_formation.py
- OnePieceApplications/scripts/thesis_workflow/03_surface_phase_diagrams.py
- OnePieceApplications/scripts/thesis_workflow/thesis_backend.py

Fixtures are deliberately synthetic and make no scientific claims. The tests
verify that a user can express and inspect the same table operations through the
Prototype 3 Python editor without creating plots.
"""

from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path

import pandas as pd
import pytest
from onepiece_studio.desktop_app import DesktopApp

BULK_FORMATION_AND_HULL_CODE = '''result = df.reset_index(drop=True).copy()

# Chapter 3 bulk gates and plotted columns.
result["modifier_fraction"] = pd.to_numeric(result["modifier_fraction"], errors="coerce")
result["formation_energy_per_atom_eV"] = pd.to_numeric(
    result["energy_minus_elemental_refs_per_host_modifier_atom_eV"],
    errors="coerce",
)
result = result.loc[
    result["modifier_fraction"].notna()
    & result["formation_energy_per_atom_eV"].notna()
].copy()
result["modifier_percent"] = 100.0 * result["modifier_fraction"]

# Lowest-energy representative at each composition.
result = (
    result.sort_values(
        ["modifier_percent", "formation_energy_per_atom_eV", "Name"],
        na_position="last",
    )
    .groupby("modifier_percent", as_index=False, dropna=False)
    .head(1)
    .sort_values("modifier_percent")
    .reset_index(drop=True)
)

# Lower convex hull, equivalent to the table calculation before plotting.
hull_positions = []
for position in range(len(result)):
    while len(hull_positions) >= 2:
        first = hull_positions[-2]
        second = hull_positions[-1]
        x1 = float(result.loc[first, "modifier_percent"])
        y1 = float(result.loc[first, "formation_energy_per_atom_eV"])
        x2 = float(result.loc[second, "modifier_percent"])
        y2 = float(result.loc[second, "formation_energy_per_atom_eV"])
        x3 = float(result.loc[position, "modifier_percent"])
        y3 = float(result.loc[position, "formation_energy_per_atom_eV"])
        cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
        if cross > 0.0:
            break
        hull_positions.pop()
    hull_positions.append(position)

result["is_hull_stable"] = False
result.loc[hull_positions, "is_hull_stable"] = True
'''

SURFACE_FIXED_CONDITION_CODE = '''result = df.reset_index(drop=True).copy()

# Materialized geometry and columns used by the Chapter 3 surface stage.
result["Area"] = (
    pd.to_numeric(result["a"], errors="coerce")
    * pd.to_numeric(result["b"], errors="coerce")
    * np.sin(np.deg2rad(pd.to_numeric(result["gamma"], errors="coerce")))
)
result["form_G"] = pd.to_numeric(
    result["energy_minus_elemental_refs_eV"], errors="coerce"
)
result["hkl"] = result["hkl"].astype("string")
result["delta_Ga"] = pd.to_numeric(result["n_modifier"], errors="coerce")
result["delta_O"] = pd.to_numeric(result["n_O"], errors="coerce")
result["mu_Ga"] = 0.0
result["mu_O"] = 0.0

# The same facet, area, and finite-energy gates used before phase construction.
result = result.loc[
    result["hkl"].astype("string").isin(["111", "100", "211", "110"])
    & result["Area"].gt(0.0)
    & result["form_G"].notna()
].copy()

# Numerical slice of the oxide-buffered symbolic expression at one condition.
temperature_K = 500.0
x_pH2O_over_pH2 = 1.0e-8
kb_eV_per_K = 8.617333262145e-5
reference_formation_eV = -3.0
reference_modifier_count = 2.0
reference_oxygen_count = 3.0
dmu_O = kb_eV_per_K * temperature_K * np.log(x_pH2O_over_pH2)
dmu_Ga = (
    reference_formation_eV - reference_oxygen_count * dmu_O
) / reference_modifier_count
result["dmu_O_eV"] = dmu_O
result["dmu_Ga_eV"] = dmu_Ga
result["phase_expression_per_area_eV_A2"] = (
    result["form_G"]
    + result["delta_Ga"] * (result["mu_Ga"] - dmu_Ga)
    + result["delta_O"] * (result["mu_O"] - dmu_O)
) / result["Area"]

# Stable candidate at this single condition for each facet.
result = (
    result.sort_values(["hkl", "phase_expression_per_area_eV_A2", "Name"])
    .groupby("hkl", as_index=False, dropna=False)
    .head(1)
    .reset_index(drop=True)
)
'''

OXIDE_BUFFER_SCAN_CODE = '''result = df.reset_index(drop=True).copy()

# Oxide-buffer constraint: a*dmu_modifier + b*dmu_O = formation energy.
formation_eV = float(result.loc[result.index[0], "oxide_formation_eV_per_formula"])
a_modifier = float(result.loc[result.index[0], "modifier_formula_count"])
b_oxygen = float(result.loc[result.index[0], "oxygen_formula_count"])
dmu_O = np.linspace(formation_eV / b_oxygen, 0.0, 7)
dmu_modifier = (formation_eV - b_oxygen * dmu_O) / a_modifier
result = pd.DataFrame(
    {
        "dmu_O_eV": dmu_O,
        "dmu_modifier_eV": dmu_modifier,
        "allowed": (dmu_O <= 0.0) & (dmu_modifier <= 1.0e-10),
        "metal_rich_boundary": np.isclose(dmu_modifier, 0.0),
        "oxygen_rich_boundary": np.isclose(dmu_O, 0.0),
    }
)
'''


def _wait_for_graph(app: DesktopApp, root: tk.Misc, timeout_seconds: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        root.update()
        future = app._active_future
        if future is not None and future.done() and (
            app.status_var.get().startswith("Graph finished")
            or app.status_var.get() == "Graph failed"
        ):
            return
        time.sleep(0.01)
    raise AssertionError(f"Graph execution timed out: {app.status_var.get()}")


def _open_frame(app: DesktopApp, root: tk.Misc, path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(path, index=False)
    app.open_dataset(path)
    _wait_for_graph(app, root)


def _apply_python(
    app: DesktopApp,
    root: tk.Misc,
    code: str,
    *,
    row_identity_preserved: bool = True,
) -> str:
    app.add_transform("table.python_transform", open_editor=True)
    node_id = app.selected_node_id
    assert node_id is not None
    app._set_python_editor_code(code)
    app.preview_python_editor()
    preview = app._python_preview_text.get("1.0", "end")
    assert f"Row identity preserved: {row_identity_preserved}" in preview
    app.apply_python_editor()
    _wait_for_graph(app, root)
    assert app.status_var.get().startswith("Graph finished")
    return node_id


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.scientific
@pytest.mark.timeout(30)
def test_chapter3_bulk_formation_selection_and_lower_hull_through_python_editor(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tkinter.messagebox.askyesno", lambda *_args, **_kwargs: True)
    app = DesktopApp(tk_root)
    _open_frame(
        app,
        tk_root,
        tmp_path / "synthetic_bulk_formation_inputs.csv",
        pd.DataFrame(
            {
                "Name": ["host", "alloy-a", "alloy-b", "equiatomic", "modifier", "invalid"],
                "modifier_fraction": [0.0, 0.25, 0.25, 0.5, 1.0, None],
                "energy_minus_elemental_refs_per_host_modifier_atom_eV": [
                    0.0,
                    -0.10,
                    -0.15,
                    -0.20,
                    0.0,
                    -0.5,
                ],
            }
        ),
    )

    node_id = _apply_python(app, tk_root, BULK_FORMATION_AND_HULL_CODE)
    app.select_node(node_id)
    result = app.current_table

    assert result is not None
    assert result["Name"].tolist() == ["host", "alloy-b", "equiatomic", "modifier"]
    assert result["modifier_percent"].tolist() == [0.0, 25.0, 50.0, 100.0]
    assert result["is_hull_stable"].tolist() == [True, True, True, True]
    assert len(app.table.get_children()) == 4
    app.close()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.scientific
@pytest.mark.timeout(30)
def test_chapter3_surface_gates_and_fixed_condition_stability_through_python_editor(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tkinter.messagebox.askyesno", lambda *_args, **_kwargs: True)
    app = DesktopApp(tk_root)
    _open_frame(
        app,
        tk_root,
        tmp_path / "synthetic_clean_surface_grand_potential_inputs.csv",
        pd.DataFrame(
            {
                "Name": ["clean-111", "Ga-111", "GaO-111", "bad-area", "clean-100"],
                "hkl": ["111", "111", "111", "111", "100"],
                "a": [2.0, 2.0, 2.0, 0.0, 2.0],
                "b": [5.0, 5.0, 5.0, 5.0, 5.0],
                "gamma": [90.0, 90.0, 90.0, 90.0, 90.0],
                "n_modifier": [0.0, 1.0, 1.0, 1.0, 0.0],
                "n_O": [0.0, 0.0, 1.0, 0.0, 0.0],
                "energy_minus_elemental_refs_eV": [0.0, -1.0, -0.5, -9.0, 0.2],
            }
        ),
    )

    node_id = _apply_python(app, tk_root, SURFACE_FIXED_CONDITION_CODE)
    app.select_node(node_id)
    result = app.current_table

    assert result is not None
    assert result[["hkl", "Name"]].to_records(index=False).tolist() == [
        ("100", "clean-100"),
        ("111", "Ga-111"),
    ]
    assert result["Area"].tolist() == pytest.approx([10.0, 10.0])
    assert result["phase_expression_per_area_eV_A2"].notna().all()
    assert "bad-area" not in result["Name"].tolist()
    app.close()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.scientific
@pytest.mark.timeout(30)
def test_chapter3_oxide_buffer_chemical_potential_scan_through_python_editor(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tkinter.messagebox.askyesno", lambda *_args, **_kwargs: True)
    app = DesktopApp(tk_root)
    _open_frame(
        app,
        tk_root,
        tmp_path / "synthetic_reference_state.csv",
        pd.DataFrame(
            {
                "Name": ["Ga2O3-reference"],
                "oxide_formation_eV_per_formula": [-9.0],
                "modifier_formula_count": [2.0],
                "oxygen_formula_count": [3.0],
            }
        ),
    )

    node_id = _apply_python(
        app,
        tk_root,
        OXIDE_BUFFER_SCAN_CODE,
        row_identity_preserved=False,
    )
    app.select_node(node_id)
    result = app.current_table

    assert result is not None
    assert len(result) == 7
    assert result["dmu_O_eV"].iloc[[0, -1]].tolist() == pytest.approx([-3.0, 0.0])
    assert result["dmu_modifier_eV"].iloc[[0, -1]].tolist() == pytest.approx([0.0, -4.5])
    assert result["allowed"].all()
    assert result["metal_rich_boundary"].sum() == 1
    assert result["oxygen_rich_boundary"].sum() == 1
    app.close()
