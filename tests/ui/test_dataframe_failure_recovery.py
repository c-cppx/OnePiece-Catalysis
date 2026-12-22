from __future__ import annotations

import json
import time
import tkinter as tk
from pathlib import Path

import pandas as pd
import pytest
from onepiece_studio.desktop_app import DesktopApp


def _wait(app: DesktopApp, root: tk.Misc, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        root.update()
        if app._active_future is not None and app._active_future.done():
            if app.status_var.get() != "Running graph…":
                return
        time.sleep(0.01)
    raise AssertionError(f"UI worker did not return control: {app.status_var.get()}")


FAILURE_CASES = (
    ("table.select_columns", {"columns": "Name,missing"}, {"columns": "Name,E"}),
    (
        "table.formula",
        {"expression": "E +", "new_column": "derived"},
        {"expression": "E + 1", "new_column": "derived"},
    ),
    (
        "table.rename_columns",
        {"renames": json.dumps({"E": "Name"})},
        {"renames": json.dumps({"E": "energy"})},
    ),
    (
        "energy.linear_combination",
        {"terms": json.dumps({"missing": 1.0}), "constant": "0", "output_column": "energy_result"},
        {"terms": json.dumps({"E": 1.0}), "constant": "0", "output_column": "energy_result"},
    ),
    (
        "thermo.gibbs",
        {
            "energy_column": "missing",
            "thermo_model": "adsorbate",
            "temperature": "500",
            "output_column": "G",
        },
        {
            "energy_column": "E",
            "thermo_model": "adsorbate",
            "temperature": "500",
            "output_column": "G",
        },
    ),
)


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.timeout(30)
def test_dataframe_failures_are_reported_and_corrected_runs_recover(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    errors: list[str] = []
    monkeypatch.setattr(
        "tkinter.messagebox.showerror",
        lambda _title, message, **_kwargs: errors.append(str(message)),
    )
    source = tmp_path / "many_rows.csv"
    pd.DataFrame(
        {
            "Name": [f"row-{index}" for index in range(2_000)],
            "E": [-10.0 - index / 1000 for index in range(2_000)],
            "E_ZPE": [0.1] * 2_000,
            "Cv_vib": [0.02] * 2_000,
            "S_vib": [0.0001] * 2_000,
        }
    ).to_csv(source, index=False)

    app = DesktopApp(tk_root)
    app.open_dataset(source)
    _wait(app, tk_root)
    for kind, invalid, valid in FAILURE_CASES:
        app.select_node("source")
        app.add_transform(kind)
        node_id = app.selected_node_id
        assert node_id is not None

        for name, value in invalid.items():
            app._parameter_vars[name].set(value)
        app.apply_parameters()
        app.run_graph()
        _wait(app, tk_root)

        assert app.status_var.get() == "Graph failed", kind
        assert errors, kind
        assert app.run_button.cget("state") != "disabled"
        tk_root.update()

        app.select_node(node_id)
        for name, value in valid.items():
            app._parameter_vars[name].set(value)
        app.apply_parameters()
        app.run_graph()
        _wait(app, tk_root)

        assert app.status_var.get().startswith("Graph finished"), kind
        assert app.current_table is not None
        assert len(app.current_table) == 2_000
        app.select_node(node_id)
        app.delete_selected_node()
    app.close()
