from __future__ import annotations

import json
import time
import tkinter as tk
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from onepiece_studio.desktop_app import DesktopApp


def _walk(widget: tk.Misc):
    for child in widget.winfo_children():
        yield child
        yield from _walk(child)


def _button(root: tk.Misc, label: str) -> Any:
    matches = [
        widget
        for widget in _walk(root)
        if widget.winfo_class() == "TButton" and str(widget.cget("text")) == label
    ]
    assert len(matches) == 1, label
    return matches[0]


def _wait(app: DesktopApp, root: tk.Misc, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        root.update()
        if app._active_future is not None and app._active_future.done():
            if app.status_var.get() != "Running graph…":
                return
        time.sleep(0.01)
    raise AssertionError(f"UI did not finish: {app.status_var.get()}")


def _node_id(app: DesktopApp, kind: str) -> str:
    matches = [node.id for node in app.nodes.values() if node.kind == kind]
    assert len(matches) == 1, (kind, matches)
    return matches[0]


def _click_node(app: DesktopApp, root: tk.Misc, node_id: str) -> None:
    node = app.nodes[node_id]
    canvas_width = max(app.canvas.winfo_width(), 200)
    canvas_height = max(app.canvas.winfo_height(), 200)
    app.canvas.xview_moveto(max(0.0, node.x - canvas_width / 3) / 3000.0)
    app.canvas.yview_moveto(max(0.0, node.y - canvas_height / 3) / 2000.0)
    root.update()
    x = int(node.x + 20 - app.canvas.canvasx(0))
    y = int(node.y + 15 - app.canvas.canvasy(0))
    app.canvas.focus_force()
    app.canvas.event_generate("<Motion>", x=x, y=y, when="now")
    root.update()
    app.canvas.event_generate("<ButtonPress-1>", x=x, y=y, when="now")
    app.canvas.event_generate("<ButtonRelease-1>", x=x, y=y, when="now")
    root.update()
    assert app.selected_node_id == node_id, {
        "target": (node.x, node.y),
        "event": (x, y),
        "canvas_size": (app.canvas.winfo_width(), app.canvas.winfo_height()),
        "canvas_origin": (app.canvas.canvasx(0), app.canvas.canvasy(0)),
        "current": app.canvas.find_withtag("current"),
        "overlapping": app.canvas.find_overlapping(
            app.canvas.canvasx(x),
            app.canvas.canvasy(y),
            app.canvas.canvasx(x),
            app.canvas.canvasy(y),
        ),
        "mapped": app.canvas.winfo_ismapped(),
    }


def _set_parameters(app: DesktopApp, values: dict[str, object]) -> None:
    for name, value in values.items():
        rendered = json.dumps(value) if isinstance(value, dict | list) else str(value)
        app._parameter_vars[name].set(rendered)
    app.apply_parameters()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.scientific
@pytest.mark.timeout(90)
def test_complete_reservoir_recipes_via_visible_nodes_save_and_reopen(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tkinter.messagebox.askyesno", lambda *_args, **_kwargs: True)
    errors: list[str] = []
    monkeypatch.setattr(
        "tkinter.messagebox.showerror",
        lambda _title, message, **_kwargs: errors.append(str(message)),
    )
    source = tmp_path / "recipe_input.csv"
    pd.DataFrame(
        {
            "Name": ["clean", "one", "two", "three"],
            "E_adsorbed": [-100.0, -115.2, -129.0, -143.5],
            "E_clean": [-100.0] * 4,
            "n_CO": [0, 1, 2, 3],
            "E_alloy": [-6.0, -13.0, -20.0, -27.0],
            "surface_reference_name": ["clean"] * 4,
            "n_Cu": [1, 1, 2, 3],
            "n_Ga": [0, 1, 1, 1],
            "delta_Ga": [0, 1, 2, 3],
            "delta_Cu": [0, -1, -2, -3],
            "n_modifier": [0, 1, 2, 3],
            "Area": [20.0] * 4,
        }
    ).to_csv(source, index=False)

    recipes = (
        (
            "+ Adsorption",
            "energy.adsorption",
            {"CO": -14.0},
            {
                "energy_column": "E_adsorbed",
                "surface_reference_column": "E_clean",
                "stoichiometry": {"CO": "n_CO"},
                "output_column": "adsorption_energy",
                "energy_basis": "electronic_E",
                "missing_reservoir_policy": "mark",
            },
            "adsorption_energy",
        ),
        (
            "+ Alloy",
            "energy.alloy_formation",
            {"Cu": -6.0, "Ga": -4.0},
            {
                "energy_column": "E_alloy",
                "count_columns": {"Cu": "n_Cu", "Ga": "n_Ga"},
                "normalization": "per_atom",
                "modifier_species": "Ga",
                "output_column": "alloy_formation_energy",
                "energy_basis": "electronic_E",
                "missing_reservoir_policy": "mark",
            },
            "alloy_formation_energy",
        ),
        (
            "+ Surface alloy",
            "energy.surface_alloy",
            {"Cu": -6.0, "Ga": -4.0},
            {
                "energy_column": "E_alloy",
                "name_column": "Name",
                "reference_name_column": "surface_reference_name",
                "count_columns": {"Cu": "n_Cu", "Ga": "n_Ga"},
                "output_column": "surface_alloy_formation_energy",
                "energy_basis": "electronic_E",
                "missing_reservoir_policy": "mark",
            },
            "surface_alloy_formation_energy",
        ),
    )

    # Give the real window a desktop-sized viewport.  A withdrawn 1x1 root can
    # invoke widgets programmatically, but it cannot faithfully dispatch a
    # user's canvas click to nodes outside that single pixel.
    tk_root.geometry("1440x900+20+20")
    tk_root.deiconify()
    app = DesktopApp(tk_root)
    tk_root.update()
    app.open_dataset(source)
    _wait(app, tk_root)
    source_id = _node_id(app, "source.dataframe")
    configured: list[tuple[str, str]] = []
    for button, kind, reservoirs, parameters, output_column in recipes:
        _click_node(app, tk_root, source_id)
        old_ids = set(app.nodes)
        _button(tk_root, button).invoke()

        added_ids = set(app.nodes) - old_ids
        reservoir_id = next(
            node_id for node_id in added_ids if app.nodes[node_id].kind == "source.reservoirs"
        )
        _click_node(app, tk_root, reservoir_id)
        assert "values" in app._parameter_vars
        _set_parameters(
            app,
            {"values": reservoirs, "energy_basis": "electronic_E", "unit": "eV"},
        )

        recipe_id = next(node_id for node_id in added_ids if app.nodes[node_id].kind == kind)
        _click_node(app, tk_root, recipe_id)
        assert set(parameters) <= set(app._parameter_vars)
        _set_parameters(app, parameters)
        _button(tk_root, "Run graph").invoke()
        _wait(app, tk_root)

        assert app.status_var.get().startswith("Graph finished"), kind
        assert app.current_table is not None and len(app.current_table) == 4
        assert output_column in app.current_table
        configured.append((recipe_id, output_column))

    project = tmp_path / "complete-recipes.onepiece.json"
    saved_positions = {node_id: (app.nodes[node_id].x, app.nodes[node_id].y) for node_id, _ in configured}
    assert len(set(saved_positions.values())) == len(saved_positions)
    monkeypatch.setattr(
        "tkinter.filedialog.asksaveasfilename", lambda **_kwargs: str(project)
    )
    _button(tk_root, "Save").invoke()
    assert project.is_file()

    _button(tk_root, "Open project").invoke()
    tk_root.update()
    assert app._project_dialog is not None and app._project_path_var is not None
    app._project_path_var.set(str(project))
    _button(app._project_dialog, "Refresh").invoke()
    _wait(app, tk_root)
    assert {
        node_id: (app.nodes[node_id].x, app.nodes[node_id].y) for node_id, _ in configured
    } == saved_positions
    for reopened_id, output_column in configured:
        _click_node(app, tk_root, reopened_id)
        assert app._parameter_vars["output_column"].get() == output_column
        assert app.current_table is not None and output_column in app.current_table

    assert errors == []
    app.close()
