from __future__ import annotations

import json
import time
import tkinter as tk
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from ase import Atoms
from ase.io import write
from onepiece_studio.desktop_app import DesktopApp

TRANSFORM_BUTTONS = (
    ("+ Filter", "table.filter_split"),
    ("+ Columns", "table.select_columns"),
    ("+ Formula", "table.formula"),
    ("+ Python", "table.python_transform"),
    ("+ Rename", "table.rename_columns"),
    ("+ ASE", "descriptor.ase_basic"),
    ("+ Energy", "energy.linear_combination"),
    ("+ Formation", "energy.formation"),
    ("+ Reaction", "energy.reaction"),
    ("+ Free G", "thermo.gibbs"),
    ("+ Classify", "workflow.classify_enrich"),
)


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
    assert len(matches) == 1, f"expected one visible {label!r} button, found {len(matches)}"
    return matches[0]


def _wait(app: DesktopApp, root: tk.Misc, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        root.update()
        future = app._active_future
        if future is not None and future.done() and app.status_var.get() != "Running graph…":
            return
        time.sleep(0.01)
    raise AssertionError(f"UI execution timed out: {app.status_var.get()}")


def _source_csv(tmp_path: Path, rows: int = 2) -> Path:
    path = tmp_path / "source.csv"
    pd.DataFrame(
        {
            "Name": [f"row-{index}" for index in range(rows)],
            "E": [-10.0 - index for index in range(rows)],
            "E_surface": [-8.0] * rows,
            "E_clean": [-8.0] * rows,
            "n_A": [1] * rows,
            "Area": [20.0] * rows,
        }
    ).to_csv(path, index=False)
    return path


def _app_with_source(tmp_path: Path, root: tk.Tk) -> DesktopApp:
    root.deiconify()
    app = DesktopApp(root)
    app.open_dataset(_source_csv(tmp_path))
    _wait(app, root)
    return app


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.timeout(30)
def test_open_data_button_selects_and_displays_dataset(
    tmp_path: Path, tk_root: tk.Tk, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source_csv(tmp_path)
    monkeypatch.setattr(
        "tkinter.filedialog.askopenfilename", lambda **_kwargs: str(source)
    )
    tk_root.deiconify()
    app = DesktopApp(tk_root)

    _button(tk_root, "Open data").invoke()
    _wait(app, tk_root)

    assert app.current_table is not None and len(app.current_table) == 2
    assert app.sources["source"].path == str(source.resolve())
    app.close()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.timeout(30)
def test_crawl_folder_button_selects_and_displays_inventory(
    tmp_path: Path, tk_root: tk.Tk, monkeypatch: pytest.MonkeyPatch
) -> None:
    calculation_root = tmp_path / "calculations"
    (calculation_root / "arbitrary" / "run").mkdir(parents=True)
    write(
        calculation_root / "arbitrary" / "run" / "POSCAR",
        Atoms("Cu2Ga", positions=[(0, 0, 0), (2, 0, 0), (1, 1, 2)], cell=[6, 7, 15], pbc=True),
        format="vasp",
    )
    monkeypatch.setattr(
        "tkinter.filedialog.askdirectory", lambda **_kwargs: str(calculation_root)
    )
    tk_root.deiconify()
    app = DesktopApp(tk_root)

    _button(tk_root, "Crawl folder").invoke()
    _wait(app, tk_root)

    assert app.current_table is not None and not app.current_table.empty
    relative = app.current_table["Path"].map(
        lambda value: Path(value).relative_to(calculation_root).as_posix()
    )
    row = app.current_table.assign(relative=relative).set_index("relative").loc["arbitrary/run"]
    assert row["Cu"] == 2
    assert row["Ga"] == 1
    assert row["Formula"] == "Cu2Ga"
    assert "surface_area_A2" not in app.current_table
    assert "record_kind" not in app.current_table
    app.close()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.timeout(30)
@pytest.mark.parametrize(("label", "kind"), TRANSFORM_BUTTONS)
def test_transform_button_adds_configures_runs_and_displays_result(
    label: str,
    kind: str,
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
    app = _app_with_source(tmp_path, tk_root)

    _button(tk_root, label).invoke()
    node_id = app.selected_node_id
    assert node_id is not None and app.nodes[node_id].kind == kind
    if kind == "table.python_transform":
        assert app._python_editor is not None
        _button(app._python_editor, "Apply and run").invoke()
    elif kind == "descriptor.ase_basic":
        app.source_frames["source"] = pd.DataFrame(
            {"Name": ["H2"], "structure": [Atoms("H2")]}
        )
        app._parameter_vars["structure_column"].set("structure")
        _button(tk_root, "Apply parameters").invoke()
        _button(tk_root, "Run graph").invoke()
    else:
        if kind == "energy.formation":
            app._parameter_vars["energy_column"].set("E")
            app._parameter_vars["count_columns"].set(json.dumps({"A": "n_A"}))
            app._parameter_vars["reference_energies"].set(json.dumps({"A": -1.0}))
        elif kind == "energy.reaction":
            app._parameter_vars["terms"].set(json.dumps({"E": 1.0}))
        elif kind == "thermo.gibbs":
            app._parameter_vars["energy_column"].set("E")
            app._parameter_vars["temperature"].set("300")
        _button(tk_root, "Apply parameters").invoke()
        _button(tk_root, "Run graph").invoke()
    _wait(app, tk_root)
    app.select_node(node_id)
    _button(tk_root, "Show result").invoke()

    assert errors == []
    assert app.status_var.get().startswith("Graph finished")
    assert app.current_table is not None
    app.close()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.timeout(30)
def test_column_button_completes_editor_process_and_displays_new_column(
    tmp_path: Path, tk_root: tk.Tk
) -> None:
    app = _app_with_source(tmp_path, tk_root)

    _button(tk_root, "+ Column").invoke()
    assert app._column_editor is not None
    app._column_output_var.set("double_E")
    app._column_expression_var.set("E * 2")
    _button(app._column_editor, "Preview 100 rows").invoke()
    _button(app._column_editor, "Apply and run").invoke()
    _wait(app, tk_root)

    assert app.current_table is not None
    assert app.current_table["double_E"].tolist() == [-20.0, -22.0]
    app.close()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    ("label", "recipe_kind"),
    (("+ Adsorption", "energy.adsorption"), ("+ Alloy", "energy.alloy_formation")),
)
def test_reservoir_recipe_buttons_create_complete_predefined_graph(
    label: str, recipe_kind: str, tmp_path: Path, tk_root: tk.Tk
) -> None:
    app = _app_with_source(tmp_path, tk_root)

    _button(tk_root, label).invoke()

    kinds = {node.kind for node in app.nodes.values()}
    assert "source.reservoirs" in kinds
    assert recipe_kind in kinds
    assert len(app.edges) == 2
    assert "define reservoir values" in app.status_var.get().lower()
    app.close()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.timeout(30)
def test_atomic_table_is_not_exposed_in_the_current_ui(
    tmp_path: Path, tk_root: tk.Tk
) -> None:
    app = _app_with_source(tmp_path, tk_root)
    labels = {
        child.cget("text")
        for child in _walk(tk_root)
        if child.winfo_class() == "TButton"
    }
    assert "Atomic table" not in labels
    app.close()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.timeout(30)
def test_save_button_selects_path_and_writes_reopenable_project(
    tmp_path: Path, tk_root: tk.Tk, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _app_with_source(tmp_path, tk_root)
    project = tmp_path / "saved-by-button.onepiece.json"
    monkeypatch.setattr(
        "tkinter.filedialog.asksaveasfilename", lambda **_kwargs: str(project)
    )

    _button(tk_root, "Save").invoke()

    assert project.is_file()
    assert project.with_name("saved-by-button.onepiece.h5").is_file()
    assert app.current_project_path == project
    assert app.status_var.get() == f"Saved {project.name}"
    app.close()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.timeout(30)
def test_add_selected_apply_show_run_and_page_buttons_complete_processes(
    tmp_path: Path, tk_root: tk.Tk
) -> None:
    source = _source_csv(tmp_path, rows=205)
    tk_root.deiconify()
    app = DesktopApp(tk_root)
    app.open_dataset(source)
    _wait(app, tk_root)

    app.node_list.selection_set(2)  # Formula
    _button(tk_root, "Add selected node").invoke()
    formula_id = app.selected_node_id
    assert formula_id is not None and app.nodes[formula_id].kind == "table.formula"
    app._parameter_vars["expression"].set("E * 2")
    app._parameter_vars["new_column"].set("double_E")
    _button(tk_root, "Apply parameters").invoke()
    _button(tk_root, "Run graph").invoke()
    _wait(app, tk_root)
    _button(tk_root, "Show result").invoke()
    assert app.current_table is not None and "double_E" in app.current_table

    _button(tk_root, "Next").invoke()
    assert app.current_page == 1
    _button(tk_root, "Previous").invoke()
    assert app.current_page == 0
    app.close()
