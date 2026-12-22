from __future__ import annotations

import json
import time
import tkinter as tk
from pathlib import Path

import pandas as pd
import pytest
from ase import Atoms
from ase.io import write
from onepiece_studio.desktop_app import DesktopApp

from onepiece.nodes import ADSORPTION_ENERGY_EXAMPLE, SURFACE_REFERENCE_EXAMPLE, GraphEdge


def _wait_for_graph(app: DesktopApp, root: tk.Misc, *, timeout_seconds: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        root.update()
        future = app._active_future
        status = app.status_var.get()
        if (
            future is not None
            and future.done()
            and (status.startswith("Graph finished") or status == "Graph failed")
        ):
            return
        time.sleep(0.01)
    raise AssertionError(f"UI graph execution timed out; status={app.status_var.get()!r}")


def _open_csv(app: DesktopApp, root: tk.Misc, path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(path, index=False)
    app.open_dataset(path)
    _wait_for_graph(app, root)


def _double_click_table_item(app: DesktopApp, root: tk.Misc, item: str) -> None:
    """Generate the real Treeview gesture at the centre of a visible row."""
    root.update()
    x, y, width, height = app.table.bbox(item)
    pointer = {"x": x + width // 2, "y": y + height // 2, "when": "now"}
    app.table.event_generate("<ButtonPress-1>", **pointer)
    app.table.event_generate("<ButtonRelease-1>", **pointer)
    app.table.event_generate("<ButtonPress-1>", **pointer)
    app.table.event_generate("<ButtonRelease-1>", **pointer)
    root.update()


def _button(root: tk.Misc, label: str) -> object:
    pending = list(root.winfo_children())
    while pending:
        widget = pending.pop()
        if widget.winfo_class() == "TButton" and str(widget.cget("text")) == label:
            return widget
        pending.extend(widget.winfo_children())
    raise AssertionError(f"Button {label!r} was not found")


def _configure_formation_recipe(app: DesktopApp) -> str:
    source_id = next(iter(app.nodes))
    app.selected_node_id = source_id
    app.add_transform("energy.formation")
    _set_formation_parameters(app)
    assert app.selected_node_id is not None
    return app.selected_node_id


def _set_formation_parameters(app: DesktopApp) -> None:
    app._parameter_vars["energy_column"].set("whatever_energy")
    app._parameter_vars["count_columns"].set(json.dumps({"A": "first_count", "B": "second_count"}))
    app._parameter_vars["reference_energies"].set(json.dumps({"A": -3.0, "B": -2.0}))
    app._parameter_vars["normalization"].set("total")
    app._parameter_vars["output_column"].set("user_defined_formation")
    app.apply_parameters_button.invoke()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.scientific
@pytest.mark.timeout(20)
def test_user_maps_arbitrary_columns_and_runs_formation_recipe(
    tmp_path: Path,
    tk_root: tk.Tk,
) -> None:
    app = DesktopApp(tk_root)
    _open_csv(
        app,
        tk_root,
        tmp_path / "arbitrary-columns.csv",
        pd.DataFrame(
            {
                "row_label": ["alloy-a", "alloy-b"],
                "whatever_energy": [-8.0, -10.0],
                "first_count": [1, 2],
                "second_count": [1, 1],
            }
        ),
    )
    recipe_id = _configure_formation_recipe(app)
    assert app.inspector_title.cget("text").endswith("energy.formation v1")
    assert app.nodes[recipe_id].parameters["energy_column"] == "whatever_energy"
    app.run_button.invoke()
    _wait_for_graph(app, tk_root)
    app.show_selected_result()
    assert app.current_table is not None
    assert app.current_table["user_defined_formation"].tolist() == [-3.0, -2.0]
    assert len(app.table.get_children()) == 2
    assert "Graph finished" in app.status_var.get()
    app.close()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.timeout(20)
def test_folder_chooser_crawls_and_displays_parsed_and_unparsed_folders(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "calculations"
    parsed = root / "arbitrary" / "run"
    unparsed = root / "notes"
    parsed.mkdir(parents=True)
    unparsed.mkdir(parents=True)
    write(parsed / "POSCAR", Atoms("H", cell=[5, 5, 5], pbc=True), format="vasp")
    (unparsed / "readme.txt").write_text("not a calculation", encoding="utf-8")
    monkeypatch.setattr("tkinter.filedialog.askdirectory", lambda **_kwargs: str(root))
    app = DesktopApp(tk_root)
    app.choose_calculation_folder()
    _wait_for_graph(app, tk_root)
    frame = next(iter(app.source_frames.values()))
    relative = frame["Path"].map(lambda value: Path(value).relative_to(root).as_posix())
    assert set(relative) == {"arbitrary", "arbitrary/run", "notes"}
    by_relative = frame.assign(relative=relative).set_index("relative")
    assert by_relative["Name"].to_dict() == {
        "arbitrary": "arbitrary",
        "arbitrary/run": "arbitrary-run",
        "notes": "notes",
    }
    status = by_relative["parse_status"].to_dict()
    assert status["arbitrary/run"] == "parsed"
    assert status["notes"] == "unparsed"
    assert {"folder_0", "folder_1"}.issubset(frame.columns)
    parsed_row = by_relative.loc["arbitrary/run"]
    assert parsed_row["H"] == 1
    assert parsed_row["Formula"] == "H"
    assert "CONTCAR" not in frame
    assert not any(column.startswith(("chgcar_", "doscar_")) for column in frame)
    app.show_selected_result()
    assert len(app.table.get_children()) == 3
    app.close()


@pytest.mark.ui
@pytest.mark.timeout(20)
def test_invalid_binding_shows_error_and_can_be_corrected(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = DesktopApp(tk_root)
    _open_csv(
        app,
        tk_root,
        tmp_path / "data.csv",
        pd.DataFrame(
            {
                "Name": ["row"],
                "whatever_energy": [-8.0],
                "first_count": [1],
                "second_count": [1],
            }
        ),
    )
    source_id = next(iter(app.nodes))
    app.selected_node_id = source_id
    app.add_transform("energy.formation")
    errors: list[str] = []
    monkeypatch.setattr(
        "tkinter.messagebox.showerror",
        lambda _title, message, **_kwargs: errors.append(str(message)),
    )
    app._parameter_vars["count_columns"].set("not-json")
    app.apply_parameters_button.invoke()
    assert errors and "Expecting value" in errors[-1]
    recipe_id = app.selected_node_id
    assert recipe_id is not None
    _set_formation_parameters(app)
    app.run_button.invoke()
    _wait_for_graph(app, tk_root)
    output = app.node_results[recipe_id].outputs["table"]
    assert output["user_defined_formation"].iloc[0] == -3.0
    app.close()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.timeout(30)
def test_project_save_and_reopen_preserves_recipe_and_result(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    errors: list[str] = []
    monkeypatch.setattr(
        "tkinter.messagebox.showerror",
        lambda _title, message, **_kwargs: errors.append(str(message)),
    )
    app = DesktopApp(tk_root)
    source_path = tmp_path / "data.csv"
    _open_csv(
        app,
        tk_root,
        source_path,
        pd.DataFrame(
            {
                "Name": ["row"],
                "whatever_energy": [-8.0],
                "first_count": [1],
                "second_count": [1],
            }
        ),
    )
    recipe_id = _configure_formation_recipe(app)
    project_path = tmp_path / "saved.onepiece.json"
    app.current_project_path = project_path
    app.save_project()
    assert not errors, errors
    assert project_path.exists()
    assert (tmp_path / "saved.onepiece.h5").exists()
    expected_parameters = dict(app.nodes[recipe_id].parameters)
    source_path.unlink()
    monkeypatch.chdir(tmp_path)
    _button(tk_root, "Open project").invoke()
    assert app._project_dialog is not None and app._project_list is not None
    project_index = app._project_items.index(project_path.resolve())
    app._project_list.selection_set(project_index)
    _button(app._project_dialog, "Open selected").invoke()
    assert not errors, errors
    _wait_for_graph(app, tk_root)
    assert app.nodes[recipe_id].parameters == expected_parameters
    app.selected_node_id = recipe_id
    app.show_selected_result()
    assert app.current_table is not None
    assert app.current_table["user_defined_formation"].tolist() == [-3.0]
    app.close()


@pytest.mark.ui
@pytest.mark.timeout(20)
def test_open_project_dialog_starts_in_current_folder(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    app = DesktopApp(tk_root)
    _button(tk_root, "Open project").invoke()

    assert app._project_dialog is not None
    assert app._project_path_var.get() == str(tmp_path)
    _button(app._project_dialog, "Cancel project open").invoke()
    assert app._project_dialog is None
    app.close()


@pytest.mark.ui
@pytest.mark.timeout(20)
def test_large_table_paging_displays_every_page_size_correctly(
    tmp_path: Path,
    tk_root: tk.Tk,
) -> None:
    app = DesktopApp(tk_root)
    _open_csv(
        app,
        tk_root,
        tmp_path / "large.csv",
        pd.DataFrame({"Name": [f"row-{index}" for index in range(205)], "value": range(205)}),
    )
    app.show_selected_result()
    assert len(app.table.get_children()) == 100
    assert "Page 1/3" in app.page_var.get()
    app.change_page(1)
    assert len(app.table.get_children()) == 100
    assert "Page 2/3" in app.page_var.get()
    app.change_page(1)
    assert len(app.table.get_children()) == 5
    assert "Page 3/3" in app.page_var.get()
    app.close()


@pytest.mark.ui
@pytest.mark.timeout(20)
def test_empty_filter_result_is_rendered_without_error(
    tmp_path: Path,
    tk_root: tk.Tk,
) -> None:
    app = DesktopApp(tk_root)
    _open_csv(
        app,
        tk_root,
        tmp_path / "filter.csv",
        pd.DataFrame({"Name": ["a", "b"], "value": [1, 2]}),
    )
    source_id = next(iter(app.nodes))
    app.selected_node_id = source_id
    app.add_transform("table.filter_split")
    app._parameter_vars["column"].set("Name")
    app._parameter_vars["operator"].set("contains")
    app._parameter_vars["value"].set("missing-token")
    app.apply_parameters_button.invoke()
    app.run_button.invoke()
    _wait_for_graph(app, tk_root)
    app.output_var.set("selected")
    app.show_selected_result()
    assert app.current_table is not None and app.current_table.empty
    assert len(app.table.get_children()) == 0
    assert "0 rows" in app.page_var.get()
    app.close()


@pytest.mark.ui
@pytest.mark.timeout(20)
def test_worker_failure_is_reported_and_corrected_run_recovers(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = DesktopApp(tk_root)
    _open_csv(
        app,
        tk_root,
        tmp_path / "worker.csv",
        pd.DataFrame({"Name": ["row"], "bad": ["text"], "good": [2.0]}),
    )
    source_id = next(iter(app.nodes))
    app.selected_node_id = source_id
    app.add_transform("energy.linear_combination")
    failures: list[str] = []
    monkeypatch.setattr(
        "tkinter.messagebox.showerror",
        lambda _title, message, **_kwargs: failures.append(str(message)),
    )
    app._parameter_vars["terms"].set(json.dumps({"bad": 1.0}))
    app._parameter_vars["constant"].set("0")
    app._parameter_vars["output_column"].set("result")
    app.apply_parameters_button.invoke()
    app.run_button.invoke()
    _wait_for_graph(app, tk_root)
    assert app.status_var.get() == "Graph failed"
    assert failures and "no numeric values" in failures[-1]
    app._parameter_vars["terms"].set(json.dumps({"good": 2.0}))
    app.apply_parameters_button.invoke()
    app.run_button.invoke()
    _wait_for_graph(app, tk_root)
    assert "Graph finished" in app.status_var.get()
    assert app.node_results[app.selected_node_id].outputs["table"]["result"].tolist() == [4.0]
    app.close()


@pytest.mark.ui
@pytest.mark.timeout(20)
def test_closing_window_during_execution_does_not_block(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import onepiece_studio.desktop_app as desktop_module

    real_execute = desktop_module.execute_graph

    def delayed_execute(*args: object, **kwargs: object) -> object:
        time.sleep(0.15)
        return real_execute(*args, **kwargs)

    monkeypatch.setattr(desktop_module, "execute_graph", delayed_execute)
    app = DesktopApp(tk_root)
    _open_csv(
        app,
        tk_root,
        tmp_path / "close.csv",
        pd.DataFrame({"Name": ["row"], "value": [1]}),
    )
    app.run_button.invoke()
    future = app._active_future
    assert future is not None and not future.done()
    started = time.monotonic()
    app.close()
    assert time.monotonic() - started < 1.0
    if not future.cancelled():
        future.result(timeout=5)


@pytest.mark.ui
@pytest.mark.timeout(20)
def test_canvas_add_delete_and_cycle_validation(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = DesktopApp(tk_root)
    _open_csv(
        app,
        tk_root,
        tmp_path / "graph.csv",
        pd.DataFrame({"Name": ["row"], "E": [1.0]}),
    )
    source_id = next(iter(app.nodes))
    app.selected_node_id = source_id
    app.add_transform("table.formula")
    formula_id = app.selected_node_id
    assert formula_id is not None and len(app.nodes) == 2 and len(app.edges) == 1
    errors: list[str] = []
    monkeypatch.setattr(
        "tkinter.messagebox.showerror",
        lambda _title, message, **_kwargs: errors.append(str(message)),
    )
    app.edges.append(GraphEdge(formula_id, "table", source_id, "table"))
    app.validate_current_graph()
    assert errors
    assert "no port" in errors[-1].lower() or "acyclic" in errors[-1].lower()
    app.edges.pop()
    app.selected_node_id = formula_id
    app.delete_selected_node()
    assert list(app.nodes) == [source_id]
    assert app.edges == []
    app.close()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.scientific
@pytest.mark.timeout(30)
def test_python_ui_extracts_surface_reference_then_calculates_adsorption_energy(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tkinter.messagebox.askyesno", lambda *_args, **_kwargs: True)
    app = DesktopApp(tk_root)
    _open_csv(
        app,
        tk_root,
        tmp_path / "adsorption.csv",
        pd.DataFrame(
            {
                "Name": ["Cu-211-CO", "Ni-111-CO"],
                "adsorbed_energy": [-115.2, -120.5],
                "surface_energy": [-100.0, -105.0],
                "gas_reference_energy": [-14.0, -14.0],
            }
        ),
    )
    source_id = next(iter(app.nodes))
    app.select_node(source_id)
    assert app.current_table is not None
    assert "Name" in app.table["columns"]

    app.add_transform("table.python_transform", open_editor=True)
    surface_node = app.selected_node_id
    assert surface_node is not None
    assert app._python_editor is not None
    assert "Input variable: df" in " ".join(
        child.cget("text")
        for child in app._python_editor.winfo_children()[0].winfo_children()
        if child.winfo_class() == "TLabel"
    )
    app._set_python_editor_code(SURFACE_REFERENCE_EXAMPLE)
    app.preview_python_editor()
    assert "Added columns: ['surface_ref']" in app._python_preview_text.get("1.0", "end")
    app.apply_python_editor()
    _wait_for_graph(app, tk_root)
    assert app.current_table is not None
    assert app.current_table["surface_ref"].tolist() == ["Cu-211", "Ni-111"]

    app.select_node(surface_node)
    app.add_transform("table.python_transform", open_editor=True)
    adsorption_node = app.selected_node_id
    assert adsorption_node is not None
    app._set_python_editor_code(ADSORPTION_ENERGY_EXAMPLE)
    app.preview_python_editor()
    assert "Added columns: ['adsorption_energy']" in app._python_preview_text.get("1.0", "end")
    app.apply_python_editor()
    _wait_for_graph(app, tk_root)

    app.select_node(adsorption_node)
    assert app.current_table is not None
    assert app.current_table["adsorption_energy"].tolist() == pytest.approx([-1.2, -1.5])
    assert len(app.table.get_children()) == 2
    app.close()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.scientific
@pytest.mark.timeout(20)
def test_reservoir_recipe_is_created_connected_and_executed(
    tmp_path: Path, tk_root: tk.Tk
) -> None:
    app = DesktopApp(tk_root)
    _open_csv(
        app,
        tk_root,
        tmp_path / "adsorption-reservoir.csv",
        pd.DataFrame({"E": [-115.2], "E_surface": [-100.0], "n_CO": [1]}),
    )
    source_id = next(iter(app.nodes))
    app.select_node(source_id)
    app.add_reservoir_recipe("energy.adsorption")
    reservoir_id = app.selected_node_id
    assert reservoir_id is not None
    app._parameter_vars["values"].set(json.dumps({"CO": -14.0}))
    app.apply_parameters_button.invoke()
    recipe_id = next(
        node_id for node_id, node in app.nodes.items() if node.kind == "energy.adsorption"
    )
    app.select_node(recipe_id)
    app._parameter_vars["energy_column"].set("E")
    app._parameter_vars["surface_reference_column"].set("E_surface")
    app._parameter_vars["stoichiometry"].set(json.dumps({"CO": "n_CO"}))
    app.apply_parameters_button.invoke()
    app.run_button.invoke()
    _wait_for_graph(app, tk_root)
    app.select_node(recipe_id)
    assert app.current_table is not None
    assert app.current_table["adsorption_energy"].iloc[0] == pytest.approx(-1.2)
    assert app.current_table["adsorption_energy_status"].iloc[0] == "ok"
    assert len(app.edges) == 2
    app.close()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.timeout(20)
def test_structure_viewer_opens_only_after_row_double_click(
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[Atoms] = []
    errors: list[str] = []
    monkeypatch.setattr("ase.visualize.view", lambda atoms: opened.append(atoms))
    monkeypatch.setattr(
        "tkinter.messagebox.showerror",
        lambda _title, message, **_kwargs: errors.append(str(message)),
    )
    app = DesktopApp(tk_root)
    app.current_table = pd.DataFrame(
        {"structure": [Atoms("H2"), "not-an-atoms-object"], "label": ["valid", "bad"]}
    )
    app._render_table()
    tk_root.update()
    assert opened == []

    first = app.table.get_children()[0]
    app.table.selection_set(first)
    app.table.event_generate("<<TreeviewSelect>>")
    tk_root.update()
    assert opened == []

    _double_click_table_item(app, tk_root, first)
    assert opened == [app.current_table.iloc[0]["structure"]]
    assert app.status_var.get() == "Opened row 1 in ASE"

    second = app.table.get_children()[1]
    app.table.selection_set(second)
    _double_click_table_item(app, tk_root, second)
    assert len(opened) == 1
    assert errors and "readable ASE Atoms" in errors[-1]
    assert app.status_var.get().startswith("Structure unavailable:")
    app.close()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.timeout(30)
def test_structure_viewer_double_clicks_every_dataframe_row_and_captures_failures(
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the actual Treeview callback for every row in a mixed table."""
    callback_errors: list[tuple[type[BaseException], BaseException, object]] = []
    tk_root.report_callback_exception = (
        lambda exception_type, exception, traceback: callback_errors.append(
            (exception_type, exception, traceback)
        )
    )
    # A small page size proves that the sweep covers the complete DataFrame,
    # not only the rows currently materialized in the Treeview.
    monkeypatch.setattr("onepiece_studio.desktop_app.PAGE_SIZE", 3)
    app = DesktopApp(tk_root)
    app.current_table = pd.DataFrame(
        {
            "structure": [
                Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]]),
                Atoms("Cu", cell=[3.6, 3.6, 3.6], pbc=True),
                "not-an-atoms-object",
                None,
                float("nan"),
                Atoms(),
            ],
            "case": ["molecule", "periodic", "string", "none", "nan", "empty"],
        }
    )
    app._render_table()
    tk_root.update()

    opened: list[Atoms] = []
    errors: list[str] = []
    monkeypatch.setattr("ase.visualize.view", lambda atoms: opened.append(atoms))
    monkeypatch.setattr(
        "tkinter.messagebox.showerror",
        lambda _title, message, **_kwargs: errors.append(str(message)),
    )
    page_count = (len(app.current_table) + 2) // 3
    for page_number in range(page_count):
        for item in app.table.get_children():
            app.table.selection_set(item)
            app.table.focus(item)
            app.table.event_generate("<<TreeviewSelect>>")
            tk_root.update()
            _double_click_table_item(app, tk_root, item)
        if page_number + 1 < page_count:
            app.change_page(1)
            tk_root.update()

    assert [atoms.get_chemical_formula() for atoms in opened] == ["H2", "Cu", ""]
    assert len(errors) == 3
    assert all("readable ASE Atoms" in error for error in errors)
    assert callback_errors == []
    app.close()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.scientific
@pytest.mark.timeout(30)
def test_direct_atomic_table_action_builds_multiindex_and_links_atom_viewer(
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[Atoms] = []
    monkeypatch.setattr("ase.visualize.view", lambda structure: opened.append(structure))
    app = DesktopApp(tk_root)
    atoms = Atoms(
        "CuH",
        positions=[[0, 0, 0], [0, 0, 1.5]],
        cell=[5, 5, 5],
        pbc=True,
    )
    atoms.arrays["magmoms"] = pd.Series([0.3, -0.1]).to_numpy()
    app.current_table = pd.DataFrame(
        {
            "Name": ["calculation"],
            "Path": ["/not/read/for/this/action"],
            "struc": [atoms],
            "atomic_charges": [[0.2, -0.2]],
            "integrated_electron_populations": [[10.8, 1.2]],
        }
    )
    monkeypatch.setattr(
        "tkinter.simpledialog.askstring", lambda *_args, **_kwargs: "struc"
    )

    app.derive_atomic_table(read_charges=False)

    atomic_table = app.managed_tables["Atoms"]
    assert atomic_table.index.names == ["row_uid", "atom_index"]
    assert len(atomic_table) == 2
    assert atomic_table["atomic_charge_e"].tolist() == pytest.approx([0.2, -0.2])
    assert app.managed_table_var.get() == "Atoms"
    assert len(app.table.get_children()) == 2

    second = app.table.get_children()[1]
    app.table.selection_set(second)
    app.table.focus(second)
    _double_click_table_item(app, tk_root, second)
    assert opened == [atoms]
    assert "atom 1" in app.status_var.get()
    app.close()
