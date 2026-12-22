from __future__ import annotations

import json
import threading
import time
import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import ttk

import pandas as pd
import pytest
from ase import Atoms
from onepiece_studio import dataframe_workbench as workbench_module
from onepiece_studio.dataframe_workbench import DataFrameWorkbench

from onepiece.dataframe_graph import DataFrameNode, TransformationEdge


def _button(root: tk.Misc, label: str):
    matches = []
    pending = [root]
    while pending:
        widget = pending.pop()
        pending.extend(widget.winfo_children())
        if isinstance(widget, (tk.Button, ttk.Button)) and widget.cget("text") == label:
            matches.append(widget)
    assert len(matches) == 1, f"expected one {label!r} button, found {len(matches)}"
    return matches[0]


def _wait_for_run_all(app: DataFrameWorkbench, root: tk.Tk, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        root.update()
        if app._run_future is None:
            return
        time.sleep(0.01)
    raise AssertionError(f"Run all timed out: {app.progress_text.get()}")


def _wait_for_crawl(app: DataFrameWorkbench, root: tk.Tk, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        root.update()
        if app._crawl_future is None:
            return
        time.sleep(0.01)
    raise AssertionError(f"Directory crawl timed out: {app.progress_text.get()}")


@pytest.mark.ui
def test_workspace_has_nodes_and_scrollable_graph_gallery_tabs(
    tk_root: tk.Tk,
) -> None:
    app = DataFrameWorkbench(tk_root)

    assert [app.workspace_tabs.tab(tab, "text") for tab in app.workspace_tabs.tabs()] == [
        "Nodes",
        "Graphs",
    ]
    assert app.graph_gallery_canvas.cget("yscrollcommand")


@pytest.mark.ui
def test_graph_gallery_placeholder_calculates_only_its_upstream_graph(
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = DataFrameWorkbench(tk_root)
    app.nodes = {
        "source": DataFrameNode("source", "Source"),
        "result": DataFrameNode("result", "Result"),
        "unrelated": DataFrameNode("unrelated", "Unrelated"),
        "graph": DataFrameNode("graph", "Saved graph"),
    }
    app.frames["source"] = pd.DataFrame({"A": [1.0, 2.0]})
    app.edges = {
        "calculate": TransformationEdge(
            "calculate",
            ("source",),
            "result",
            "columns.calculate",
            {"expressions": {"B": "A * 2"}},
            "Calculate B",
        ),
        "unrelated": TransformationEdge(
            "unrelated",
            ("source",),
            "unrelated",
            "columns.calculate",
            {"expressions": {"C": "A * 3"}},
            "Calculate C",
        ),
        "saved": TransformationEdge(
            "saved",
            ("result",),
            "graph",
            "view.saved_graph",
            {"graph_type": "pie", "config": {"node_id": "result", "column": "B"}},
            "Saved graph",
        ),
    }
    rendered: list[str] = []
    monkeypatch.setattr(app, "_render_gallery_graph", rendered.append)
    app._refresh()

    assert "graph" in app._graph_gallery_cards
    assert "graph" not in app._graph_gallery_images
    gallery_widgets = [app._graph_gallery_cards["graph"]]
    for widget in gallery_widgets:
        gallery_widgets.extend(widget.winfo_children())
    assert gallery_widgets
    assert all(widget.bind("<MouseWheel>") for widget in gallery_widgets)
    assert all(widget.bind("<Button-4>") for widget in gallery_widgets)
    assert all(widget.bind("<Button-5>") for widget in gallery_widgets)
    app._calculate_gallery_graph("graph")
    _wait_for_run_all(app, tk_root)

    assert rendered == ["graph"]
    assert app.frames["result"]["B"].tolist() == [2.0, 4.0]
    assert "graph" in app.frames
    assert "unrelated" not in app.frames


@pytest.mark.ui
def test_file_crawl_directory_invokes_ui_crawler_and_adds_source_node(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calculation_root = tmp_path / "calculations"
    calculation_root.mkdir()
    crawled = pd.DataFrame(
        {
            "Name": ["arbitrary/run"],
            "Path": [str(calculation_root / "arbitrary" / "run")],
            "E": [-10.0],
        }
    )
    calls: list[Path] = []

    def fake_crawl(path: Path) -> pd.DataFrame:
        calls.append(Path(path))
        return crawled.copy()

    monkeypatch.setattr(workbench_module, "crawl_ui_root_to_frame", fake_crawl)
    monkeypatch.setattr(
        "tkinter.filedialog.askdirectory", lambda **_kwargs: str(calculation_root)
    )
    app = DataFrameWorkbench(tk_root)

    assert app.file_menu.entrycget(1, "label") == "Crawl directory…"
    app.file_menu.invoke(1)
    _wait_for_crawl(app, tk_root)

    assert calls == [calculation_root.resolve()]
    assert len(app.nodes) == 1
    assert app.selected_node is not None
    pd.testing.assert_frame_equal(app.frames[app.selected_node], crawled)
    assert "Crawled" in app.status.get()
    assert "1 calculations" in app.progress_text.get()


@pytest.mark.ui
def test_table_cell_selection_clipboard_find_sort_and_filter_amenities(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "amenities.csv"
    pd.DataFrame(
        {"Name": ["alpha", "beta"], "E": [-10.25, -8.5], "facet": [111, 100]}
    ).to_csv(source, index=False)
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root, source)
    tk_root.update()

    app._set_active_cell(0, 1)
    assert app._active_cell == (0, 1)
    app.copy_selected_cell()
    assert tk_root.clipboard_get() == "-10.25"

    app._move_active_cell(1, 0)
    assert app._active_cell == (0, 2)
    app.copy_visible_table()
    assert "Name\tE\tfacet" in tk_root.clipboard_get()

    monkeypatch.setattr(
        "tkinter.simpledialog.askstring", lambda *_args, **_kwargs: "beta"
    )
    app.find_in_table()
    assert app._active_cell == (1, 0)

    app._sort_table_by_column(1)
    assert "▲" in app.table.heading("E", "text")
    app.reset_table_sort()
    assert app.table.heading("E", "text") == "E"

    app._set_active_cell(0, 2)
    app.filter_by_selected_value()
    edge = app.edges[app.selected_edge]
    assert edge.operation == "rows.filter"
    assert edge.parameters == {"expression": "`facet` == 111"}


@pytest.mark.ui
def test_selecting_node_refits_columns_to_header_width(
    tmp_path: Path,
    tk_root: tk.Tk,
) -> None:
    source = tmp_path / "headers.csv"
    long_header = "surface_alloying_free_energy_H2O_H2_eV_per_modifier"
    pd.DataFrame({long_header: [1.0], "E": [-1.0]}).to_csv(source, index=False)
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root, source)
    tk_root.update_idletasks()

    heading_font_name = ttk.Style(tk_root).lookup("Treeview.Heading", "font")
    import tkinter.font as tkfont

    heading_font = tkfont.nametofont(heading_font_name or "TkDefaultFont")
    assert app.table.column(long_header, "width") >= heading_font.measure(long_header) + 28


@pytest.mark.ui
def test_dtype_footer_looks_like_a_synchronised_non_data_table_row(
    tmp_path: Path,
    tk_root: tk.Tk,
) -> None:
    source = tmp_path / "dtypes.csv"
    pd.DataFrame(
        {
            "calculation_name": ["one", "two"],
            "electronic_energy_eV": [-10.0, -9.5],
            "atom_count": [4, 8],
        }
    ).to_csv(source, index=False)
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root, source)
    tk_root.update_idletasks()

    footer_text = [
        app.dtype_footer.itemcget(item, "text")
        for item in app.dtype_footer.find_all()
        if app.dtype_footer.type(item) == "text"
    ]
    assert footer_text == [str(dtype) for dtype in app._table_rendered_frame.dtypes]
    assert footer_text[1:] == ["float64", "int64"]
    assert len(app.table.get_children()) == 2

    app.table.column("electronic_energy_eV", width=260)
    app._draw_dtype_footer()
    rectangles = [
        item
        for item in app.dtype_footer.find_all()
        if app.dtype_footer.type(item) == "rectangle"
    ]
    second_rectangle = app.dtype_footer.coords(rectangles[1])
    assert second_rectangle[2] - second_rectangle[0] == 260

    app._scroll_table_x("moveto", "1.0")
    assert app.dtype_footer.xview()[0] == pytest.approx(app.table.xview()[0])


@pytest.mark.ui
def test_parameter_autofill_uses_dataframe_and_scientific_templates(
    tmp_path: Path,
    tk_root: tk.Tk,
) -> None:
    source = tmp_path / "autofill.csv"
    pd.DataFrame(
        {
            "Name": ["calculation"],
            "Path": ["/calculations/Cu/slabs/111"],
            "E": [-10.123456],
            "Cu": [4],
            "Zn": [1],
        }
    ).to_csv(source, index=False)
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root, source)
    app.add_transformation("rows.filter")

    labels = [label for label, _payload in app._parameter_autofill_templates()]
    assert "Rows with an energy" in labels
    assert "Surface calculations" in labels
    assert "Cluster calculations" in labels
    assert {"Name", "Path", "E", "Cu", "Zn"}.issubset(
        app._selected_edge_input_columns()
    )


@pytest.mark.ui
def test_free_g_operation_asks_before_overwriting_existing_column(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "free_g.csv"
    pd.DataFrame(
        {"Name": ["surface"], "E": [-10.0], "S_vib": [0.001], "Free_G": [-9.0]}
    ).to_csv(source, index=False)
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root, source)
    prompts: list[str] = []
    monkeypatch.setattr(
        "tkinter.messagebox.askyesno",
        lambda _title, message, **_kwargs: prompts.append(message) or False,
    )

    cancelled = app.add_transformation("thermochemistry.adsorption_free_energy")

    assert cancelled == ""
    assert len(prompts) == 1
    assert "Free_G" in prompts[0]
    assert not app.edges

    monkeypatch.setattr("tkinter.messagebox.askyesno", lambda *_args, **_kwargs: True)
    edge_id = app.add_transformation("thermochemistry.adsorption_free_energy")
    assert app.edges[edge_id].parameters["overwrite"] is True

    surface_template = next(
        payload
        for label, payload in app._parameter_autofill_templates()
        if label == "Surface calculations"
    )
    app._replace_parameter_editor(surface_template)
    assert json.loads(app.parameters.get("1.0", "end"))["expression"].startswith(
        "Path.str.contains"
    )
    assert "Autofilled transformation parameters" in app.status.get()


@pytest.mark.ui
def test_inspector_uses_compact_default_width(tk_root: tk.Tk) -> None:
    tk_root.geometry("1400x900")
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    tk_root.update()

    assert app.inspector_panel.winfo_width() <= 420
    assert app.graph_panel.winfo_width() > app.inspector_panel.winfo_width()


@pytest.mark.ui
def test_source_node_hides_crawl_diagnostics_without_dropping_them(
    tmp_path: Path, tk_root: tk.Tk
) -> None:
    source = tmp_path / "source.csv"
    pd.DataFrame(
        {
            "Name": ["row"],
            "Formula": ["CuZn"],
            "E": [-1.0],
            "Cu": [1],
            "Zn": [1],
            "Path": ["/calc"],
            "contcar_path": ["/calc/CONTCAR"],
            "kpoints_path": ["/calc/KPOINTS"],
            "relative_path": ["calc"],
            "has_contcar": [True],
            "structure_source_overridden_by_outcar": [False],
        }
    ).to_csv(source, index=False)
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root, source)
    node_id = next(iter(app.nodes))

    assert "contcar_path" not in app.frames[node_id]
    assert "kpoints_path" not in app.frames[node_id]
    assert "relative_path" not in app.frames[node_id]
    assert "has_contcar" not in app.nodes[node_id].display_columns
    assert "structure_source_overridden_by_outcar" not in app.table["columns"]
    assert set(app.table["columns"]) == set(app.nodes[node_id].display_columns)


@pytest.mark.ui
def test_user_selects_dataframe_then_edits_edge_and_gets_result(
    tmp_path: Path, tk_root: tk.Tk
) -> None:
    source = tmp_path / "source.csv"
    pd.DataFrame({"Name": ["a", "b", "c"], "A": [1, 2, 3], "B": [10, 20, 30]}).to_csv(source, index=False)
    tk_root.geometry("1400x900")
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root, source)
    tk_root.update()

    source_id = next(iter(app.nodes))
    assert app.selected_node == source_id
    assert len(app.nodes) == 1  # selecting data never creates hidden recipe nodes

    edge_id = app.add_transformation("columns.calculate")
    assert len(app.nodes) == 2
    assert app.selected_edge == edge_id
    app.parameters.delete("1.0", "end")
    app.parameters.insert("1.0", json.dumps({"expressions": {"C": "A + B"}}))
    app.preview_selected_edge()
    assert app.edges[edge_id].target_node not in app.frames
    app.apply_selected_edge()
    result_id = app.edges[edge_id].target_node
    assert app.selected_node == result_id
    assert app.frames[result_id]["C"].tolist() == [11, 22, 33]
    assert app.summaries[edge_id].added_columns == ("C",)


@pytest.mark.ui
def test_preview_uses_only_current_expression_without_mutating_saved_result(
    tmp_path: Path, tk_root: tk.Tk
) -> None:
    source = tmp_path / "source.csv"
    pd.DataFrame({"A": [1, 2], "B": [10, 20]}).to_csv(source, index=False)
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root, source)
    edge_id = app.add_transformation(
        "columns.calculate", parameters={"expressions": {"historic": "A + B"}}
    )
    app.apply_selected_edge()
    target_id = app.edges[edge_id].target_node
    saved_frame = app.frames[target_id].copy()
    saved_node = app.nodes[target_id]
    saved_edge = app.edges[edge_id]

    app.select_edge(edge_id)
    app.parameters.delete("1.0", "end")
    app.parameters.insert(
        "1.0", json.dumps({"expressions": {"alloy_percent": "100 * A / B"}})
    )
    app.preview_selected_edge()

    assert app.edges[edge_id] == saved_edge
    assert app.nodes[target_id] == saved_node
    pd.testing.assert_frame_equal(app.frames[target_id], saved_frame)
    assert "alloy_percent" in app.table["columns"]
    assert "historic" not in app.table["columns"]
    assert app.table["columns"].count("alloy_percent") == 1
    assert "PREVIEW — not applied" in app.audit.get("1.0", "end")


@pytest.mark.ui
def test_duplicate_display_labels_render_scalar_values(tk_root: tk.Tk) -> None:
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    frame = pd.DataFrame({"alloy_percent": [25.0]})
    node = DataFrameNode(
        "result",
        "Result",
        display_columns=("alloy_percent", "alloy_percent", "alloy_percent"),
    )

    visible = app._visible_frame(node, frame)
    app._show_frame(visible)

    assert list(visible.columns) == ["alloy_percent"]
    item = app.table.get_children()[0]
    assert app.table.item(item, "values") == ("25.0",)


@pytest.mark.ui
def test_clicking_table_heading_toggles_view_only_numeric_sort(tk_root: tk.Tk) -> None:
    tk_root.geometry("900x700")
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    original = pd.DataFrame({"alloy_percent": [100.0, 6.25, 25.0]})
    app._show_frame(original)
    tk_root.update()

    def click_heading() -> None:
        app.table.event_generate("<ButtonPress-1>", x=50, y=5, when="now")
        app.table.event_generate("<ButtonRelease-1>", x=50, y=5, when="now")
        tk_root.update()

    def displayed_values() -> list[float]:
        return [
            float(app.table.item(item, "values")[0])
            for item in app.table.get_children()
        ]

    click_heading()
    assert displayed_values() == [6.25, 25.0, 100.0]
    click_heading()
    assert displayed_values() == [100.0, 25.0, 6.25]
    assert app._table_frame is not None
    assert app._table_frame["alloy_percent"].tolist() == [100.0, 6.25, 25.0]
    assert "DataFrame unchanged" in app.status.get()


@pytest.mark.ui
def test_right_click_heading_opens_view_only_value_count_chart(
    tk_root: tk.Tk,
) -> None:
    tk_root.geometry("1000x760")
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    original = pd.DataFrame({"alloy": ["CuZn", "CuZn", "NiGa", None]})
    app.nodes["source"] = DataFrameNode("source", "Alloys")
    app.frames["source"] = original
    app.select_node("source")
    app._show_frame(original)
    tk_root.update()

    app.table.event_generate("<Button-3>", x=50, y=5, when="now")
    tk_root.update()

    assert app._table_context_menu is not None
    assert app._table_context_menu.entrycget(3, "label") == "Visualize value counts…"
    assert app._table_context_menu.entrycget(3, "state") == "normal"
    app._table_context_menu.invoke(3)
    tk_root.update()

    assert len(app._column_chart_windows) == 1
    assert app._column_chart_windows[0].title() == "Pie chart — Alloys — alloy"
    pd.testing.assert_frame_equal(app._table_frame, original)
    assert "DataFrame unchanged" in app.status.get()


@pytest.mark.ui
def test_view_pie_chart_defaults_to_selected_node_and_last_column_and_updates(
    tk_root: tk.Tk,
) -> None:
    tk_root.geometry("1000x760")
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    app.nodes["first"] = DataFrameNode("first", "First node")
    app.nodes["second"] = DataFrameNode("second", "Second node")
    app.frames["first"] = pd.DataFrame(
        {"metal": ["Cu", "Ni"], "facet": ["111", "100"]}
    )
    app.frames["second"] = pd.DataFrame(
        {
            "alloy": ["CuZn", "CuZn", "NiGa"],
            "layers": [4, 4, 6],
            "status": ["ok", "ok", "review"],
        }
    )
    app.select_node("second")

    app.view_menu.invoke(0)
    tk_root.update()

    controls = app._last_pie_chart_controls
    assert controls is not None
    node_selector = controls["node_selector"]
    column_selector = controls["column_selector"]
    assert "Second node" in node_selector.get()
    assert column_selector.get() == "status"
    assert "status" in controls["summary"].get()

    node_selector.current(0)
    node_selector.event_generate("<<ComboboxSelected>>", when="now")
    tk_root.update()
    assert tuple(column_selector["values"]) == ("metal", "facet")
    assert column_selector.get() == "facet"

    column_selector.current(0)
    column_selector.event_generate("<<ComboboxSelected>>", when="now")
    tk_root.update()
    assert "metal" in controls["summary"].get()
    assert {
        name: variable.get() for name, variable in controls["font_sizes"].items()
    } == {"plot_labels": 10, "legend": 10, "ticks": 10, "axis_labels": 10}
    controls["font_sizes"]["plot_labels"].set(13)
    controls["font_sizes"]["legend"].set(12)
    controls["redraw"]()
    tk_root.update()
    assert controls["axis"].title.get_fontsize() == 13
    assert controls["axis"].get_legend().get_texts()[0].get_fontsize() == 12
    first_window_fonts = controls["font_sizes"]
    app.open_pie_chart(initial_node_id="second")
    tk_root.update()
    second_controls = app._last_pie_chart_controls
    assert second_controls is not None
    assert second_controls["font_sizes"] is not first_window_fonts
    assert {
        name: variable.get()
        for name, variable in second_controls["font_sizes"].items()
    } == {"plot_labels": 10, "legend": 10, "ticks": 10, "axis_labels": 10}
    assert first_window_fonts["plot_labels"].get() == 13


@pytest.mark.ui
def test_view_xy_plot_selects_columns_and_draws_linear_regression(
    tk_root: tk.Tk,
) -> None:
    tk_root.geometry("1100x800")
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    app.nodes["source"] = DataFrameNode("source", "Regression data")
    app.frames["source"] = pd.DataFrame(
        {
            "label": ["a", "b", "c", "ignored"],
            "x_value": [1.0, 2.0, 3.0, None],
            "y_value": [3.0, 5.0, 7.0, 9.0],
        }
    )
    app.nodes["second"] = DataFrameNode("second", "Second graph source", 100, 260)
    app.frames["second"] = app.frames["source"].assign(
        Name=["second low", "second high"],
        x=[1.5, 2.5],
        y=[4.0, 6.0],
    )
    app.select_node("source")

    app.view_menu.invoke(1)
    tk_root.update()

    controls = app._last_xy_chart_controls
    assert controls is not None
    assert controls["x_selector"].get() == "x_value"
    assert controls["y_selector"].get() == "y_value"
    assert tuple(controls["regression_selector"]["values"]) == (
        "Linear regression",
    )
    assert "3 total points" in controls["summary"].get()
    formula = controls["series_rows"][0]["regression_text"].get()
    assert "y = 2.000x + 1.000" in formula
    assert "R² = 1.000" in formula
    plot_formula = next(
        text
        for text in controls["axis"].texts
        if "y = 2.000x + 1.000" in text.get_text()
    )
    assert plot_formula.get_position() == (0.98, 0.03)
    assert plot_formula.get_ha() == "right"
    assert plot_formula.get_va() == "bottom"
    controls["font_sizes"]["plot_labels"].set(13)
    controls["font_sizes"]["legend"].set(12)
    controls["font_sizes"]["ticks"].set(10)
    controls["font_sizes"]["axis_labels"].set(14)
    tk_root.update()
    assert controls["axis"].xaxis.label.get_fontsize() == 14
    assert controls["axis"].title.get_fontsize() == 13
    assert controls["axis"].get_legend().get_texts()[0].get_fontsize() == 12
    assert all(
        label.get_fontsize() == 10 for label in controls["axis"].get_xticklabels()
    )
    regression_lines = [
        line
        for line in controls["axis"].lines
        if line.get_label() == "Linear regression"
    ]
    assert len(regression_lines) == 1
    assert "DataFrame unchanged" in app.status.get()


@pytest.mark.ui
def test_view_phase_diagram_uses_selected_node_and_backend_calculation(
    tk_root: tk.Tk,
) -> None:
    tk_root.geometry("1100x800")
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    app.nodes["source"] = DataFrameNode("source", "Surface candidates")
    app.frames["source"] = pd.DataFrame(
        {
            "Name": ["candidate one", "candidate two"],
            "plot_label": ["25% Zn", "50% Zn"],
            "surface_reference_name": ["Cu-clean-2x2", "Cu-clean-3x3"],
            "phase_expression_eV_per_A2": [
                "0.9 - 0.001*T - 0.1*log(p_H2_over_p_H2O)",
                "1.9 - 0.002*T - 0.2*log(p_H2_over_p_H2O)",
            ],
        }
    )
    app.select_node("source")

    assert app.view_menu.entrycget(2, "label") == (
        "H2/H2O vs temperature phase diagram…"
    )
    app.view_menu.invoke(2)
    tk_root.update()

    controls = app._last_phase_diagram_controls
    assert controls is not None
    assert "Surface candidates" in controls["node_selector"].get()
    assert controls["expression_selector"].get() == (
        "phase_expression_eV_per_A2"
    )
    assert controls["legend_label_selector"].get() == "Name"
    assert tuple(controls["clean_reference_selector"]["values"]) == (
        "Cu-clean-2x2",
        "Cu-clean-3x3",
    )
    controls["legend_label_selection"].set("plot_label")
    controls["clean_reference_selection"].set("Cu-clean-3x3")
    controls["font_sizes"]["plot_labels"].set(13)
    controls["font_sizes"]["legend"].set(12)
    controls["font_sizes"]["ticks"].set(10)
    controls["font_sizes"]["axis_labels"].set(14)

    _button(controls["window"], "Create diagram").invoke()
    tk_root.update()

    assert controls["axis"].get_yscale() == "log"
    assert controls["axis"].get_ylabel() == r"$p(H_2)/p(H_2O)$"
    assert controls["axis"].xaxis.label.get_fontsize() == 14
    assert controls["axis"].title.get_fontsize() == 13
    assert controls["axis"].get_legend().get_texts()[0].get_fontsize() == 12
    assert "2 candidate functions" in controls["summary"].get()
    assert "3 ordered stable phases" in controls["summary"].get()
    assert {text.get_text() for text in controls["axis"].get_legend().get_texts()} == {
        "Cu-clean-3x3",
        "25% Zn",
        "50% Zn",
    }
    assert "DataFrame unchanged" in app.status.get()


@pytest.mark.ui
def test_fixed_temperature_phase_diagram_selects_multiple_nodes_and_defaults(
    tk_root: tk.Tk,
) -> None:
    tk_root.geometry("1200x850")
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    for node_id, facet in (("facet_111", "111"), ("facet_100", "100")):
        app.nodes[node_id] = DataFrameNode(node_id, f"Surface {facet}")
        app.frames[node_id] = pd.DataFrame(
            {
                "Name": [f"{facet} low", f"{facet} high"],
                "alloy_percent": [25.0, 75.0],
                "phase_expression": [
                    "0.1 - 0.02*log(p_H2_over_p_H2O)",
                    "0.3 - 0.06*log(p_H2_over_p_H2O)",
                ],
            }
        )
    app.select_node("facet_111")

    assert app.view_menu.entrycget(3, "label") == "Fixed Temperature phase diagram…"
    app.view_menu.invoke(3)
    tk_root.update()
    controls = app._last_fixed_temperature_controls
    assert controls is not None
    assert controls["temperature"].get() == "500"
    assert controls["conversion_one"].get() == "1"
    assert controls["conversion_two"].get() == "10"
    assert controls["color_column"].get() == "alloy_percent"
    assert controls["rows"][0]["expression_value"].get() == "phase_expression"
    assert controls["rows"][0]["label_value"].get() == "alloy_percent"
    assert {
        name: variable.get() for name, variable in controls["font_sizes"].items()
    } == {"plot_labels": 10, "legend": 10, "ticks": 10, "axis_labels": 10}
    controls["font_sizes"]["plot_labels"].set(13)
    controls["font_sizes"]["legend"].set(12)
    controls["font_sizes"]["ticks"].set(10)
    controls["font_sizes"]["axis_labels"].set(14)

    controls["add_node"]("facet_100")
    tk_root.update()
    assert len(controls["rows"]) == 2
    controls["redraw"]()
    tk_root.update()
    assert "2 panel(s)" in controls["summary"].get()
    assert "500 K" in controls["summary"].get()
    figure = controls["figure"]
    panel_axes = [axis for axis in figure.axes if axis.get_ylabel()]
    assert panel_axes[0].yaxis.label.get_fontsize() == 14
    assert all(text.get_fontsize() == 13 for text in panel_axes[0].texts)
    assert "DataFrames unchanged" in app.status.get()


@pytest.mark.ui
def test_every_graph_window_saves_a_reopenable_provenance_node(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tk_root.geometry("1400x900")
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    app.nodes["source"] = DataFrameNode("source", "Graph source", 100, 100)
    app.frames["source"] = pd.DataFrame(
        {
            "Name": ["low", "high"],
            "category": ["A", "B"],
            "x": [1.0, 2.0],
            "y": [3.0, 5.0],
            "alloy_percent": [25.0, 75.0],
            "surface_reference_name": ["clean", "clean"],
            "phase_expression": [
                "0.1 - 0.02*log(p_H2_over_p_H2O)",
                "0.3 - 0.06*log(p_H2_over_p_H2O)",
            ],
        }
    )
    app.select_node("source")
    app._refresh()

    app.open_pie_chart(initial_node_id="source", initial_column_position=1)
    tk_root.update()
    pie_controls = app._last_pie_chart_controls
    assert pie_controls is not None
    _button(pie_controls["window"], "Save graph as node").invoke()

    app.open_xy_plot(
        saved_config={
            "series": [
                {"node_id": "source", "x": "x", "y": "y"},
                {"node_id": "second", "x": "x", "y": "y"},
            ]
        },
    )
    tk_root.update()
    xy_controls = app._last_xy_chart_controls
    assert xy_controls is not None
    _button(xy_controls["window"], "Save graph as node").invoke()

    app.open_phase_diagram(
        initial_node_id="source",
        initial_expression_column="phase_expression",
    )
    tk_root.update()
    phase_controls = app._last_phase_diagram_controls
    assert phase_controls is not None
    phase_controls["clean_reference_selection"].set("clean")
    _button(phase_controls["window"], "Create diagram").invoke()
    tk_root.update()
    _button(phase_controls["window"], "Save graph as node").invoke()

    app.open_fixed_temperature_phase_diagram(initial_node_id="source")
    tk_root.update()
    fixed_controls = app._last_fixed_temperature_controls
    assert fixed_controls is not None
    _button(fixed_controls["window"], "Create diagram").invoke()
    tk_root.update()
    _button(fixed_controls["window"], "Save graph as node").invoke()

    saved_edges = [
        edge for edge in app.edges.values() if edge.operation == "view.saved_graph"
    ]
    assert [edge.parameters["graph_type"] for edge in saved_edges] == [
        "pie",
        "xy",
        "phase_temperature",
        "phase_fixed_temperature",
    ]
    assert saved_edges[0].source_nodes == ("source",)
    assert saved_edges[1].source_nodes == ("source", "second")
    assert all(edge.source_nodes == ("source",) for edge in saved_edges[2:])
    assert all(edge.target_node not in app.frames for edge in saved_edges)

    project = tmp_path / "saved-graphs.onepiece-workbench.json"
    monkeypatch.setattr(
        "tkinter.filedialog.asksaveasfilename", lambda **_kwargs: str(project)
    )
    app.save_project(save_as=True)
    payload = json.loads(project.read_text())
    assert payload["snapshot_nodes"] == ["source", "second"]
    assert sum(
        edge["operation"] == "view.saved_graph" for edge in payload["edges"]
    ) == 4

    reopened = DataFrameWorkbench(tk_root)
    reopened.open_project_path(project)
    graph_node = saved_edges[0].target_node
    windows_before = len(reopened._column_chart_windows)
    reopened.select_node(graph_node)
    tk_root.update()
    assert len(reopened._column_chart_windows) == windows_before + 1
    reopened_controls = reopened._last_pie_chart_controls
    assert reopened_controls is not None
    assert reopened_controls["column_selector"].get() == "category"


@pytest.mark.ui
def test_xy_plot_adds_up_to_ten_series_and_fits_all_points_together(
    tk_root: tk.Tk,
) -> None:
    tk_root.geometry("1200x850")
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    app.nodes["source"] = DataFrameNode("source", "Multiple series")
    app.frames["source"] = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "y_one": [3.0, 5.0, 7.0],
            "y_two": [3.0, 5.0, 7.0],
            "y_three": [3.0, 5.0, 7.0],
        }
    )
    app.select_node("source")
    app.open_xy_plot(
        initial_node_id="source",
        initial_x_column="x",
        initial_y_column="y_one",
    )
    tk_root.update()

    controls = app._last_xy_chart_controls
    assert controls is not None
    add_button = controls["add_y_button"]
    add_button.invoke()
    tk_root.update()
    rows = controls["series_rows"]
    assert len(rows) == 2
    assert rows[1]["x_selector"].get() == "x"
    assert rows[1]["y_selector"].get() == "y_two"

    add_button.invoke()
    tk_root.update()
    assert rows[2]["x_selector"].get() == "x"
    assert rows[2]["y_selector"].get() == "y_three"
    add_button.invoke()
    tk_root.update()
    assert rows[3]["y_selector"].get() == "y_two"

    for _index in range(6):
        add_button.invoke()
        tk_root.update()
    assert len(rows) == 10
    assert str(add_button["state"]) == "disabled"
    assert "30 total points" in controls["summary"].get()
    assert "10 series" in controls["summary"].get()
    assert all("y = 2.000x + 1.000" in row["regression_text"].get() for row in rows)
    assert all("R² = 1.000" in row["regression_text"].get() for row in rows)
    regression_lines = [
        line
        for line in controls["axis"].lines
        if line.get_label() == "Linear regression"
    ]
    assert len(regression_lines) == 1


@pytest.mark.ui
def test_xy_plot_series_can_select_different_dataframe_nodes(
    tk_root: tk.Tk,
) -> None:
    tk_root.geometry("1200x850")
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    app.nodes = {
        "first": DataFrameNode("first", "First results"),
        "second": DataFrameNode("second", "Second results"),
    }
    app.frames = {
        "first": pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [3.0, 5.0, 7.0]}),
        "second": pd.DataFrame(
            {"other_x": [4.0, 5.0, 6.0], "other_y": [9.0, 11.0, 13.0]}
        ),
    }
    app.select_node("first")
    app.open_xy_plot(
        initial_node_id="first",
        initial_x_column="x",
        initial_y_column="y",
    )
    tk_root.update()

    controls = app._last_xy_chart_controls
    assert controls is not None
    controls["add_y_button"].invoke()
    tk_root.update()
    rows = controls["series_rows"]
    second = rows[1]
    second["node_selector"].current(1)
    second["node_selector"].event_generate("<<ComboboxSelected>>", when="now")
    tk_root.update()

    assert tuple(second["x_selector"]["values"]) == ("other_x", "other_y")
    assert tuple(second["y_selector"]["values"]) == ("other_x", "other_y")
    assert second["x_selector"].get() == "other_x"
    assert second["y_selector"].get() == "other_y"
    assert "6 total points" in controls["summary"].get()
    assert "2 series" in controls["summary"].get()
    assert "y = 2.000x + 1.000" in second["regression_text"].get()
    legend_labels = controls["axis"].get_legend_handles_labels()[1]
    assert any("First results" in label for label in legend_labels)
    assert any("Second results" in label for label in legend_labels)


@pytest.mark.ui
def test_column_value_chart_can_be_disabled_without_affecting_table(
    tk_root: tk.Tk,
) -> None:
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root, enable_column_pie_charts=False)
    original = pd.DataFrame({"alloy": ["CuZn", "NiGa"]})
    app._show_frame(original)

    assert app.view_menu.entrycget(0, "state") == "disabled"
    assert app.open_column_value_counts(0) is None
    assert "disabled" in app.status.get()
    pd.testing.assert_frame_equal(app._table_frame, original)


@pytest.mark.ui
def test_recipe_template_is_only_a_generic_calculation_edge(
    tmp_path: Path, tk_root: tk.Tk
) -> None:
    source = tmp_path / "source.csv"
    pd.DataFrame({"E_adsorbed": [-5.0], "E_clean": [-2.0], "n_adsorbate": [1]}).to_csv(source, index=False)
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root, source)
    app.add_recipe_template("adsorption_energy")
    edge = next(iter(app.edges.values()))
    assert edge.operation == "columns.calculate"
    assert "adsorption" not in edge.operation


@pytest.mark.ui
def test_layer_count_action_uses_materialized_structure_column(tk_root: tk.Tk) -> None:
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    source_id = "source"
    app.nodes[source_id] = DataFrameNode(source_id, "Slabs", 80, 100)
    app.frames[source_id] = pd.DataFrame(
        {
            "structure": [
                Atoms(
                        "Cu6",
                        positions=[
                            [0, 0, 0],
                            [1, 0, 0.05],
                            [0, 0, 1.8],
                            [1, 0, 1.85],
                            [0, 0, 3.6],
                            [1, 0, 3.65],
                        ],
                ),
                None,
            ]
        }
    )
    app.select_node(source_id)

    edge_id = app.add_transformation("structures.layer_count")
    assert app.edges[edge_id].parameters["structure_column"] == "structure"
    assert app.edges[edge_id].parameters["max_clusters"] == 7
    assert app.edges[edge_id].parameters["knee_sensitivity"] == 1.0
    assert app.edges[edge_id].parameters["kmeans_init"] == "k-means++"
    assert app.edges[edge_id].parameters["kmeans_n_init"] == 3
    assert app.edges[edge_id].parameters["kmeans_max_iter"] == 100
    assert app.edges[edge_id].parameters["random_state"] == 42
    app.apply_selected_edge()

    result = app.frames[app.edges[edge_id].target_node]
    assert result["layer_count"].iloc[0] == 3.0
    assert pd.isna(result["layer_count"].iloc[1])
    assert app.progress_value.get() == 100.0
    assert app.progress_text.get() == "Transformation complete"
    assert "Applied Calculate slab layer count" in app.status.get()


@pytest.mark.ui
def test_double_clicking_struc_cell_opens_ase_viewer(
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    app.nodes["source"] = DataFrameNode("source", "Structures", 80, 100)
    app.frames["source"] = pd.DataFrame(
        {"struc": [atoms], "Name": ["hydrogen"]}
    )
    app.select_node("source")
    tk_root.update()

    opened: list[Atoms] = []
    monkeypatch.setattr("ase.visualize.view", lambda structure: opened.append(structure))
    item = app.table.get_children()[0]
    x, y, width, height = app.table.bbox(item, "#1")
    pointer = {"x": x + width // 2, "y": y + height // 2, "when": "now"}
    app.table.event_generate("<ButtonPress-1>", **pointer)
    app.table.event_generate("<ButtonRelease-1>", **pointer)
    app.table.event_generate("<ButtonPress-1>", **pointer)
    app.table.event_generate("<ButtonRelease-1>", **pointer)
    tk_root.update()

    assert opened == [atoms]
    assert app.status.get() == "Opened structure from row 1 in ASE"


@pytest.mark.ui
def test_reveal_folder_uses_only_canonical_path(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    app._show_frame(
        pd.DataFrame(
            {
                "Path": [str(tmp_path)],
                "CONTCAR Path": ["/must/not/be-used"],
            }
        )
    )
    launched: list[list[str]] = []
    monkeypatch.setattr(
        workbench_module.subprocess,
        "Popen",
        lambda command, **_kwargs: launched.append(command),
    )
    app.reveal_calculation_folder(0)
    assert launched == [["open", str(tmp_path)]]


@pytest.mark.ui
def test_explain_column_and_go_to_producing_edge(
    tmp_path: Path,
    tk_root: tk.Tk,
) -> None:
    source = tmp_path / "source.csv"
    pd.DataFrame({"A": [1, 2]}).to_csv(source, index=False)
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root, source)
    edge_id = app.add_transformation(
        "columns.calculate", parameters={"expressions": {"B": "A + 1"}}
    )
    app.apply_selected_edge()
    app.add_transformation("rows.filter", parameters={"expression": "A > 1"})
    app.apply_selected_edge()
    position = list(map(str, app._table_rendered_frame.columns)).index("B")

    app.explain_column(position)
    assert "Produced or last modified" in app._last_column_explanation
    assert edge_id in app.summaries
    app.go_to_producing_edge(position)
    assert app.selected_edge == edge_id


@pytest.mark.ui
def test_recalculate_until_edge_runs_ancestors_but_not_downstream_branches(
    tmp_path: Path,
    tk_root: tk.Tk,
) -> None:
    source = tmp_path / "source.csv"
    pd.DataFrame({"A": [1, 2]}).to_csv(source, index=False)
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root, source)
    root_node = next(iter(app.nodes))
    first = app.add_transformation(
        "columns.calculate", parameters={"expressions": {"B": "A + 1"}}
    )
    app.apply_selected_edge()
    second = app.add_transformation(
        "columns.calculate", parameters={"expressions": {"C": "B * 2"}}
    )
    app.apply_selected_edge()
    downstream = app.add_transformation(
        "columns.calculate", parameters={"expressions": {"F": "C + 1"}}
    )
    app.apply_selected_edge()
    downstream_before = app.frames[app.edges[downstream].target_node].copy()
    app.select_node(root_node)
    independent = app.add_transformation(
        "columns.calculate", parameters={"expressions": {"D": "A * 100"}}
    )
    app.apply_selected_edge()
    independent_before = app.frames[app.edges[independent].target_node].copy()

    app.edges[first] = replace(
        app.edges[first], parameters={"expressions": {"B": "A + 10"}}
    )
    app.edges[downstream] = replace(
        app.edges[downstream], parameters={"expressions": {"F": "C + 100"}}
    )
    app.select_edge(second)
    app.recalculate_until_here()
    _wait_for_run_all(app, tk_root)

    assert app.frames[app.edges[first].target_node]["B"].tolist() == [11, 12]
    assert app.frames[app.edges[second].target_node]["C"].tolist() == [22, 24]
    pd.testing.assert_frame_equal(
        app.frames[app.edges[downstream].target_node], downstream_before
    )
    pd.testing.assert_frame_equal(
        app.frames[app.edges[independent].target_node], independent_before
    )


@pytest.mark.ui
def test_real_canvas_click_selects_nodes_and_edges_and_project_reopens(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.csv"
    pd.DataFrame({"A": [1, 2], "B": [3, 4]}).to_csv(source, index=False)
    tk_root.geometry("1400x900")
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root, source)
    source_id = next(iter(app.nodes))
    edge_id = app.add_transformation(
        "columns.calculate", parameters={"expressions": {"C": "A + B"}}
    )
    app.apply_selected_edge()
    target_id = app.edges[edge_id].target_node
    tk_root.update()

    target = app.nodes[target_id]
    app.canvas.event_generate(
        "<ButtonPress-1>", x=int(target.x + 20), y=int(target.y + 20), when="now"
    )
    app.canvas.event_generate("<ButtonRelease-1>", x=0, y=0, when="now")
    tk_root.update()
    assert app.selected_node == target_id

    source_node = app.nodes[source_id]
    midpoint_x = int((source_node.x + 210 + target.x) / 2)
    midpoint_y = int((source_node.y + target.y + 88) / 2)
    app.canvas.event_generate(
        "<ButtonPress-1>", x=midpoint_x, y=midpoint_y, when="now"
    )
    tk_root.update()
    assert app.selected_edge == edge_id
    assert "A + B" in app.parameters.get("1.0", "end")

    project = tmp_path / "generic.onepiece-workbench.json"
    monkeypatch.setattr(
        "tkinter.filedialog.asksaveasfilename", lambda **_kwargs: str(project)
    )
    app.save_project(save_as=True)
    assert project.is_file()
    assert project.with_suffix(".h5").is_file()

    monkeypatch.setattr(
        "tkinter.filedialog.askopenfilename", lambda **_kwargs: str(project)
    )
    app.open_project()
    assert target_id not in app.frames
    assert "await Run all" in app.status.get()
    app.run_all()
    _wait_for_run_all(app, tk_root)
    assert app.frames[target_id]["C"].tolist() == [4, 6]
    assert app.nodes[target_id].x == target.x
    app.select_node(target_id)
    new_edge = app.add_transformation("rows.filter", parameters={"expression": "C > 4"})
    assert new_edge != edge_id
    assert len(app.nodes) == 3


@pytest.mark.ui
def test_visual_edge_reconnect_then_delete_process(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Press the real controls needed to restructure a saved workflow."""
    source = tmp_path / "source.csv"
    pd.DataFrame({"A": [1, 2, 3]}).to_csv(source, index=False)
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root, source)
    source_id = next(iter(app.nodes))
    first_edge = app.add_transformation(
        "columns.calculate", parameters={"expressions": {"B": "A + 1"}}
    )
    app.apply_selected_edge()
    intermediate_id = app.edges[first_edge].target_node
    second_edge = app.add_transformation(
        "rows.filter", parameters={"expression": "B > 1"}
    )
    app.apply_selected_edge()

    app.select_edge(second_edge)
    _button(tk_root, "Change input DataFrame(s)…").invoke()
    tk_root.update()
    listing = app._edge_input_list
    listing.selection_clear(0, "end")
    listing.selection_set(list(app.nodes).index(source_id))
    _button(app._edge_input_dialog, "Update inputs").invoke()
    tk_root.update()
    assert app.edges[second_edge].source_nodes == (source_id,)

    app.select_edge(first_edge)
    monkeypatch.setattr("tkinter.messagebox.askyesno", lambda *args, **kwargs: True)
    _button(tk_root, "Delete transformation").invoke()
    tk_root.update()
    assert first_edge not in app.edges
    assert intermediate_id not in app.nodes
    assert intermediate_id not in app.frames
    assert second_edge in app.edges


@pytest.mark.ui
def test_mouse_wheel_scrolls_node_canvas_in_both_directions(
    tk_root: tk.Tk,
) -> None:
    tk_root.geometry("1000x700")
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    tk_root.update()
    app.canvas.xview_moveto(0.0)
    app.canvas.yview_moveto(0.0)
    tk_root.update()

    initial_y = app.canvas.yview()[0]
    app.canvas.event_generate(
        "<MouseWheel>", x=100, y=100, delta=-120, when="now"
    )
    tk_root.update()
    assert app.canvas.yview()[0] > initial_y

    initial_x = app.canvas.xview()[0]
    app.canvas.event_generate(
        "<Shift-MouseWheel>", x=100, y=100, delta=-120, when="now"
    )
    tk_root.update()
    assert app.canvas.xview()[0] > initial_x

    vertical_after = app.canvas.yview()[0]
    app.canvas.event_generate(
        "<Shift-MouseWheel>", x=100, y=100, delta=120, when="now"
    )
    tk_root.update()
    assert app.canvas.xview()[0] < initial_x + 0.001
    assert app.canvas.yview()[0] == vertical_after


@pytest.mark.ui
def test_node_canvas_zoom_controls_and_zoomed_selection(tk_root: tk.Tk) -> None:
    tk_root.geometry("1000x700")
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    app.nodes = {
        "source": DataFrameNode("source", "Source data", 300, 240)
    }
    app.frames["source"] = pd.DataFrame({"A": [1, 2]})
    app._refresh()
    tk_root.update()

    initial_bbox = app.canvas.bbox("node:source")
    assert initial_bbox is not None
    app.zoom_in()
    tk_root.update()

    zoomed_bbox = app.canvas.bbox("node:source")
    assert zoomed_bbox is not None
    assert app._canvas_zoom == pytest.approx(1.2)
    assert app.canvas_zoom_text.get() == "120%"
    assert zoomed_bbox[2] - zoomed_bbox[0] > initial_bbox[2] - initial_bbox[0]

    node_x = int(310 * app._canvas_zoom - app.canvas.canvasx(0))
    node_y = int(250 * app._canvas_zoom - app.canvas.canvasy(0))
    app.canvas.event_generate("<ButtonPress-1>", x=node_x, y=node_y, when="now")
    app.canvas.event_generate("<ButtonRelease-1>", x=node_x, y=node_y, when="now")
    tk_root.update()
    assert app.selected_node == "source"

    app.reset_canvas_zoom()
    tk_root.update()
    assert app._canvas_zoom == pytest.approx(1.0)
    assert app.canvas_zoom_text.get() == "100%"


@pytest.mark.ui
def test_control_wheel_zooms_node_canvas_around_cursor(tk_root: tk.Tk) -> None:
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    tk_root.update()

    app.canvas.event_generate(
        "<Control-MouseWheel>", x=150, y=120, delta=120, when="now"
    )
    tk_root.update()
    assert app._canvas_zoom > 1.0

    app.canvas.event_generate(
        "<Control-MouseWheel>", x=150, y=120, delta=-120, when="now"
    )
    tk_root.update()
    assert app._canvas_zoom == pytest.approx(1.0)


@pytest.mark.ui
def test_node_canvas_scroll_region_expands_for_generated_graph_layout(
    tk_root: tk.Tk,
) -> None:
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    app.nodes = {
        "far": DataFrameNode("far", "Far downstream node", 9280, 4365),
        "above": DataFrameNode("above", "Negative-coordinate node", 500, -700),
    }
    app._redraw()
    tk_root.update()

    region = tuple(float(value) for value in app.canvas.cget("scrollregion").split())
    assert region[0] <= 0
    assert region[1] <= -700 - 240
    assert region[2] >= 9280 + 210 + 240
    assert region[3] >= 4365 + 88 + 240

    app.zoom_in()
    tk_root.update()
    zoomed = tuple(float(value) for value in app.canvas.cget("scrollregion").split())
    assert zoomed[0] == pytest.approx(region[0] * 1.2)
    assert zoomed[1] == pytest.approx(region[1] * 1.2)
    assert zoomed[2] == pytest.approx(region[2] * 1.2)
    assert zoomed[3] == pytest.approx(region[3] * 1.2)

    app.fit_canvas_to_nodes()
    tk_root.update()
    fitted = tuple(float(value) for value in app.canvas.cget("scrollregion").split())
    assert app._canvas_zoom < 0.4
    assert app._canvas_zoom >= workbench_module.MIN_CANVAS_ZOOM
    assert fitted[2] - fitted[0] <= app.canvas.winfo_width() + 1
    assert fitted[3] - fitted[1] <= app.canvas.winfo_height() + 1

    app._center_graph_on_node("above")
    tk_root.update()
    above_bbox = app.canvas.bbox("node:above")
    assert above_bbox is not None
    assert app.canvas.canvasy(0) <= above_bbox[1]
    assert app.canvas.canvasy(app.canvas.winfo_height()) >= above_bbox[3]


@pytest.mark.ui
def test_dragging_node_moves_its_complete_downstream_subgraph(tk_root: tk.Tk) -> None:
    tk_root.geometry("1200x750")
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    app.nodes = {
        "upstream": DataFrameNode("upstream", "Upstream", 100, 100),
        "picked": DataFrameNode("picked", "Picked", 400, 100),
        "downstream": DataFrameNode("downstream", "Downstream", 700, 100),
        "parallel": DataFrameNode("parallel", "Parallel", 400, 350),
    }
    app.edges = {
        "first": TransformationEdge(
            "first", ("upstream",), "picked", "rows.filter", {}
        ),
        "second": TransformationEdge(
            "second", ("picked",), "downstream", "rows.filter", {}
        ),
    }
    app._refresh()
    app.canvas.xview_moveto(0.0)
    app.canvas.yview_moveto(0.0)
    tk_root.update()

    app.canvas.event_generate("<ButtonPress-1>", x=420, y=120, when="now")
    app.canvas.event_generate("<B1-Motion>", x=480, y=165, when="now")
    app.canvas.event_generate("<ButtonRelease-1>", x=480, y=165, when="now")
    tk_root.update()

    assert (app.nodes["upstream"].x, app.nodes["upstream"].y) == (100, 100)
    assert (app.nodes["parallel"].x, app.nodes["parallel"].y) == (400, 350)
    assert (app.nodes["picked"].x, app.nodes["picked"].y) == (460, 145)
    assert (app.nodes["downstream"].x, app.nodes["downstream"].y) == (760, 145)


@pytest.mark.ui
def test_multi_input_energy_edge_draws_every_reference_connection(
    tk_root: tk.Tk,
) -> None:
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root)
    app.nodes = {
        "calculations": DataFrameNode("calculations", "Calculations", 50, 50),
        "cluster_refs": DataFrameNode("cluster_refs", "Cluster refs", 50, 180),
        "reservoirs": DataFrameNode("reservoirs", "Reservoirs", 50, 310),
        "result": DataFrameNode("result", "Result", 500, 180),
    }
    app.edges = {
        "formation": TransformationEdge(
            "formation",
            ("calculations", "cluster_refs", "reservoirs"),
            "result",
            "energy.cluster_alloy_formation",
            {"host": "Cu", "modifier": "Zn"},
            "Cluster formation",
        )
    }

    app._redraw()
    tk_root.update()

    tagged = app.canvas.find_withtag("edge:formation")
    lines = [item for item in tagged if app.canvas.type(item) == "line"]
    assert len(lines) == 3
    assert len(app.canvas.coords(lines[0])) == 4
    assert len(app.canvas.coords(lines[1])) == 8
    assert len(app.canvas.coords(lines[2])) == 8
    assert app.canvas.coords(lines[1])[2] == pytest.approx(470.0)
    assert app.canvas.coords(lines[2])[2] == pytest.approx(470.0)


@pytest.mark.ui
def test_run_all_shows_finished_edge_count_and_overall_progress(
    tmp_path: Path,
    tk_root: tk.Tk,
) -> None:
    source = tmp_path / "source.csv"
    pd.DataFrame({"A": [1, 2, 3]}).to_csv(source, index=False)
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root, source)
    first_edge = app.add_transformation(
        "columns.calculate", parameters={"expressions": {"B": "A + 1"}}
    )
    app.apply_selected_edge()
    app.add_transformation(
        "columns.calculate", parameters={"expressions": {"C": "B * 2"}}
    )
    observed: list[str] = []
    app.progress_text.trace_add(
        "write", lambda *_args: observed.append(app.progress_text.get())
    )
    # Reverse insertion order to prove readiness follows graph dependencies,
    # not the order in which saved edges happen to appear.
    app.edges = dict(reversed(tuple(app.edges.items())))
    app.run_all()
    tk_root.update()
    assert app._progress_window is not None
    assert app._progress_window.winfo_ismapped()
    assert app._progress_bar is not None
    assert app._progress_bar.winfo_width() > 500
    assert "/2" in app.progress_text.get()
    _wait_for_run_all(app, tk_root)

    assert any(text.startswith("1/2 finished") for text in observed)
    assert app.progress_text.get() == "2/2 transformations complete"
    assert app.progress_value.get() == 100.0
    assert app._progress_close_button is not None
    assert "disabled" not in app._progress_close_button.state()
    second_edge = next(edge for edge in app.edges.values() if edge.id != first_edge)
    assert app.frames[second_edge.target_node]["C"].tolist() == [4, 6, 8]


@pytest.mark.ui
def test_run_all_executes_ready_branches_in_parallel_and_shows_each_counter(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "parallel.csv"
    pd.DataFrame({"A": list(range(20))}).to_csv(source, index=False)
    tk_root.deiconify()
    app = DataFrameWorkbench(tk_root, source)
    root_node = next(iter(app.nodes))
    app.add_transformation(
        "columns.calculate", parameters={"expressions": {"B": "A + 1"}}
    )
    app.select_node(root_node)
    app.add_transformation(
        "columns.calculate", parameters={"expressions": {"C": "A * 2"}}
    )

    real_execute = workbench_module.execute_operation
    rendezvous = threading.Barrier(2)

    def delayed_execute(*args, **kwargs):
        rendezvous.wait(timeout=3)
        time.sleep(0.15)
        return real_execute(*args, **kwargs)

    monkeypatch.setattr(workbench_module, "execute_operation", delayed_execute)
    app.run_all()

    deadline = time.monotonic() + 3
    maximum_visible_rows = 0
    while time.monotonic() < deadline and app._run_future is not None:
        tk_root.update()
        maximum_visible_rows = max(
            maximum_visible_rows, len(app._progress_row_widgets)
        )
        if maximum_visible_rows >= 2:
            break
        time.sleep(0.01)

    assert maximum_visible_rows == 2
    assert all("/20 rows" in text.get() for _, text in app._progress_row_widgets.values())
    _wait_for_run_all(app, tk_root)
    assert app.progress_text.get() == "2/2 transformations complete"


@pytest.mark.ui
def test_adsorbate_views_plot_every_terminal_dataframe_row(
    tk_root: tk.Tk,
) -> None:
    app = DataFrameWorkbench(tk_root)
    pathway = pd.DataFrame(
        {
            "surface_ref_name": ["surface-a", "surface-a", "surface-b"],
            "surface_label": ["CuZn 25% Zn", "CuZn 25% Zn", "NiGa 25% Ga"],
            "reaction_state": ["CO2*", "HCOO*", "CO2*"],
            "state_order": [0, 2, 0],
            "rxnE": [0.2, -0.1, 0.4],
        }
    )
    comparison = pd.DataFrame(
        {
            "surface_ref_name": ["surface-a", "surface-b", "surface-c"],
            "surface_label": ["CuZn 25% Zn", "NiGa 25% Ga", "NiZn 25% Zn"],
            "reaction_state": ["HCOO*"] * 3,
            "state_order": [2] * 3,
            "rxnE": [-0.1, 0.3, 0.1],
        }
    )
    app.nodes = {
        "pathway": DataFrameNode("pathway", "Facet 111", 10, 10),
        "comparison": DataFrameNode("comparison", "HCOO", 300, 10),
    }
    app.frames = {"pathway": pathway, "comparison": comparison}
    app._refresh()

    profile_window = app.open_reaction_profile(initial_node_id="pathway")
    assert profile_window is not None
    profile = app._last_reaction_profile_controls
    assert profile is not None
    assert sum(len(line.get_xdata()) for line in profile["axis"].lines if line.get_marker() == "o") == len(pathway)
    assert {text.get_text() for text in profile["axis"].get_legend().get_texts()} == {
        "CuZn 25% Zn",
        "NiGa 25% Ga",
    }
    assert "no graph-time filtering" in profile["summary"].get()

    comparison_window = app.open_adsorbate_comparison(
        initial_node_id="comparison"
    )
    assert comparison_window is not None
    controls = app._last_adsorbate_comparison_controls
    assert controls is not None
    assert len(controls["axis"].patches) == len(comparison)
    assert {text.get_text() for text in controls["axis"].get_xticklabels()} == {
        "CuZn 25% Zn",
        "NiGa 25% Ga",
        "NiZn 25% Zn",
    }
    assert {text.get_text() for text in controls["axis"].get_legend().get_texts()} == {
        "CuZn 25% Zn",
        "NiGa 25% Ga",
        "NiZn 25% Zn",
    }
    assert "no graph-time filtering" in controls["summary"].get()
