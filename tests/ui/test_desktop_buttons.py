from __future__ import annotations

import tkinter as tk
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from onepiece_studio.desktop_app import DesktopApp

MAIN_BUTTON_LABELS = {
    "Open data",
    "Open project",
    "Crawl folder",
    "+ Filter",
    "+ Columns",
    "+ Formula",
    "+ Column",
    "+ Python",
    "+ Phase inputs",
    "+ Classify",
    "+ Rename",
    "+ ASE",
    "+ Energy",
    "+ Formation",
    "+ Reaction",
    "+ Free G",
    "+ Adsorption",
    "+ Alloy",
    "+ Surface alloy",
    "Run graph",
    "Save",
    "Add selected node",
    "Apply parameters",
    "Show result",
    "Previous",
    "Next",
}


def _walk_widgets(widget: tk.Misc) -> Iterator[tk.Misc]:
    for child in widget.winfo_children():
        yield child
        yield from _walk_widgets(child)


def _button_map(root: tk.Misc) -> dict[str, Any]:
    buttons: dict[str, Any] = {}
    duplicates: list[str] = []
    for widget in _walk_widgets(root):
        if widget.winfo_class() != "TButton":
            continue
        label = str(widget.cget("text"))
        if label in buttons:
            duplicates.append(label)
        buttons[label] = widget
    assert duplicates == [], f"button labels must be unique for test selection: {duplicates}"
    return buttons


@pytest.mark.ui
@pytest.mark.timeout(30)
def test_every_main_window_button_is_present_enabled_and_dispatches(
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    def recorder(name: str):
        def record(_self: object, *args: object, **kwargs: object) -> None:
            calls.append((name, args, kwargs))

        return record

    action_methods = (
        "choose_dataset",
        "open_project",
        "choose_calculation_folder",
        "add_transform",
        "open_column_operation_editor",
        "add_reservoir_recipe",
        "run_graph",
        "save_project",
        "_add_list_selection",
        "apply_parameters",
        "show_selected_result",
        "change_page",
    )
    for method_name in action_methods:
        monkeypatch.setattr(DesktopApp, method_name, recorder(method_name))

    app = DesktopApp(tk_root)
    buttons = _button_map(tk_root)

    assert set(buttons) == MAIN_BUTTON_LABELS
    for label in sorted(MAIN_BUTTON_LABELS):
        button = buttons[label]
        assert "disabled" not in button.state(), f"{label!r} unexpectedly disabled"
        button.invoke()

    assert len(calls) == len(MAIN_BUTTON_LABELS)
    assert Counter(name for name, _args, _kwargs in calls) == Counter(
        {
            "choose_dataset": 1,
            "open_project": 1,
            "choose_calculation_folder": 1,
            "add_transform": 12,
            "open_column_operation_editor": 1,
            "add_reservoir_recipe": 3,
            "run_graph": 1,
            "save_project": 1,
            "_add_list_selection": 1,
            "apply_parameters": 1,
            "show_selected_result": 1,
            "change_page": 2,
        }
    )
    app.close()


@pytest.mark.ui
@pytest.mark.timeout(30)
def test_column_editor_cancel_button_closes_editor_without_adding_node(
    tmp_path: Path,
    tk_root: tk.Tk,
) -> None:
    source = tmp_path / "columns.csv"
    pd.DataFrame({"A": [1.0], "B": [2.0]}).to_csv(source, index=False)
    app = DesktopApp(tk_root)
    app.open_dataset(source)
    original_nodes = tuple(app.nodes)

    app.open_column_operation_editor()
    assert app._column_editor is not None
    cancel = _button_map(app._column_editor)["Cancel"]
    cancel.invoke()
    tk_root.update()

    assert app._column_editor is None
    assert tuple(app.nodes) == original_nodes
    app.close()


@pytest.mark.ui
@pytest.mark.timeout(30)
def test_python_editor_cancel_button_closes_editor_without_adding_another_node(
    tmp_path: Path,
    tk_root: tk.Tk,
) -> None:
    source = tmp_path / "python.csv"
    pd.DataFrame({"A": [1.0]}).to_csv(source, index=False)
    app = DesktopApp(tk_root)
    app.open_dataset(source)
    app.add_transform("table.python_transform", open_editor=True)
    node_ids = tuple(app.nodes)
    assert app._python_editor is not None
    editor = app._python_editor

    cancel = _button_map(editor)["Cancel"]
    cancel.invoke()
    tk_root.update()

    assert not editor.winfo_exists()
    assert tuple(app.nodes) == node_ids
    app.close()
