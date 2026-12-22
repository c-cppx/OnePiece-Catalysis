from __future__ import annotations

import os
import time
import tkinter as tk
from pathlib import Path

import pandas as pd
import pytest
from onepiece_studio.desktop_app import DesktopApp


def _durable_recipe_projects() -> tuple[str, ...]:
    root_value = os.environ.get("ONEPIECE_RECIPE_WORKSPACE_DIR", "").strip()
    if not root_value:
        return ("<workspace-directory-not-configured>",)
    root = Path(root_value).expanduser().resolve()
    projects = tuple(path.name for path in sorted(root.glob("*.onepiece.json")))
    return projects or ("<no-json-workspaces-found>",)


RECIPE_PROJECTS = _durable_recipe_projects()


def _walk(widget: tk.Misc):
    for child in widget.winfo_children():
        yield child
        yield from _walk(child)


def _button(root: tk.Misc, label: str):
    matches = [
        widget
        for widget in _walk(root)
        if widget.winfo_class() == "TButton" and str(widget.cget("text")) == label
    ]
    assert len(matches) == 1, f"expected one visible {label!r} button, found {len(matches)}"
    return matches[0]


def _wait_for_graph(app: DesktopApp, root: tk.Misc, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        root.update()
        future = app._active_future
        if future is not None and future.done():
            root.update()
            return
        time.sleep(0.01)
    raise AssertionError(f"graph did not finish: {app.status_var.get()}")


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.timeout(60)
def test_every_visible_main_button_is_actually_pressed_without_tk_callback_crash(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Press real widgets with real callbacks; mock only blocking native dialogs."""
    source = tmp_path / "buttons.csv"
    pd.DataFrame({"Name": ["row"], "E": [-1.0], "value": [1.0]}).to_csv(
        source, index=False
    )
    callback_errors: list[BaseException] = []
    tk_root.report_callback_exception = (
        lambda _kind, error, _traceback: callback_errors.append(error)
    )
    monkeypatch.setattr("tkinter.filedialog.askopenfilename", lambda **_kwargs: "")
    monkeypatch.setattr("tkinter.filedialog.askdirectory", lambda **_kwargs: "")
    monkeypatch.setattr("tkinter.filedialog.asksaveasfilename", lambda **_kwargs: "")
    monkeypatch.setattr("tkinter.simpledialog.askstring", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("tkinter.messagebox.showinfo", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("tkinter.messagebox.showerror", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("tkinter.messagebox.askyesno", lambda *_args, **_kwargs: False)

    tk_root.deiconify()
    app = DesktopApp(tk_root)
    app.open_dataset(source)
    _wait_for_graph(app, tk_root)
    buttons = {
        str(widget.cget("text")): widget
        for widget in _walk(tk_root)
        if widget.winfo_class() == "TButton"
    }

    for label in sorted(buttons):
        if label == "Add selected node":
            app.node_list.selection_set(0)
        buttons[label].invoke()
        tk_root.update()
        if app._python_editor is not None and app._python_editor.winfo_exists():
            app._python_editor.destroy()
            app._python_editor = None
            app._python_code_text = None
            app._python_preview_text = None
        if app._column_editor is not None and app._column_editor.winfo_exists():
            app._close_column_editor()
        if app._project_dialog is not None and app._project_dialog.winfo_exists():
            app._close_project_dialog()

    assert callback_errors == []
    app.close()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.timeout(30)
@pytest.mark.parametrize("project_name", RECIPE_PROJECTS)
def test_actual_open_project_button_loads_each_durable_recipe_workspace(
    project_name: str,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_value = os.environ.get("ONEPIECE_RECIPE_WORKSPACE_DIR", "").strip()
    if not root_value:
        pytest.skip("set ONEPIECE_RECIPE_WORKSPACE_DIR to run durable workspace UI tests")
    if project_name.startswith("<"):
        pytest.fail(project_name.strip("<>").replace("-", " "))
    project_path = Path(root_value).expanduser().resolve() / project_name
    if not project_path.is_file():
        pytest.fail(f"durable recipe workspace is missing: {project_path}")

    callback_errors: list[BaseException] = []
    dialog_errors: list[str] = []
    tk_root.report_callback_exception = (
        lambda _kind, error, _traceback: callback_errors.append(error)
    )
    monkeypatch.chdir(project_path.parent)
    monkeypatch.setattr(
        "tkinter.messagebox.showerror",
        lambda _title, message, **_kwargs: dialog_errors.append(str(message)),
    )
    tk_root.deiconify()
    app = DesktopApp(tk_root)

    _button(tk_root, "Open project").invoke()
    assert app._project_dialog is not None and app._project_list is not None
    project_index = app._project_items.index(project_path)
    app._project_list.selection_set(project_index)
    _button(app._project_dialog, "Open selected").invoke()
    _wait_for_graph(app, tk_root)

    assert callback_errors == []
    assert dialog_errors == []
    assert app.current_project_path == project_path
    assert app.nodes
    assert app.current_table is not None
    app.close()
