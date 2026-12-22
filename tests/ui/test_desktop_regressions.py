from __future__ import annotations

import queue
import tkinter as tk
from pathlib import Path
from types import SimpleNamespace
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
    assert len(matches) == 1, f"expected one {label!r} button, found {len(matches)}"
    return matches[0]


class _FakeWindow:
    def __init__(self) -> None:
        self.destroyed = False

    def winfo_exists(self) -> bool:
        return not self.destroyed

    def destroy(self) -> None:
        self.destroyed = True


def test_stale_worker_event_is_ignored_after_workspace_generation_changes() -> None:
    scheduled: list[tuple[int, object]] = []
    app = DesktopApp.__new__(DesktopApp)
    app._worker_events = queue.Queue()
    app._worker_events.put((4, "result", SimpleNamespace(node_results={"old": object()})))
    app._execution_generation = 5
    app.node_results = {"new": object()}
    app.root = SimpleNamespace(after=lambda delay, callback: scheduled.append((delay, callback)))

    app._poll_worker()

    assert set(app.node_results) == {"new"}
    assert scheduled and scheduled[0][0] == 100


def test_workspace_editor_cleanup_destroys_old_windows_and_clears_references() -> None:
    python_editor = _FakeWindow()
    column_editor = _FakeWindow()
    app = DesktopApp.__new__(DesktopApp)
    app._python_editor = python_editor
    app._python_code_text = object()
    app._python_preview_text = object()
    app._column_editor = column_editor
    app._column_output_var = object()
    app._column_expression_var = object()
    app._column_preview_text = object()

    app._close_workspace_editors()

    assert python_editor.destroyed and column_editor.destroyed
    assert app._python_editor is None
    assert app._python_code_text is None
    assert app._python_preview_text is None
    assert app._column_editor is None
    assert app._column_output_var is None
    assert app._column_expression_var is None
    assert app._column_preview_text is None


@pytest.mark.ui
def test_open_project_keyboard_shortcut_is_really_bound(tk_root: tk.Tk) -> None:
    app = DesktopApp(tk_root)
    assert tk_root.bind_all("<Control-Shift-O>")
    app.close()


@pytest.mark.ui
@pytest.mark.timeout(30)
def test_replacing_dataset_uses_stable_source_id_and_rejects_unsaved_discard(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    pd.DataFrame({"value": [1]}).to_csv(first, index=False)
    pd.DataFrame({"value": [2]}).to_csv(second, index=False)
    app = DesktopApp(tk_root)

    app.open_dataset(first)
    assert list(app.nodes) == ["source"]
    app.add_transform("table.formula")
    assert app._workspace_dirty is True
    monkeypatch.setattr("tkinter.messagebox.askyesno", lambda *_args, **_kwargs: False)

    app.open_dataset(second)

    assert app.sources["source"].path == str(first.resolve())
    assert len(app.nodes) == 2
    app.close()


@pytest.mark.ui
@pytest.mark.timeout(30)
def test_accepting_unsaved_discard_replaces_workspace_and_closes_editor(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    pd.DataFrame({"value": [1]}).to_csv(first, index=False)
    pd.DataFrame({"value": [2]}).to_csv(second, index=False)
    app = DesktopApp(tk_root)
    app.open_dataset(first)
    app.add_transform("table.python_transform", open_editor=True)
    old_editor = app._python_editor
    assert old_editor is not None and old_editor.winfo_exists()
    monkeypatch.setattr("tkinter.messagebox.askyesno", lambda *_args, **_kwargs: True)

    app.open_dataset(second)

    assert not old_editor.winfo_exists()
    assert app._python_editor is None
    assert list(app.nodes) == ["source"]
    assert app.sources["source"].path == str(second.resolve())
    assert app._workspace_dirty is False
    app.close()


@pytest.mark.ui
def test_no_selection_buttons_provide_visible_feedback(
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "tkinter.messagebox.showinfo",
        lambda title, message, **_kwargs: messages.append((title, message)),
    )
    app = DesktopApp(tk_root)

    _button(tk_root, "Add selected node").invoke()
    _button(tk_root, "Show result").invoke()
    _button(tk_root, "Next").invoke()

    assert messages and messages[0][0] == "Select a node type"
    assert app.status_var.get() == "No table is available for paging"
    app.close()


@pytest.mark.ui
def test_primary_and_action_controls_use_separate_toolbar_rows(tk_root: tk.Tk) -> None:
    tk_root.deiconify()
    app = DesktopApp(tk_root)
    tk_root.update_idletasks()

    open_data = _button(tk_root, "Open data")
    add_filter = _button(tk_root, "+ Filter")
    assert open_data.master is not add_filter.master
    assert open_data.winfo_rooty() < add_filter.winfo_rooty()
    app.close()


@pytest.mark.ui
@pytest.mark.timeout(30)
def test_python_editor_all_buttons_and_dynamic_inspector_button_are_reachable(
    tmp_path: Path,
    tk_root: tk.Tk,
) -> None:
    source = tmp_path / "data.csv"
    pd.DataFrame({"Name": ["Cu-211-CO"], "E": [-1.0]}).to_csv(source, index=False)
    app = DesktopApp(tk_root)
    app.open_dataset(source)
    app.add_transform("table.python_transform", open_editor=True)
    editor = app._python_editor
    assert editor is not None
    labels = {
        str(widget.cget("text"))
        for widget in _walk(editor)
        if widget.winfo_class() == "TButton"
    }
    assert labels == {
        "Load surface-reference example",
        "Load adsorption-energy example",
        "Preview 100 rows",
        "Apply and run",
        "Cancel",
    }

    _button(editor, "Load adsorption-energy example").invoke()
    assert "adsorption_energy" in app._python_code_text.get("1.0", "end")
    _button(editor, "Load surface-reference example").invoke()
    assert "surface_ref" in app._python_code_text.get("1.0", "end")
    assert _button(tk_root, "Edit Python code…")
    app.close()
