from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path

import pandas as pd
import pytest
from onepiece_studio.desktop_app import DesktopApp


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


def _editor_button(editor: tk.Misc, label: str) -> object:
    pending = list(editor.winfo_children())
    while pending:
        widget = pending.pop()
        if widget.winfo_class() == "TButton" and str(widget.cget("text")) == label:
            return widget
        pending.extend(widget.winfo_children())
    raise AssertionError(f"Editor button {label!r} was not found")


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.timeout(30)
def test_python_editor_executes_function_style_transform(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tkinter.messagebox.askyesno", lambda *_args, **_kwargs: True)
    monkeypatch.setattr("tkinter.messagebox.showerror", lambda *_args, **_kwargs: None)
    app = DesktopApp(tk_root)
    _open_frame(
        app,
        tk_root,
        tmp_path / "function-input.csv",
        pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0]}),
    )
    app.add_transform("table.python_transform", open_editor=True)
    app._set_python_editor_code(
        '''def transform(df):
    result = df.copy()
    result["C"] = result["A"] + result["B"]
    return result
'''
    )
    _editor_button(app._python_editor, "Preview 100 rows").invoke()
    assert "Added columns: ['C']" in app._python_preview_text.get("1.0", "end")
    _editor_button(app._python_editor, "Apply and run").invoke()
    _wait_for_graph(app, tk_root)

    assert app.current_table is not None
    assert app.current_table["C"].tolist() == [4.0, 6.0]
    app.close()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.timeout(30)
def test_column_operation_editor_creates_named_column_from_existing_columns(
    tmp_path: Path,
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tkinter.messagebox.askyesno", lambda *_args, **_kwargs: True)
    app = DesktopApp(tk_root)
    _open_frame(
        app,
        tk_root,
        tmp_path / "column-input.csv",
        pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0]}),
    )

    assert hasattr(app, "open_column_operation_editor"), (
        "DesktopApp must provide a dedicated column-operation editor"
    )
    app.open_column_operation_editor()
    assert app._column_output_var is not None
    assert app._column_expression_var is not None
    app._column_output_var.set("C")
    app._column_expression_var.set("A + B")
    _editor_button(app._column_editor, "Preview 100 rows").invoke()
    assert "C" in app._column_preview_text.get("1.0", "end")
    _editor_button(app._column_editor, "Apply and run").invoke()
    _wait_for_graph(app, tk_root)

    assert app.current_table is not None
    assert app.current_table["C"].tolist() == [4.0, 6.0]
    app.close()
