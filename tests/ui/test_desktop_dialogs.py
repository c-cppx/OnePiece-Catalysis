from __future__ import annotations

import tkinter as tk
from types import SimpleNamespace

import onepiece_studio.desktop_app as desktop_module
import pytest
from onepiece_studio.desktop_app import DesktopApp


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
    assert len(matches) == 1
    return matches[0]


@pytest.mark.ui
def test_dataset_dialog_starts_in_current_folder_and_cancel_is_safe(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    options: dict[str, object] = {}

    def cancel_dialog(**kwargs: object) -> str:
        options.update(kwargs)
        return ""

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("tkinter.filedialog.askopenfilename", cancel_dialog)

    parent = object()
    DesktopApp.choose_dataset(SimpleNamespace(root=parent))

    assert options["initialdir"] == str(tmp_path)
    assert options["title"] == "Open OnePiece dataset"
    assert options["parent"] is parent


@pytest.mark.ui
def test_calculation_folder_dialog_starts_in_current_folder_and_cancel_is_safe(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    options: dict[str, object] = {}

    def cancel_dialog(**kwargs: object) -> str:
        options.update(kwargs)
        return ""

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("tkinter.filedialog.askdirectory", cancel_dialog)

    parent = object()
    DesktopApp.choose_calculation_folder(SimpleNamespace(root=parent))

    assert options == {
        "title": "Choose calculation root",
        "parent": parent,
        "initialdir": str(tmp_path),
    }


@pytest.mark.ui
def test_save_project_dialog_starts_in_current_folder_and_cancel_is_safe(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    options: dict[str, object] = {}

    def cancel_dialog(**kwargs: object) -> str:
        options.update(kwargs)
        return ""

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("tkinter.filedialog.asksaveasfilename", cancel_dialog)
    parent = object()
    app = SimpleNamespace(current_project_path=None, root=parent)

    DesktopApp.save_project(app)

    assert options["initialdir"] == str(tmp_path)
    assert options["defaultextension"] == ".onepiece.json"
    assert options["parent"] is parent


@pytest.mark.ui
def test_open_project_cancel_does_not_attempt_to_load(
    tmp_path, tk_root: tk.Tk, monkeypatch: pytest.MonkeyPatch
) -> None:
    load_attempted = False

    def fail_if_called(*_args: object, **_kwargs: object) -> None:
        nonlocal load_attempted
        load_attempted = True
        raise AssertionError("cancelled dialog must not load a project")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(desktop_module, "load_desktop_project", fail_if_called)
    app = DesktopApp(tk_root)

    _button(tk_root, "Open project").invoke()
    assert app._project_dialog is not None
    _button(app._project_dialog, "Cancel project open").invoke()

    assert load_attempted is False
    assert app._project_dialog is None
    app.close()


@pytest.mark.ui
def test_invalid_project_reports_error_without_replacing_current_project(
    tmp_path, tk_root: tk.Tk, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_path = tmp_path / "broken.onepiece.json"
    project_path.write_text("not valid JSON", encoding="utf-8")
    errors: list[tuple[str, str, object]] = []
    current_project = tmp_path / "existing.onepiece.json"
    monkeypatch.chdir(tmp_path)
    app = DesktopApp(tk_root)
    app.current_project_path = current_project
    monkeypatch.setattr(
        "tkinter.messagebox.showerror",
        lambda title, message, *, parent: errors.append((title, str(message), parent)),
    )

    _button(tk_root, "Open project").invoke()
    assert app._project_dialog is not None and app._project_list is not None
    project_index = app._project_items.index(project_path.resolve())
    app._project_list.selection_set(project_index)
    _button(app._project_dialog, "Open selected").invoke()

    assert errors
    assert errors[0][0] == "Could not open project"
    assert app.current_project_path == current_project
    app.close()


@pytest.mark.ui
def test_project_browser_refresh_and_up_buttons_navigate_visible_folders(
    tmp_path, tk_root: tk.Tk, monkeypatch: pytest.MonkeyPatch
) -> None:
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    app = DesktopApp(tk_root)

    _button(tk_root, "Open project").invoke()
    assert app._project_dialog is not None
    assert app._project_path_var.get() == str(child)

    app._project_path_var.set(str(tmp_path))
    _button(app._project_dialog, "Refresh").invoke()
    assert app._project_path_var.get() == str(tmp_path)
    assert child.resolve() in app._project_items

    app._project_path_var.set(str(child))
    _button(app._project_dialog, "Refresh").invoke()
    _button(app._project_dialog, "Up").invoke()
    assert app._project_path_var.get() == str(tmp_path)
    _button(app._project_dialog, "Cancel project open").invoke()
    app.close()


@pytest.mark.parametrize(
    ("method_name", "dialog_name", "app_attributes"),
    (
        ("choose_dataset", "askopenfilename", {}),
        ("save_project", "asksaveasfilename", {"current_project_path": None}),
    ),
)
def test_native_file_dialog_filters_use_one_simple_pattern_per_entry(
    method_name: str,
    dialog_name: str,
    app_attributes: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent the macOS Tk setAllowedFileTypes abort seen in crash reports."""
    options: dict[str, object] = {}

    def cancel_dialog(**kwargs: object) -> str:
        options.update(kwargs)
        return ""

    monkeypatch.setattr(f"tkinter.filedialog.{dialog_name}", cancel_dialog)
    app = SimpleNamespace(root=object(), **app_attributes)

    getattr(DesktopApp, method_name)(app)

    filetypes = options["filetypes"]
    assert isinstance(filetypes, list)
    for _label, pattern in filetypes:
        assert isinstance(pattern, str)
        assert " " not in pattern
        assert pattern == "*" or pattern.startswith("*.")
        assert pattern.count(".") <= 1
