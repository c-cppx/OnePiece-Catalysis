"""Lifecycle boundary for the Studio V3 Tk application."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path

from onepiece_studio.branding import TkStartupSplash, activate_tk_window
from onepiece_studio.workbench_v3.app import DataFrameWorkbenchV3


def run_dataframe_workbench_v3(
    path: str | Path | None = None,
    *,
    root: tk.Tk | None = None,
    splash: object | None = None,
) -> int:
    root = root or tk.Tk()
    if splash is None:
        splash = TkStartupSplash(root, message="Loading OnePiece Studio 3…")
    try:
        DataFrameWorkbenchV3(root, path=path)
    except Exception:
        root.destroy()
        raise
    try:
        splash.close()  # type: ignore[attr-defined]
    except (AttributeError, tk.TclError):
        try:
            splash.destroy()  # type: ignore[attr-defined]
        except (AttributeError, tk.TclError):
            root.deiconify()
    activate_tk_window(root)
    root.mainloop()
    return 0
