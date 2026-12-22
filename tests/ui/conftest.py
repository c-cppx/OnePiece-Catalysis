from __future__ import annotations

import tkinter as tk
from collections.abc import Iterator

import pytest


@pytest.fixture
def tk_root() -> Iterator[tk.Tk]:
    """Create a real withdrawn Tk root or skip when no display server exists."""

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tkinter display is unavailable: {exc}")
    root.withdraw()
    yield root
    try:
        if root.winfo_exists():
            root.destroy()
    except tk.TclError:
        pass
