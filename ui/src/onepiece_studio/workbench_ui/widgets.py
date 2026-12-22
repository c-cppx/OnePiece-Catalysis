"""Small reusable Tk widgets."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk


class HoverHelp:
    """Show the same explanation on hover and keyboard focus."""

    def __init__(self, widget: tk.Misc, text: str, explanation: tk.StringVar) -> None:
        self.widget = widget
        self.text = text
        self.explanation = explanation
        self.popup: tk.Toplevel | None = None
        widget.bind("<Enter>", self._show, add=True)
        widget.bind("<Leave>", self._hide, add=True)
        widget.bind("<FocusIn>", self._show, add=True)
        widget.bind("<FocusOut>", self._hide, add=True)

    def _show(self, _event: object | None = None) -> None:
        self.explanation.set(self.text)
        if self.popup is not None or not self.widget.winfo_exists():
            return
        popup = tk.Toplevel(self.widget)
        popup.wm_overrideredirect(True)
        popup.wm_geometry(
            f"+{self.widget.winfo_rootx() + 18}"
            f"+{self.widget.winfo_rooty() + self.widget.winfo_height() + 4}"
        )
        ttk.Label(
            popup,
            text=self.text,
            padding=(8, 6),
            relief="solid",
            wraplength=430,
            justify="left",
        ).pack()
        self.popup = popup

    def _hide(self, _event: object | None = None) -> None:
        if self.popup is not None:
            self.popup.destroy()
            self.popup = None
