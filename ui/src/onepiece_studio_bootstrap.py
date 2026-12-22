"""Minimal console bootstrap that paints the splash before scientific imports."""

from __future__ import annotations

import sys
from typing import Any


def _launches_tk(argv: list[str]) -> bool:
    if not argv:
        return True
    return argv[0] in {"desktop", "workbench", "v2"}


class _EarlySplash:
    def __init__(self) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.root = tk.Tk()
        self.root.withdraw()
        self.root.title("OnePiece")
        try:
            self.root.tk.call("tk", "appname", "OnePiece")
        except Exception:
            pass

        self.window = tk.Toplevel(self.root)
        self.window.overrideredirect(True)
        self.window.configure(background="#172033")
        screen_width = self.window.winfo_screenwidth()
        screen_height = self.window.winfo_screenheight()
        width = min(520, max(1, screen_width - 80))
        height = min(280, max(1, screen_height - 80))
        x = max(0, (screen_width - width) // 2)
        y = max(0, (screen_height - height) // 2)
        self.window.geometry(f"{width}x{height}+{x}+{y}")
        self.window.attributes("-topmost", True)

        panel = tk.Frame(self.window, background="#172033", padx=38, pady=30)
        panel.pack(fill="both", expand=True)
        tk.Label(
            panel,
            text="OnePiece",
            background="#172033",
            foreground="#f5f7fb",
            font=("TkDefaultFont", 24, "bold"),
        ).pack(pady=(24, 8))
        tk.Label(
            panel,
            text="Scientific data and workflow studio",
            background="#172033",
            foreground="#aebbd0",
            font=("TkDefaultFont", 11),
        ).pack()
        self.message_label = tk.Label(
            panel,
            text="Loading DataFrame workbench…",
            background="#172033",
            foreground="#dce4f2",
            font=("TkDefaultFont", 10),
        )
        self.message_label.pack(pady=(34, 10))
        self.progress = ttk.Progressbar(panel, mode="indeterminate", length=320)
        self.progress.pack()
        self.progress.start(12)

        self.window.update_idletasks()
        self.window.deiconify()
        self.window.lift()
        self.window.focus_force()
        self.window.update()

    def set_message(self, message: str) -> None:
        self.message_label.configure(text=message)
        self.window.update_idletasks()

    def close(self) -> None:
        try:
            self.progress.stop()
        except Exception:
            pass
        try:
            self.window.destroy()
        except Exception:
            pass
        self.root.deiconify()

    def abort(self) -> None:
        try:
            self.root.destroy()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    splash: _EarlySplash | None = None
    if _launches_tk(arguments):
        splash = _EarlySplash()
    try:
        from onepiece_studio.cli import main as cli_main

        kwargs: dict[str, Any] = {}
        if splash is not None:
            kwargs = {"startup_root": splash.root, "startup_splash": splash}
        return cli_main(arguments, **kwargs)
    except BaseException:
        if splash is not None:
            splash.abort()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
