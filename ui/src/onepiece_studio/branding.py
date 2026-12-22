"""Shared visual identity assets for all OnePiece Studio front ends."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

STUDIO_APPLICATION_NAME = "OnePiece"


def centered_window_geometry(
    screen_width: int,
    screen_height: int,
    *,
    width: int = 520,
    height: int = 280,
) -> str:
    """Return a centered geometry that remains smaller than the display."""
    available_width = max(1, int(screen_width) - 80)
    available_height = max(1, int(screen_height) - 80)
    safe_width = min(max(320, int(width)), available_width)
    safe_height = min(max(180, int(height)), available_height)
    x = max(0, (int(screen_width) - safe_width) // 2)
    y = max(0, (int(screen_height) - safe_height) // 2)
    return f"{safe_width}x{safe_height}+{x}+{y}"


def studio_icon_path() -> Path:
    """Return the packaged OnePiece Studio icon."""
    return Path(__file__).with_name("assets") / "onepiece_icon.png"


def apply_tk_application_identity(
    root: Any, *, name: str = STUDIO_APPLICATION_NAME
) -> None:
    """Use the OnePiece name for the window, Tk app, and macOS process.

    A Python-launched Tk application otherwise inherits names such as
    ``Python`` or ``Python 3.12`` in the macOS menu bar and Dock even when its
    title bar has already been customized.
    """
    root.title(name)
    try:
        root.tk.call("tk", "appname", name)
    except Exception:
        pass

    if sys.platform == "darwin":
        try:
            from Foundation import NSProcessInfo

            NSProcessInfo.processInfo().setProcessName_(name)
        except Exception:
            # PyObjC is optional and Tk must remain usable without it.
            pass


def apply_tk_window_icon(root: Any) -> bool:
    """Apply and retain the Studio icon on a Tk root window.

    Tk silently losing the ``PhotoImage`` after garbage collection is a common
    cause of the generic blank-page icon returning, so the image is retained on
    the root for the complete application lifetime.
    """
    applied = False
    try:
        import tkinter as tk

        icon = tk.PhotoImage(master=root, file=str(studio_icon_path()))
        root.iconphoto(True, icon)
        root._onepiece_studio_icon = icon
        applied = True
    except Exception:
        # Branding must never prevent the scientific workbench from opening on
        # a Tk build or window manager that does not support custom icons.
        pass

    if sys.platform == "darwin":
        try:
            from AppKit import NSApplication, NSImage

            dock_icon = NSImage.alloc().initWithContentsOfFile_(str(studio_icon_path()))
            if dock_icon is not None:
                NSApplication.sharedApplication().setApplicationIconImage_(dock_icon)
                root._onepiece_studio_dock_icon = dock_icon
                applied = True
        except Exception:
            # PyObjC is optional; Tk's window icon still works where supported.
            pass
    return applied


def activate_tk_window(root: Any, *, topmost_ms: int = 350) -> None:
    """Bring a newly launched Tk application to the foreground once.

    ``-topmost`` is released after a short interval so Studio starts in front
    without becoming a permanently always-on-top window.
    """

    def release_topmost() -> None:
        try:
            root.attributes("-topmost", False)
        except Exception:
            pass

    def activate() -> None:
        try:
            root.deiconify()
            root.lift()
            root.attributes("-topmost", True)
            root.focus_force()
            root.after(max(1, int(topmost_ms)), release_topmost)
        except Exception:
            # Window-manager focus policies differ; failure to request focus
            # must not prevent the workbench from opening.
            release_topmost()
        if sys.platform == "darwin":
            try:
                from AppKit import NSApplication

                NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
            except Exception:
                pass

    root.after_idle(activate)


class TkStartupSplash:
    """Small foreground startup window shown while a Tk application is built."""

    def __init__(
        self,
        root: Any,
        *,
        title: str = STUDIO_APPLICATION_NAME,
        message: str = "Loading workspace…",
    ) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.root = root
        apply_tk_application_identity(root, name=title)
        apply_tk_window_icon(root)
        root.withdraw()

        self.window = tk.Toplevel(root)
        self.window.overrideredirect(True)
        self.window.configure(background="#172033")
        self.window.geometry(
            centered_window_geometry(
                self.window.winfo_screenwidth(),
                self.window.winfo_screenheight(),
            )
        )
        self.window.attributes("-topmost", True)

        panel = tk.Frame(self.window, background="#172033", padx=38, pady=30)
        panel.pack(fill="both", expand=True)
        tk.Label(
            panel,
            text=title,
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
            text=message,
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
        if sys.platform == "darwin":
            try:
                from AppKit import NSApplication

                NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
            except Exception:
                pass

    def set_message(self, message: str) -> None:
        """Update and immediately paint the current startup activity."""
        self.message_label.configure(text=message)
        self.window.update_idletasks()

    def close(self) -> None:
        """Remove the splash and reveal the application root."""
        try:
            self.progress.stop()
        except Exception:
            pass
        try:
            self.window.destroy()
        except Exception:
            pass
        self.root.deiconify()


def load_studio_icon_image() -> Any:
    """Return a Pillow image suitable for Streamlit's page icon."""
    from PIL import Image

    with Image.open(studio_icon_path()) as icon:
        return icon.copy()
