"""Launch the real desktop UI with a caption bar for tutorial recording."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path

from onepiece_studio.desktop_app import DesktopApp

CAPTIONS = (
    "1. The source DataFrame is shown as a node. Click any node to edit its variables.",
    "2. Add an adsorption-energy recipe. It creates a reservoir and calculation node.",
    "3. Click the reservoir node and declare the chemical-potential values.",
    "4. Click the recipe node and map each required input to a DataFrame column.",
    "5. Run the graph. The complete four-row result appears in the table below.",
    "6. Add an alloy recipe. It is placed in a separate lane so every node remains selectable.",
    "7. Save the complete workspace. OnePiece writes JSON metadata and a safe HDF snapshot.",
    "Tutorial complete: reopening the project restores nodes, parameters, tables, and layout.",
)


def main() -> None:
    root = tk.Tk()
    root.geometry("1440x900+20+70")
    source = (
        Path(__file__).resolve().parents[1]
        / "artifacts"
        / "tutorials"
        / "recipe_tutorial_input.csv"
    )
    app = DesktopApp(root, initial_path=source)

    caption = tk.Toplevel(root)
    caption.title("OnePiece Studio tutorial")
    caption.geometry("1400x62+40+0")
    caption.attributes("-topmost", True)
    caption.configure(background="#172554")
    text = tk.StringVar(value=CAPTIONS[0])
    tk.Label(
        caption,
        textvariable=text,
        background="#172554",
        foreground="white",
        font=("Helvetica", 17, "bold"),
        padx=16,
        pady=14,
    ).pack(fill="both", expand=True)
    state = {"index": 0}

    def advance(_event: object | None = None) -> None:
        state["index"] = min(state["index"] + 1, len(CAPTIONS) - 1)
        text.set(CAPTIONS[state["index"]])

    root.bind_all("<F2>", advance)
    caption.bind("<F2>", advance)
    root.lift()
    caption.lift()
    root.mainloop()
    try:
        if root.winfo_exists():
            app.close()
    except tk.TclError:
        pass


if __name__ == "__main__":
    main()
