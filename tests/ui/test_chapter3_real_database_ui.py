"""Display-backed acceptance test using the materialized Chapter 3 database.

Unlike the small editor contract tests, this test sends every evaluation row
through the same HDF-only backend operation used by the thesis materializer and
compares the UI node outputs with its persisted asset group.
"""

from __future__ import annotations

import hashlib
import json
import time
import tkinter as tk
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from onepiece_studio.desktop_app import DesktopApp

APPLICATION_ROOT = Path("/Users/dk2994/Desktop/git/OnePieceApplications")
EVALUATION_HDF = (
    APPLICATION_ROOT
    / "local/phd_thesis_figures/data/crawl_results/chapter3_evaluation.hdf"
)
EXPECTED_ROOT = (
    APPLICATION_ROOT
    / "local/phd_thesis_figures/data/derived_workflows/oxide_buffered_workflows"
)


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
    assert len(matches) == 1
    return matches[0]


def _wait(app: DesktopApp, root: tk.Misc, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        root.update()
        future = app._active_future
        if future is not None and future.done() and (
            app.status_var.get().startswith("Graph finished")
            or app.status_var.get() == "Graph failed"
        ):
            return
        time.sleep(0.02)
    raise AssertionError(f"Graph execution timed out: {app.status_var.get()}")


def _row_key_sha256(frame: pd.DataFrame) -> str:
    keys = sorted(
        frame["Name"].fillna("").astype(str)
        + "\t"
        + frame["Path"].fillna("").astype(str)
    )
    return hashlib.sha256("\n".join(keys).encode()).hexdigest()


@pytest.mark.ui
@pytest.mark.integration
@pytest.mark.scientific
@pytest.mark.timeout(120)
def test_full_chapter3_dataframe_is_filtered_by_phase_input_button(
    tk_root: tk.Tk,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not EVALUATION_HDF.exists() or not EXPECTED_ROOT.exists():
        pytest.skip("local Chapter 3 evaluation database and generated assets are required")
    monkeypatch.setattr("tkinter.messagebox.askyesno", lambda *_args, **_kwargs: True)

    manifest = json.loads((EXPECTED_ROOT / "workflow_manifest.json").read_text())
    expected_input_rows = manifest["systems"]["CuGa"]["rows"]["input"]
    assert expected_input_rows == 4979

    app = DesktopApp(tk_root)
    app.open_dataset(EVALUATION_HDF, key="df")
    _wait(app, tk_root)
    assert len(app.source_frames["source"]) == expected_input_rows

    # Exercise the real visible control. The operation consumes the complete
    # source node; the table widget may paginate but the recipe must not.
    _button(tk_root, "+ Phase inputs").invoke()
    assert app.status_var.get() == "Graph changed — run to update results"
    _button(tk_root, "Run graph").invoke()
    _wait(app, tk_root)
    assert app.status_var.get().startswith("Graph finished")

    node_id = app.selected_node_id
    assert node_id is not None
    result = app.node_results[node_id]
    # Exact identity hashes make this a regression test for the complete row
    # selection, rather than only checking aggregate counts or one example row.
    expected_outputs = {
        "bulk": (35, "27177ed78c55f5f3583d01f18972e41263a1f3daeaab76aad2bcc45d8151c3d7"),
        "surfaces": (181, "e0b7f048d77f41e6952c39b1adfe1dda53d2d92e66c77faaf58045b0a67b00df"),
        "adsorption": (627, "6483cbae9e8110e61dd506db1eb2f6c30257a36cab3369a27756a6aeb68810de"),
        "references": (5, "4d5746b3687ebbcbfc0ea58342129db2b8cced26a744bd58362480dd2bdb54f9"),
        "audit": (1723, "87ad56f47a8135d090c454cecd48655444fdfdb57f298706bb059c5c824c67e9"),
    }
    for port, (row_count, row_hash) in expected_outputs.items():
        actual = result.outputs[port]
        assert len(actual) == row_count, port
        assert _row_key_sha256(actual) == row_hash, port

    chemical_potentials = result.outputs["chemical_potentials"]
    assert len(chemical_potentials) == 301
    assert chemical_potentials["allowed"].all()

    assert result.operation_metadata["rows"]["input"] == expected_input_rows
    assert result.operation_metadata["evaluation_mode"] == "HDF-only"
    assert result.operation_metadata["path_column_policy"] == "provenance-only"
    assert result.operation_metadata["included_211_plain_rows"] == 0
    assert result.operation_metadata["included_211_hk_rows"] == 16
    app.close()
