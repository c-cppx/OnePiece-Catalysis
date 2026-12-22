"""OnePiece Studio V3 frontend with lazy Tk imports.

Backend-only workspace generation imports ``phase_migration`` on systems that
do not provide Tk.  Keep the public frontend names lazy so that path remains
headless.
"""

from __future__ import annotations

from typing import Any

__all__ = ["DataFrameWorkbenchV3", "ViewRenderingController", "run_dataframe_workbench_v3"]


def __getattr__(name: str) -> Any:
    if name == "DataFrameWorkbenchV3":
        from .app import DataFrameWorkbenchV3

        return DataFrameWorkbenchV3
    if name == "run_dataframe_workbench_v3":
        from .launcher import run_dataframe_workbench_v3

        return run_dataframe_workbench_v3
    if name == "ViewRenderingController":
        from .rendering import ViewRenderingController

        return ViewRenderingController
    raise AttributeError(name)
