from __future__ import annotations

import pandas as pd
import pytest
from onepiece_studio.dataframe_workbench_v2 import DataFrameWorkbenchV2

from onepiece.workbench_v2 import DataFrameGraph, DataFrameNode, ViewSpec


@pytest.mark.ui
def test_xy_view_restores_lazy_saved_source_without_switching_nodes(tk_root) -> None:
    app = DataFrameWorkbenchV2(tk_root)
    app.graph = DataFrameGraph(
        nodes={
            "root": DataFrameNode("root", "Root", is_root=True),
            "facet_111": DataFrameNode("facet_111", "Facet 111"),
        },
        views={
            "xy": ViewSpec(
                "xy",
                ("facet_111",),
                "xy",
                {
                    "config": {
                        "series": [
                            {
                                "node_id": "facet_111",
                                "x": "Ga_per_A2",
                                "y": "adsorption_free_energy_500K_eV_per_Ga",
                            }
                        ]
                    }
                },
                "Facet plot",
            )
        },
    )
    app.executor.set_root("root", pd.DataFrame({"other_x": [0.0], "other_y": [1.0]}))
    loaded: list[str] = []

    def load_frame(node_id: str) -> pd.DataFrame:
        loaded.append(node_id)
        if node_id != "facet_111":
            raise KeyError(node_id)
        return pd.DataFrame(
            {
                "Ga_per_A2": [0.05, 0.1],
                "adsorption_free_energy_500K_eV_per_Ga": [0.2, 0.4],
            }
        )

    app.executor.frame_loader = load_frame

    window = app.open_view("xy")
    tk_root.update()
    controls = app._last_view_controls
    assert controls is not None
    assert loaded == ["facet_111"]
    row = controls["xy_series_rows"][0]
    assert row["node_selection"].get() == "facet_111"
    assert "facet_111" in tuple(row["node_selector"]["values"])
    assert row["x_selection"].get() == "Ga_per_A2"
    assert row["y_selection"].get() == "adsorption_free_energy_500K_eV_per_Ga"
    window.destroy()
