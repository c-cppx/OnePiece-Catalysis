from __future__ import annotations

import pytest
from onepiece_studio.dataframe_workbench_v2 import DataFrameWorkbenchV2
from onepiece_studio.workbench_ui import (
    TableViewState,
    format_composition_phase_label,
    operation_default_parameters,
)
from onepiece_studio.workbench_v3 import DataFrameWorkbenchV3, ViewRenderingController

from onepiece.alloy_models import fit_alloy_composition_model
from onepiece.workbench_v2 import DataFrameGraph, DataFrameNode, ViewSpec
from onepiece.workbench_v2.rendering import ViewRenderService


def test_alloy_composition_model_fits_metal_referenced_groups() -> None:
    import pandas as pd

    frame = pd.DataFrame(
        {
            "alloy_system": ["CuZn"] * 3,
            "alloy_facet": ["111"] * 3,
            "alloy_fraction": [0.25, 0.5, 0.75],
            "surface_alloying_energy_eV_per_modifier": [-0.5, -0.4, -0.3],
            "alloy_composition_model_eligible": [True, True, True],
        }
    )

    result = fit_alloy_composition_model(frame)

    assert result["composition_model_b0_eV_per_modifier"].iloc[0] == pytest.approx(-0.6)
    assert result["composition_model_b1_eV_per_modifier_fraction"].iloc[0] == pytest.approx(0.4)
    assert result["composition_model_r2"].iloc[0] == pytest.approx(1.0)
    assert result["composition_model_residual_eV_per_modifier"].abs().max() < 1e-12
    assert result.attrs["onepiece_operation"]["reference_scheme"] == (
        "pure host and modifier bulk metals"
    )


def test_v3_is_the_behavior_compatible_modular_frontend() -> None:
    assert issubclass(DataFrameWorkbenchV3, DataFrameWorkbenchV2)
    assert DataFrameWorkbenchV3.frontend_version == 3


def test_v3_prepares_phase_graph_before_project_cache_validation() -> None:
    app = DataFrameWorkbenchV3.__new__(DataFrameWorkbenchV3)
    graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)},
        views={
            "phase": ViewSpec(
                "phase",
                ("source",),
                "phase_temperature",
                {"config": {"expression": "phase_expression"}},
            )
        },
    )

    prepared = app._prepare_opened_graph(graph)

    assert len(prepared.edges) > len(graph.edges)
    assert prepared.views["phase"].source_nodes != graph.views["phase"].source_nodes


def test_shared_renderer_applies_matplotlib_legend_contract() -> None:
    from matplotlib.figure import Figure

    figure = Figure()
    axis = figure.add_subplot(111)
    axis.plot([0, 1], [0, 1], label="series")
    axis.legend()
    renderer = ViewRenderService.__new__(ViewRenderService)

    renderer._apply_matplotlib_legend(
        figure,
        {
            "legend_show": True,
            "legend_title": "Materials",
            "legend_ncol": 2,
            "legend_location": "upper left",
            "legend_frameon": False,
            "legend_fancybox": False,
            "legend_shadow": False,
            "legend_framealpha": 0.7,
            "legend_markerscale": 1.5,
            "legend_labelspacing": 0.6,
            "legend_columnspacing": 1.2,
            "legend_handlelength": 1.8,
            "legend_handletextpad": 0.4,
            "legend_borderpad": 0.3,
            "legend_borderaxespad": 0.2,
        },
    )

    legend = axis.get_legend()
    assert legend is not None
    assert legend.get_title().get_text() == "Materials"
    assert legend.get_frame_on() is False


def test_shared_ui_models_do_not_enter_workflow_declarations() -> None:
    state = TableViewState(sort_column="Energy", filter_text="Ni")
    assert state.sort_column == "Energy"
    assert format_composition_phase_label("25 % Ga", "Ga") == "25.0 % Ga"


def test_operation_defaults_are_owned_outside_the_tk_application() -> None:
    parameters = operation_default_parameters("structures.layer_count")
    assert parameters["structure_column"] == "struc"
    assert parameters["use_label_fast_path"] is True


def test_cli_default_and_explicit_v3_route_to_v3(monkeypatch) -> None:
    import onepiece_studio.workbench_v3 as workbench_v3
    from onepiece_studio import cli

    opened: list[object] = []

    def fake_run(path=None, **_kwargs) -> int:
        opened.append(path)
        return 0

    monkeypatch.setattr(workbench_v3, "run_dataframe_workbench_v3", fake_run)

    assert cli.main([]) == 0
    assert cli.main(["v3", "workspace.onepiece-v2.json"]) == 0
    assert opened == [None, "workspace.onepiece-v2.json"]


def test_v3_rendering_controller_delegates_to_backend_service() -> None:
    calls: list[tuple[DataFrameGraph, str]] = []

    class Renderer:
        def render(self, graph: DataFrameGraph, view_id: str) -> object:
            calls.append((graph, view_id))
            return object()

    graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)},
        views={"plot": ViewSpec("plot", ("source",), "xy")},
    )
    controller = ViewRenderingController(Renderer())  # type: ignore[arg-type]
    figure = controller.render(graph, "plot")

    assert figure is not None
    assert calls == [(graph, "plot")]


def test_v3_rejects_tk_owned_scientific_renderers() -> None:
    app = DataFrameWorkbenchV3.__new__(DataFrameWorkbenchV3)

    for method_name in (
        "_reaction_profile_figure",
        "_adsorbate_comparison_figure",
        "_phase_temperature_figure",
        "_phase_fixed_temperature_figure",
    ):
        method = getattr(app, method_name)
        try:
            method(None, {})
        except RuntimeError as exc:
            assert "ViewRenderService.render()" in str(exc)
        else:
            raise AssertionError(f"{method_name} did not reject legacy rendering")
