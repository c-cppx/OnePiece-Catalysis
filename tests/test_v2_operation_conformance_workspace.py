import json
from pathlib import Path

import pandas as pd
from onepiece_studio.desktop_project import LazySnapshotFrames

from onepiece.workbench_v2 import onepiece_operation_registry

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT / "workspaces/ui_v2_operation_conformance.json"
TABLES = ROOT / "workspaces/Tables/ui_v2_operation_conformance"


def test_conformance_workspace_has_default_and_fully_edited_ui_cases() -> None:
    payload = json.loads(WORKSPACE.read_text(encoding="utf-8"))
    registry = onepiece_operation_registry()
    registered = {spec.id for spec in registry.specs()}
    cases = payload["ui_parameter_cases"]

    assert len(cases) == 2 * len(registered)
    assert {case["operation_id"] for case in cases} == registered
    for operation_id in registered:
        variants = {
            case["variant"]: case
            for case in cases
            if case["operation_id"] == operation_id
        }
        assert set(variants) == {"default", "all_editable_parameters_changed"}
        default = variants["default"]
        edited = variants["all_editable_parameters_changed"]
        assert edited["editable_parameters"] == default["editable_parameters"]
        for parameter in default["editable_parameters"]:
            assert edited["parameters"][parameter] != default["parameters"][parameter]
        for parameter in default["optional_parameters"]:
            assert edited["parameters"][parameter] is not None
        spec = registry.get(operation_id)
        spec.validate(spec.minimum_inputs, default["parameters"])
        spec.validate(spec.minimum_inputs, edited["parameters"])

    assert payload["asset_summary"]["ui_parameter_case_operations"] == len(registered)
    assert payload["asset_summary"]["ui_parameter_cases"] == 2 * len(registered)


def test_executable_operation_cases_remain_directly_comparable() -> None:
    payload = json.loads(WORKSPACE.read_text(encoding="utf-8"))

    assert payload["asset_summary"]["identical_csv_results"] == len(payload["edges"])


def test_every_workspace_node_has_a_v2_csv_export() -> None:
    payload = json.loads(WORKSPACE.read_text(encoding="utf-8"))
    exported = {path.stem for path in (TABLES / "v2").glob("*.csv")}

    assert exported == {node["id"] for node in payload["nodes"]}


def test_direct_and_v2_operation_exports_are_byte_identical() -> None:
    payload = json.loads(WORKSPACE.read_text(encoding="utf-8"))
    comparison = pd.read_csv(TABLES / "comparison.csv")

    assert len(comparison) == len(payload["edges"])
    assert comparison["csv_identical"].all()
    assert (comparison["v2_sha256"] == comparison["direct_sha256"]).all()


def test_manifest_records_source_and_row_limit_exceptions() -> None:
    payload = json.loads(WORKSPACE.read_text(encoding="utf-8"))
    manifest = json.loads((TABLES / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["all_registered_operations_covered"] is False
    assert manifest["all_registered_operations_have_ui_parameter_cases"] is True
    assert manifest["all_csv_identical"] is True
    assert payload["source_workspace"].endswith("workspaces/alloys_v2.json")
    assert set(payload["asset_metadata"]["row_limit_exceptions"]) == {
        "adsorbate_workspace.product_relative_to_methanol",
        "adsorbate_workspace.reaction_states",
        "plot_reaction",
    }


def test_every_supported_plot_has_default_and_custom_renderings() -> None:
    payload = json.loads(WORKSPACE.read_text(encoding="utf-8"))
    views = payload["views"]
    plot_types = {view["view_type"] for view in views}

    assert plot_types == {
        "pie", "xy", "reaction_diagram", "reaction_profile", "adsorbate_comparison",
        "adsorption_bump", "adsorption_waterfall",
        "waterfall",
        "phase_temperature", "phase_fixed_temperature",
    }
    assert len(views) == 2 * len(plot_types)
    for view_type in plot_types:
        assert {view["id"].rsplit("__", 1)[-1] for view in views if view["view_type"] == view_type} == {"default", "custom"}


def test_every_plot_export_is_nonempty_and_plotly_keeps_exact_html() -> None:
    payload = json.loads(WORKSPACE.read_text(encoding="utf-8"))
    plot_directory = ROOT / "workspaces" / payload["asset_metadata"]["plot_directory"]

    for item in payload["asset_metadata"]["plot_manifest"]:
        assert (plot_directory / item["png"]).stat().st_size > 5_000
        assert (plot_directory / item["pdf"]).stat().st_size > 5_000
        if item["view_type"] in {"adsorption_bump", "adsorption_waterfall", "waterfall"}:
            assert (plot_directory / item["html"]).stat().st_size > 5_000


def test_waterfall_and_rainbow_views_use_small_checkable_values() -> None:
    payload = json.loads(WORKSPACE.read_text(encoding="utf-8"))
    data = LazySnapshotFrames(
        ROOT / "workspaces" / payload["data_file"], ("plot_reaction",)
    )["plot_reaction"]

    assert sorted(data["rxnE"].round(2).unique().tolist()) == [-0.15, -0.05, 0.05, 0.15]
    assert data["surface_label"].nunique() == 2
    assert data["reaction_state"].nunique() == 3
