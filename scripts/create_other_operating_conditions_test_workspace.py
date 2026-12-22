"""Create a test copy of alloys_v2 using configurable operating-condition views."""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

from onepiece.workbench_v2 import graph_from_v2_payload, view_materialization_keys

DEFAULT_SOURCE = Path("workspaces/alloys_v2.json")
DEFAULT_OUTPUT = Path("workspaces/alloys_v2_other_operating_conditions_test.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate_test_workspace(source: Path, output: Path) -> dict[str, object]:
    """Replace variable-T methanol views with equivalent configurable views."""

    source = source.resolve()
    output = output.resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    converted_ids: list[str] = []
    retained_fixed_ids: list[str] = []

    for view in payload.get("views", []):
        if view.get("view_type") == "phase_temperature":
            view["view_type"] = "phase_operating_conditions"
            parameters = view.setdefault("parameters", {})
            parameters["graph_type"] = "phase_operating_conditions"
            config = parameters.setdefault("config", {})
            config.update(
                {
                    "scientific_preset": "custom",
                    "source_ratio_symbol": "p_H2_over_p_H2O",
                    "ratio_numerator_label": "H2",
                    "ratio_denominator_label": "H2O",
                }
            )
            converted_ids.append(str(view["id"]))
        elif view.get("view_type") == "phase_fixed_temperature":
            retained_fixed_ids.append(str(view["id"]))

    payload["generator"] = str(Path(__file__).relative_to(Path.cwd()))
    payload["source_workspace"] = str(source)
    payload["source_workspace_sha256"] = _sha256(source)
    payload["test_workspace_manifest"] = {
        "purpose": (
            "Verify that Other operating conditions reproduces the existing "
            "variable-temperature methanol phase diagrams."
        ),
        "converted_view_type": {
            "from": "phase_temperature",
            "to": "phase_operating_conditions",
        },
        "converted_view_ids": converted_ids,
        "converted_view_count": len(converted_ids),
        "retained_fixed_temperature_view_ids": retained_fixed_ids,
        "retained_fixed_temperature_view_count": len(retained_fixed_ids),
        "fixed_temperature_reason": (
            "Other operating conditions currently declares one variable-temperature "
            "source view, not a multi-node fixed-temperature panel view."
        ),
        "data_asset": payload.get("data_file"),
        "data_sha256": payload.get("data_sha256"),
        "workflow_nodes_changed": False,
        "workflow_edges_changed": False,
    }
    graph = graph_from_v2_payload(payload)
    payload["view_materialization_keys"] = view_materialization_keys(
        graph, payload.get("materialization_keys", {})
    )
    payload["asset_summary"] = deepcopy(payload.get("asset_summary", {}))
    payload["asset_summary"]["saved_views"] = len(payload.get("views", []))
    payload["asset_summary"]["other_operating_conditions_views"] = len(converted_ids)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def verify_rendering(source: Path, generated: Path) -> dict[str, object]:
    """Render every converted view and compare its complete Plotly JSON."""

    from onepiece_studio.desktop_project import LazySnapshotFrames

    from onepiece.workbench_v2 import WorkspaceSession, onepiece_operation_registry

    source_payload = json.loads(source.read_text(encoding="utf-8"))
    generated_payload = json.loads(generated.read_text(encoding="utf-8"))
    source_graph = graph_from_v2_payload(source_payload)
    generated_graph = graph_from_v2_payload(generated_payload)
    view_ids = generated_payload["test_workspace_manifest"]["converted_view_ids"]
    node_ids = tuple(
        dict.fromkeys(
            node_id
            for view_id in view_ids
            for node_id in generated_graph.views[view_id].source_nodes
        )
    )
    frames = LazySnapshotFrames(source.parent / source_payload["data_file"], node_ids)
    source_session = WorkspaceSession(onepiece_operation_registry())
    generated_session = WorkspaceSession(onepiece_operation_registry())
    comparisons: list[dict[str, object]] = []
    try:
        for node_id in node_ids:
            frame = frames[node_id]
            source_session.restore(node_id, frame)
            generated_session.restore(node_id, frame)
        for view_id in view_ids:
            source_figure = source_session.renderer.render(source_graph, view_id)
            generated_figure = generated_session.renderer.render(generated_graph, view_id)
            source_json = source_figure.to_json()
            generated_json = generated_figure.to_json()
            comparisons.append(
                {
                    "view_id": view_id,
                    "identical": source_json == generated_json,
                    "source_figure_sha256": hashlib.sha256(
                        source_json.encode("utf-8")
                    ).hexdigest(),
                    "generated_figure_sha256": hashlib.sha256(
                        generated_json.encode("utf-8")
                    ).hexdigest(),
                }
            )
    finally:
        source_session.close()
        generated_session.close()
    return {
        "source_workspace": str(source.resolve()),
        "generated_workspace": str(generated.resolve()),
        "comparison": "complete Plotly figure JSON",
        "view_count": len(comparisons),
        "identical_view_count": sum(bool(item["identical"]) for item in comparisons),
        "all_identical": all(bool(item["identical"]) for item in comparisons),
        "views": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Render and compare all converted views after generation.",
    )
    args = parser.parse_args()
    payload = generate_test_workspace(args.source, args.output)
    manifest = payload["test_workspace_manifest"]
    print(
        f"Wrote {args.output} with "
        f"{manifest['converted_view_count']} configurable phase views; "
        f"retained {manifest['retained_fixed_temperature_view_count']} fixed-T views."
    )
    if args.verify:
        report = verify_rendering(args.source, args.output)
        report_path = args.output.with_suffix(".verification.json")
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            f"Verified {report['identical_view_count']}/{report['view_count']} "
            f"identical renderings; wrote {report_path}."
        )
        if not report["all_identical"]:
            raise SystemExit("One or more converted renderings differ")


if __name__ == "__main__":
    main()
