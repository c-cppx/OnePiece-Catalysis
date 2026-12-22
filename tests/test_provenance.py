from __future__ import annotations

from pathlib import Path

import pandas as pd

from onepiece.provenance import (
    WORKFLOW_AUDIT_ATTR,
    ReferenceScheme,
    attach_workflow_audit_log,
    build_dataset_provenance,
    dataframe_provenance_payload,
    entity_from_path,
    file_checksum,
    plot_dataframe_provenance,
    provenance_graph,
    provenance_graph_dot,
    provenance_graph_svg,
    ro_crate_metadata,
    validate_provenance_payload,
    write_artifact_provenance_sidecar,
    write_provenance_diagram,
)
from onepiece.workflows import apply_operations


def test_file_checksum_and_entity_from_path(tmp_path: Path) -> None:
    source = tmp_path / "OUTCAR"
    source.write_text("energy = -1.23\n")

    checksum = file_checksum(source)
    entity = entity_from_path(source, kind="vasp_output")

    assert checksum.startswith("sha256:")
    assert entity.kind == "vasp_output"
    assert entity.checksum == checksum
    assert entity.path == str(source)


def test_build_dataset_provenance_records_source_activity_and_fair_metadata(tmp_path: Path) -> None:
    source = tmp_path / "created_frame.hdf"
    source.write_text("fake hdf content")

    record = build_dataset_provenance(
        dataset_id="cuvo-oer",
        source_path=source,
        parameters={"reference_scheme": "CHE_H2_H2O"},
        software_version="1.0.0",
    )
    payload = record.to_dict()

    assert payload["schema_version"] == 1
    assert payload["entities"][0]["kind"] == "source_dataset"
    assert payload["activities"][0]["inputs"] == [str(source)]
    assert payload["activities"][0]["parameters"]["reference_scheme"] == "CHE_H2_H2O"
    assert payload["fair"]["reusable"]
    assert any(agent["identifier"] == "onepiece/1.0.0" for agent in payload["agents"])


def test_reference_scheme_serializes_computational_hydrogen_electrode() -> None:
    scheme = ReferenceScheme.computational_hydrogen_electrode(
        h2_eV=-6.77,
        h2o_eV=-14.22,
        potential_V_RHE=1.23,
        pH=14,
        corrections_eV={"OH_solvation": -0.3, "OOH_solvation": -0.35},
        metadata={"surface_family": "MnVO"},
    )

    payload = scheme.to_dict()

    assert payload["name"] == "CHE_H2_H2O"
    assert payload["type"] == "computational_hydrogen_electrode"
    assert payload["gas_references_eV"]["H2"] == -6.77
    assert payload["electrochemical_terms"]["potential_V_RHE"] == 1.23
    assert payload["electrochemical_terms"]["pH"] == 14.0
    assert payload["corrections_eV"]["OOH_solvation"] == -0.35
    assert payload["metadata"]["surface_family"] == "MnVO"


def test_build_dataset_provenance_embeds_reference_scheme_object() -> None:
    scheme = ReferenceScheme.gas_phase(
        name="CO2_H2_H2O_CH3OH",
        gas_references_eV={"CO2": -22.1, "H2": -6.8, "H2O": -14.2, "CH3OH": -29.5},
        temperature_K=523.15,
        pressure_bar={"CO2": 30, "H2": 90},
    )

    record = build_dataset_provenance(dataset_id="cu-zno-methanol", reference_scheme=scheme)
    parameters = record.to_dict()["activities"][0]["parameters"]

    assert parameters["reference_scheme"]["type"] == "gas_phase_thermochemistry"
    assert parameters["reference_scheme"]["temperature_K"] == 523.15
    assert parameters["reference_scheme"]["pressure_bar"]["H2"] == 90.0


def test_validate_provenance_payload_passes_for_reference_bearing_record(tmp_path: Path) -> None:
    source = tmp_path / "created_frame.hdf"
    source.write_text("fake hdf content")
    scheme = ReferenceScheme.computational_hydrogen_electrode(h2_eV=-6.77, h2o_eV=-14.22)
    record = build_dataset_provenance(
        dataset_id="mnvo-oer",
        source_path=source,
        software_version="1.0.0",
        reference_scheme=scheme,
    )

    result = validate_provenance_payload(record, require_reference_scheme=True)

    assert result.passed is True
    assert result.errors == []


def test_validate_provenance_payload_requires_reference_scheme_when_requested() -> None:
    record = build_dataset_provenance(dataset_id="generic-dataset")

    result = validate_provenance_payload(record, require_reference_scheme=True)

    assert result.passed is False
    assert "reference_scheme" in result.errors[0]


def test_provenance_graph_exports_used_and_generated_edges(tmp_path: Path) -> None:
    source = tmp_path / "created_frame.hdf"
    source.write_text("fake hdf content")
    record = build_dataset_provenance(dataset_id="cuvo-oer", source_path=source)

    graph = provenance_graph(record)

    assert any(node["node_type"] == "entity" and node["id"] == str(source) for node in graph["nodes"])
    assert any(edge["source"] == str(source) and edge["relation"] == "used" for edge in graph["edges"])
    assert any(edge["target"] == "onepiece:cuvo-oer" and edge["relation"] == "generated" for edge in graph["edges"])


def test_provenance_graph_dot_exports_aiida_like_diagram_text(tmp_path: Path) -> None:
    source = tmp_path / "created_frame.hdf"
    source.write_text("fake hdf content")
    record = build_dataset_provenance(dataset_id="cuvo-oer", source_path=source)

    dot = provenance_graph_dot(record, title="CuVO provenance")

    assert dot.startswith("digraph OnePieceProvenance")
    assert 'shape="box"' in dot
    assert 'shape="ellipse"' in dot
    assert "CuVO provenance" in dot
    assert "source_dataset" in dot
    assert "OnePiece dataframe_snapshot" not in dot
    assert "USED" in dot
    assert "GENERATED" in dot


def test_write_provenance_diagram_writes_dot_without_graphviz(tmp_path: Path) -> None:
    record = build_dataset_provenance(dataset_id="cuvo-oer")
    output_path = write_provenance_diagram(record, tmp_path / "provenance.dot")

    dot = output_path.read_text(encoding="utf-8")
    assert output_path.name == "provenance.dot"
    assert "onepiece:cuvo-oer" in dot
    assert "OnePiece save_dataset" in dot


def test_provenance_graph_svg_renders_without_graphviz() -> None:
    record = build_dataset_provenance(dataset_id="cuvo-oer")

    svg = provenance_graph_svg(record, title="CuVO provenance")

    assert svg.startswith('<svg xmlns="http://www.w3.org/2000/svg"')
    assert "<ellipse" in svg
    assert "<rect" in svg
    assert "CuVO provenance" in svg
    assert "GENERATED" in svg


def test_write_artifact_provenance_sidecar_saves_next_to_plot(tmp_path: Path) -> None:
    record = build_dataset_provenance(dataset_id="cuvo-oer")
    plot_path = tmp_path / "cuvo_phase_plot.png"
    plot_path.write_bytes(b"plot")

    sidecar = write_artifact_provenance_sidecar(record, plot_path, title="CuVO provenance")

    assert sidecar == tmp_path / "cuvo_phase_plot_provenance.svg"
    assert sidecar.exists()
    assert "CuVO provenance" in sidecar.read_text(encoding="utf-8")


def test_attach_workflow_audit_log_adds_dataframe_entities_and_activities() -> None:
    record = build_dataset_provenance(dataset_id="derived")
    payload = attach_workflow_audit_log(
        record,
        [
            {
                "id": "workflow-step:1:derive_scalar",
                "kind": "derive_scalar",
                "inputs": ["dataframe:step-0"],
                "outputs": ["dataframe:step-1"],
                "parameters": {"new_column": "E_shifted"},
            }
        ],
    )

    assert payload["activities"][1]["kind"] == "derive_scalar"
    assert any(entity["id"] == "dataframe:step-0" for entity in payload["entities"])
    assert any(entity["id"] == "dataframe:step-1" for entity in payload["entities"])


def test_dataframe_provenance_payload_uses_workflow_audit_attrs() -> None:
    frame = pd.DataFrame({"Name": ["row-a", "row-b"], "E": [1.0, 2.0]})
    result = apply_operations(
        frame,
        [
            {
                "kind": "derive_scalar",
                "label": "Shift energy",
                "left": "E",
                "operator": "+",
                "scalar": 0.2,
                "new_column": "E_shifted",
            }
        ],
    )

    assert result.dataframe.attrs[WORKFLOW_AUDIT_ATTR] == result.audit_log
    payload = dataframe_provenance_payload(result.dataframe, dataset_id="shifted")
    graph = provenance_graph(payload)

    assert any(node["id"] == "dataframe:shifted" for node in graph["nodes"])
    assert any(node["id"] == "workflow-step:1:derive_scalar" for node in graph["nodes"])
    assert any(
        edge["source"] == "dataframe:step-1" and edge["target"] == "activity:shifted:final_dataframe"
        for edge in graph["edges"]
    )


def test_plot_dataframe_provenance_writes_dot_from_final_dataframe(tmp_path: Path) -> None:
    frame = pd.DataFrame({"Name": ["row-a", "row-b"], "E": [1.0, 3.0]})
    result = apply_operations(
        frame,
        [
            {
                "kind": "derive_scalar",
                "label": "Shift energy",
                "left": "E",
                "operator": "+",
                "scalar": 0.2,
                "new_column": "E_shifted",
            },
            {
                "kind": "filter",
                "label": "Keep low shifted energies",
                "column": "E_shifted",
                "operator": "<=",
                "value": 2.0,
            }
        ],
    )

    output_path = plot_dataframe_provenance(result.dataframe, tmp_path / "final_dataframe.dot", dataset_id="shifted")

    dot = output_path.read_text(encoding="utf-8")
    assert "Final dataframe" in dot
    assert "Shift energy" in dot
    assert "Keep low shifted energies" in dot
    assert "rows: 2 -&gt; 2" in dot or "rows: 2 -> 2" in dot
    assert "rows: 2 -&gt; 1 (1 filtered)" in dot or "rows: 2 -> 1 (1 filtered)" in dot
    assert "used: E" in dot
    assert "added: E_shifted" in dot
    assert "dataframe:shifted" in dot


def test_ro_crate_metadata_exports_entities_activities_and_agents(tmp_path: Path) -> None:
    source = tmp_path / "created_frame.hdf"
    source.write_text("fake hdf content")
    record = build_dataset_provenance(
        dataset_id="cuvo-oer",
        source_path=source,
        software_version="1.0.0",
    )

    crate = ro_crate_metadata(record, name="CuVO OER dataset")
    graph = crate["@graph"]

    assert crate["@context"] == "https://w3id.org/ro/crate/1.1/context"
    assert any(item["@id"] == "./" and item["name"] == "CuVO OER dataset" for item in graph)
    assert any(item["@id"] == str(source) and item["@type"] == "File" and item["sha256"] for item in graph)
    assert any(item["@type"] == "CreateAction" and item["onepiece:kind"] == "save_dataset" for item in graph)
    assert any(item["@type"] == "SoftwareApplication" and item["@id"] == "onepiece/1.0.0" for item in graph)
