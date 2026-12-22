from __future__ import annotations

import hashlib
import html
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROVENANCE_SCHEMA_VERSION = 1
WORKFLOW_AUDIT_ATTR = "onepiece_workflow_audit_log"


@dataclass(frozen=True, slots=True)
class ReferenceScheme:
    """Thermodynamic reference convention used to interpret derived energies.

    Examples
    --------
    >>> from onepiece.provenance import ReferenceScheme
    >>> scheme = ReferenceScheme.gas_phase(name="DFT gases", gas_references_eV={"CO": -14.0})
    >>> scheme.to_dict()["gas_references_eV"]["CO"]
    -14.0
    """

    name: str
    scheme_type: str
    gas_references_eV: dict[str, float] = field(default_factory=dict)
    electrochemical_terms: dict[str, float] = field(default_factory=dict)
    corrections_eV: dict[str, float] = field(default_factory=dict)
    temperature_K: float | None = None
    pressure_bar: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["type"] = payload.pop("scheme_type")
        return {key: value for key, value in payload.items() if value not in ({}, None)}

    @classmethod
    def computational_hydrogen_electrode(
        cls,
        *,
        name: str = "CHE_H2_H2O",
        h2_eV: float | None = None,
        h2o_eV: float | None = None,
        potential_V_RHE: float | None = None,
        pH: float | None = None,
        corrections_eV: dict[str, float] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ReferenceScheme:
        gas_references = {}
        if h2_eV is not None:
            gas_references["H2"] = float(h2_eV)
        if h2o_eV is not None:
            gas_references["H2O"] = float(h2o_eV)
        electrochemical_terms = {}
        if potential_V_RHE is not None:
            electrochemical_terms["potential_V_RHE"] = float(potential_V_RHE)
        if pH is not None:
            electrochemical_terms["pH"] = float(pH)
        return cls(
            name=name,
            scheme_type="computational_hydrogen_electrode",
            gas_references_eV=gas_references,
            electrochemical_terms=electrochemical_terms,
            corrections_eV=corrections_eV or {},
            metadata=metadata or {},
        )

    @classmethod
    def gas_phase(
        cls,
        *,
        name: str,
        gas_references_eV: dict[str, float],
        temperature_K: float | None = None,
        pressure_bar: dict[str, float] | None = None,
        corrections_eV: dict[str, float] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ReferenceScheme:
        return cls(
            name=name,
            scheme_type="gas_phase_thermochemistry",
            gas_references_eV={str(key): float(value) for key, value in gas_references_eV.items()},
            temperature_K=None if temperature_K is None else float(temperature_K),
            pressure_bar={str(key): float(value) for key, value in (pressure_bar or {}).items()},
            corrections_eV=corrections_eV or {},
            metadata=metadata or {},
        )


@dataclass(frozen=True, slots=True)
class ProvenanceAgent:
    """Person, group, program, or service responsible for a provenance action."""

    name: str
    role: str = "software"
    identifier: str | None = None


@dataclass(frozen=True, slots=True)
class ProvenanceEntity:
    """Dataset, file, calculation, or derived table used in a provenance graph."""

    id: str
    kind: str
    path: str | None = None
    checksum: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ProvenanceActivity:
    """One transformation step in an AiiDA-like provenance chain."""

    id: str
    kind: str
    label: str
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    parameters: dict[str, Any] = field(default_factory=dict)
    started_at: str | None = None
    ended_at: str | None = None
    agent: str | None = None


@dataclass(frozen=True, slots=True)
class ProvenanceRecord:
    """Portable provenance payload stored with a OnePiece dataset manifest.

    The shape is intentionally JSON-native so it can be written into
    ``manifest.json`` and translated later to PROV-O, RO-Crate, NOMAD metadata,
    or an AiiDA export boundary.
    """

    schema_version: int
    entities: list[ProvenanceEntity] = field(default_factory=list)
    activities: list[ProvenanceActivity] = field(default_factory=list)
    agents: list[ProvenanceAgent] = field(default_factory=list)
    fair: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ProvenanceValidationResult:
    """Validation summary for a OnePiece provenance payload."""

    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_checksum(path: str | Path, *, algorithm: str = "sha256", chunk_size: int = 1024 * 1024) -> str:
    """Return a stable checksum for a local file.

    Checksums make datasets findable and reusable because a later reader can
    verify that an HDF, parquet table, OUTCAR, CHGCAR, or derived report is the
    same byte sequence that the manifest describes.
    """

    digest = hashlib.new(algorithm)
    with Path(path).expanduser().open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return f"{algorithm}:{digest.hexdigest()}"


def entity_from_path(
    path: str | Path,
    *,
    kind: str = "file",
    entity_id: str | None = None,
    checksum: bool = True,
    metadata: dict[str, Any] | None = None,
) -> ProvenanceEntity:
    source = Path(path).expanduser()
    return ProvenanceEntity(
        id=entity_id or str(source),
        kind=kind,
        path=str(source),
        checksum=file_checksum(source) if checksum and source.is_file() else None,
        metadata=metadata or {},
    )


def onepiece_agent(*, version: str | None = None) -> ProvenanceAgent:
    identifier = f"onepiece/{version}" if version else "onepiece"
    return ProvenanceAgent(name="OnePiece", role="software", identifier=identifier)


def local_python_agent() -> ProvenanceAgent:
    return ProvenanceAgent(
        name="Python",
        role="runtime",
        identifier=f"{platform.python_implementation()} {platform.python_version()}",
    )


def build_dataset_provenance(
    *,
    dataset_id: str,
    source_path: str | Path | None = None,
    operation: str = "save_dataset",
    parameters: dict[str, Any] | None = None,
    outputs: list[ProvenanceEntity] | None = None,
    software_version: str | None = None,
    reference_scheme: ReferenceScheme | dict[str, Any] | None = None,
    fair: dict[str, Any] | None = None,
    notes: list[str] | None = None,
) -> ProvenanceRecord:
    """Create a minimal FAIR/provenance record for a saved dataset.

    This does not try to replace AiiDA's full node graph. It gives OnePiece a
    local, lightweight provenance contract: entities, activities, agents, and
    enough FAIR metadata to make later export or audit possible.

    Examples
    --------
    >>> from onepiece.provenance import build_dataset_provenance
    >>> record = build_dataset_provenance(dataset_id="demo")
    >>> record.activities[0].kind
    'save_dataset'
    """

    entities: list[ProvenanceEntity] = []
    input_ids: list[str] = []
    if source_path is not None:
        source_entity = entity_from_path(source_path, kind="source_dataset")
        entities.append(source_entity)
        input_ids.append(source_entity.id)

    output_entities = outputs or [
        ProvenanceEntity(
            id=f"onepiece:{dataset_id}",
            kind="managed_dataset",
            metadata={"dataset_id": dataset_id},
        )
    ]
    entities.extend(output_entities)
    output_ids = [entity.id for entity in output_entities]

    activity_parameters = dict(parameters or {})
    if reference_scheme is not None:
        activity_parameters["reference_scheme"] = (
            reference_scheme.to_dict() if isinstance(reference_scheme, ReferenceScheme) else reference_scheme
        )

    software_agent = onepiece_agent(version=software_version)
    activity = ProvenanceActivity(
        id=f"activity:{dataset_id}:{operation}",
        kind=operation,
        label=f"OnePiece {operation}",
        inputs=input_ids,
        outputs=output_ids,
        parameters=activity_parameters,
        started_at=None,
        ended_at=now_utc_iso(),
        agent=software_agent.identifier,
    )

    return ProvenanceRecord(
        schema_version=PROVENANCE_SCHEMA_VERSION,
        entities=entities,
        activities=[activity],
        agents=[software_agent, local_python_agent()],
        fair=fair
        or {
            "findable": ["dataset_id", "manifest.json", "checksums"],
            "accessible": ["local_path", "open_manifest"],
            "interoperable": ["json_manifest", "parquet_or_hdf", "ase_atoms_sidecar"],
            "reusable": ["license", "citation", "workflow_parameters", "provenance_entities"],
        },
        notes=notes or [],
    )


def dataframe_operation_metadata(
    before: pd.DataFrame,
    after: pd.DataFrame,
    *,
    used_columns: list[str] | tuple[str, ...] | None = None,
    row_filter_reason: str | None = None,
    max_removed_rows: int = 200,
) -> dict[str, Any]:
    """Return row and column accounting for one dataframe operation."""

    before_columns = [str(column) for column in before.columns]
    requested_columns = _unique_text_list(used_columns or [])
    present_used_columns = [column for column in requested_columns if column in before_columns]
    missing_input_columns = [column for column in requested_columns if column not in before_columns]
    removed_row_count = max(int(len(before)) - int(len(after)), 0)
    removed_rows, removed_status = _removed_row_records(before, after, max_rows=max_removed_rows)

    metadata: dict[str, Any] = {
        "input_row_count": int(len(before)),
        "output_row_count": int(len(after)),
        "filtered_row_count": removed_row_count,
        "excluded_row_count": removed_row_count,
        "removed_row_count": removed_row_count,
        "used_columns": present_used_columns,
        "missing_input_columns": missing_input_columns,
        "modified_columns": _modified_columns(before, after),
        "removed_rows": removed_rows,
        "removed_rows_truncated": removed_row_count > len(removed_rows),
    }
    if row_filter_reason and removed_row_count:
        metadata["row_filter_reason"] = row_filter_reason
    if removed_status:
        metadata["removed_row_record_status"] = removed_status
    return metadata


def workflow_activity(
    *,
    step_index: int,
    operation: dict[str, Any],
    input_entity: str,
    output_entity: str,
    status: str,
    rows_before: int,
    rows_after: int | None = None,
    columns_before: list[str] | None = None,
    columns_after: list[str] | None = None,
    operation_metadata: dict[str, Any] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """Return a JSON-native activity record for one dataframe workflow step."""

    kind = str(operation.get("kind", "unknown"))
    label = str(operation.get("label") or kind)
    before_columns = columns_before or []
    after_columns = columns_after or before_columns
    added_columns = [column for column in after_columns if column not in before_columns]
    removed_columns = [column for column in before_columns if column not in after_columns]
    payload: dict[str, Any] = {
        "id": f"workflow-step:{step_index}:{kind}",
        "kind": kind,
        "label": label,
        "step_index": int(step_index),
        "status": status,
        "inputs": [input_entity],
        "outputs": [output_entity],
        "parameters": _json_safe_operation(operation),
        "started_at": None,
        "ended_at": now_utc_iso(),
        "agent": "onepiece.workflow",
        "row_count_before": int(rows_before),
        "row_count_after": None if rows_after is None else int(rows_after),
        "column_count_before": len(before_columns),
        "column_count_after": len(after_columns),
        "added_columns": added_columns,
        "removed_columns": removed_columns,
    }
    if operation_metadata:
        payload.update(_json_safe_value(operation_metadata))
    if error:
        payload["error"] = error
    return payload


def validate_provenance_payload(
    payload: ProvenanceRecord | dict[str, Any],
    *,
    require_reference_scheme: bool = False,
) -> ProvenanceValidationResult:
    """Validate the minimum FAIR/provenance contract for a saved dataset.

    Examples
    --------
    >>> from onepiece.provenance import build_dataset_provenance, validate_provenance_payload
    >>> record = build_dataset_provenance(dataset_id="demo")
    >>> validate_provenance_payload(record).passed
    True
    """

    data = payload.to_dict() if isinstance(payload, ProvenanceRecord) else dict(payload or {})
    errors: list[str] = []
    warnings: list[str] = []

    if data.get("schema_version") != PROVENANCE_SCHEMA_VERSION:
        errors.append(f"schema_version must be {PROVENANCE_SCHEMA_VERSION}.")

    entities = _list_field(data, "entities", errors)
    activities = _list_field(data, "activities", errors)
    agents = _list_field(data, "agents", errors)
    fair = data.get("fair")
    if not isinstance(fair, dict) or not fair:
        warnings.append("fair metadata is missing or empty.")

    entity_ids = _validate_entities(entities, errors, warnings)
    agent_ids = _validate_agents(agents, errors)
    _validate_activities(
        activities,
        entity_ids=entity_ids,
        agent_ids=agent_ids,
        require_reference_scheme=require_reference_scheme,
        errors=errors,
        warnings=warnings,
    )

    return ProvenanceValidationResult(passed=not errors, errors=errors, warnings=warnings)


def provenance_graph(payload: ProvenanceRecord | dict[str, Any]) -> dict[str, Any]:
    """Return a compact graph representation of entities, activities, and agents.

    Examples
    --------
    >>> from onepiece.provenance import build_dataset_provenance, provenance_graph
    >>> graph = provenance_graph(build_dataset_provenance(dataset_id="demo"))
    >>> sorted(graph)
    ['edges', 'nodes', 'schema_version']
    """

    data = payload.to_dict() if isinstance(payload, ProvenanceRecord) else dict(payload or {})
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, str]] = []

    for entity in data.get("entities", []) or []:
        nodes.append({"id": str(entity.get("id")), "node_type": "entity", **entity})
    for agent in data.get("agents", []) or []:
        agent_id = _agent_id(agent)
        nodes.append({"id": agent_id, "node_type": "agent", **agent})
    for activity in data.get("activities", []) or []:
        activity_id = str(activity.get("id"))
        nodes.append({"id": activity_id, "node_type": "activity", **activity})
        for entity_id in activity.get("inputs", []) or []:
            edges.append({"source": str(entity_id), "target": activity_id, "relation": "used"})
        for entity_id in activity.get("outputs", []) or []:
            edges.append({"source": activity_id, "target": str(entity_id), "relation": "generated"})
        if activity.get("agent"):
            edges.append({"source": str(activity.get("agent")), "target": activity_id, "relation": "wasAssociatedWith"})

    return {
        "schema_version": data.get("schema_version"),
        "nodes": nodes,
        "edges": edges,
    }


def dataframe_provenance_payload(
    frame: pd.DataFrame,
    *,
    dataset_id: str = "final-dataframe",
    provenance: ProvenanceRecord | dict[str, Any] | None = None,
    workflow_audit_log: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return a provenance payload for a final dataframe.

    The function prefers explicit provenance, then ``frame.attrs["provenance"]``
    or ``frame.attrs["onepiece_provenance"]``. If no payload exists, it builds a
    lightweight dataframe snapshot record. Workflow audit activities are taken
    from the explicit argument or ``frame.attrs["onepiece_workflow_audit_log"]``.
    """

    payload_source = provenance or frame.attrs.get("provenance") or frame.attrs.get("onepiece_provenance")
    audit_log = workflow_audit_log if workflow_audit_log is not None else frame.attrs.get(WORKFLOW_AUDIT_ATTR)

    if payload_source is not None:
        payload = payload_source.to_dict() if isinstance(payload_source, ProvenanceRecord) else dict(payload_source)
        return attach_workflow_audit_log(payload, audit_log if isinstance(audit_log, list) else None)

    final_entity = ProvenanceEntity(
        id=f"dataframe:{dataset_id}",
        kind="final_dataframe",
        metadata={
            "dataset_id": dataset_id,
            "row_count": int(len(frame)),
            "columns": [str(column) for column in frame.columns],
        },
    )
    record = build_dataset_provenance(
        dataset_id=dataset_id,
        operation="dataframe_snapshot",
        parameters={"row_count": int(len(frame)), "columns": [str(column) for column in frame.columns]},
        outputs=[final_entity],
    )
    payload = record.to_dict()

    if isinstance(audit_log, list) and audit_log:
        payload = attach_workflow_audit_log(payload, audit_log)
        terminal_entity = _last_workflow_output_entity(audit_log)
        if terminal_entity:
            payload["activities"].append(
                {
                    "id": f"activity:{dataset_id}:final_dataframe",
                    "kind": "final_dataframe",
                    "label": "Final dataframe",
                    "status": "ok",
                    "inputs": [terminal_entity],
                    "outputs": [final_entity.id],
                    "parameters": {"row_count": int(len(frame))},
                    "started_at": None,
                    "ended_at": now_utc_iso(),
                    "agent": "onepiece.workflow",
                }
            )
            _ensure_agent(payload, {"name": "OnePiece workflow", "role": "software", "identifier": "onepiece.workflow"})
    return payload


def provenance_graph_dot(
    payload: ProvenanceRecord | dict[str, Any] | pd.DataFrame,
    *,
    title: str | None = None,
    rankdir: str = "TB",
    include_agents: bool = True,
    max_label_length: int = 80,
) -> str:
    """Return Graphviz DOT text for a OnePiece provenance graph.

    The DOT output is deterministic and can be written directly to ``.dot`` or
    rendered with Graphviz's ``dot`` command. Activities are boxes, dataframe or
    file entities are ellipses, and agents are blue ovals, mirroring the
    AiiDA-style provenance diagrams used in computational workflows.
    """

    graph = _coerce_provenance_graph(payload)
    nodes = [node for node in graph.get("nodes", []) if include_agents or node.get("node_type") != "agent"]
    node_ids = {str(node.get("id")) for node in nodes}
    edges = [
        edge
        for edge in graph.get("edges", []) or []
        if str(edge.get("source")) in node_ids and str(edge.get("target")) in node_ids
    ]
    name_by_id = {str(node.get("id")): f"n{index}" for index, node in enumerate(nodes)}

    lines = [
        "digraph OnePieceProvenance {",
        f'  graph [rankdir="{_dot_escape(rankdir)}", bgcolor="white", pad="0.25", nodesep="0.45", ranksep="0.6"];',
        '  node [fontname="Helvetica", fontsize="10", margin="0.08,0.05"];',
        '  edge [fontname="Helvetica", fontsize="9", color="#303030", arrowsize="0.75"];',
    ]
    if title:
        lines.append('  labelloc="t";')
        lines.append(f'  label="{_dot_escape(title)}";')

    for node in nodes:
        style = _dot_node_style(node)
        label = _provenance_dot_node_label(node, max_label_length=max_label_length)
        attributes = {"label": label, **style}
        lines.append(f"  {name_by_id[str(node.get('id'))]} [{_dot_attributes(attributes)}];")

    for edge in edges:
        source = name_by_id[str(edge.get("source"))]
        target = name_by_id[str(edge.get("target"))]
        attributes = _dot_edge_style(edge)
        lines.append(f"  {source} -> {target} [{_dot_attributes(attributes)}];")

    lines.append("}")
    return "\n".join(lines) + "\n"


def write_provenance_diagram(
    payload: ProvenanceRecord | dict[str, Any] | pd.DataFrame,
    output_path: str | Path,
    *,
    title: str | None = None,
    format: str | None = None,
    rankdir: str = "TB",
    include_agents: bool = True,
) -> Path:
    """Write a provenance diagram as DOT or render it with Graphviz.

    ``.dot``, ``.gv``, and ``.svg`` outputs are written without external
    dependencies. ``.png`` and ``.pdf`` require the local Graphviz ``dot``
    executable. If Graphviz is installed, it is also used for SVG; otherwise a
    deterministic built-in SVG renderer is used.
    """

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    output_format = _diagram_output_format(path, format)
    dot = provenance_graph_dot(payload, title=title, rankdir=rankdir, include_agents=include_agents)
    if output_format == "dot":
        path.write_text(dot, encoding="utf-8")
        return path

    executable = shutil.which("dot")
    if executable is None and output_format == "svg":
        path.write_text(provenance_graph_svg(payload, title=title, rankdir=rankdir, include_agents=include_agents), encoding="utf-8")
        return path
    if executable is None:
        raise RuntimeError(
            "Graphviz 'dot' executable is required to render provenance diagrams. "
            "Write a .dot file instead or install Graphviz."
        )
    result = subprocess.run(  # noqa: S603
        [executable, f"-T{output_format}", "-o", str(path)],
        input=dot,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        message = result.stderr.strip() or result.stdout.strip() or f"dot exited with code {result.returncode}"
        raise RuntimeError(f"Graphviz failed to render provenance diagram: {message}")
    return path


def write_artifact_provenance_sidecar(
    payload: ProvenanceRecord | dict[str, Any] | pd.DataFrame,
    artifact_path: str | Path,
    *,
    suffix: str = "_provenance",
    format: str = "svg",
    title: str | None = None,
    rankdir: str = "TB",
    include_agents: bool = True,
) -> Path:
    """Write a provenance diagram next to a generated artifact such as a plot."""

    artifact = Path(artifact_path)
    sidecar = artifact.with_name(f"{artifact.stem}{suffix}.{format.lower().removeprefix('.')}")
    return write_provenance_diagram(
        payload,
        sidecar,
        title=title,
        format=format,
        rankdir=rankdir,
        include_agents=include_agents,
    )


def write_dataframe_provenance_diagram(
    frame: pd.DataFrame,
    output_path: str | Path,
    *,
    dataset_id: str = "final-dataframe",
    provenance: ProvenanceRecord | dict[str, Any] | None = None,
    workflow_audit_log: list[dict[str, Any]] | None = None,
    title: str | None = None,
    format: str | None = None,
    rankdir: str = "TB",
    include_agents: bool = True,
) -> Path:
    """Write a provenance diagram for a dataframe and its workflow audit trail."""

    payload = dataframe_provenance_payload(
        frame,
        dataset_id=dataset_id,
        provenance=provenance,
        workflow_audit_log=workflow_audit_log,
    )
    return write_provenance_diagram(
        payload,
        output_path,
        title=title,
        format=format,
        rankdir=rankdir,
        include_agents=include_agents,
    )


def provenance_graph_svg(
    payload: ProvenanceRecord | dict[str, Any] | pd.DataFrame,
    *,
    title: str | None = None,
    rankdir: str = "TB",
    include_agents: bool = True,
    max_label_length: int = 52,
) -> str:
    """Return a standalone SVG provenance diagram without requiring Graphviz."""

    graph = _filtered_provenance_graph(payload, include_agents=include_agents)
    layout = _layout_provenance_nodes(graph, rankdir=rankdir, max_label_length=max_label_length)
    return _render_provenance_svg(graph, layout, title=title, rankdir=rankdir, max_label_length=max_label_length)


def plot_dataframe_provenance(
    frame: pd.DataFrame,
    output_path: str | Path,
    *,
    dataset_id: str = "final-dataframe",
    provenance: ProvenanceRecord | dict[str, Any] | None = None,
    workflow_audit_log: list[dict[str, Any]] | None = None,
    title: str | None = None,
    format: str | None = None,
    rankdir: str = "TB",
    include_agents: bool = True,
) -> Path:
    """Alias for ``write_dataframe_provenance_diagram`` for notebook workflows."""

    return write_dataframe_provenance_diagram(
        frame,
        output_path,
        dataset_id=dataset_id,
        provenance=provenance,
        workflow_audit_log=workflow_audit_log,
        title=title,
        format=format,
        rankdir=rankdir,
        include_agents=include_agents,
    )


def ro_crate_metadata(
    payload: ProvenanceRecord | dict[str, Any],
    *,
    name: str = "OnePiece dataset",
    description: str | None = None,
) -> dict[str, Any]:
    """Return an RO-Crate-style JSON-LD metadata document for provenance.

    Examples
    --------
    >>> from onepiece.provenance import build_dataset_provenance, ro_crate_metadata
    >>> crate = ro_crate_metadata(build_dataset_provenance(dataset_id="demo"), name="Demo")
    >>> crate["@graph"][1]["name"]
    'Demo'
    """

    data = payload.to_dict() if isinstance(payload, ProvenanceRecord) else dict(payload or {})
    graph: list[dict[str, Any]] = [
        {
            "@id": "ro-crate-metadata.json",
            "@type": "CreativeWork",
            "about": {"@id": "./"},
        },
        {
            "@id": "./",
            "@type": "Dataset",
            "name": name,
            "description": description or "OnePiece managed dataset with FAIR provenance metadata.",
            "hasPart": [{"@id": str(entity.get("id"))} for entity in data.get("entities", []) or []],
            "mentions": [{"@id": str(activity.get("id"))} for activity in data.get("activities", []) or []],
        },
    ]

    for entity in data.get("entities", []) or []:
        graph.append(_entity_to_ro_crate(entity))
    for agent in data.get("agents", []) or []:
        graph.append(_agent_to_ro_crate(agent))
    for activity in data.get("activities", []) or []:
        graph.append(_activity_to_ro_crate(activity))

    return {
        "@context": "https://w3id.org/ro/crate/1.1/context",
        "@graph": graph,
    }


def attach_workflow_audit_log(
    payload: ProvenanceRecord | dict[str, Any],
    audit_log: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Attach workflow activities to a dataset provenance payload."""

    data = payload.to_dict() if isinstance(payload, ProvenanceRecord) else dict(payload or {})
    if not audit_log:
        return data

    entities = list(data.get("entities", []) or [])
    activities = list(data.get("activities", []) or [])
    known_entities = {str(entity.get("id")) for entity in entities if isinstance(entity, dict)}

    for activity in audit_log:
        if not isinstance(activity, dict):
            continue
        activity_copy = _json_safe_value(activity)
        activities.append(activity_copy)
        for entity_id in [*activity_copy.get("inputs", []), *activity_copy.get("outputs", [])]:
            entity_text = str(entity_id)
            if entity_text in known_entities:
                continue
            entities.append(
                {
                    "id": entity_text,
                    "kind": "dataframe",
                    "metadata": {"generated_by": activity_copy.get("id")},
                }
            )
            known_entities.add(entity_text)

    _ensure_agent(data, {"name": "OnePiece workflow", "role": "software", "identifier": "onepiece.workflow"})
    data["entities"] = entities
    data["activities"] = activities
    return data


def _entity_to_ro_crate(entity: dict[str, Any]) -> dict[str, Any]:
    entity_id = str(entity.get("id"))
    item_type = "File" if entity.get("path") else "Dataset"
    item: dict[str, Any] = {
        "@id": entity_id,
        "@type": item_type,
        "name": entity_id,
        "additionalType": entity.get("kind"),
    }
    if entity.get("path"):
        item["contentUrl"] = entity.get("path")
    if entity.get("checksum"):
        item["sha256"] = str(entity.get("checksum")).removeprefix("sha256:")
    if entity.get("metadata"):
        item["onepiece:metadata"] = entity.get("metadata")
    return item


def _agent_to_ro_crate(agent: dict[str, Any]) -> dict[str, Any]:
    agent_id = _agent_id(agent)
    item_type = "SoftwareApplication" if str(agent.get("role", "")).lower() in {"software", "runtime"} else "Organization"
    item: dict[str, Any] = {
        "@id": agent_id,
        "@type": item_type,
        "name": agent.get("name"),
    }
    if agent.get("identifier"):
        item["identifier"] = agent.get("identifier")
    if agent.get("role"):
        item["roleName"] = agent.get("role")
    return item


def _activity_to_ro_crate(activity: dict[str, Any]) -> dict[str, Any]:
    item: dict[str, Any] = {
        "@id": str(activity.get("id")),
        "@type": "CreateAction",
        "name": activity.get("label") or activity.get("kind"),
        "actionStatus": "CompletedActionStatus" if activity.get("status", "ok") != "failed" else "FailedActionStatus",
        "object": [{"@id": str(entity_id)} for entity_id in activity.get("inputs", []) or []],
        "result": [{"@id": str(entity_id)} for entity_id in activity.get("outputs", []) or []],
        "onepiece:kind": activity.get("kind"),
        "onepiece:parameters": activity.get("parameters", {}),
    }
    if activity.get("agent"):
        item["agent"] = {"@id": str(activity.get("agent"))}
    if activity.get("ended_at"):
        item["endTime"] = activity.get("ended_at")
    if activity.get("error"):
        item["error"] = activity.get("error")
    return item


def _list_field(data: dict[str, Any], key: str, errors: list[str]) -> list[dict[str, Any]]:
    value = data.get(key)
    if not isinstance(value, list) or not value:
        errors.append(f"{key} must be a non-empty list.")
        return []
    invalid = [item for item in value if not isinstance(item, dict)]
    if invalid:
        errors.append(f"{key} must contain only dictionaries.")
        return []
    return value


def _validate_entities(
    entities: list[dict[str, Any]],
    errors: list[str],
    warnings: list[str],
) -> set[str]:
    ids: set[str] = set()
    for index, entity in enumerate(entities):
        entity_id = str(entity.get("id") or "")
        if not entity_id:
            errors.append(f"entities[{index}] is missing id.")
            continue
        ids.add(entity_id)
        if not entity.get("kind"):
            errors.append(f"entities[{index}] is missing kind.")
        if entity.get("path") and not entity.get("checksum"):
            warnings.append(f"entities[{index}] has a path but no checksum.")
    return ids


def _validate_agents(agents: list[dict[str, Any]], errors: list[str]) -> set[str]:
    ids: set[str] = set()
    for index, agent in enumerate(agents):
        if not agent.get("name"):
            errors.append(f"agents[{index}] is missing name.")
            continue
        ids.add(_agent_id(agent))
    return ids


def _validate_activities(
    activities: list[dict[str, Any]],
    *,
    entity_ids: set[str],
    agent_ids: set[str],
    require_reference_scheme: bool,
    errors: list[str],
    warnings: list[str],
) -> None:
    has_reference_scheme = False
    for index, activity in enumerate(activities):
        if not activity.get("id"):
            errors.append(f"activities[{index}] is missing id.")
        if not activity.get("kind"):
            errors.append(f"activities[{index}] is missing kind.")
        for entity_id in activity.get("inputs", []) or []:
            if str(entity_id) not in entity_ids:
                warnings.append(f"activities[{index}] input '{entity_id}' is not listed as an entity.")
        for entity_id in activity.get("outputs", []) or []:
            if str(entity_id) not in entity_ids:
                warnings.append(f"activities[{index}] output '{entity_id}' is not listed as an entity.")
        agent = activity.get("agent")
        if agent and str(agent) not in agent_ids:
            warnings.append(f"activities[{index}] agent '{agent}' is not listed as an agent.")
        parameters = activity.get("parameters", {})
        if isinstance(parameters, dict) and parameters.get("reference_scheme"):
            has_reference_scheme = True

    if require_reference_scheme and not has_reference_scheme:
        errors.append("at least one activity must include parameters.reference_scheme.")


def _agent_id(agent: dict[str, Any]) -> str:
    return str(agent.get("identifier") or agent.get("name") or "")


def _coerce_provenance_graph(payload: ProvenanceRecord | dict[str, Any] | pd.DataFrame) -> dict[str, Any]:
    if isinstance(payload, pd.DataFrame):
        return provenance_graph(dataframe_provenance_payload(payload))
    if isinstance(payload, dict) and "nodes" in payload and "edges" in payload:
        return payload
    return provenance_graph(payload)


def _filtered_provenance_graph(
    payload: ProvenanceRecord | dict[str, Any] | pd.DataFrame,
    *,
    include_agents: bool,
) -> dict[str, Any]:
    graph = _coerce_provenance_graph(payload)
    nodes = [node for node in graph.get("nodes", []) if include_agents or node.get("node_type") != "agent"]
    node_ids = {str(node.get("id")) for node in nodes}
    edges = [
        edge
        for edge in graph.get("edges", []) or []
        if str(edge.get("source")) in node_ids and str(edge.get("target")) in node_ids
    ]
    return {"schema_version": graph.get("schema_version"), "nodes": nodes, "edges": edges}


def _last_workflow_output_entity(audit_log: list[dict[str, Any]]) -> str:
    for activity in reversed(audit_log):
        outputs = activity.get("outputs", []) if isinstance(activity, dict) else []
        if outputs:
            return str(outputs[-1])
    return ""


def _unique_text_list(values: list[str] | tuple[str, ...]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = str(value)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _modified_columns(before: pd.DataFrame, after: pd.DataFrame) -> list[str]:
    if before.empty and after.empty:
        return []
    if not before.index.is_unique or not after.index.is_unique:
        return []
    common_index = before.index.intersection(after.index)
    if common_index.empty and len(before) and len(after):
        return []
    modified: list[str] = []
    after_columns = set(after.columns)
    for column in before.columns:
        if column not in after_columns:
            continue
        try:
            before_series = before.loc[common_index, column]
            after_series = after.loc[common_index, column]
            if not before_series.equals(after_series):
                modified.append(str(column))
        except Exception:
            continue
    return modified


def _removed_row_records(
    before: pd.DataFrame,
    after: pd.DataFrame,
    *,
    max_rows: int,
) -> tuple[list[dict[str, Any]], str]:
    removed_count = max(int(len(before)) - int(len(after)), 0)
    if removed_count <= 0:
        return [], ""
    if not before.index.is_unique or not after.index.is_unique:
        return [], "unavailable_non_unique_index"

    after_index = set(after.index)
    removed_index = [index for index in before.index if index not in after_index]
    if len(removed_index) != removed_count:
        return [], "unavailable_non_preserved_index"

    records: list[dict[str, Any]] = []
    for index in removed_index[:max_rows]:
        row = before.loc[index]
        record: dict[str, Any] = {"index": _json_safe_value(index)}
        for column in (
            "row_id",
            "Name",
            "Path",
            "source_path",
            "calculation_path",
            "Formula",
            "adsorbate",
            "surface_ref_name",
        ):
            if column in before.columns:
                record[column] = _json_safe_value(row.get(column))
        records.append(record)
    status = "truncated" if len(removed_index) > len(records) else ""
    return records, status


def _ensure_agent(payload: dict[str, Any], agent: dict[str, Any]) -> None:
    agents = list(payload.get("agents", []) or [])
    agent_id = _agent_id(agent)
    if agent_id and all(_agent_id(existing) != agent_id for existing in agents if isinstance(existing, dict)):
        agents.append(agent)
    payload["agents"] = agents


def _diagram_output_format(path: Path, requested: str | None) -> str:
    if requested:
        output_format = requested.lower().removeprefix(".")
    else:
        output_format = path.suffix.lower().removeprefix(".") or "dot"
    if output_format == "gv":
        return "dot"
    allowed = {"dot", "svg", "png", "pdf"}
    if output_format not in allowed:
        raise ValueError(f"Unsupported provenance diagram format '{output_format}'. Use one of {sorted(allowed)}.")
    return output_format


def _dot_node_style(node: dict[str, Any]) -> dict[str, str]:
    node_type = str(node.get("node_type", ""))
    kind = str(node.get("kind", "")).lower()
    if node_type == "activity":
        fill = "#E88950"
        if str(node.get("status", "")).lower() == "failed":
            fill = "#D95F6A"
        return {"shape": "box", "style": "rounded,filled", "fillcolor": fill, "color": "#8A4A24"}
    if node_type == "agent":
        return {"shape": "ellipse", "style": "filled", "fillcolor": "#88C2D0", "color": "#4C8A98"}
    fill = "#8AD69A"
    if "source" in kind or kind == "file":
        fill = "#B2DF8A"
    if "final" in kind or "managed" in kind:
        fill = "#72C586"
    return {"shape": "ellipse", "style": "filled", "fillcolor": fill, "color": "#4F9A5F"}


def _dot_edge_style(edge: dict[str, Any]) -> dict[str, str]:
    relation = str(edge.get("relation", ""))
    label = {
        "used": "USED",
        "generated": "GENERATED",
        "wasAssociatedWith": "AGENT",
    }.get(relation, relation)
    style = {
        "used": "dashed",
        "generated": "solid",
        "wasAssociatedWith": "dotted",
    }.get(relation, "solid")
    return {"label": label, "style": style}


def _provenance_dot_node_label(node: dict[str, Any], *, max_label_length: int) -> str:
    node_type = str(node.get("node_type", ""))
    if node_type == "activity":
        lines = [str(node.get("label") or node.get("kind") or "activity")]
        if node.get("kind"):
            lines.append(f"kind: {node.get('kind')}")
        if node.get("status"):
            lines.append(f"state: {node.get('status')}")
        row_line = _activity_row_accounting_label(node)
        if row_line:
            lines.append(row_line)
        for label, key in (
            ("used", "used_columns"),
            ("added", "added_columns"),
            ("modified", "modified_columns"),
        ):
            column_line = _activity_column_accounting_label(label, node.get(key))
            if column_line:
                lines.append(column_line)
        return _dot_label_lines(lines, max_label_length=max_label_length)
    if node_type == "agent":
        return _dot_label_lines(
            [str(node.get("name") or node.get("id") or "agent"), str(node.get("role") or "")],
            max_label_length=max_label_length,
        )

    lines = [str(node.get("kind") or "entity"), _shorten_middle(str(node.get("id") or ""), max_label_length)]
    path = node.get("path")
    if path:
        lines.append(Path(str(path)).name)
    metadata = node.get("metadata", {})
    if isinstance(metadata, dict):
        if metadata.get("row_count") is not None:
            lines.append(f"rows: {metadata.get('row_count')}")
        if metadata.get("dataset_id") and str(metadata.get("dataset_id")) not in lines[1]:
            lines.append(str(metadata.get("dataset_id")))
    return _dot_label_lines(lines, max_label_length=max_label_length)


def _dot_label_lines(lines: list[str], *, max_label_length: int) -> str:
    clean = [line for line in (_shorten_middle(str(item), max_label_length) for item in lines) if line]
    return "\n".join(clean)


def _activity_row_accounting_label(node: dict[str, Any]) -> str:
    rows_in = node.get("input_row_count", node.get("row_count_before"))
    rows_out = node.get("output_row_count", node.get("row_count_after"))
    filtered = node.get("filtered_row_count", node.get("removed_row_count"))
    if rows_in is not None and rows_out is not None:
        line = f"rows: {rows_in} -> {rows_out}"
        if filtered not in (None, 0, "0"):
            line = f"{line} ({filtered} filtered)"
        return line
    if rows_out is not None:
        return f"rows: {rows_out}"
    return ""


def _activity_column_accounting_label(label: str, values: Any) -> str:
    if not isinstance(values, list | tuple):
        return ""
    clean = [str(value) for value in values if str(value)]
    if not clean:
        return ""
    return f"{label}: {_summarize_text_items(clean)}"


def _summarize_text_items(values: list[str], *, limit: int = 4) -> str:
    shown = values[:limit]
    suffix = f", +{len(values) - limit}" if len(values) > limit else ""
    return ", ".join(shown) + suffix


def _shorten_middle(value: str, max_length: int) -> str:
    if max_length <= 0 or len(value) <= max_length:
        return value
    if max_length <= 5:
        return value[:max_length]
    keep = max_length - 3
    left = keep // 2
    right = keep - left
    return f"{value[:left]}...{value[-right:]}"


def _dot_attributes(attributes: dict[str, str]) -> str:
    return ", ".join(f'{key}="{_dot_escape(value)}"' for key, value in attributes.items())


def _dot_escape(value: object) -> str:
    return str(value).replace("\\", "\\\\").replace('"', r"\"").replace("\n", r"\n")


def _layout_provenance_nodes(
    graph: dict[str, Any],
    *,
    rankdir: str,
    max_label_length: int,
) -> dict[str, Any]:
    nodes = [node for node in graph.get("nodes", []) or [] if node.get("id")]
    edges = graph.get("edges", []) or []
    node_ids = {str(node.get("id")) for node in nodes}
    layers = {node_id: 0 for node_id in node_ids}
    for _ in range(max(len(nodes), 1)):
        changed = False
        for edge in edges:
            source = str(edge.get("source"))
            target = str(edge.get("target"))
            if source not in layers or target not in layers:
                continue
            next_layer = layers[source] + 1
            if next_layer > layers[target]:
                layers[target] = next_layer
                changed = True
        if not changed:
            break

    grouped: dict[int, list[dict[str, Any]]] = {}
    for node in nodes:
        grouped.setdefault(layers[str(node.get("id"))], []).append(node)
    for layer_nodes in grouped.values():
        layer_nodes.sort(key=_svg_node_sort_key)

    horizontal = rankdir.upper() in {"LR", "RL"}
    margin = 46.0
    title_space = 54.0
    layer_gap = 120.0
    node_gap = 28.0
    positioned: dict[str, dict[str, Any]] = {}
    layer_metrics: dict[int, dict[str, float]] = {}
    for layer, layer_nodes in grouped.items():
        widths: list[float] = []
        heights: list[float] = []
        for node in layer_nodes:
            label = _provenance_dot_node_label(node, max_label_length=max_label_length)
            lines = label.split("\n")
            width = min(300.0, max(150.0, 34.0 + max((len(line) for line in lines), default=0) * 6.0))
            height = max(54.0, 28.0 + len(lines) * 16.0)
            widths.append(width)
            heights.append(height)
        layer_metrics[layer] = {
            "width": sum(widths) + max(len(widths) - 1, 0) * node_gap,
            "height": max(heights, default=54.0),
            "depth": max(widths, default=150.0),
        }

    if horizontal:
        cursor_x = margin
        total_height = max(
            (metric["width"] for metric in layer_metrics.values()),
            default=520.0,
        ) + 2 * margin + title_space
        for layer in sorted(grouped):
            layer_nodes = grouped[layer]
            depth = layer_metrics[layer]["depth"]
            layer_width = layer_metrics[layer]["width"]
            cursor_y = title_space + margin + (total_height - title_space - 2 * margin - layer_width) / 2
            for node in layer_nodes:
                node_id = str(node.get("id"))
                label = _provenance_dot_node_label(node, max_label_length=max_label_length)
                lines = label.split("\n")
                width = min(300.0, max(150.0, 34.0 + max((len(line) for line in lines), default=0) * 6.0))
                height = max(54.0, 28.0 + len(lines) * 16.0)
                positioned[node_id] = {
                    "x": cursor_x + depth / 2,
                    "y": cursor_y + height / 2,
                    "width": width,
                    "height": height,
                    "label": label,
                    "node": node,
                }
                cursor_y += height + node_gap
            cursor_x += depth + layer_gap
        total_width = cursor_x - layer_gap + margin
    else:
        cursor_y = title_space + margin
        total_width = max((metric["width"] for metric in layer_metrics.values()), default=600.0) + 2 * margin
        for layer in sorted(grouped):
            layer_nodes = grouped[layer]
            layer_height = layer_metrics[layer]["height"]
            layer_width = layer_metrics[layer]["width"]
            cursor_x = margin + (total_width - 2 * margin - layer_width) / 2
            for node in layer_nodes:
                node_id = str(node.get("id"))
                label = _provenance_dot_node_label(node, max_label_length=max_label_length)
                lines = label.split("\n")
                width = min(300.0, max(150.0, 34.0 + max((len(line) for line in lines), default=0) * 6.0))
                height = max(54.0, 28.0 + len(lines) * 16.0)
                positioned[node_id] = {
                    "x": cursor_x + width / 2,
                    "y": cursor_y + layer_height / 2,
                    "width": width,
                    "height": height,
                    "label": label,
                    "node": node,
                }
                cursor_x += width + node_gap
            cursor_y += layer_height + layer_gap
        total_height = cursor_y - layer_gap + margin

    return {
        "nodes": positioned,
        "width": max(total_width, 420.0),
        "height": max(total_height, 260.0),
        "horizontal": horizontal,
    }


def _render_provenance_svg(
    graph: dict[str, Any],
    layout: dict[str, Any],
    *,
    title: str | None,
    rankdir: str,
    max_label_length: int,
) -> str:
    width = float(layout["width"])
    height = float(layout["height"])
    nodes = layout["nodes"]
    horizontal = bool(layout["horizontal"])
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" viewBox="0 0 {width:.0f} {height:.0f}" role="img">',
        f"<title>{_svg_escape(title or 'OnePiece provenance')}</title>",
        "<defs>",
        '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">',
        '<path d="M 0 0 L 10 5 L 0 10 z" fill="#303030" />',
        "</marker>",
        "</defs>",
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff" />',
    ]
    if title:
        lines.append(
            f'<text x="{width / 2:.1f}" y="30" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="17" font-weight="700" fill="#222222">{_svg_escape(title)}</text>'
        )

    for edge in graph.get("edges", []) or []:
        source = nodes.get(str(edge.get("source")))
        target = nodes.get(str(edge.get("target")))
        if not source or not target:
            continue
        sx, sy, tx, ty = _svg_edge_endpoints(source, target, horizontal=horizontal)
        style = _dot_edge_style(edge)
        dash = ' stroke-dasharray="7 6"' if style.get("style") == "dashed" else ""
        dash = ' stroke-dasharray="2 6"' if style.get("style") == "dotted" else dash
        lines.append(
            f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="#303030" stroke-width="1.45"{dash} marker-end="url(#arrow)" />'
        )
        label = str(style.get("label", ""))
        if label:
            lx = (sx + tx) / 2
            ly = (sy + ty) / 2 - 6
            lines.append(
                f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#303030">{_svg_escape(label)}</text>'
            )

    for node_id, item in nodes.items():
        node = item["node"]
        style = _dot_node_style(node)
        fill = style.get("fillcolor", "#dddddd")
        stroke = style.get("color", "#555555")
        x = float(item["x"])
        y = float(item["y"])
        width_node = float(item["width"])
        height_node = float(item["height"])
        if style.get("shape") == "box":
            lines.append(
                f'<rect x="{x - width_node / 2:.1f}" y="{y - height_node / 2:.1f}" width="{width_node:.1f}" height="{height_node:.1f}" rx="7" ry="7" fill="{fill}" stroke="{stroke}" stroke-width="1.2" />'
            )
        else:
            lines.append(
                f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{width_node / 2:.1f}" ry="{height_node / 2:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="1.2" />'
            )
        _ = node_id
        label_lines = _provenance_dot_node_label(node, max_label_length=max_label_length).split("\n")
        first_y = y - (len(label_lines) - 1) * 7.5
        for index, label_line in enumerate(label_lines):
            weight = "700" if index == 0 else "400"
            lines.append(
                f'<text x="{x:.1f}" y="{first_y + index * 15:.1f}" text-anchor="middle" dominant-baseline="middle" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="{weight}" fill="#111111">{_svg_escape(label_line)}</text>'
            )
    lines.append("</svg>")
    _ = rankdir
    return "\n".join(lines) + "\n"


def _svg_node_sort_key(node: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(node.get("node_type", "")),
        str(node.get("kind", "")),
        str(node.get("label") or node.get("name") or node.get("id") or ""),
    )


def _svg_edge_endpoints(
    source: dict[str, Any],
    target: dict[str, Any],
    *,
    horizontal: bool,
) -> tuple[float, float, float, float]:
    sx = float(source["x"])
    sy = float(source["y"])
    tx = float(target["x"])
    ty = float(target["y"])
    if horizontal:
        if tx >= sx:
            sx += float(source["width"]) / 2
            tx -= float(target["width"]) / 2
        else:
            sx -= float(source["width"]) / 2
            tx += float(target["width"]) / 2
    elif ty >= sy:
        sy += float(source["height"]) / 2
        ty -= float(target["height"]) / 2
    else:
        sy -= float(source["height"]) / 2
        ty += float(target["height"]) / 2
    return sx, sy, tx, ty


def _svg_escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def _json_safe_operation(operation: dict[str, Any]) -> dict[str, Any]:
    return {str(key): _json_safe_value(value) for key, value in operation.items()}


def _json_safe_value(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe_value(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe_value(item) for item in value]
    return str(value)
