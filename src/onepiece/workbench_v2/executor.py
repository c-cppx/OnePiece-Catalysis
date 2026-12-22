"""Headless, atomic executor for strict DataFrame graphs."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

import pandas as pd

from onepiece.row_identity import ROW_LINEAGE_COLUMN, ROW_UID_COLUMN, add_stable_row_identity

from .frame import (
    INPUT_SCHEMA_ALIGNMENT_VERSION,
    ROW_LINEAGE_VERSION,
    OnePieceDataFrame,
    OnePieceFrameMetadata,
    align_input_columns,
    as_onepiece_frame,
)
from .graph import DataFrameEdge, DataFrameGraph
from .operations import DataFrameOperationRegistry


@dataclass(frozen=True, slots=True)
class ExecutionRecord:
    id: str
    edge_id: str
    operation_id: str
    input_revisions: tuple[str, ...]
    output_revision: str
    input_rows: tuple[int, ...]
    output_rows: int
    added_columns: tuple[str, ...]
    removed_columns: tuple[str, ...]
    modified_columns: tuple[str, ...]
    started_at: str
    finished_at: str
    execution_key: str


ExecutionEventSink = Callable[[str, object], None]
FrameCheckpointSink = Callable[[str, OnePieceDataFrame], None]
FrameLoader = Callable[[str], pd.DataFrame]


class DataFrameExecutor:
    """Executes only registered DataFrame operations and publishes atomically."""

    def __init__(
        self,
        registry: DataFrameOperationRegistry,
        *,
        frame_loader: FrameLoader | None = None,
    ) -> None:
        self.registry = registry
        self.frame_loader = frame_loader
        self.frames: dict[str, OnePieceDataFrame] = {}
        self.records: dict[str, ExecutionRecord] = {}

    def set_root(self, node_id: str, frame: pd.DataFrame) -> None:
        root = pd.DataFrame(as_onepiece_frame(frame, copy=True)).copy()
        if ROW_UID_COLUMN not in root or ROW_LINEAGE_COLUMN not in root:
            root, _report = add_stable_row_identity(root, dataset_id=node_id)
        self.frames[node_id] = as_onepiece_frame(root, copy=True)

    def restore_frame(self, node_id: str, frame: pd.DataFrame) -> None:
        """Restore a previously materialized frame without claiming execution.

        Restored frames remain display-only unless ``execute_all`` receives a
        matching content-addressed materialization key and explicitly lists the
        node as reusable. An unverified restored frame never suppresses work.
        """

        self.frames[node_id] = as_onepiece_frame(frame, copy=True)

    def execute_all(
        self,
        graph: DataFrameGraph,
        *,
        target_node: str | None = None,
        event_sink: ExecutionEventSink | None = None,
        checkpoint_sink: FrameCheckpointSink | None = None,
        evict_consumed: bool = False,
        retain_nodes: set[str] | None = None,
        materialization_keys: Mapping[str, str] | None = None,
        reusable_nodes: set[str] | None = None,
    ) -> Mapping[str, OnePieceDataFrame]:
        ordered = (
            graph.upstream_edges(target_node, self.registry)
            if target_node is not None
            else graph.topological_edges(self.registry)
        )
        missing_roots = [
            node_id
            for node_id, node in graph.nodes.items()
            if node.is_root and node_id not in self.frames
        ]
        if missing_roots:
            raise ValueError(f"Root DataFrames are not materialized: {missing_roots}")
        retained = set(retain_nodes or ())
        retained.update(node_id for node_id, node in graph.nodes.items() if node.is_root)
        remaining_consumers = Counter(
            source_node for edge in ordered for source_node in edge.source_nodes
        )
        reusable = set(reusable_nodes or ())
        for edge in ordered:
            expected_materialization_key = (
                materialization_keys.get(edge.target_node)
                if materialization_keys is not None
                else None
            )
            if (
                expected_materialization_key is not None
                and edge.target_node in reusable
            ):
                if event_sink:
                    event_sink("edge_skipped", edge)
            else:
                self.execute_edge(
                    edge,
                    event_sink=event_sink,
                    checkpoint_sink=checkpoint_sink,
                )
            if evict_consumed:
                for source_node in edge.source_nodes:
                    remaining_consumers[source_node] -= 1
                    if remaining_consumers[source_node] <= 0 and source_node not in retained:
                        self.frames.pop(source_node, None)
        return dict(self.frames)

    def execute_edge(
        self,
        edge: DataFrameEdge,
        *,
        event_sink: ExecutionEventSink | None = None,
        checkpoint_sink: FrameCheckpointSink | None = None,
    ) -> OnePieceDataFrame:
        spec = self.registry.get(edge.operation_id)
        spec.validate(len(edge.source_nodes), edge.parameters)
        missing_inputs = [node_id for node_id in edge.source_nodes if node_id not in self.frames]
        if missing_inputs and self.frame_loader is not None:
            for node_id in missing_inputs:
                self.restore_frame(node_id, self.frame_loader(node_id))
        try:
            source_inputs = tuple(self.frames[node_id] for node_id in edge.source_nodes)
        except KeyError as exc:
            raise ValueError(f"Input DataFrame {exc.args[0]!r} is not materialized") from exc
        inputs = align_input_columns(source_inputs)
        execution_key = hashlib.sha256(
            json.dumps(
                {
                    "operation": spec.id,
                    "implementation_version": spec.implementation_version,
                    "row_lineage_version": ROW_LINEAGE_VERSION,
                    "input_schema_alignment_version": (
                        INPUT_SCHEMA_ALIGNMENT_VERSION
                        if len(source_inputs) > 1
                        else None
                    ),
                    "parameters": edge.parameters,
                    "input_revisions": [
                        frame.onepiece_meta.revision_id for frame in source_inputs
                    ],
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        existing_record = self.records.get(edge.id)
        existing_frame = self.frames.get(edge.target_node)
        if (
            existing_record is not None
            and existing_frame is not None
            and existing_record.execution_key == execution_key
            and existing_record.output_revision == existing_frame.onepiece_meta.revision_id
        ):
            if event_sink:
                event_sink("edge_skipped", existing_record)
            if checkpoint_sink:
                checkpoint_sink(edge.target_node, existing_frame)
            return existing_frame
        snapshots = tuple(pd.DataFrame(frame.copy(deep=True)) for frame in inputs)
        started = datetime.now(timezone.utc).isoformat()
        if event_sink:
            event_sink("edge_started", edge)
        raw_result = spec.function(inputs, edge.parameters)
        if not isinstance(raw_result, pd.DataFrame):
            raise TypeError(f"Operation {edge.operation_id!r} did not return a DataFrame")
        raw_result = _attach_row_lineage(
            raw_result,
            inputs,
            operation_id=edge.operation_id,
            parameters=edge.parameters,
            execution_key=execution_key,
        )
        for position, (before, after) in enumerate(zip(snapshots, inputs, strict=True)):
            try:
                pd.testing.assert_frame_equal(before, pd.DataFrame(after), check_exact=True)
            except AssertionError as exc:
                raise RuntimeError(
                    f"Operation {edge.operation_id!r} mutated input DataFrame {position}"
                ) from exc

        record_id = uuid4().hex
        parent_revisions = tuple(frame.onepiece_meta.revision_id for frame in inputs)
        base_meta = inputs[0].onepiece_meta if inputs else OnePieceFrameMetadata()
        metadata = base_meta.next_revision(parents=parent_revisions, provenance_id=record_id)
        result = as_onepiece_frame(raw_result, metadata=metadata)
        before_columns = set(map(str, inputs[0].columns)) if inputs else set()
        after_columns = set(map(str, result.columns))
        shared = before_columns & after_columns
        modified = tuple(
            column for column in sorted(shared) if not inputs[0][column].equals(result[column])
        )
        record = ExecutionRecord(
            id=record_id,
            edge_id=edge.id,
            operation_id=edge.operation_id,
            input_revisions=parent_revisions,
            output_revision=result.onepiece_meta.revision_id,
            input_rows=tuple(len(frame) for frame in inputs),
            output_rows=len(result),
            added_columns=tuple(sorted(after_columns - before_columns)),
            removed_columns=tuple(sorted(before_columns - after_columns)),
            modified_columns=modified,
            started_at=started,
            finished_at=datetime.now(timezone.utc).isoformat(),
            execution_key=execution_key,
        )
        # Publication is deliberately last: failures leave the previous target intact.
        self.frames[edge.target_node] = result
        self.records[edge.id] = record
        if event_sink:
            event_sink("edge_materialized", record)
        if checkpoint_sink:
            checkpoint_sink(edge.target_node, result)
        if event_sink:
            event_sink("edge_finished", record)
        return result


def _lineage_values(row: pd.Series) -> tuple[str, ...]:
    value = row.get(ROW_LINEAGE_COLUMN, ())
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (list, tuple, set)):
        return tuple(dict.fromkeys(map(str, value)))
    return ()


def _attach_row_lineage(
    result: pd.DataFrame,
    inputs: tuple[OnePieceDataFrame, ...],
    *,
    operation_id: str,
    parameters: Mapping[str, object],
    execution_key: str,
) -> pd.DataFrame:
    """Preserve row lineage and add declared reference dependencies."""

    output = result.copy()
    name_lookups: list[dict[str, list[pd.Series]]] = []
    for frame in inputs:
        lookup: dict[str, list[pd.Series]] = {}
        if "Name" in frame:
            for _, row in frame.iterrows():
                lookup.setdefault(str(row.get("Name")), []).append(row)
        name_lookups.append(lookup)

    elemental_operations = {
        "energy.bulk_alloy_formation",
        "energy.bulk_alloy_free_energy",
    }
    reference_operation = operation_id == "energy.reference_alloy_free_energy"
    reference_column = str(parameters.get("reference_name_column", "surface_reference_name"))
    count_columns = dict(
        parameters.get("count_columns")
        or {element: element for element in ("Cu", "Ni", "Zn", "Ga")}
    )
    lineages: list[tuple[str, ...]] = []
    row_uids: list[str] = []
    for position, (_, row) in enumerate(output.iterrows()):
        lineage = list(_lineage_values(row))
        name = str(row.get("Name"))
        if not lineage:
            for lookup in name_lookups:
                for source in lookup.get(name, ()):
                    lineage.extend(_lineage_values(source))
        if operation_id in elemental_operations and len(inputs) >= 2:
            elemental_lookup = name_lookups[1]
            for element, column in count_columns.items():
                count = pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
                if pd.notna(count) and float(count) != 0.0:
                    for reference in elemental_lookup.get(str(element), ()):
                        lineage.extend(_lineage_values(reference))
        elif reference_operation:
            references_index = 1 if len(inputs) > 2 else 0
            elemental_index = 2 if len(inputs) > 2 else 1
            reference_name = str(row.get(reference_column, ""))
            if reference_name:
                matched_references = name_lookups[references_index].get(reference_name, ())
                for reference in matched_references:
                    lineage.extend(_lineage_values(reference))
                reference = matched_references[0] if len(matched_references) == 1 else None
            else:
                reference = None
            elemental_lookup = name_lookups[elemental_index]
            if reference is not None:
                for element, column in count_columns.items():
                    row_count = pd.to_numeric(
                        pd.Series([row.get(column)]), errors="coerce"
                    ).iloc[0]
                    reference_count = pd.to_numeric(
                        pd.Series([reference.get(column)]), errors="coerce"
                    ).iloc[0]
                    delta = (0.0 if pd.isna(row_count) else float(row_count)) - (
                        0.0 if pd.isna(reference_count) else float(reference_count)
                    )
                    if delta != 0.0:
                        for elemental in elemental_lookup.get(str(element), ()):
                            lineage.extend(_lineage_values(elemental))
        lineage_tuple = tuple(dict.fromkeys(lineage))
        lineages.append(lineage_tuple)
        existing_uid = row.get(ROW_UID_COLUMN)
        row_uids.append(
            str(existing_uid)
            if existing_uid is not None and not pd.isna(existing_uid)
            else hashlib.sha256(
                f"{execution_key}:{position}:{name}".encode()
            ).hexdigest()[:24]
        )
    output[ROW_UID_COLUMN] = row_uids
    output[ROW_LINEAGE_COLUMN] = lineages
    return output
