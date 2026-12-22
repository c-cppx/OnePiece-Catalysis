"""Strict DataFrame-native workflow core for OnePiece Studio V2."""

from .access import FrameAccess, FrameColumn, FrameHandle, FrameSlice, FrameSummary
from .canvas_layout import LayeredCanvasLayout, layered_canvas_layout, workflow_networkx_graph
from .executor import DataFrameExecutor, ExecutionRecord
from .frame import (
    OnePieceDataFrame,
    OnePieceFrame,
    OnePieceFrameMetadata,
    align_input_columns,
    as_onepiece_frame,
)
from .graph import (
    DataFrameEdge,
    DataFrameGraph,
    DataFrameNode,
    GraphValidationError,
    ValidationIssue,
    ViewSpec,
)
from .materializations import ColumnProfile, MaterializationStore
from .migration import V1MigrationResult, migrate_v1_graph
from .operations import (
    OPERATION_CATEGORY_ORDER,
    DataFrameOperationRegistry,
    OperationGuidance,
    OperationSpec,
    default_operation_registry,
    onepiece_operation_registry,
    operation_guidance,
)
from .persistence import (
    graph_from_v2_payload,
    materialization_fingerprint,
    materialization_keys,
    read_asset_manifest,
    view_materialization_keys,
    write_asset_manifest,
)
from .prepared_rendering import PreparedViewRenderService
from .queries import FrameQueryService
from .rendering import (
    DEFAULT_PHASE_EXPRESSION_COLUMNS,
    REACTION_DIAGRAM_VIEW_DEFAULTS,
    DEFAULT_VIEW_COLUMNS,
    DEFAULT_XY_X_COLUMNS,
    ViewRenderService,
)
from .session import WorkspaceSession
from .trace import EdgeTrace, GraphTrace, NodeTrace, build_graph_trace

__all__ = [
    "DataFrameEdge",
    "DEFAULT_VIEW_COLUMNS",
    "DEFAULT_PHASE_EXPRESSION_COLUMNS",
    "REACTION_DIAGRAM_VIEW_DEFAULTS",
    "DEFAULT_XY_X_COLUMNS",
    "DataFrameExecutor",
    "DataFrameGraph",
    "DataFrameNode",
    "DataFrameOperationRegistry",
    "EdgeTrace",
    "ExecutionRecord",
    "FrameAccess",
    "FrameColumn",
    "FrameHandle",
    "FrameSlice",
    "FrameSummary",
    "FrameQueryService",
    "ColumnProfile",
    "MaterializationStore",
    "GraphTrace",
    "LayeredCanvasLayout",
    "layered_canvas_layout",
    "workflow_networkx_graph",
    "GraphValidationError",
    "NodeTrace",
    "OnePieceDataFrame",
    "OnePieceFrame",
    "OnePieceFrameMetadata",
    "OperationSpec",
    "PreparedViewRenderService",
    "OperationGuidance",
    "OPERATION_CATEGORY_ORDER",
    "V1MigrationResult",
    "ValidationIssue",
    "ViewSpec",
    "as_onepiece_frame",
    "align_input_columns",
    "build_graph_trace",
    "default_operation_registry",
    "graph_from_v2_payload",
    "materialization_fingerprint",
    "materialization_keys",
    "read_asset_manifest",
    "view_materialization_keys",
    "write_asset_manifest",
    "WorkspaceSession",
    "ViewRenderService",
    "migrate_v1_graph",
    "onepiece_operation_registry",
    "operation_guidance",
]
