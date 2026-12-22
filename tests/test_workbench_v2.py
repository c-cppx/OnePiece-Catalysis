from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest
from ase import Atoms

from onepiece.workbench_v2 import (
    DataFrameEdge,
    DataFrameExecutor,
    DataFrameGraph,
    DataFrameNode,
    FrameAccess,
    FrameQueryService,
    GraphValidationError,
    MaterializationStore,
    OnePieceDataFrame,
    OnePieceFrame,
    OperationSpec,
    ViewSpec,
    WorkspaceSession,
    align_input_columns,
    as_onepiece_frame,
    build_graph_trace,
    default_operation_registry,
    graph_from_v2_payload,
    materialization_fingerprint,
    materialization_keys,
    migrate_v1_graph,
    onepiece_operation_registry,
    operation_guidance,
    read_asset_manifest,
    view_materialization_keys,
    write_asset_manifest,
)
from onepiece.workbench_v2.rpc import DisplayRpcServer


def test_operation_guidance_declares_generated_column_prerequisites() -> None:
    guidance = operation_guidance("charges.element_average_bader_by_coordinates")

    assert guidance.required_columns == (
        ("struc", "acf_coordinates_A", "integrated_electron_populations", "charge_source_used"),
    )
    assert guidance.prerequisite_operations == ("charges.materialize_acf",)
    assert guidance.default_parameters["structure_column"] == "struc"


def test_frame_access_exposes_handles_and_revision_checked_slices(
    tmp_path,
) -> None:
    executor = DataFrameExecutor(default_operation_registry())
    executor.set_root(
        "source",
        pd.DataFrame({"value": range(1200), "label": [f"row-{i}" for i in range(1200)]}),
    )
    access = FrameAccess(executor)

    summary = access.summary("source")
    handle = access.handle("source")

    assert summary is not None
    assert summary.row_count == 1200
    assert summary.column_count == 3
    assert handle is not None
    assert access.handle("source") is handle
    assert handle.row_count == 1200
    assert handle.column_count == 3  # canonical Name identity plus the two source columns
    assert tuple(column.name for column in handle.columns) == ("Name", "value", "label")
    window = access.slice("source", revision_id=handle.revision_id, row_start=100, row_count=25)
    assert window.row_start == 100
    assert window.row_stop == 125
    assert window.total_rows == 1200
    assert window.source_total_rows == 1200
    assert window.columns == ("Name", "value", "label")
    assert len(window.values) == 25
    assert window.values[0][1:] == (100, "row-100")

    with pytest.raises(ValueError, match="Stale DataFrame revision"):
        access.slice("source", revision_id="old", row_count=1)
    with pytest.raises(ValueError, match="row_count must be between"):
        access.slice("source", revision_id=handle.revision_id, row_count=1001)

    filtered = access.slice(
        "source",
        revision_id=handle.revision_id,
        row_count=10,
        sort_keys=(("value", False),),
        contains_filter=("label", "row-11"),
    )
    assert filtered.source_total_rows == 1200
    assert filtered.total_rows == 111
    assert filtered.values[0][1:] == (1199, "row-1199")

    target = tmp_path / "source.csv"
    assert access.export("source", target) == 1200
    assert target.read_text(encoding="utf-8").startswith("__onepiece_name__,Name,value,label")

    executor.set_root("source", pd.DataFrame({"value": [99], "label": ["new"]}))
    replacement = access.handle("source")
    assert replacement is not None
    assert replacement is not handle
    assert replacement.revision_id != handle.revision_id


def test_frame_access_exports_unique_graph_base_calculations(tmp_path) -> None:
    executor = DataFrameExecutor(default_operation_registry())
    first = Atoms("Cu", positions=[(0, 0, 0)], cell=[4, 4, 4], pbc=True)
    second = Atoms("Zn", positions=[(0, 0, 0)], cell=[4, 4, 4], pbc=True)
    authority = pd.DataFrame(
        {
            "Name": ["Cu-raw", "Zn-raw"],
            "E": [-3.0, -1.0],
            "Path": [str(tmp_path / "cu"), str(tmp_path / "zn")],
            "struc": [first, second],
        }
    )
    executor.set_root("all_data", authority)
    identified = pd.DataFrame(executor.frames["all_data"])
    executor.set_root("facet_a", identified.iloc[[0]])
    executor.set_root("facet_b", pd.concat([identified, identified.iloc[[0]]]))
    access = FrameAccess(executor)

    result = access.export_graph_base_data(
        "saved_graph",
        ("facet_a", "facet_b"),
        tmp_path / "base_data",
        ("all_data",),
    )
    exported = pd.read_csv(tmp_path / "base_data" / "node_export.csv", sep="\t")

    assert result.row_count == 2
    assert result.contcar_count == 2
    assert exported[["Name", "E"]].to_dict("records") == [
        {"Name": "Cu-raw", "E": -3.0},
        {"Name": "Zn-raw", "E": -1.0},
    ]
    assert sorted(path.name for path in (tmp_path / "base_data" / "structures").iterdir()) == [
        "Cu-raw_CONTCAR",
        "Zn-raw_CONTCAR",
    ]


def test_graph_base_export_resolves_hidden_transitive_row_lineage(tmp_path) -> None:
    from onepiece.row_identity import ROW_LINEAGE_COLUMN, ROW_UID_COLUMN

    executor = DataFrameExecutor(default_operation_registry())
    authority = pd.DataFrame(
        {
            "Name": ["Cu-bulk", "gasphases-H2"],
            "E": [-12.0, -6.0],
            "struc": [
                Atoms("Cu", cell=[4, 4, 4], pbc=True),
                Atoms("H2", cell=[8, 8, 8], pbc=True),
            ],
        }
    )
    executor.set_root("all_data", authority)
    root = executor.frames["all_data"]
    executor.restore_frame(
        "derived",
        pd.DataFrame(
            {
                "Name": ["derived-energy"],
                "E": [-3.0],
                ROW_LINEAGE_COLUMN: [tuple(root[ROW_UID_COLUMN])],
            }
        ),
    )
    access = FrameAccess(executor)

    result = access.export_graph_base_data(
        "graph",
        ("derived",),
        tmp_path / "lineage",
        ("all_data",),
    )
    exported = pd.read_csv(tmp_path / "lineage" / "node_export.csv", sep="\t")

    assert result.row_count == 2
    assert exported["Name"].tolist() == ["Cu-bulk", "gasphases-H2"]
    assert all(
        not column.name.startswith("__onepiece_") for column in access.handle("all_data").columns
    )


def test_disk_materialization_serves_slices_profiles_and_survives_eviction(
    tmp_path,
) -> None:
    from ase import Atoms

    executor = DataFrameExecutor(default_operation_registry())
    executor.set_root(
        "source",
        pd.DataFrame(
            {
                "value": [3.0, 1.0, 2.0],
                "structure": [Atoms("H2"), Atoms("O2"), Atoms("N2")],
            }
        ),
    )
    store = MaterializationStore(tmp_path / "materializations")
    access = FrameAccess(executor, store=store)
    handle = access.publish("source")
    assert handle is not None
    assert access.evict("source")
    assert "source" not in executor.frames

    restored_handle = access.handle("source")
    assert restored_handle == handle
    window = access.slice(
        "source",
        revision_id=handle.revision_id,
        row_start=0,
        row_count=2,
        sort_keys=(("value", True),),
    )
    assert [row[1] for row in window.values] == [1.0, 2.0]
    assert window.values[0][2] == "O2 · 2 atoms"
    profile = access.profile("source", "value")
    assert profile.row_count == 3
    assert profile.unique_count == 3
    assert profile.minimum == 1.0
    assert profile.maximum == 3.0


def test_frame_access_enforces_lru_memory_budget(tmp_path) -> None:
    executor = DataFrameExecutor(default_operation_registry())
    executor.set_root("keep", pd.DataFrame({"value": range(100)}))
    executor.set_root("old", pd.DataFrame({"value": range(100)}))
    executor.set_root("new", pd.DataFrame({"value": range(100)}))
    access = FrameAccess(executor, store=MaterializationStore(tmp_path / "materializations"))
    access.handle("old")
    access.handle("new")

    evicted = access.enforce_memory_budget(1, retained_nodes={"keep", "new"})

    assert evicted == ("old",)
    assert "old" not in executor.frames
    assert access.handle("old") is not None
    assert {"keep", "new"} <= executor.frames.keys()


def test_frame_query_service_supersedes_stale_slice_requests() -> None:
    executor = DataFrameExecutor(default_operation_registry())
    executor.set_root("source", pd.DataFrame({"value": range(20)}))
    access = FrameAccess(executor)
    handle = access.handle("source")
    assert handle is not None
    queries = FrameQueryService(access, workers=1)
    try:
        first_id, _first = queries.submit_slice(
            "table",
            node_id="source",
            revision_id=handle.revision_id,
            row_start=0,
            row_count=5,
        )
        second_id, second = queries.submit_slice(
            "table",
            node_id="source",
            revision_id=handle.revision_id,
            row_start=10,
            row_count=5,
        )
        assert not queries.is_current("table", first_id)
        assert queries.is_current("table", second_id)
        assert second.result(timeout=5).row_start == 10
    finally:
        queries.shutdown()


def test_every_derived_frame_is_a_onepiece_dataframe() -> None:
    registry = default_operation_registry()
    graph = DataFrameGraph(
        nodes={
            "source": DataFrameNode("source", "Source", is_root=True),
            "filtered": DataFrameNode("filtered", "Filtered"),
            "calculated": DataFrameNode("calculated", "Calculated"),
        },
        edges={
            "filter": DataFrameEdge(
                "filter", ("source",), "filtered", "rows.filter", {"expression": "A >= 2"}
            ),
            "calculate": DataFrameEdge(
                "calculate",
                ("filtered",),
                "calculated",
                "columns.calculate",
                {"expressions": {"C": "A + B"}},
            ),
        },
    )
    executor = DataFrameExecutor(registry)
    source = pd.DataFrame({"A": [1, 2, 3], "B": [10, 20, 30]})
    executor.set_root("source", source)

    frames = executor.execute_all(graph)

    assert all(isinstance(frame, OnePieceDataFrame) for frame in frames.values())
    assert frames["calculated"]["C"].tolist() == [22, 33]
    pd.testing.assert_frame_equal(source, pd.DataFrame({"A": [1, 2, 3], "B": [10, 20, 30]}))
    assert OnePieceDataFrame is OnePieceFrame


def test_operation_specs_expose_user_facing_task_categories() -> None:
    registry = onepiece_operation_registry()

    assert registry.get("frames.merge").category == "Table operations"
    assert (
        registry.get("structures.element_average_gcn").category
        == "Structures and atomic properties"
    )
    assert registry.get("references.elemental_energies").category == "References"
    assert registry.get("energy.bulk_alloy_formation").category == "Energies and thermochemistry"
    assert registry.get("adsorption.calculate_total").category == "Adsorption workflows"
    assert registry.get("phase_workspace.selection_columns").category == "Phase diagrams"
    assert registry.get("plot.prepare_waterfall_levels").category == "Plot-data preparation"
    assert registry.get("frame.validate").category == "Validation"


def test_atom_frame_multiindex_survives_v2_and_selected_value_returns_calculation_frame() -> None:
    registry = onepiece_operation_registry()
    graph = DataFrameGraph(
        nodes={
            "calculations": DataFrameNode("calculations", "Calculation Frame", is_root=True),
            "atoms": DataFrameNode("atoms", "Atom Frame"),
            "selected": DataFrameNode("selected", "Selected atom value"),
        },
        edges={
            "make_atoms": DataFrameEdge(
                "make_atoms",
                ("calculations",),
                "atoms",
                "structures.atom_table",
                {"structure_column": "struc"},
            ),
            "select_atom": DataFrameEdge(
                "select_atom",
                ("atoms",),
                "selected",
                "atoms.select_value",
                {"atom_index": 1, "column": "atomic_charge_e"},
            ),
        },
    )
    source = pd.DataFrame(
        {
            "Name": ["calc-a", "calc-b"],
            "struc": [
                Atoms("CuNi", positions=[(0, 0, 0), (1, 0, 0)]),
                Atoms("CuNi", positions=[(0, 0, 0), (1, 0, 0)]),
            ],
            "atomic_charges": [[0.1, 0.2], [-0.1, -0.2]],
        }
    )
    executor = DataFrameExecutor(registry)
    executor.set_root("calculations", source)

    frames = executor.execute_all(graph)

    assert isinstance(frames["atoms"].index, pd.MultiIndex)
    assert frames["atoms"].index.names == ["__onepiece_name__", "atom_index"]
    assert frames["atoms"].loc[("calc-a", 1), "atomic_charge_e"] == 0.2
    assert not isinstance(frames["selected"].index, pd.MultiIndex)
    assert frames["selected"].index.name == "__onepiece_name__"
    assert frames["selected"].loc["calc-b", "atom_1_atomic_charge_e"] == -0.2


def test_atom_frame_keeps_declared_all_missing_atomic_property_columns() -> None:
    atom_frame = pd.DataFrame(
        {
            "Name": ["calc-a"],
            "atom_index": [0],
            "atomic_charge_e": [0.1],
            "atomic_magnetic_moment_muB": [float("nan")],
        }
    ).set_index(["Name", "atom_index"], drop=False)

    result = as_onepiece_frame(atom_frame)

    assert "atomic_magnetic_moment_muB" in result.columns
    assert pd.isna(result.iloc[0]["atomic_magnetic_moment_muB"])


def test_each_root_accepts_only_one_atom_frame() -> None:
    registry = onepiece_operation_registry()
    graph = DataFrameGraph(
        nodes={
            "root": DataFrameNode("root", "Root", is_root=True),
            "atoms_a": DataFrameNode("atoms_a", "Atoms A"),
            "atoms_b": DataFrameNode("atoms_b", "Atoms B"),
        },
        edges={
            "atoms_a": DataFrameEdge("atoms_a", ("root",), "atoms_a", "structures.atom_table", {}),
            "atoms_b": DataFrameEdge("atoms_b", ("root",), "atoms_b", "structures.atom_table", {}),
        },
    )

    with pytest.raises(GraphValidationError) as caught:
        graph.validate(registry)

    assert any(issue.code == "atom_frame.duplicate_for_root" for issue in caught.value.issues)


def test_execute_all_can_stop_at_selected_dataframe() -> None:
    registry = default_operation_registry()
    graph = DataFrameGraph(
        nodes={
            "source": DataFrameNode("source", "Source", is_root=True),
            "middle": DataFrameNode("middle", "Middle"),
            "result": DataFrameNode("result", "Result"),
            "branch": DataFrameNode("branch", "Branch"),
        },
        edges={
            "first": DataFrameEdge(
                "first", ("source",), "middle", "rows.filter", {"expression": "A >= 2"}
            ),
            "second": DataFrameEdge(
                "second", ("middle",), "result", "rows.filter", {"expression": "A >= 3"}
            ),
            "branch_edge": DataFrameEdge(
                "branch_edge", ("source",), "branch", "rows.filter", {"expression": "A <= 2"}
            ),
        },
    )
    executor = DataFrameExecutor(registry)
    executor.set_root("source", pd.DataFrame({"A": [1, 2, 3]}))

    frames = executor.execute_all(graph, target_node="middle")

    assert set(frames) == {"source", "middle"}
    assert frames["middle"]["A"].tolist() == [2, 3]
    assert [edge.id for edge in graph.upstream_edges("result", registry)] == [
        "first",
        "second",
    ]


def test_merge_and_groupby_are_normalized_to_subclass() -> None:
    registry = default_operation_registry()
    graph = DataFrameGraph(
        nodes={
            "left": DataFrameNode("left", "Left", is_root=True),
            "right": DataFrameNode("right", "Right", is_root=True),
            "merged": DataFrameNode("merged", "Merged"),
            "summary": DataFrameNode("summary", "Summary"),
        },
        edges={
            "merge": DataFrameEdge(
                "merge",
                ("left", "right"),
                "merged",
                "frames.merge",
                {"on": "id", "how": "left", "validate": "many_to_one"},
            ),
            "group": DataFrameEdge(
                "group",
                ("merged",),
                "summary",
                "group.aggregate",
                {"by": ["kind"], "aggregations": {"value": "sum"}},
            ),
        },
    )
    executor = DataFrameExecutor(registry)
    executor.set_root("left", pd.DataFrame({"id": [1, 2], "value": [3.0, 4.0]}))
    executor.set_root("right", pd.DataFrame({"id": [1, 2], "kind": ["a", "a"]}))

    frames = executor.execute_all(graph)

    assert isinstance(frames["merged"], OnePieceDataFrame)
    assert isinstance(frames["summary"], OnePieceDataFrame)
    assert frames["summary"][["kind", "value"]].to_dict("records") == [{"kind": "a", "value": 7.0}]
    assert frames["summary"].index.tolist() == frames["summary"]["Name"].tolist()


def test_execute_all_can_evict_consumed_intermediate_frames() -> None:
    registry = onepiece_operation_registry()
    graph = DataFrameGraph(
        nodes={
            "source": DataFrameNode("source", "Source", is_root=True),
            "middle": DataFrameNode("middle", "Middle"),
            "result": DataFrameNode("result", "Result"),
        },
        edges={
            "first": DataFrameEdge(
                "first",
                ("source",),
                "middle",
                "columns.calculate",
                {"expressions": {"B": "A + 1"}},
            ),
            "second": DataFrameEdge(
                "second",
                ("middle",),
                "result",
                "columns.calculate",
                {"expressions": {"C": "B + 1"}},
            ),
        },
    )
    executor = DataFrameExecutor(registry)
    executor.set_root("source", pd.DataFrame({"A": [1]}))

    frames = executor.execute_all(graph, evict_consumed=True)

    assert set(frames) == {"source", "result"}
    assert frames["result"]["C"].tolist() == [3]


def test_layer_count_operation_version_invalidates_legacy_materializations() -> None:
    spec = onepiece_operation_registry().get("structures.layer_count")

    assert spec.implementation_version == "2"


def test_in_plane_alloy_symmetry_operation_has_ui_defaults() -> None:
    spec = onepiece_operation_registry().get("structures.in_plane_alloy_symmetry")

    assert spec.title == "Classify in-plane alloy symmetry"
    assert spec.minimum_inputs == 1
    assert spec.maximum_inputs == 1


def test_v2_normalizes_all_missing_columns_and_concatenates_mismatched_schemas() -> None:
    registry = default_operation_registry()
    graph = DataFrameGraph(
        nodes={
            "left": DataFrameNode("left", "Left", is_root=True),
            "right": DataFrameNode("right", "Right", is_root=True),
            "combined": DataFrameNode("combined", "Combined"),
        },
        edges={
            "concat": DataFrameEdge("concat", ("left", "right"), "combined", "frames.concat", {})
        },
    )
    executor = DataFrameExecutor(registry)
    executor.set_root("left", pd.DataFrame({"id": [1], "left_value": [10], "empty": [pd.NA]}))
    executor.set_root("right", pd.DataFrame({"id": [2], "right_value": [20]}))

    frames = executor.execute_all(graph)

    assert "empty" not in frames["left"]
    assert [
        column for column in frames["combined"].columns if not str(column).startswith("__onepiece_")
    ] == ["Name", "id", "left_value", "right_value"]
    assert frames["combined"].iloc[0]["left_value"] == 10
    assert frames["combined"].iloc[1]["right_value"] == 20


def test_v2_merge_accepts_different_non_key_columns() -> None:
    registry = default_operation_registry()
    spec = registry.get("frames.merge")
    left = as_onepiece_frame(pd.DataFrame({"id": [1], "left_value": [10]}))
    right = as_onepiece_frame(pd.DataFrame({"id": [1], "right_value": [20]}))

    result = spec.function((left, right), {"on": "id", "how": "inner"})

    assert result[["id", "left_value", "right_value"]].to_dict("records") == [
        {"id": 1, "left_value": 10, "right_value": 20}
    ]


def test_multi_input_edges_align_missing_columns_before_operation() -> None:
    registry = default_operation_registry()

    def inspect_aligned(inputs, _parameters):
        left, right = inputs
        assert [column for column in left.columns if not str(column).startswith("__onepiece_")] == [
            "Name",
            "id",
            "left_value",
            "right_value",
        ]
        assert [
            column for column in right.columns if not str(column).startswith("__onepiece_")
        ] == ["Name", "id", "left_value", "right_value"]
        assert pd.isna(left.iloc[0]["right_value"])
        assert pd.isna(right.iloc[0]["left_value"])
        return pd.concat(inputs, ignore_index=True)

    registry.register(
        OperationSpec("test.aligned", "Inspect aligned inputs", inspect_aligned, 2, 2)
    )
    graph = DataFrameGraph(
        nodes={
            "left": DataFrameNode("left", "Left", is_root=True),
            "right": DataFrameNode("right", "Right", is_root=True),
            "result": DataFrameNode("result", "Result"),
        },
        edges={"align": DataFrameEdge("align", ("left", "right"), "result", "test.aligned", {})},
    )
    executor = DataFrameExecutor(registry)
    executor.set_root("left", pd.DataFrame({"id": [1], "left_value": [10]}))
    executor.set_root("right", pd.DataFrame({"id": [2], "right_value": [20]}))

    result = executor.execute_all(graph)["result"]

    assert [column for column in result.columns if not str(column).startswith("__onepiece_")] == [
        "Name",
        "id",
        "left_value",
        "right_value",
    ]
    assert [
        column
        for column in executor.frames["left"].columns
        if not str(column).startswith("__onepiece_")
    ] == ["Name", "id", "left_value"]
    assert [
        column
        for column in executor.frames["right"].columns
        if not str(column).startswith("__onepiece_")
    ] == ["Name", "id", "right_value"]


def test_align_input_columns_leaves_single_input_unchanged() -> None:
    frame = as_onepiece_frame(pd.DataFrame({"id": [1]}))

    assert align_input_columns((frame,)) == (frame,)


def test_executor_reconstructs_missing_source_with_lazy_loader() -> None:
    registry = default_operation_registry()
    requested: list[str] = []

    def load(node_id: str) -> pd.DataFrame:
        requested.append(node_id)
        return pd.DataFrame({"Name": ["path-a"], "A": [2]})

    executor = DataFrameExecutor(registry, frame_loader=load)
    edge = DataFrameEdge(
        "calculate",
        ("cached",),
        "result",
        "columns.calculate",
        {"expressions": {"B": "A + 1"}},
    )

    result = executor.execute_edge(edge)

    assert requested == ["cached"]
    assert result.loc["path-a", "B"] == 3


def test_v2_preserves_duplicate_name_identity_for_pandas_to_handle() -> None:
    duplicated = as_onepiece_frame(pd.DataFrame({"Name": ["same", "same"], "E": [1, 2]}))

    assert duplicated.index.tolist() == ["same", "same"]
    assert duplicated.index.duplicated().tolist() == [False, True]


def test_asset_manifest_records_dataframes_edges_and_graphs(tmp_path) -> None:
    registry = default_operation_registry()
    graph = DataFrameGraph(
        nodes={
            "source": DataFrameNode("source", "Source", is_root=True),
            "result": DataFrameNode("result", "Result"),
        },
        edges={"sort": DataFrameEdge("sort", ("source",), "result", "rows.sort", {"by": ["id"]})},
        views={
            "plot": ViewSpec("plot", ("result",), "phase_temperature", {"expression": "E"}, "Plot")
        },
    )
    node_keys = materialization_keys(graph, registry, {"source": "root-key"})
    target = tmp_path / "workspace.materializations.txt"

    write_asset_manifest(
        target,
        data_file="workspace.h5",
        graph=graph,
        node_keys=node_keys,
        graph_files={"plot": ("images/plot.pdf", "images/plot.preview.png")},
    )
    loaded = read_asset_manifest(target)

    assert loaded["dataframe"]["result"][-1] == node_keys["result"]
    assert loaded["edge"]["sort"] == ("result", "-", node_keys["result"])
    assert loaded["graph"]["plot"][:2] == (
        "images/plot.pdf",
        "images/plot.preview.png",
    )
    assert loaded["graph"]["plot"][-1] == view_materialization_keys(graph, node_keys)["plot"]


def test_graph_rejects_multiple_producers_and_cycles() -> None:
    registry = default_operation_registry()
    graph = DataFrameGraph(
        nodes={
            "root": DataFrameNode("root", "Root", is_root=True),
            "a": DataFrameNode("a", "A"),
            "b": DataFrameNode("b", "B"),
        },
        edges={
            "one": DataFrameEdge("one", ("root",), "a", "columns.select", {"keep": []}),
            "two": DataFrameEdge("two", ("b",), "a", "columns.select", {"keep": []}),
            "three": DataFrameEdge("three", ("a",), "b", "columns.select", {"keep": []}),
        },
    )

    with pytest.raises(GraphValidationError) as caught:
        graph.validate(registry)

    assert {issue.code for issue in caught.value.issues} >= {
        "node.multiple_producers",
        "graph.cycle",
    }


def test_view_does_not_create_a_dataframe_node() -> None:
    registry = default_operation_registry()
    graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)},
        views={"plot": ViewSpec("plot", ("source",), "bar", {"x": "Name", "y": "adsE"})},
    )
    graph.validate(registry)
    assert graph.edges == {}


def test_v2_payload_loader_preserves_saved_view_export_name() -> None:
    graph = graph_from_v2_payload(
        {
            "format": "onepiece-dataframe-workbench-v2",
            "nodes": [
                {"id": "source", "name": "Source", "is_root": True},
            ],
            "edges": [],
            "views": [
                {
                    "id": "phase",
                    "source_nodes": ["source"],
                    "view_type": "phase_temperature",
                    "parameters": {
                        "config": {
                            "node_id": "source",
                            "export_name": "CuZn_111_pH2_over_pH2O_vs_T.png",
                        }
                    },
                    "title": "CuZn 111 phase diagram",
                }
            ],
        }
    )

    assert graph.views["phase"].parameters["config"]["export_name"] == (
        "CuZn_111_pH2_over_pH2O_vs_T.png"
    )


def test_operation_cannot_mutate_an_input() -> None:
    registry = default_operation_registry()

    def mutating(inputs, _parameters):
        inputs[0]["bad"] = 1
        return inputs[0]

    registry.register(OperationSpec("test.mutating", "Mutating", mutating))
    graph = DataFrameGraph(
        nodes={
            "source": DataFrameNode("source", "Source", is_root=True),
            "target": DataFrameNode("target", "Target"),
        },
        edges={"bad": DataFrameEdge("bad", ("source",), "target", "test.mutating")},
    )
    executor = DataFrameExecutor(registry)
    executor.set_root("source", pd.DataFrame({"A": [1]}))

    with pytest.raises(RuntimeError, match="mutated input"):
        executor.execute_all(graph)
    assert "target" not in executor.frames


def test_non_dataframe_result_is_rejected_without_publication() -> None:
    registry = default_operation_registry()
    registry.register(OperationSpec("test.bad_result", "Bad result", lambda _xs, _p: [1, 2]))  # type: ignore[arg-type, return-value]
    graph = DataFrameGraph(
        nodes={
            "source": DataFrameNode("source", "Source", is_root=True),
            "target": DataFrameNode("target", "Target"),
        },
        edges={"bad": DataFrameEdge("bad", ("source",), "target", "test.bad_result")},
    )
    executor = DataFrameExecutor(registry)
    executor.set_root("source", pd.DataFrame({"A": [1]}))

    with pytest.raises(TypeError, match="did not return a DataFrame"):
        executor.execute_all(graph)
    assert "target" not in executor.frames


def test_trace_is_an_immutable_projection_of_backend_state() -> None:
    registry = default_operation_registry()
    graph = DataFrameGraph(
        nodes={
            "source": DataFrameNode("source", "Source", is_root=True),
            "target": DataFrameNode("target", "Target"),
        },
        edges={
            "filter": DataFrameEdge(
                "filter", ("source",), "target", "rows.filter", {"expression": "A > 1"}
            )
        },
    )
    executor = DataFrameExecutor(registry)
    executor.set_root("source", pd.DataFrame({"A": [1, 2]}))
    before = build_graph_trace(graph, registry, frames=executor.frames)
    executor.execute_all(graph)
    after = build_graph_trace(graph, registry, frames=executor.frames, records=executor.records)
    assert before.edges[0].status == "ready"
    assert after.edges[0].status == "complete"
    assert after.nodes[1].rows == 1


def test_v1_migration_separates_views_and_blocks_python() -> None:
    payload = {
        "format": "onepiece-dataframe-workbench-v1",
        "nodes": [
            {"id": "source", "name": "Source"},
            {"id": "derived", "name": "Derived"},
            {"id": "plot_node", "name": "Plot"},
        ],
        "edges": [
            {
                "id": "custom",
                "source_nodes": ["source"],
                "target_node": "derived",
                "operation": "python.function",
                "parameters": {
                    "code": (
                        "def transform(df):\n"
                        "    from onepiece.adsorbate_workspace import classify_adsorbate_rows\n"
                        "    return classify_adsorbate_rows(df)\n"
                    )
                },
            },
            {
                "id": "plot",
                "source_nodes": ["derived"],
                "target_node": "plot_node",
                "operation": "view.saved_graph",
                "parameters": {"graph_type": "bar"},
            },
        ],
    }
    result = migrate_v1_graph(payload)
    assert result.blocked_edges == ()
    assert result.graph.edges["custom"].operation_id == "adsorbate_workspace.classify"
    assert "plot" in result.graph.views
    assert "plot" not in result.graph.edges
    assert "plot_node" not in result.graph.nodes


def test_unknown_python_edge_remains_blocked() -> None:
    payload = {
        "format": "onepiece-dataframe-workbench-v1",
        "nodes": [{"id": "source"}, {"id": "target"}],
        "edges": [
            {
                "id": "arbitrary",
                "source_nodes": ["source"],
                "target_node": "target",
                "operation": "python.function",
                "parameters": {"code": "def transform(df):\n    return df.assign(x=42)\n"},
            }
        ],
    }
    result = migrate_v1_graph(payload)
    assert result.blocked_edges == ("arbitrary",)


def test_onepiece_registry_contains_scientific_dataframe_operations() -> None:
    registry = onepiece_operation_registry()
    assert "adsorption.natoms" in registry
    assert "adsorbate_workspace.prepare_adsorbate_bars" in registry
    assert "python.function" not in registry
    assert "view.saved_graph" not in registry
    assert "phase_workspace.selection_columns" in registry


def test_generated_phase_python_is_migrated_by_declared_edge_pattern() -> None:
    payload = {
        "format": "onepiece-dataframe-workbench-v1",
        "nodes": [{"id": "source"}, {"id": "target"}],
        "edges": [
            {
                "id": "calculate_phase_score_cuzn_111",
                "source_nodes": ["source"],
                "target_node": "target",
                "operation": "python.function",
                "parameters": {"code": "generated legacy phase code"},
            }
        ],
    }
    result = migrate_v1_graph(payload)
    edge = result.graph.edges["calculate_phase_score_cuzn_111"]
    assert result.blocked_edges == ()
    assert edge.operation_id == "phase_workspace.selection_columns"
    assert edge.parameters == {
        "modifier": "Zn",
        "facet": "111",
        "temperature_K": 550.15,
        "coverage_decimals": 1,
    }


def test_unchanged_edge_is_reused_without_recalculation() -> None:
    registry = default_operation_registry()
    graph = DataFrameGraph(
        nodes={
            "source": DataFrameNode("source", "Source", is_root=True),
            "target": DataFrameNode("target", "Target"),
        },
        edges={
            "filter": DataFrameEdge(
                "filter", ("source",), "target", "rows.filter", {"expression": "A > 1"}
            )
        },
    )
    executor = DataFrameExecutor(registry)
    executor.set_root("source", pd.DataFrame({"A": [1, 2]}))
    executor.execute_all(graph)
    first_revision = executor.frames["target"].onepiece_meta.revision_id
    events = []
    executor.execute_all(graph, event_sink=lambda kind, value: events.append(kind))
    assert executor.frames["target"].onepiece_meta.revision_id == first_revision
    assert events == ["edge_skipped"]


def test_restored_frame_is_available_but_recalculated_without_execution_record() -> None:
    registry = default_operation_registry()
    graph = DataFrameGraph(
        nodes={
            "source": DataFrameNode("source", "Source", is_root=True),
            "target": DataFrameNode("target", "Target"),
        },
        edges={
            "filter": DataFrameEdge(
                "filter", ("source",), "target", "rows.filter", {"expression": "A > 1"}
            )
        },
    )
    executor = DataFrameExecutor(registry)
    executor.set_root("source", pd.DataFrame({"A": [1, 2]}))
    executor.restore_frame("target", pd.DataFrame({"A": [999]}))

    assert executor.frames["target"]["A"].tolist() == [999]
    assert executor.records == {}

    executor.execute_all(graph)

    assert executor.frames["target"]["A"].tolist() == [2]
    assert set(executor.records) == {"filter"}


def test_materialization_fingerprint_tracks_operation_semantics() -> None:
    registry = default_operation_registry()
    first = DataFrameGraph(
        nodes={
            "source": DataFrameNode("source", "Source", is_root=True),
            "target": DataFrameNode("target", "Target"),
        },
        edges={
            "filter": DataFrameEdge(
                "filter", ("source",), "target", "rows.filter", {"expression": "A > 1"}
            )
        },
    )
    second = DataFrameGraph(
        nodes=first.nodes,
        edges={
            "filter": DataFrameEdge(
                "filter", ("source",), "target", "rows.filter", {"expression": "A > 2"}
            )
        },
    )

    assert materialization_fingerprint(first, registry) != materialization_fingerprint(
        second, registry
    )


def test_materialization_keys_invalidate_only_changed_edge_and_descendants() -> None:
    registry = default_operation_registry()
    nodes = {
        "source": DataFrameNode("source", "Source", is_root=True),
        "left": DataFrameNode("left", "Left"),
        "left_end": DataFrameNode("left_end", "Left end"),
        "right": DataFrameNode("right", "Right"),
    }
    first = DataFrameGraph(
        nodes=nodes,
        edges={
            "left": DataFrameEdge(
                "left", ("source",), "left", "rows.filter", {"expression": "A > 1"}
            ),
            "left_end": DataFrameEdge(
                "left_end", ("left",), "left_end", "rows.sort", {"by": ["A"]}
            ),
            "right": DataFrameEdge(
                "right", ("source",), "right", "rows.filter", {"expression": "A < 4"}
            ),
        },
    )
    second = DataFrameGraph(
        nodes=nodes,
        edges={
            **first.edges,
            "left": DataFrameEdge(
                "left", ("source",), "left", "rows.filter", {"expression": "A > 2"}
            ),
        },
    )

    first_keys = materialization_keys(first, registry, {"source": "root-content"})
    second_keys = materialization_keys(second, registry, {"source": "root-content"})

    assert first_keys["source"] == second_keys["source"]
    assert first_keys["right"] == second_keys["right"]
    assert first_keys["left"] != second_keys["left"]
    assert first_keys["left_end"] != second_keys["left_end"]


def test_execute_all_reuses_only_checksum_validated_saved_frames() -> None:
    calls: list[str] = []
    registry = default_operation_registry()
    original = registry.get("columns.calculate")
    registry._operations["columns.calculate"] = replace(  # type: ignore[attr-defined]
        original,
        function=lambda inputs, parameters: (
            calls.append(str(next(iter(parameters["expressions"])))),
            original.function(inputs, parameters),
        )[1],
    )
    graph = DataFrameGraph(
        nodes={
            "source": DataFrameNode("source", "Source", is_root=True),
            "saved": DataFrameNode("saved", "Saved"),
            "result": DataFrameNode("result", "Result"),
        },
        edges={
            "saved_edge": DataFrameEdge(
                "saved_edge", ("source",), "saved", "columns.calculate",
                {"expressions": {"B": "A + 1"}},
            ),
            "result_edge": DataFrameEdge(
                "result_edge", ("saved",), "result", "columns.calculate",
                {"expressions": {"C": "B + 1"}},
            ),
        },
    )
    keys = materialization_keys(graph, registry, {"source": "root-checksum"})
    cached = pd.DataFrame({"A": [1], "B": [2]})
    executor = DataFrameExecutor(
        registry,
        frame_loader=lambda node_id: cached if node_id == "saved" else (_ for _ in ()).throw(
            KeyError(node_id)
        ),
    )
    executor.set_root("source", pd.DataFrame({"A": [1]}))
    events: list[str] = []

    executor.execute_all(
        graph,
        materialization_keys=keys,
        reusable_nodes={"saved"},
        event_sink=lambda kind, _value: events.append(kind),
    )

    assert calls == ["C"]
    assert events.count("edge_skipped") == 1
    assert executor.frames["result"]["C"].tolist() == [3]


def test_execute_all_does_not_load_unchanged_saved_frames() -> None:
    registry = default_operation_registry()
    graph = DataFrameGraph(
        nodes={
            "source": DataFrameNode("source", "Source", is_root=True),
            "first": DataFrameNode("first", "First"),
            "second": DataFrameNode("second", "Second"),
        },
        edges={
            "first_edge": DataFrameEdge(
                "first_edge", ("source",), "first", "columns.calculate",
                {"expressions": {"B": "A + 1"}},
            ),
            "second_edge": DataFrameEdge(
                "second_edge", ("first",), "second", "columns.calculate",
                {"expressions": {"C": "B + 1"}},
            ),
        },
    )
    keys = materialization_keys(graph, registry, {"source": "root-checksum"})
    loaded: list[str] = []
    executor = DataFrameExecutor(
        registry,
        frame_loader=lambda node_id: loaded.append(node_id) or pd.DataFrame(),
    )
    executor.set_root("source", pd.DataFrame({"A": [1]}))
    events: list[str] = []

    frames = executor.execute_all(
        graph,
        materialization_keys=keys,
        reusable_nodes={"first", "second"},
        event_sink=lambda kind, _value: events.append(kind),
    )

    assert loaded == []
    assert events == ["edge_skipped", "edge_skipped"]
    assert set(frames) == {"source"}


def test_execute_all_checkpoints_each_frame_before_starting_next_edge() -> None:
    registry = onepiece_operation_registry()
    graph = DataFrameGraph(
        nodes={
            "source": DataFrameNode("source", "Source", is_root=True),
            "first": DataFrameNode("first", "First"),
            "second": DataFrameNode("second", "Second"),
        },
        edges={
            "first_edge": DataFrameEdge(
                "first_edge",
                ("source",),
                "first",
                "columns.calculate",
                {"expressions": {"B": "A + 1"}},
            ),
            "second_edge": DataFrameEdge(
                "second_edge",
                ("first",),
                "second",
                "columns.calculate",
                {"expressions": {"C": "B + 1"}},
            ),
        },
    )
    executor = DataFrameExecutor(registry)
    executor.set_root("source", pd.DataFrame({"A": [1]}))
    order: list[str] = []

    executor.execute_all(
        graph,
        event_sink=lambda kind, value: order.append(
            f"{kind}:{getattr(value, 'edge_id', getattr(value, 'id', ''))}"
        ),
        checkpoint_sink=lambda node_id, _frame: order.append(f"checkpoint:{node_id}"),
    )

    first_checkpoint = order.index("checkpoint:first")
    second_start = order.index("edge_started:second_edge")
    assert first_checkpoint < second_start
    assert order.index("edge_materialized:first_edge") < first_checkpoint
    assert order.index("edge_materialized:second_edge") < order.index("checkpoint:second")
    assert order.index("checkpoint:second") < order.index("edge_finished:second_edge")


def test_workspace_session_discards_stale_display_materialization(tmp_path) -> None:
    session = WorkspaceSession(
        default_operation_registry(), cache_directory=tmp_path / "workspace.display-cache"
    )
    session.set_root("source", pd.DataFrame({"A": [1, 2]}))
    session.access.publish("source", materialization_key="old-key")

    assert session.access.handle("source") is not None
    session.access.evict("source")
    assert session.validate_display_materializations({"source": "new-key"}, {"source"}) == (
        "source",
    )
    assert session.access.handle("source") is None
    session.close()


def test_append_selected_row_maps_columns_and_supplies_literals() -> None:
    registry = default_operation_registry()
    operation = registry.get("rows.append_selected_row")
    destination = OnePieceDataFrame(
        {"Adsorbate": ["HCOO"], "Reaction energy": [-0.4], "state_order": [1]}
    )
    source = OnePieceDataFrame({"gas_state": ["CO2_H2", "methanol"], "formation_eV": [0.0, -0.7]})

    result = operation.function(
        (destination, source),
        {
            "selector_column": "gas_state",
            "selector_value": "CO2_H2",
            "column_mapping": {"Reaction energy": "formation_eV"},
            "literal_values": {"Adsorbate": "CO2 + H2", "state_order": 0},
            "position": "start",
        },
    )

    assert result.to_dict("records") == [
        {"Adsorbate": "CO2 + H2", "Reaction energy": 0.0, "state_order": 0},
        {"Adsorbate": "HCOO", "Reaction energy": -0.4, "state_order": 1},
    ]


def test_matched_difference_materializes_values_before_plotting() -> None:
    operation = default_operation_registry().get("rows.matched_difference")
    left = OnePieceDataFrame(
        {
            "Adsorbate": ["start", "HCOO"],
            "state_order": [0, 1],
            "Reaction energy": [0.0, -0.2],
        }
    )
    right = OnePieceDataFrame(
        {
            "Adsorbate": ["start", "HCOO"],
            "state_order": [0, 1],
            "Reaction energy": [0.0, -0.5],
        }
    )

    result = operation.function(
        (left, right),
        {
            "on": ["Adsorbate", "state_order"],
            "left_value": "Reaction energy",
            "right_value": "Reaction energy",
            "output": "Reaction energy",
        },
    )

    assert result.columns.tolist() == ["Adsorbate", "state_order", "Reaction energy"]
    assert result["Reaction energy"].tolist() == [0.0, 0.3]


def test_grouped_forward_difference_materializes_next_minus_current() -> None:
    operation = default_operation_registry().get("rows.grouped_forward_difference")
    frame = OnePieceDataFrame(
        {
            "surface": ["Cu", "Ni", "Cu", "Ni"],
            "state_order": [1, 0, 0, 1],
            "free_energy": [-0.2, 0.0, 0.0, 0.3],
        }
    )

    result = operation.function(
        (frame,),
        {
            "group_by": "surface",
            "order_column": "state_order",
            "value_column": "free_energy",
            "output_column": "step_difference",
        },
    )

    assert result[["surface", "state_order"]].to_records(index=False).tolist() == [
        ("Cu", 0), ("Cu", 1), ("Ni", 0), ("Ni", 1)
    ]
    assert result.loc[result["state_order"].eq(0), "step_difference"].tolist() == pytest.approx(
        [-0.2, 0.3]
    )
    assert result.loc[result["state_order"].eq(1), "step_difference"].isna().all()

    aligned = operation.function(
        (frame,),
        {
            "group_by": "surface",
            "order_column": "state_order",
            "value_column": "free_energy",
            "output_column": "step_difference",
            "align_to": "next",
        },
    )
    assert aligned.loc[aligned["state_order"].eq(0), "step_difference"].isna().all()
    assert aligned.loc[aligned["state_order"].eq(1), "step_difference"].tolist() == pytest.approx(
        [-0.2, 0.3]
    )


def test_display_rpc_exposes_schema_slice_and_profile_only(tmp_path) -> None:
    workspace = tmp_path / "example.onepiece-v2.json"
    store = MaterializationStore(workspace.with_suffix(".display-cache"))
    frame = as_onepiece_frame(pd.DataFrame({"value": [1, 2, 3]}))
    store.write("source", frame, frame.onepiece_meta.revision_id)
    server = DisplayRpcServer(workspace)

    schema = server.dispatch({"method": "schema", "params": {"node_id": "source"}})
    window = server.dispatch(
        {
            "method": "slice",
            "params": {"node_id": "source", "row_start": 1, "row_count": 1},
        }
    )
    profile = server.dispatch(
        {"method": "profile", "params": {"node_id": "source", "column": "value"}}
    )

    assert schema["row_count"] == 3
    assert window["row_start"] == 1
    assert len(window["values"]) == 1
    assert profile["unique_count"] == 3


def test_backend_renderer_applies_complete_font_contract() -> None:
    session = WorkspaceSession(default_operation_registry())
    session.set_root(
        "source",
        pd.DataFrame(
            {
                "state_order": [0, 1],
                "reaction_state": ["CO2", "HCOO"],
                "G_reaction_500K_eV": [0.0, -0.4],
                "adsorbate_ref_name": ["Ni", "Ni"],
            }
        ),
    )
    graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)},
        views={
            "profile": ViewSpec(
                "profile",
                ("source",),
                "reaction_profile",
                {
                    "config": {
                        "node_id": "source",
                        "font_sizes": {
                            "title": 19,
                            "plot_labels": 17,
                            "legend": 13,
                            "ticks": 11,
                            "axis_labels": 15,
                        },
                    }
                },
                "Profile",
            )
        },
    )

    figure = session.renderer.render(graph, "profile")
    assert figure.layout.title.font.size == 19
    assert figure.layout.xaxis.title.font.size == 15
    assert figure.layout.xaxis.tickfont.size == 11
    assert figure.layout.legend.font.size == 13
    session.close()


def test_backend_renderer_draws_declared_horizontal_line_and_label() -> None:
    session = WorkspaceSession(default_operation_registry())
    session.set_root(
        "source",
        pd.DataFrame(
            {
                "state_order": [0, 1],
                "reaction_state": ["CO2", "HCOO"],
                "G_reaction_500K_eV": [0.0, -0.4],
                "adsorbate_ref_name": ["Ni", "Ni"],
            }
        ),
    )
    graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)},
        views={
            "profile": ViewSpec(
                "profile",
                ("source",),
                "reaction_profile",
                {
                    "config": {
                        "node_id": "source",
                        "horizontal_lines": [
                            {
                                "y": -0.2,
                                "label": "User threshold",
                                "label_font_size": 23,
                            },
                            {
                                "y": 0.1,
                                "label": "Second threshold",
                                "label_font_size": 17,
                            },
                        ],
                    }
                },
                "Profile",
            )
        },
    )

    figure = session.renderer.render(graph, "profile")
    assert [shape.y0 for shape in figure.layout.shapes[-2:]] == pytest.approx([-0.2, 0.1])
    assert [annotation.text for annotation in figure.layout.annotations[-2:]] == [
        "User threshold",
        "Second threshold",
    ]
    assert [annotation.font.size for annotation in figure.layout.annotations[-2:]] == [
        23,
        17,
    ]
    session.close()


def test_backend_renderer_draws_multi_dataframe_reaction_levels() -> None:
    session = WorkspaceSession(default_operation_registry())
    session.set_root(
        "first",
        pd.DataFrame(
            {
                "step": [0, 1],
                "energy": [0.0, -0.4],
                "adsorbate": ["CO2", "HCOO"],
            }
        ),
    )
    session.set_root("second", pd.DataFrame({"coordinate": [2], "free_energy": [0.3]}))
    graph = DataFrameGraph(
        nodes={
            "first": DataFrameNode("first", "First", is_root=True),
            "second": DataFrameNode("second", "Second", is_root=True),
        },
        views={
            "diagram": ViewSpec(
                "diagram",
                ("first", "second"),
                "reaction_diagram",
                {
                    "config": {
                        "series": [
                            {
                                "node_id": "first",
                                "x": "step",
                                "y": "energy",
                                "tick_column": "adsorbate",
                                "label": "A",
                            },
                            {
                                "node_id": "second",
                                "x": "coordinate",
                                "y": "free_energy",
                                "label": "B",
                            },
                        ]
                    }
                },
                "Reaction diagram",
            )
        },
    )

    figure = session.renderer.render(graph, "diagram")

    assert list(figure.data[0].x) == [-0.25, 0.25, None, 0.75, 1.25, None]
    assert list(figure.data[0].y) == [0.0, 0.0, None, -0.4, -0.4, None]
    assert list(figure.data[1].x) == [1.75, 2.25, None]
    assert list(figure.layout.xaxis.ticktext) == ["CO2", "HCOO"]
    assert figure._onepiece_xy_summary == "3 total levels · 2 series"
    session.close()


def test_backend_renderer_option_connects_consecutive_reaction_levels() -> None:
    session = WorkspaceSession(default_operation_registry())
    session.set_root(
        "source",
        pd.DataFrame(
            {
                "step": [0, 1, 2],
                "energy": [0.0, -0.4, 0.2],
                "step_difference": [-0.4, 0.6, float("nan")],
            }
        ),
    )
    graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)},
        views={
            "diagram": ViewSpec(
                "diagram",
                ("source",),
                "reaction_diagram",
                {
                    "config": {
                        "node_id": "source",
                        "series": [{"node_id": "source", "x": "step", "y": "energy"}],
                        "connect_levels": True,
                        "show_step_differences": True,
                        "difference_column": "step_difference",
                        "legend_ncol": 3,
                        "legend_position": "bottom_center",
                    }
                },
                "Connected reaction diagram",
            )
        },
    )

    figure = session.renderer.render(graph, "diagram")

    assert list(figure.data[0].x)[-6:] == [0.25, 0.75, None, 1.25, 1.75, None]
    assert list(figure.data[0].y)[-6:] == [0.0, -0.4, None, -0.4, 0.2, None]
    assert figure.layout.legend.orientation == "h"
    assert figure.layout.legend.x == pytest.approx(0.5)
    assert figure.layout.legend.y == pytest.approx(-0.28)
    assert figure.layout.legend.entrywidth == pytest.approx(1 / 3)
    assert figure.layout.legend.entrywidthmode == "fraction"
    assert [annotation.text for annotation in figure.layout.annotations] == ["-0.40", "+0.60"]
    assert all(annotation.font.color == "#334155" for annotation in figure.layout.annotations)
    session.close()


def test_backend_renderer_draws_pie_value_counts() -> None:
    session = WorkspaceSession(default_operation_registry())
    session.set_root(
        "source",
        pd.DataFrame({"phase": ["Ni", "Ni", "Ni3Ga", None]}),
    )
    graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)},
        views={
            "composition": ViewSpec(
                "composition",
                ("source",),
                "pie",
                {
                    "config": {
                        "node_id": "source",
                        "column": "phase",
                        "include_missing": True,
                    }
                },
                "Composition",
            )
        },
    )

    figure = session.renderer.render(graph, "composition")
    assert figure.data[0].type == "pie"
    assert set(figure.data[0].labels) == {
        "Ni",
        "Ni3Ga",
        "Missing",
    }
    assert figure.data[0].direction == "clockwise"
    assert figure.data[0].rotation == 90
    assert tuple(figure.data[0].marker.colors) == (
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
    )
    assert tuple(figure.data[0].text) == ("50.0%", "25.0%", "25.0%")
    assert figure.layout.legend.x == 1.0
    assert figure.layout.legend.y == 0.5
    session.close()


def test_backend_renderer_draws_xy_series_and_regression() -> None:
    session = WorkspaceSession(default_operation_registry())
    session.set_root(
        "source",
        pd.DataFrame({"coverage": [0.0, 0.5, 1.0], "energy": [0.1, 0.3, 0.5]}),
    )
    graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)},
        views={
            "xy": ViewSpec(
                "xy",
                ("source",),
                "xy",
                {"config": {"series": [{"node_id": "source", "x": "coverage", "y": "energy"}]}},
                "Energy vs coverage",
            )
        },
    )

    figure = session.renderer.render(graph, "xy")
    assert figure.layout.xaxis.title.text == "coverage"
    assert figure.layout.yaxis.title.text == "energy"
    assert figure.data[0].mode == "markers"
    assert any("R² = 1.000" in annotation.text for annotation in figure.layout.annotations)
    assert figure._onepiece_xy_summary == "3 total points · 1 series"
    assert figure._onepiece_xy_regressions == ["y = 0.400x + 0.100 · R² = 1.000"]
    session.close()


def test_backend_renderer_draws_colored_per_series_regressions() -> None:
    session = WorkspaceSession(default_operation_registry())
    session.set_root("small", pd.DataFrame({"gcn": [4.0, 5.0, 6.0], "energy": [0.1, 0.2, 0.3]}))
    session.set_root("large", pd.DataFrame({"gcn": [5.0, 6.0, 7.0], "energy": [0.4, 0.3, 0.2]}))
    graph = DataFrameGraph(
        nodes={
            "small": DataFrameNode("small", "147 atoms", is_root=True),
            "large": DataFrameNode("large", "309 atoms", is_root=True),
        },
        views={
            "xy": ViewSpec(
                "xy",
                ("small", "large"),
                "xy",
                {
                    "config": {
                        "series": [
                            {
                                "node_id": "small",
                                "x": "gcn",
                                "y": "energy",
                                "label": "147 atoms",
                                "color": "#0072B2",
                            },
                            {
                                "node_id": "large",
                                "x": "gcn",
                                "y": "energy",
                                "label": "309 atoms",
                                "color": "#D55E00",
                            },
                        ],
                        "regression_by_series": True,
                        "figure_width": 4.62,
                        "figure_height": 3.255,
                        "x_axis_label": "Average Ga GCN",
                        "y_axis_label": "Alloying free energy per Ga at 500 K / eV",
                    }
                },
                "Cluster trends",
            )
        },
    )

    figure = session.renderer.render(graph, "xy")

    assert figure.layout.xaxis.title.text == "Average Ga GCN"
    assert figure.layout.yaxis.title.text == "Alloying free energy per Ga at 500 K / eV"
    assert (figure.layout.width, figure.layout.height) == (462, 325)
    assert sum(trace.mode == "markers" for trace in figure.data) == 2
    assert sum(trace.mode == "lines" for trace in figure.data) == 2
    assert {trace.name for trace in figure.data if trace.mode == "lines"} == {
        "147 atoms fit (R² = 1.000)",
        "309 atoms fit (R² = 1.000)",
    }
    assert figure._onepiece_xy_summary == "6 total points · 2 series"
    assert all("R² = 1.000" in value for value in figure._onepiece_xy_regressions)
    session.close()


def test_backend_renderer_can_exclude_xy_outliers_by_standard_deviation() -> None:
    session = WorkspaceSession(default_operation_registry())
    session.set_root(
        "source",
        pd.DataFrame(
            {
                "x": list(range(13)),
                "y": [0.0] * 12 + [100.0],
            }
        ),
    )
    graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)},
        views={
            "xy": ViewSpec(
                "xy",
                ("source",),
                "xy",
                {
                    "config": {
                        "series": [{"node_id": "source", "x": "x", "y": "y"}],
                        "regression": "None",
                        "standard_deviation_filter": True,
                        "standard_deviations": 3,
                    }
                },
                "Filtered values",
            )
        },
    )

    figure = session.renderer.render(graph, "xy")

    assert len(figure.data[0].x) == 12
    assert 100.0 not in figure.data[0].y
    assert figure._onepiece_xy_excluded_points == 1
    assert figure._onepiece_xy_summary == ("12 total points · 1 series · 1 excluded by 3σ")
    session.close()


def test_backend_renderer_supports_custom_operating_condition_ratio() -> None:
    session = WorkspaceSession(default_operation_registry())
    session.set_root(
        "source",
        pd.DataFrame(
            {
                "Name": ["clean", "nitrogenated"],
                "phase_expression": [
                    "0",
                    "0.1 + 8.617e-5*T*log(p_N2_over_p_H2)",
                ],
                "phase_label": ["clean", "N-containing"],
            }
        ),
    )
    graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)},
        views={
            "phase": ViewSpec(
                "phase",
                ("source",),
                "phase_operating_conditions",
                {
                    "config": {
                        "node_id": "source",
                        "expression": "phase_expression",
                        "legend_label": "phase_label",
                        "source_ratio_symbol": "p_N2_over_p_H2",
                        "ratio_numerator_label": "N2",
                        "ratio_denominator_label": "H2",
                        "displayed_ratio": "source_ratio",
                        "temperature_min": "300",
                        "temperature_max": "800",
                        "ratio_log_min": "-4",
                        "ratio_log_max": "4",
                    }
                },
                "Other operating conditions",
            )
        },
    )

    figure = session.renderer.render(graph, "phase")

    assert figure.__class__.__module__.startswith("matplotlib.")
    assert figure.axes[0].get_xlabel() == "Temperature (K)"
    assert figure.axes[0].get_ylabel() == "p(N2)/p(H2)"
    session.close()


def test_fixed_temperature_renderer_preserves_declared_log_ratio_limits() -> None:
    session = WorkspaceSession(default_operation_registry())
    session.set_root(
        "source",
        pd.DataFrame(
            {
                "Name": ["Cu", "GaO"],
                "phase_expression": ["0", "0.2 + 0.01*log(p_H2_over_p_H2O)"],
                "alloy_percent": [0.0, 25.0],
            }
        ),
    )
    graph = DataFrameGraph(
        nodes={"source": DataFrameNode("source", "Source", is_root=True)},
        views={
            "phase": ViewSpec(
                "phase",
                ("source",),
                "phase_fixed_temperature",
                {
                    "config": {
                        "panels": [
                            {
                                "node_id": "source",
                                "title": "Cu 111 + GaO overlayer",
                                "expression": "phase_expression",
                                "label": "alloy_percent",
                            }
                        ],
                        "ratio_log_min": "-11",
                        "ratio_log_max": "10",
                        "invert_x_axis": True,
                    }
                },
                "Fixed-temperature phases",
            )
        },
    )

    figure = session.renderer.render(graph, "phase")

    assert figure.layout.xaxis.type == "log"
    assert figure.layout.xaxis.autorange is False
    assert tuple(figure.layout.xaxis.range) == (10.0, -11.0)
    session.close()
