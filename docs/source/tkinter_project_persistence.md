# Studio V2 Project Persistence

A saved Studio project consists of neighboring JSON and HDF files. The JSON is
the workflow declaration; the HDF contains root/source snapshots only.

```text
analysis.onepiece-v2.json
analysis.onepiece-v2.h5
```

## JSON contract

The payload uses:

```json
{"format": "onepiece-dataframe-workbench-v2"}
```

It stores DataFrame nodes, registered edges, `ViewSpec` declarations, canvas
positions, the root snapshot node IDs, the HDF filename, and its SHA-256 hash.
Operation and view parameters must be JSON-compatible.

## HDF contract

Only roots are persisted. Derived DataFrames are reproducible materializations
of edges and are rebuilt with the registered operation implementations. This
avoids conflicting copies of derived state and keeps provenance traceable.

Snapshots use the existing safe project helper and are loaded lazily through
`LazySnapshotFrames`. Project persistence does not write pickle sidecars.

## Save transaction

1. Validate the strict graph.
2. Ensure every root is materialized.
3. Write the root snapshots to a temporary neighboring HDF.
4. Calculate the HDF SHA-256 hash.
5. Serialize nodes, edges, views, snapshot IDs, filename, and checksum.
6. Atomically replace the destination files only after both writes succeed.

## Open transaction

1. Parse JSON without executing project code.
2. Dispatch a V2 payload to `graph_from_v2_payload()`; dispatch an older payload
   to the declaration-only migration adapter.
3. Resolve the HDF relative to the JSON file.
4. Verify its checksum before exposing snapshots.
5. Create lazy root access and a fresh executor.
6. Validate the graph, then run only when requested.

Opening never trusts a materialized derived frame over its producing edge.

## Older workspace compatibility

Older `.onepiece-workbench.json`/HDF pairs are supported as import sources.
`migrate_v1_graph()` translates known declarative operations and saved views.
Unknown executable Python is blocked. Saving after import writes a V2 project;
new code must not extend the old project schema.

## Required coverage

- V2 node/edge/view round trip;
- roots-only snapshot round trip;
- checksum failure rejection;
- graph validation after reopening;
- derived rematerialization from roots;
- view-setting persistence;
- safe migration of supported older workspaces;
- rejection or diagnostic reporting for unsupported executable edges;
- no pickle project output.
