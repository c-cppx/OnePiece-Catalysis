# First Day Guide

Before using Studio, read [How To Think About OnePiece Studio](studio_philosophy.md).
The first session should establish the node-edge-view mental model with a small,
checkable workflow.

## Commands

```bash
conda activate OnePiece
onepiece-studio doctor
onepiece-studio qa
onepiece-studio
```

To open an existing V2 or migratable project directly:

```bash
onepiece-studio v2 "/path/to/project.onepiece-v2.json"
```

## First exercise

1. Add a small, known-good DataFrame source.
2. Select its root node and inspect its columns, row identities, and missing
   values.
3. Add one registered operation, such as a row filter or calculated column.
4. Run the graph and select the derived node.
5. Check the row count and verify several output values manually.
6. Create a view only after the derived DataFrame contains the intended rows and
   columns.
7. Save the project as V2, close it, and reopen it.

## Concepts to remember

- A node is a complete DataFrame state.
- An edge is an explicit DataFrame operation.
- A view presents prepared data without changing it.
- Source nodes are saved; derived nodes are reproducible from their edges.
- A workflow should preserve excluded or unresolved rows in review branches
  when they remain scientifically relevant.
- A successful run proves that the operations executed, not that every
  scientific assumption is correct. Inspect the data at important nodes.

The session is complete when you can explain which source and which operations
produced the final node without referring to an unrecorded manual step.
