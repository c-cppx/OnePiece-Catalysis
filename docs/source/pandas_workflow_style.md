# Pandas Workflow Style For OnePiece

This guide defines how thesis and tutorial workflow scripts should be written.
The goal is not to make every script look like a library module. The goal is to
make scientific pandas workflows readable after a week, auditable after a year,
and easy for a new group member to modify.

The style is inspired by Matt Harrison's pandas teaching: treat data processing
as a recipe, prefer idiomatic pandas operations, keep types and aggregations
clear, and write code that your future self can debug.

## Recipe First

A workflow script should expose the scientific recipe near the top-level
`main()` or `run()` function:

```python
config = load_config(config_path)

raw = read_source_tables(config)
profile = profile_source_tables(raw)

curated = (
    raw
    .pipe(normalize_source_columns)
    .pipe(apply_curation_overlay, config=config)
)

with_references = assign_surface_references(curated, config=workflow_config)
with_energy = add_adsorption_energies(with_references)
summary = build_summary_table(with_energy)

write_outputs(summary, config)
write_manifest(summary, config)
```

This is good when each function is a real repeated or tested workflow concept.
It is not good when every line is hidden behind one-off wrappers.

## Function Extraction Rule

Create a function only when at least one condition is true:

- The logic is used more than three times total.
- The operation is reusable OnePiece backend behavior.
- The operation needs a focused test, provenance record, or stable public API.
- The name captures a real scientific step that a chemist would recognize.
- The code handles IO, plotting, rendering, or manifest writing in a repeated
  pattern.

Keep one-off pandas manipulation inline when it is clearer as part of the
recipe.

## Names That Help

Good function names:

```text
load_oxide_buffered_manifest
build_convergence_inventory
assign_surface_references
build_phase_family_minima
plot_reservoir_dmu_lines
write_workflow_stage_manifest
```

Weak function names:

```text
prepare_dataframe
clean_data
process_rows
make_table
postprocess
helper
```

Weak names are acceptable only for very local private helpers where the meaning
is obvious from a nearby caller.

## Intermediate DataFrame Names

Prefer names that say what scientific state the table is in:

```python
raw_rows = read_rows(path)
classified_rows = add_workflow_classification(raw_rows)
included_rows = classified_rows.loc[included_mask].copy()
reference_rows = assign_surface_references(included_rows)
phase_candidates = clean_phase_candidates(reference_rows, allowed_elements=("Cu", "Ga", "O"))
```

Avoid names that only describe programming mechanics:

```python
df1 = read_rows(path)
df2 = transform(df1)
result = step(df2)
```

## Pandas Patterns

Prefer vectorized pandas operations:

```python
rows["surface_label"] = rows["surfaceComposition"].fillna("unknown").astype(str)
valid = rows.loc[rows["surface_ref_status"].eq("ok")].copy()
summary = valid.groupby(["system", "facet"], dropna=False)["E"].median().reset_index()
```

Use `.apply(axis=1)` only when the operation genuinely needs row-wise Python
logic, such as inspecting an ASE object, a path, or a mixed symbolic expression.

Use `.pipe(...)` when the function name is part of the workflow language. Do not
use `.pipe(...)` to hide arbitrary line-by-line cleanup.

## Row Accounting

Every scientific filter should have explicit row accounting:

```python
before = len(phase_candidates)
valid_phase_candidates = phase_candidates.loc[valid_mask].copy()
filtered = before - len(valid_phase_candidates)
```

For reusable workflows, attach or write:

- input row count
- output row count
- filtered or excluded row count
- columns used
- columns added or modified
- reason for filtering

## Config-Driven Scripts

Thesis and tutorial scripts should have one input/config file when the workflow
has user-controlled variables. That file should group controls by workflow
section:

```json
{
  "reading": {},
  "filtering": {},
  "calculations": {},
  "onepiece_functions": {},
  "plotting": {},
  "outputs": {}
}
```

Do not hide thesis paths, reference choices, axis limits, colormaps, or row
filters in the middle of a long script unless they are true constants of the
published workflow.

## Backend Boundary

Move logic into `src/onepiece/` when it is generic scientific behavior:

- reference matching
- adsorption/free-energy formulas
- phase-diagram scanning
- convergence classification
- row identity and provenance
- source/profile detection

Keep logic in workflow scripts when it is specific to a thesis chapter:

- figure layout
- chapter-specific captions
- selected systems/facets
- local file inventory paths
- manuscript-specific grouping or ordering

## Refactoring Existing Scripts

When refactoring old thesis scripts:

1. Do not start by moving hundreds of helpers.
2. First make `main()` read as a clear recipe.
3. Group constants into config sections.
4. Inline one-off helpers when doing so reveals the workflow.
5. Move repeated scientific logic into backend functions only after tests exist.
6. Preserve generated artifact names unless the task explicitly changes them.
7. Re-run the smallest workflow layer that proves behavior stayed equivalent.

The target is a readable, auditable workflow, not a smaller function count for
its own sake.

The short version is: load, inspect, normalize, filter, derive, validate, plot/export, manifest.
