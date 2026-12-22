# Phase-Diagram Workflow

OnePiece phase diagrams follow the same DataFrame-first boundary as other
evaluations: crawl raw calculation folders once, persist a self-contained
evaluation HDF, and perform candidate selection, thermodynamic evaluation, and
plotting from the HDF/DataFrame only.

## End-To-End Flow

```text
calculation folders
    -> crawl + materialize requested data
    -> evaluation HDF (df + crawl_audit + manifest)
    -> validated DataFrame
    -> candidate audit and cleaning
    -> symbolic free-energy expressions
    -> numerical scan
    -> stable-phase table and plot
```

The HDF is the reproducible hand-off between ingestion and evaluation. Its
`Path` column records origin but must not be used to reopen raw files during
evaluation.

## 1. Build The Evaluation HDF

```python
from onepiece import crawl_roots_to_evaluation_hdf

evaluation_hdf = crawl_roots_to_evaluation_hdf(
    {"bulk": "calculations/bulk", "surfaces": "calculations/surfaces"},
    "data/phase_candidates.hdf",
    read_electronic_files=False,
)
```

Choose crawl options according to the columns the application will require.
The output includes the calculation rows, row-level crawl accounting, and a
manifest of the roots, filters, and settings used to create it.

## 2. Load And Validate Materialized Columns

```python
from onepiece import read_evaluation_hdf

frame = read_evaluation_hdf(
    evaluation_hdf,
    capabilities=("base", "structures", "file_status", "thermochemistry"),
)
```

Validation fails early when the requested contract is missing. Add
application-specific columns with explicit, reviewable DataFrame operations;
for example, classify phase families, assign reference energies, calculate
formation energies, and add surface areas. Preserve the stable row identity
through every transformation.

## 3. Audit Candidate Selection

Phase stability is meaningful only for a well-defined candidate set. Use
generic validation rules from the backend and keep project-specific choices in
the application:

```python
from onepiece.phase_diagrams import (
    PhaseCandidateValidationRules,
    clean_phase_candidates,
    validate_phase_candidates,
)

rules = PhaseCandidateValidationRules()
audit = validate_phase_candidates(frame, phase_set="surface", rules=rules)
candidates = clean_phase_candidates(frame, phase_set="surface", rules=rules)
```

Inspect and save `audit`; do not hide excluded, incomplete, or invalid rows.
Real applications will usually supply explicit allowed elements, phase-family
labels, or exclusion rules based on their scientific scope.

## 4. Build Expressions And Scan The Phase Field

Each candidate needs a comparable energy or symbolic free-energy expression.
The high-level builder can construct expressions, evaluate them over one scan
coordinate and temperature, and summarize which rows are stable:

```python
import numpy as np

from onepiece.phase_diagrams import build_surface_phase_diagram

result = build_surface_phase_diagram(
    candidates,
    energy_column="formation_free_energy",
    normalized_energy_column=None,
    area_column="surface_area",
    x_symbol="mu_x",
    x_values=np.linspace(-2.0, 0.0, 201),
    t_values=np.array([298.15]),
    variables={"reservoir_energy": -1.0},
)

stable_summary = result.stable_summary
stable_index = result.field.stable_index
stable_energy = result.field.stable_energy
```

The names above are intentionally generic. An application project must define
the chemically correct energy column, reference convention, correction map,
variables, and scan bounds, and record those choices with its outputs. For
multiple facets or candidate families, use
`build_grouped_surface_phase_diagrams(...)` with an explicit group column.

## 5. Plot Without Raw-Folder Access

Plot `stable_index` on `result.x_values` and `result.t_values`, or plot/export
`stable_summary`. Resolve labels, structures, and provenance by joining the
winning indices back to `result.frame`. All required values come from the
loaded DataFrame and result object; the plot should be reproducible even when
the original calculation folders are unavailable.

## What Belongs Where

Put reusable expression construction, scanning, validation, summaries, and
provenance contracts in OnePiece core. Put the following in an application
project:

- calculation-root configuration and evaluation-HDF location
- material-specific candidate rules and reference values
- chemical-potential definitions and scan ranges
- figure layout, labels, colors, notebooks, reports, and generated artifacts

This boundary lets multiple applications share tested scientific machinery
without putting private paths or one-off scientific assumptions into the
package.
