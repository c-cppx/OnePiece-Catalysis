# Rebuilding Generated Assets

OnePiece package code owns reusable crawling, HDF validation, row selection,
phase-diagram algorithms, and provenance contracts. Application repositories
own material-specific inputs and generated tables, figures, reports, and decks.

For the local Chapter 3 workflow, the authoritative command index is:

```text
/Users/dk2994/Desktop/git/OnePieceApplications/scripts/thesis_workflow/README.md
```

The normal rule-change loop is one targeted package test followed by one
declared application materialization:

```bash
cd /Users/dk2994/Desktop/git/OnePiece
PYTHONPATH=src python -m pytest -q tests/test_phase_diagrams.py \
  -k comparable_surface_alloy

cd /Users/dk2994/Desktop/git/OnePieceApplications
python scripts/thesis_workflow/workflow.py materialize \
  chapter3-descriptors --with-dependencies --verify
```

Inspect the asset dependency graph without writing outputs:

```bash
python scripts/thesis_workflow/workflow.py list
python scripts/thesis_workflow/workflow.py plan chapter3-descriptors
```

Validate existing outputs without rebuilding them:

```bash
python scripts/thesis_workflow/workflow.py validate chapter3-descriptors
```

An asset group is considered valid only when its declared inputs exist, its
output inventory is complete, its manifest references existing files, and its
scientific row-selection checks pass. For Chapter 3 descriptor outputs, all
included `211` rows must use `/slabs/211_hk/`; plain `/slabs/211/` rows are
superseded.

Evaluation commands remain HDF-only. The `Path` column is provenance and must
not be used to recover missing structures or calculation data during evaluation.

The canonical Chapter 3 graph is:

```text
chapter3_evaluation.hdf
  -> oxide-buffered reference/scan/candidate tables
  -> current phase diagrams (temperature + normalization are path dimensions)
  -> descriptor/model tables
  -> reports
```

Rebuild every declared Chapter 3 group with one command:

```bash
cd /Users/dk2994/Desktop/git/OnePieceApplications
PYTHONPATH=/Users/dk2994/Desktop/git/OnePiece/src \
python scripts/thesis_workflow/workflow.py \
  --temperatures-k 500,573 materialize chapter3-all \
  --with-dependencies --verify
```

`phase_diagrams/current/chapter3_phase_asset_manifest.json` is the canonical
phase index. Generator staging directories are temporary and are not assets.
Manifests use paths relative to the application root where possible so the
workspace can be moved without rewriting provenance.
