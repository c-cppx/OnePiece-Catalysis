# OnePiece Agent Harness

This page is the startup harness for Codex or another coding agent working in
this repository. It does not replace `AGENTS.md`; it turns the repeated project
context into a task router.

## Startup Checklist

Before changing files:

1. Run `python scripts/agent_context.py --task "<short task description>"`.
2. Read the docs and tests listed for the detected task family.
3. Inspect the relevant source files with `rg` before editing.
4. Check `git status --short` and leave unrelated dirty files untouched.
5. Choose the narrowest reliable verification command.

## Project Interpretation

OnePiece is a dataframe-first scientific backend for computational
heterogeneous catalysis. The package is not only a plotting collection or UI.
The scientific center is a canonical pandas DataFrame with
stable row identity, ASE structures, source paths, energies, descriptors,
reference matches, workflow audit metadata, and provenance.

External application workflows are demanding local research clients of that
backend. They are allowed to use private data and generated local artifacts, but
they must distinguish exact references, fallbacks, incomplete jobs, partial
jobs, invalid rows, and missing calculations.

## Task Routing

Use this table first. If a task fits multiple rows, read all matching source
docs but keep edits scoped to the smallest affected layer.

| Task family | Read first | Preferred implementation home | Narrow verification |
|---|---|---|---|
| Backend scientific behavior | `docs/source/onepiece_backend_api.md`, `docs/source/dataframe_schema.md`, relevant `src/onepiece/*` module | `src/onepiece/` | Targeted `pytest` for the touched module |
| Workflow/provenance behavior | `docs/source/fair_and_provenance.md`, `tests/test_workflow_provenance.py`, `tests/test_provenance.py` | `src/onepiece/workflows/`, `src/onepiece/provenance.py` | `PYTHONPATH=src:ui/src python -m pytest -q tests/test_workflow_provenance.py tests/test_provenance.py` |
| Studio V2 workflow | `docs/source/onepiece_studio_v2.md`, `docs/source/onepiece_studio_architecture.md`, `docs/source/node_workbench_design.md`, `ui/README.md` | Frame/graph/executor contracts in `src/onepiece/workbench_v2/`; scientific operations in `src/onepiece/`; presentation in `dataframe_workbench_v2.py` | `tests/test_workbench_v2.py` and the real Tk tests in `tests/ui/test_workbench_v2_ui.py` |
| External thesis/application workflows | `docs/source/pandas_workflow_style.md`, `../OnePieceApplications/local/phd_thesis_figures/README.md`, relevant `../OnePieceApplications/scripts/thesis_workflow/*` | External script-first, config-driven workflow; backend only for reusable scientific logic | Targeted external workflow script rerun plus relevant external tests when requested |
| Convergence analysis | `../OnePieceApplications/scripts/thesis_workflow/09_convergence_appendix.py`, `docs/source/artifact_policy.md`, `../OnePieceApplications/local/phd_thesis_figures/01_four_alloys/cluster_submission/README.md` | External discovery/report scripts plus backend convergence helpers | External workflow tests when requested; package tests for touched backend helpers |
| Cluster submission | `docs/source/cluster_submission_bundles.md`, `../OnePieceApplications/local/phd_thesis_figures/01_four_alloys/cluster_submission/README.md` | One self-contained campaign directory and `.tar.gz` under the external Chapter 3 cluster-submission workspace | Extracted-bundle preflight plus staging against an empty temporary calculation root; do not submit unless explicitly asked |
| Tutorial/script-first workflows | `docs/source/pandas_workflow_style.md`, `../OnePieceApplications/notebooks/tutorial_workflows/README.md` | `../OnePieceApplications/notebooks/tutorial_workflows/` and package-safe examples | Run the external tutorial workflow when inputs are available |
| Artifact/package policy | `docs/source/artifact_policy.md`, `docs/source/release_workflow.md` | `.gitignore`, packaging config, docs | `python scripts/release_check.py --skip-docs --skip-build` when feasible |

## Non-Negotiable Rules

- Do not invent scientific data.
- Do not silently treat fallbacks as exact references.
- Do not make adsorption, free-energy, OER, CO2RR, methanol, oxide-buffered,
  pH, potential, or gas-reservoir results comparable unless the reference
  convention is explicit.
- Keep `E` and `G` separate.
- Preserve stable row identity. Prefer `Name`; when sources are merged, also
  preserve `source_hdf` and `source_row`.
- Keep row accounting visible: input rows, filtered rows, output rows, columns
  used, columns added, and scientific filter reason.
- New scientific behavior belongs in backend services or workflow contracts;
  the workbench configures and presents those operations.
- Cluster submission scripts live in the external Chapter 3 workspace. Deployed
  copies are runtime copies.
- Every cluster campaign must be delivered as one self-contained folder/archive
  with bundled inputs, helpers, execution templates, scheduler template,
  manifest, checksums, README, and preflight. Test the extracted archive against
  an empty calculation root; a populated-tree dry run is insufficient.
- Use dry-run discipline for cluster staging and submission.

## Pandas Workflow Rule

Thesis and tutorial workflow scripts should read like lab protocols:

```text
load inputs
inspect/profile rows
normalize columns
filter with explicit reasons
derive scientific quantities through OnePiece
validate row counts and references
plot/export
write manifest/provenance
```

Use functions only when one of these is true:

- The logic is used more than three times total.
- The function is a reusable backend scientific operation.
- The function needs focused tests or provenance.
- The function name carries a real workflow concept, such as
  `assign_surface_references` or `build_convergence_inventory`.

Do not extract one-off pandas manipulations into vague helpers such as
`prepare_dataframe`, `clean_dataframe`, or `postprocess_results` when inline
recipe code would be clearer.

## Common Failure Modes

- Reintroducing thesis/application folders such as `local/`, `notebooks/`, or
  `scripts/thesis_workflow/` into this package repository. They belong in the
  external application workspace; Chapter 3 cluster submission scripts belong
  under `../OnePieceApplications/local/phd_thesis_figures/01_four_alloys/cluster_submission/`.
- Treating external application scripts as public package code. They may be
  real and important, but they are not part of the distributable package.
- Re-running long workflows without first identifying the narrow source table,
  cache, or generated artifact that needs to change.
- Adding UI logic that duplicates backend scientific operations.
- Reporting that calculations are complete without checking exact paths,
  completion markers, and generated inventories.
- Collapsing surface/bulk, per-area/per-atom/per-Ga, or E/G normalization units.

## Recommended First Command

```bash
python scripts/agent_context.py --task "describe the current task here"
```

The script prints repo status, task-family matches, docs to read, commands to
consider, and the largest workflow scripts likely to be affected.
