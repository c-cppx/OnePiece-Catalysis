# OnePiece Codex Context

This repository is the OnePiece package project. Treat everything in the tree as
potentially important package code, tests, UI code, documentation, or package
maintenance tooling.

Thesis chapters, Chapter 3 phase diagrams, generated notebooks, local analysis
workspaces, generated reports, and other project applications of OnePiece live
outside this repository. On this workstation the current external application
workspace is `/Users/dk2994/Desktop/git/OnePieceApplications`.

## Start Here

- Work from `/Users/dk2994/Desktop/git/OnePiece`.
- Before editing, inspect the relevant code, scripts, docs, and tests. Use `rg`
  or `rg --files` first.
- Keep changes scoped to the requested task. Do not clean up unrelated dirty
  files or generated outputs unless explicitly asked.
- Do not invent scientific data. Distinguish exact references, fallbacks,
  missing calculations, partial jobs, complete jobs, invalid rows, and
  out-of-scope rows.
- Report exact paths and naming patterns when data is missing.
- Verify with the narrowest reliable check: targeted `pytest`, a workflow script
  rerun, regenerated CSV/report/figure, LaTeX compile, or visual inspection.
  State exactly what was run and what was not run.

## Critical Lesson: Generated Analysis Must Be Asset-Like

Recent Chapter 3 phase-table and descriptor-table work exposed a recurring
failure mode: treating generated CSVs, plots, and reports as loose files made a
small scientific rule change (`211_hk` supersedes low-k `211`) take far too
long. Future Codex chats must avoid repeating this.

Before changing or regenerating any generated analysis output:

- Build a concrete asset inventory first: each requested output, its generator
  script/function, input HDF/CSV files, parameters, downstream dependents, and
  existing manifest/audit files.
- Do not infer a workflow from filenames alone. Search for the generator with
  `rg`, inspect manifests, inspect timestamps only as secondary evidence, and
  identify stale side products before rerunning anything.
- Prefer one declared regeneration target over manual file-by-file fixes. If no
  target exists, create or document the missing asset group instead of silently
  patching outputs.
- Treat generated tables, plots, reports, and decks as materialized assets:
  they need source paths, parameters, row counts, exclusions, code version or
  script path, and a manifest that says how to rebuild them.
- Keep evaluation HDF-only unless the task is explicitly crawl/enrichment. In
  evaluation mode, never reopen calculation folders to recover data; `Path` is
  provenance text, not an input. Missing materialized columns must fail clearly
  or be reported as missing data.
- Keep reusable scientific rules in `src/onepiece`, not buried in Chapter 3
  scripts. Application scripts should mostly choose inputs, parameters, and
  output locations.
- When a requested change affects scientific row selection, regenerate and
  verify all downstream dependent assets, not only the first visible CSV.

For Chapter 3 alloy/surface phase analysis specifically:

- Current external application workspace:
  `/Users/dk2994/Desktop/git/OnePieceApplications`.
- Authoritative curated crawl output for evaluation:
  `OnePieceApplications/local/phd_thesis_figures/data/crawl_results/chapter3_evaluation.hdf`.
- Descriptor-table output group:
  `OnePieceApplications/local/output/audited_thesis_workflow/18_alloy_interaction_descriptors/tables`.
- If a `211_hk` surface family exists for a host, plain `211` rows are
  low-k/legacy and must normally be treated as superseded for comparable
  surface-alloy evaluation. There is one evidence-backed exception: for the
  Chapter 3 NiZn and NiGa alloying-energy screen, matched plain-`211` and
  `211_hk` calculations are interchangeable and may be pooled as one `211`
  family. The full surface-alloy databases give differences of at most 1.6 meV
  per modifier using the same elemental reservoirs and matched clean slabs:
  NiZn `3x3x4` with 1/2/3 Zn differs by -1.13/+0.49/-1.56 meV per Zn, and
  NiGa `4x3x4` with 2 Ga differs by +1.04 meV per Ga (`211_hk - 211`).
  This exception is limited to clean NiZn/NiGa surface-alloy formation or
  alloying energies at matched cell and modifier count; it does not authorize
  pooling CuZn/CuGa, different slab models, adsorption energies, or other
  thermodynamic properties without a new equivalence check.
- Modifier surface folders may be named `M-surface`, `M1-surface`,
  `M2-surface`, etc.; these are still modifier surface-alloy rows when the
  element matches the modifier.
- Surface alloy coverage is two-dimensional. For `211`, coverage is based on
  the step-edge row, not all atoms in the slab.
- For Chapter 3 `211`/`211_hk` alloy selection, every Ga or Zn atom must be
  exclusively in the uppermost step-edge row. Exclude terrace/subsurface
  modifier configurations even when total coverage is <=1 ML or their energy
  is lower. Check materialized HDF atomic coordinates; total modifier count,
  folder name, or coverage alone does not establish top-row occupancy.
  `onepiece.step_edge.step_edge_occupancy` audits the uppermost row using the
  declared row capacity and slab-normal heights; missing structures and
  ambiguous row boundaries require review and must not be silently included.
  The Ni 211/211_hk energy equivalence never overrides this geometry rule.
  The Chapter 3 audit and rebuild record is in
  `OnePieceApplications/local/phd_thesis_figures/figures/01_four_alloys/211_top_row_rebuild`;
  regenerate the declared group with
  `OnePieceApplications/scripts/thesis_workflow/rebuild_chapter3_211_top_row.py`.
- If regenerated tables include `211` alloy rows, verify that included paths use
  `/slabs/211_hk/`, except for the documented pooled NiZn/NiGa equivalence
  above. Report the included/excluded row counts by system and, for either Ni
  system, separately report the `211` and `211_hk` contributions.

Use current best-practice models as design guidance: AiiDA-style provenance
graphs for scientific data lineage, Dagster-style software-defined assets for
materialized tables/figures, Snakemake-style explicit inputs/outputs/configs for
rebuildable workflows, and DataFrame schema/expectation checks for implicit
scientific assumptions.

## Mandatory Cluster Submission Bundle Standard

Cluster submission work has repeatedly failed because setup scripts were tested
inside a populated workstation tree and silently depended on helpers, templates,
archives, or source calculation folders that were not transferred. Future chats
must treat every submission campaign as one self-contained deployment asset from
the beginning.

- The primary deliverable is one campaign directory and a matching `.tar.gz`.
  The user should need to copy only that directory or archive to the cluster.
- The campaign directory must contain its staging script, all sourced shell
  helpers, the exact `run.py` or calculation template, the exact Slurm submission
  template, every generated POSCAR/input file, a job manifest, provenance or
  asset metadata, a README with exact commands, a preflight script, and checksums.
- Do not depend on `~/Calculations/scripts`, a workstation calculation tree,
  `flat_cluster_poscars.tar.gz`, an old relaxed source folder, shell aliases, or
  another campaign unless that dependency is unavoidable, explicitly declared,
  and checked by preflight. Prefer bundling the dependency.
- Generated structures must be staged directly from bundled prepared inputs.
  Do not route them through a helper that insists on reopening an original
  calculation folder merely to obtain a POSCAR.
- Audit copied templates before bundling them. Check Python imports, scheduler
  directives, hard-coded users or paths, environment assumptions, and unintended
  follow-up actions such as automatic vibration submissions.
- The job manifest is the authoritative declaration of targets. The staging
  script must consume it rather than maintain a second hard-coded job list.
- Preflight must validate required commands, required files, checksums, manifest
  schema, unique target paths, expected job counts, and existence of every input
  structure before creating calculation folders.
- Verify the final archive at the actual transfer boundary: unpack it into an
  isolated temporary directory, run preflight there, and stage against an empty
  temporary calculation root. Confirm the expected counts of POSCAR, KPOINTS,
  run, and submission files. A dry run in the populated local calculation tree
  is not sufficient.
- Never submit during verification. `--submit` must remain a separate, explicit
  user action after dry-run and staged-folder review.
- The final response must identify the one directory/archive to copy, state that
  no parent-directory files are needed, list remaining external runtime
  requirements, and provide exact unpack, preflight, dry-run, stage, and submit
  commands.

The detailed reusable checklist is documented in
`docs/source/cluster_submission_bundles.md`.

## Product Direction

OnePiece is intended to become a dataframe-first scientific data backend and
local workbench for computational heterogeneous catalysis, not just a collection
of plotting scripts.

- The core user is a computational chemist, materials scientist, or student who
  works with ASE, pandas, VASP outputs, local HDF/parquet files, and thesis or
  publication workflows.
- The package should make ad hoc DFT workflows reproducible: crawl local
  calculation folders, normalize them into canonical DataFrames, add physical
  columns, preserve row identity, audit every transformation, and save reusable
  managed datasets.
- The scientific center is a canonical `pandas.DataFrame` with stable row
  identity, ASE structures, source paths, energies, descriptors, reference
  matches, workflow/audit metadata, and provenance.
- Prefer existing OnePiece functions and transparent `pandas.DataFrame`
  operations over custom ad hoc logic in scripts. When a task needs repeated
  chemistry, parsing, filtering, or plotting behavior, add or reuse a clear
  OnePiece function so scripts stay short and chemically readable.
- OnePiece should support practical catalysis workflows: surface and bulk phase
  diagrams, adsorption energies/free energies, gas and electrochemical reference
  schemes, Bader charge and magnetization descriptors, convergence analysis,
  reaction paths, structure thumbnails, and report-ready figure tables.
- FAIR and provenance are product requirements. Important outputs should record
  source files, row identities, reference schemes, corrections, workflow
  operation parameters, software version, and generated artifacts.
- Data provenance must cover the actual DataFrame operations, not only the
  final files. Each reusable operation should report which input columns were
  used, which columns were added or modified, which rows were removed or marked
  invalid, and the scientific reason for filtering when applicable.
- OnePiece should stay local-first. It is a workbench for private workstation,
  thesis, and cluster datasets; it is not a public database portal and should
  not require cloud services for normal use.
- The software should be understandable for new group members and chemists who
  know catalysis better than software engineering. Prefer clear API names,
  beginner-facing docs, worked examples, and explicit scientific assumptions.
- User-facing project scripts and notebooks should live in external application
  workspaces and call the package. Reusable chemistry, parsing, filtering, and
  plotting behavior belongs in the OnePiece core.
- Pymatgen can complement ASE where it clearly adds value, especially Materials
  Project access, slab generation, and active-site or structure tooling. ASE
  remains the primary structure object for OnePiece workflows.

## Architecture Direction

- Keep the backend package `onepiece` as the scientific authority. It owns data
  loading, schema/capability detection, reference resolution, thermochemistry,
  adsorption and phase-diagram calculations, validation, provenance, project
  persistence, and workflow execution.
- Keep `onepiece_studio` as a thin local UI. It owns layout, controls,
  navigation, selected/pinned row state, chart/table presentation, and local user
  preferences. It must not become a second implementation of scientific logic.
- Prefer V2 backend contracts that can be tested without Tk: `OnePieceFrame`,
  graph declarations, operation specifications, execution records, graph
  traces, migration results, phase-diagram scan results, and export results.
- New reusable workflows should be callable from plain Python first. The UI and
  external application projects should call the same backend operations instead
  of forking logic.
- Backend transformation functions should return or expose operation metadata
  that records input row count, filtered or excluded row count, output row
  count, used columns, added columns, modified columns, and row-filter reasons.
  Keep this metadata close to the DataFrame result so later plotting, reports,
  and saved datasets can show exactly what happened.
- Make reference schemes first-class metadata. Adsorption, OER, CO2 reduction,
  methanol synthesis, oxide-buffered phase diagrams, pH/potential corrections,
  and gas reservoirs are not comparable unless the reference convention is
  stored with the result.
- Treat row curation as an explicit workflow. Rows should be classifiable as
  included, excluded, review, or reference, with reasons stored in local overlays
  rather than mutating source HDF files.
- The UI direction is a dense local materials workbench: dataset open/profile,
  material filters, row counts, records table, structure/energy/reference
  inspector, reference preview, adsorption workflow, phase-diagram workspace,
  provenance/export, and local project save/load.
- Visualizers and UI workflow panels should show row accounting for each
  operation: rows given to the function, rows filtered or excluded, rows left,
  and the columns used or created. A plot should make it possible to trace back
  which DataFrame operation produced the plotted columns.
- New workflow features target Studio V2. The older Tk workbench is retained as
  a migration source and must not receive a parallel implementation.

## Repository Map

- `src/onepiece/`: backend package. Put reusable parsing, energetics,
  thermochemistry, reference assignment, validation, provenance, storage, and
  DataFrame transforms here.
- `src/onepiece/workbench_v2/`: strict DataFrame subclass, graph, operation,
  executor, trace, persistence, and migration contracts.
- `ui/src/onepiece_studio/`: thin Studio V2 Tk tracer plus separate Streamlit
  demo/tutorial commands. Workflow UI code delegates to backend APIs.
- Before changing the Tk workbench or another Studio frontend, read the scoped
  `ui/src/onepiece_studio/AGENTS.md`. It identifies the active frontend,
  documents the current Tk architecture, and records UI-specific failure
  patterns that tests must prevent.
- `tests/`: targeted package and UI tests.
- `examples/`: small package-facing examples only.
- `scripts/`: package maintenance scripts only.
- `/Users/dk2994/Desktop/git/OnePieceApplications`: external application
  workspace for thesis/research automation, generated notebooks, local analysis
  output, report artifacts, and application-specific tests.
- `/Users/dk2994/Desktop/git/OnePieceApplications/local/phd_thesis_figures/01_four_alloys/cluster_submission`:
  Chapter 3 cluster submission scripts and generated submission manifests.
- `docs/source/artifact_policy.md`: artifact policy. Do not commit large raw DFT
  outputs, caches, temporary LaTeX files, or private thesis internals by default.

## Important Data Roots

- Local calculation tree: `/Users/dk2994/Desktop/Uni/Calculations`
- Local Justus mirror: `/Users/dk2994/Desktop/Uni/justus/Calculations`
- Cluster calculation tree: `/home/ka/ka_ikft/ka_dk2994/Calculations`
- Deployed cluster scripts are runtime copies. Keep repo scripts canonical.

## Scientific Rules

### Scientific-value and export boundary

- Exporters and renderers may select rows, reshape tables, format values, and
  display existing columns. They must never calculate or reconstruct scientific
  quantities. Missing requested columns or missing/incompatible reference
  metadata are hard errors that must identify the absent column and expected
  reference scheme; there is no silent fallback.
- Scientific DataFrame transformations must use pandas operations whenever the
  transformation is expressible in pandas. Non-pandas code is reserved for
  work that is not a DataFrame operation, such as parsing a file or rendering
  an ASE structure.
- Do not retain or expose slab-minus-surface intermediate energy differences.
  Adsorption workflows keep only the final total adsorption energy and, in a
  separate explicitly normalized operation, adsorption energy per adsorbate.
- Adsorption-energy operations require explicit total-energy, surface-reference
  (name or energy), elemental-energy-table, and elemental-count-column inputs.
  Missing arguments or ambiguous reference choices are errors.
- Table and LaTeX exports should be assembled from pandas DataFrames (including
  pivoting/reshaping and `DataFrame.to_latex`) and must preserve source row
  identity, source column, units, and reference-scheme metadata in their asset
  manifest.

- Keep electronic energy `E` and Gibbs/free energy `G` separate and carry both
  consistently when the workflow supports them.
- Gas references, entropy corrections, H2/H2O reservoirs, oxide buffers,
  adsorption references, phase diagrams, Bader charge, magnetization, convergence
  status, and provenance are all scientifically significant.
- Reactions with gas phases need entropy/free-energy handling where available.
- Do not claim missing calculations are complete. Mark incomplete sections
  explicitly and list what remains.
- For surface/alloy reference logic, inspect existing reference-resolution code
  and generated audit tables before changing behavior.

## Jupyter Notebook Rule

- Create notebook workflows as plain Python scripts first.
- Only convert scripts to `.ipynb`, execute notebooks, or test notebooks when
  the user explicitly asks for that.
- In the sandbox, Jupyter execution often fails or hangs because kernels need
  localhost ports, runtime directories, or environment access. Do not rely on
  notebook execution as the default verification path.
- If a notebook deliverable is required, keep the Python source/regeneration
  script as the reproducible authority and report whether the `.ipynb` was
  actually executed.

## Sandbox And Failure Avoidance

- Network access is restricted. Do not assume internet, GitHub, package
  installation, ResearchRabbit, Materials Project, or other external APIs are
  available. Use local files first and ask for exports, DOI lists, PDFs, or
  metadata when a connector is unavailable.
- Do not write outside the repo, `/tmp`, or the configured temporary directory
  without explicit approval. External calculation trees should normally be read
  or dry-run targets, not edited directly from Codex.
- Commands that open GUI apps, browsers, `open`, `osascript`, `scp`, cluster
  access, or remote operations need approval or must be left as instructions for
  the user to run.
- Cluster commands such as `sbatch`, module loading, and Justus-only paths cannot
  be validated locally. Prefer dry-runs, generated inventories, staged folder
  checks, and script syntax checks. Do not use `--submit` unless submission of
  all staged jobs is intended.
- Jupyter, Matplotlib, ASE, and LaTeX may try to write caches outside the repo.
  Prefer repo-local caches, for example:

  ```bash
  export MPLCONFIGDIR="$PWD/.tmp_mpl_cache"
  export XDG_CACHE_HOME="$PWD/.tmp_mpl_cache"
  ```

- If imports fail because the package is not installed editable, prefer the repo
  environment when available or run narrow scripts with `PYTHONPATH=src`.
- POV-Ray rendering may fail if `povray` is not installed or structure files are
  missing. Verify source structures and generated images before claiming visual
  assets are ready.
- LaTeX compilation may fail because of missing packages or missing generated
  figures. Compile only when needed, inspect the log, and report unresolved
  warnings or missing assets.
- Avoid long full-workflow reruns unless the task requires them. Use targeted
  reruns and clearly state residual risk.

## Common Verification Commands

Use the narrowest command that covers the touched area:

```bash
python -m pytest -q tests/test_adsorption.py
python -m pytest -q tests/test_phase_diagrams.py
python -m pytest -q tests/test_convergence_appendix.py
python -m ruff check src ui/src tests examples
python scripts/release_check.py --skip-docs --skip-build
```

For thesis workflow scripts, inspect the script first and run the smallest
relevant script or function-level check. For generated figures or PDFs, verify
that output files exist and visually inspect important images when possible.
