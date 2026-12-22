# onepiece-studio Documentation

`onepiece-studio` is a local scientific database workbench for computational
chemistry and materials science.

It combines:

- `onepiece`: a backend engine for scientific `pandas.DataFrame` workflows
- `onepiece_studio`: a local UI for search, filtering, visualization, project
  state, and structure inspection

The package is designed for local HDF datasets, ASE structures, adsorption and
phase-diagram workflows, reaction-path analysis, and reproducible scientific
curation. Raw calculation folders are ingestion inputs; reusable evaluation
starts from a self-contained HDF and its materialized DataFrame.

## Package Boundary

`onepiece` is the reusable scientific backend. It owns crawling, schemas,
DataFrame transformations, thermochemistry, phase-diagram algorithms,
validation, provenance, and persistence. Application repositories own the
material-specific configuration, notebooks, reports, private paths, and
generated figures that call those backend operations. OnePiece Studio is a thin
local interface over the backend, not a separate scientific implementation.

## What This Site Covers

- how to install and launch the package
- how to run the built-in package QA
- how to use the Python API and CLI
- how the UI works with `pandas` and ASE
- how to think about the package if ASE is already your native tool
- how the package is architected internally
- how to adapt the workbench to local scientific datasets

```{toctree}
:maxdepth: 2
:caption: Getting Started

tutorial
studio_philosophy
first_day_student
load_first_lab_dataset
troubleshooting
api_usage
quality_control
changelog
pandas_ase
from_notebook_to_fair_dataset
```

```{toctree}
:maxdepth: 2
:caption: ASE-Focused Guide

ase_user_guide
ase_structures_in_dataframes
dataframe_schema
fair_and_provenance
vasp_charge_and_dos
xarray_vasp
```

```{toctree}
:maxdepth: 2
:caption: Package And Product Design

backend_overview
crawl_to_hdf_backend
phase_diagram_workflow
bundled_hdf_backend_tutorial
function_inventory
artifact_policy
rebuilding_generated_assets
cluster_submission_bundles
node_workbench_design
onepiece_studio_v2
node_framework_decisions
recipe_contract_inventory
shared_recipe_data_model
testing_strategy
tkinter_project_persistence
agent_harness
column_review
logos
onepiece_studio_architecture
architecture_for_ase_catalysis
onepiece_backend_api
release_workflow
```

```{toctree}
:maxdepth: 2
:caption: Scientific Workflows And Examples

visualization_recipes
catalysis_hub_worked_example
cuga_worked_example
electrochemical_oer_tutorial
co2rr_methanol_reference_tutorial
phase_aware_adsorption_screening
methanol_feed_transition_thermodynamics
pandas_workflow_style
published_dft_data_intake
```

## First Look

Start the local workbench:

```bash
onepiece-studio
```

Or open a V2 or migratable workspace:

```bash
onepiece-studio v2 "/path/to/project.onepiece-v2.json"
```

Run the bundled package self-test:

```bash
onepiece-studio qa
onepiece-studio doctor
```
