# Canonical DataFrame Schema

OnePiece is dataframe-first. The package does not require every dataset to have
every column, but several column names have stable meaning across the backend,
the tutorials, and OnePiece Studio.

This page documents that implicit contract explicitly. Treat it as the schema
for a OnePiece-compatible catalytic dataset.

## Row Identity

| Column | Required | Meaning |
|---|---:|---|
| `Name` | yes | Stable row label for a calculation, structure, gas reference, surface, adsorbate, or pathway image. |
| `source_hdf` | recommended | Source file that produced the row. |
| `source_row` | recommended | Row identifier inside the source file. |
| `crawl_label` | recommended | Short label for the crawl root or source batch. |
| `evaluation_status` | recommended | HDF evaluation status, usually `included` for rows in the `df` key. |
| `evaluation_filter_reasons` | recommended | Semicolon-separated curation reasons for evaluation rows; empty for included rows. |
| `dataset` | recommended | Short source dataset name. |
| `dataset_label` | recommended | Human-readable source label. |

`Name` is the canonical index after `ensure_name_index(...)`. If multiple
sources are merged, `source_hdf` plus `source_row` should be used for stable UI
state, provenance, and row review.

## Structures

| Column | Required | Meaning |
|---|---:|---|
| `struc` | recommended | Preferred ASE `Atoms` object for the row. |
| `CONTCAR` | optional | ASE `Atoms` object read from a VASP `CONTCAR`. |
| `structure` | optional | Alternative ASE `Atoms` object column. |
| `atoms` | optional | Alternative ASE `Atoms` object column. |
| `Path` | recommended | Calculation folder or source path; provenance only in evaluation HDFs. |

The backend searches structure columns in this order in several helper
functions:

```text
struc, CONTCAR, structure, atoms
```

For new datasets, prefer `struc`.

## Energies And Forces

| Column | Required | Meaning |
|---|---:|---|
| `E` | yes for energetics | Electronic energy, normally in eV. |
| `G` | optional | Gibbs free energy after thermochemical correction. |
| `fmax` | recommended | Maximum force, usually eV/A. |
| `E_ZPE` | optional | Zero-point energy correction. |
| `Cv_trans` | optional | Gas translational heat-capacity contribution in eV. |
| `Cv_rot` | optional | Gas rotational heat-capacity contribution in eV. |
| `Cv_vib` | optional | Vibrational heat-capacity contribution in eV. |
| `S_trans` | optional | Gas translational entropy in eV/K. |
| `S_rot` | optional | Gas rotational entropy in eV/K. |
| `S_vib` | optional | Vibrational entropy in eV/K. |
| `free_energy_expression` | recommended | SymPy object for the row free energy, conventionally `G_i(T) - sum(n_element * mu_element)`. |
| `free_energy_source_column` | derived | Energy column used to build `free_energy_expression`, normally `E` or `G`. |
| `free_energy_missing_terms` | derived | Semicolon-separated thermal terms missing from the symbolic expression. Empty means no expected term was missing. |

`add_gibbs_free_energy(...)` uses gas-phase rows differently from surface and
adsorbate rows. Gas rows use translational, rotational, and vibrational terms.
Surface and adsorbate rows use vibrational terms only.

`add_free_energy_expressions(...)` in `onepiece.thermo` adds the canonical
SymPy expression column to any compatible dataframe. When the expression is
built from `E`, available thermal terms are kept symbolic in `T`; elemental
composition is inferred from element-count columns, ASE structures, or
`Formula`. Values are then obtained by substituting `T` and chemical potentials
such as `mu_Cu`, `mu_Ga`, `mu_Zn`, and `mu_O`. Missing thermal terms are not
invented; they are listed in `free_energy_missing_terms`.

## Chemistry Labels

| Column | Required | Meaning |
|---|---:|---|
| `Formula` | recommended | Chemical formula string. |
| `record_class` | recommended | Semantic row class such as `gas_reference`, `surface`, `bulk`, or `adsorbate`. |
| `adsorbate` | derived | Adsorbate label inferred from name or workflow metadata. |
| `surface_key` | derived | Clean-surface matching key. |
| `is_adsorbate` | derived | Boolean marker for adsorbate rows. |

Name-based inference is useful for old HDF files, but it should not be the only
source of truth in publication datasets. Prefer explicit `record_class`,
`adsorbate`, and reference metadata when possible.

## Surface References

| Column | Required | Meaning |
|---|---:|---|
| `surface_ref_name` | derived | Matched clean-surface row name. |
| `surface_ref_E` | derived | Electronic energy of the matched clean surface. |
| `surface_ref_G` | optional | Free energy of the matched clean surface. |
| `surface_ref_formula` | derived | Formula of the clean-surface reference. |
| `surface_ref_status` | recommended | Reference match status such as `ok`, `missing`, or `ambiguous`. |
| `surface_ref_ambiguous` | derived | Boolean ambiguity flag. |

Ambiguous or missing references should block automatic adsorption-energy
interpretation. They can still be shown in the UI, but they should not silently
enter thermodynamic plots.

## Adsorption Outputs

| Column | Required | Meaning |
|---|---:|---|
| `adsorption_energy` | optional | Generic adsorption energy in eV. |
| `adsorption_free_energy` | optional | Generic adsorption free energy in eV. |
| `E_ads_*_eV` | optional | Adsorbate-specific per-adsorbate energy. |
| `E_ads_*_total_eV` | optional | Total adsorption energy for the row. |
| `n_*_adsorbates` | optional | Adsorbate count used for normalization. |

These columns are not fully reusable without reference-scheme metadata. For
publication-grade datasets, store the `ReferenceScheme` in managed dataset
provenance when calling `save_dataset(...)`.

## Calculation files

`Path` is the only calculation-location column. OnePiece does not materialize
redundant `final_traj_path`, `outcar_path`, `kpoints_path`, `contcar_path`, or
other per-file path aliases. The corresponding file is resolved from `Path`
only while an explicitly requested crawl/enrichment operation is running.
Evaluation workflows should read materialized columns such as `has_acf`,
`has_chgcar`, `has_potcar`,
`frequencies_cm1`, `highest_frequency_cm1`, `atomic_charges`,
`integrated_electron_populations`, and DOS summary columns instead of reopening
the folders named by `Path`.

An evaluation HDF should contain keys named `df`, `crawl_audit`, and `manifest`.
Use `read_evaluation_hdf(...)` to load the `df` key and
`validate_evaluation_frame(...)` to report missing materialized columns for the
capabilities a workflow needs.

`read_evaluation_hdf(...)` requires a strict manifest contract by default. The
manifest records `onepiece.evaluation_hdf.v1`, the dataframe key, row count,
ordered columns, persisted pandas dtypes, available capabilities, and a SHA-256
schema fingerprint. A mismatch fails before evaluation begins; OnePiece never
tries to repair it from `Path`. For a deliberate one-time legacy migration,
pass `require_contract=False`, then rewrite the file with
`write_evaluation_hdf(...)` before using it in a reproducible workflow.

## Provenance Columns And Manifest Fields

Managed datasets store most provenance in `manifest.json`, not row columns.
Important manifest fields are:

| Field | Meaning |
|---|---|
| `dataset_id` | Stable local dataset identifier. |
| `storage_format` | `parquet` or `hdf`. |
| `columns` | DataFrame columns present when saved. |
| `object_columns` | Columns written to the Python-object sidecar. |
| `metadata` | Human/publication metadata such as license and citation. |
| `provenance` | JSON-native entities, activities, agents, FAIR metadata, and reference scheme. |

The practical rule is:

```text
columns describe the table
manifest metadata describes the dataset
manifest provenance describes how the table was created
```

## Minimum Useful Dataset

A small dataset that supports useful OnePiece workflows should contain:

```text
Name
E
Formula
Path
struc
fmax
record_class
```

A reusable catalysis dataset should additionally include:

```text
source_hdf
source_row
surface_ref_name
surface_ref_E
adsorbate
reference scheme in manifest provenance
license and citation in manifest metadata
```
