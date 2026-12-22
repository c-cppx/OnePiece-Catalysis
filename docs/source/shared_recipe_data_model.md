# Shared Scientific Data Model For Recipes

## Purpose

Recipes cannot be planned reliably until the data they consume has a precise,
shared meaning. This document defines the common data contract first and then
states exactly what each recipe additionally requires.

The rules are:

1. A recipe role is not a dataframe column name.
2. Every physical quantity has a kind, unit and grain.
3. Every row keeps stable identity and provenance.
4. Every reference calculation or reservoir is explicit.
5. ASE may derive composition and geometry, but it does not determine the
   intended scientific role of a row.
6. Missing, invalid, unmatched and review rows are retained and reported.

## 1. Four kinds of recipe data

Every recipe definition separates four kinds of information.

| Kind | Meaning | Example |
|---|---|---|
| Source data | Values already present in a connected dataframe or file | total energy, ASE object, ACF path |
| Semantic binding | User confirmation of what a source value means | `my_col_7` is electronic energy in eV per cell |
| Scientific configuration | A choice not discoverable from the dataframe | Cu bulk reservoir, normalize per modifier |
| Derived data | A value produced by a declared backend operation | Ga atom count derived from ASE, formation energy |

The UI must never blur these categories. In particular, a folder token can be
source data, but it only becomes a system/facet/state key after a semantic
binding is confirmed.

## 2. Data required by every recipe

Every executable recipe instance requires the following, regardless of its
scientific family.

### 2.1 Table and row identity

| Field | Requirement |
|---|---|
| input dataframe | One connected `pandas.DataFrame` for every declared input port |
| dataset identity | Stable dataset id or source fingerprint |
| row identity | Stable `row_uid`; source index fallback must be identified as weaker provenance |
| source provenance | Dataset/file/root identifier and, when available, relative path and source row |
| row status | included, excluded, review, reference, invalid, or unparsed |

Recipes operate on row identities, not transient display positions.

### 2.2 Semantic binding

Every required role stores:

| Binding field | Meaning |
|---|---|
| `role_id` | Stable recipe vocabulary such as `target_energy` |
| `source_kind` | column, scalar, ASE-derived, reference table, file, or expression |
| `source` | Actual column, value, file rule, table port, or expression |
| `value_type` | number, text, boolean, ASE object, composition, array, path |
| `unit` | eV, eV/atom, K, Å, Å², electron, μB, cm⁻¹, etc. |
| `grain` | per row, cell, atom, formula unit, modifier, adsorbate, area, site, or mode |
| `null_policy` | error, invalid, review, or retain missing |
| confirmation | suggested or user-confirmed |

Unit and grain are part of the data definition. A numeric column without them
is not yet suitable for a scientific recipe.

### 2.3 Execution and output definition

Every recipe also stores:

- recipe kind and version;
- output column/table names;
- overwrite policy;
- invalid/review-row policy;
- software version and backend function;
- input/output row counts;
- columns read, added, modified and removed;
- diagnostic codes and affected row identities.

### 2.4 Data not universally required

The following are common but not mandatory for every recipe:

- ASE structure;
- energy;
- composition;
- reference rows;
- calculation path;
- temperature;
- atom-resolved arrays.

For example, IR matching needs frequencies but may not need an ASE structure;
a table rename needs neither structure nor energy.

## 3. Shared scientific data objects

These reusable contracts should be implemented once.

### 3.1 Energy quantity

An energy binding contains:

- numeric value column;
- meaning: electronic energy, enthalpy, Gibbs/free energy, ZPE, correction,
  barrier, chemical potential, or already-normalized energy;
- unit, normally eV;
- grain, normally per calculation cell before normalization;
- calculation method label when known;
- missing/non-finite policy.

Electronic energy and Gibbs/free energy are different quantity kinds even when
both use eV.

### 3.2 Structure and composition

A structure binding contains an ASE `Atoms` object, its source/parse status and
atom ordering. From it OnePiece may derive:

- chemical formula;
- element counts;
- atom count;
- cell, volume and surface area;
- positions, layers and coordination;
- constraints, tags, initial/final magnetic moments where present.

The user still defines whether the row represents a bulk phase, clean slab,
surface alloy, adsorbed state, gas species, transition state, or other role.

A composition binding may instead use explicit count columns when no structure
exists. If ASE and explicit counts disagree, the recipe blocks or marks review;
it does not silently choose one.

### 3.3 Reference scheme

A reference scheme contains one record per reservoir/reference species:

| Field | Meaning |
|---|---|
| species id | Element, molecule, compound or pseudocomponent |
| phase/state | bulk, gas, aqueous, adsorbed, isolated atom, etc. |
| value | energy or chemical-potential value/expression |
| quantity kind | electronic energy, Gibbs energy, chemical potential |
| unit and grain | for example eV/molecule or eV/atom |
| source | constant, row id, connected table or expression |
| corrections | named ZPE, entropy, empirical or electrochemical terms |
| conditions | temperature, pressure, pH, potential when applicable |
| provenance | source dataset/row, method and user note |

References of different quantity kinds or incompatible conditions cannot be
mixed without an explicit conversion/correction operation.

### 3.4 Reference matching

Whenever target rows use reference rows, the recipe needs:

- target key role(s);
- reference key role(s);
- cardinality;
- duplicate policy;
- unmatched-target policy;
- unused-reference policy;
- selected-reference provenance.

Possible selection rules include explicit row selection, unique match, lowest
energy among a declared candidate set, or another named aggregation. The rule
is part of provenance.

### 3.5 Stoichiometry

A stoichiometry object contains species ids and signed coefficients. It also
stores the basis of one reaction/event and the balance audit for elements and,
where relevant, charge. Positive/negative sign convention must be declared.

### 3.6 Atom-resolved quantity

Charge, magnetic moments, forces and other per-atom values share:

- array column;
- value type and unit;
- atom ordering tied to a structure binding;
- method/source;
- length and coordinate consistency checks;
- optional atom grouping or mapping to a reference structure.

## 4. Recipe-specific requirements

Legend: **R** = required; **A** = required by one valid alternative path;
**O** = optional; **D** = derived output/input that OnePiece may materialize.

### 4.1 Basic energetics

| Recipe | Required source roles | User scientific configuration | Derived outputs |
|---|---|---|---|
| Linear energy combination | R: one or more compatible energy quantities | coefficient for every term; constant; output kind/unit/grain | combined energy |
| Elemental formation/mixing | R: target energy; A: ASE structure or element-count columns; R: reference scheme covering every element | target quantity kind; reservoir phase for every element; normalization | element counts if ASE used; total and normalized formation energy |
| Bulk alloy formation | R: alloy energy; A: structure or host/modifier counts; R: host and modifier reservoirs | identify host/modifier; bulk/atomic reservoir choice; total/per-atom/per-modifier basis | composition fraction; formation energies |
| Surface-alloy formation | R: alloy-slab energy; R: clean-slab reference energy; A: structure or composition difference; R: exchanged-species reservoirs | clean matching keys; exposed-surface count; per-modifier/per-area/per-site basis; geometry eligibility | composition difference, area/site coverage, formation energy, match audit |
| Adsorption energy | R: adsorbed-state energy; R: clean-surface reference; A: adsorbate stoichiometry or target/reference composition difference; R: adsorbate reservoir scheme | surface matching; reference equation; sign; per-cell/per-adsorbate basis | adsorbate counts, adsorption energy, match audit |
| Reaction energy | R: state energy/free-energy values; R: state id; R: reaction stoichiometry | direction; energy zero; quantity kind; normalization | reaction energy and balance audit |

No recipe may combine electronic energy with Gibbs energy merely because both
columns are numeric.

### 4.2 Thermodynamics and phase stability

| Recipe | Required source roles | User scientific configuration | Derived outputs |
|---|---|---|---|
| Gibbs/free energy | R: electronic energy; A: materialized corrections or frequencies/thermo terms; R: phase/state type | temperature; pressure/standard state; correction model; missing-term policy | each named correction and final `G`; never overwrite `E` |
| Chemical potential | R: reference energy/free energy and species identity | reservoir model; T/P/pH/potential variables and bounds | symbolic/numeric chemical potential |
| Surface free energy | R: slab/candidate free-energy base; R: composition difference; R: surface area; R: reservoir scheme | number of exposed surfaces; normalization; conditions | free-energy expression per area |
| Surface phase diagram | R: candidate phase expressions/free-energy inputs; R: phase labels; R: scan variables | candidate filtering; variable ranges; grouping; tie tolerance | stable field/grid, transitions, row audit |
| Bulk phase stability/hull | R: composition; R: formation energy/free energy | elemental references; composition basis; tolerance | hull distance, stable/metastable labels |
| Electrochemical correction | R: free-energy state; R: electron/proton stoichiometry | CHE or other model; pH, potential, temperature; reference electrode | corrected free-energy expression |

Phase stability outputs describe thermodynamic stability, not catalytic activity
or selectivity.

### 4.3 Charge, magnetism and electronic structure

| Recipe | Required source roles | User scientific configuration | Derived outputs |
|---|---|---|---|
| Atomic charge import | R: ASE structure; A: ACF data, CHGCAR, or materialized charge array; A for CHGCAR: valence reference | method; sign; coordinate tolerance; missing-file policy | atomic charge/electron arrays, totals, quality status |
| Charge transfer | R: target structure/charges; R: reference structure/charges | reference matching; atom mapping; adsorbate/surface groups; residual tolerance | atom/group deltas, balance residual, mapping audit |
| Magnetic moments | R: structure containing moments or materialized moment array | scalar/component; atom groups; aggregation | atomic/group/total moments |
| DOS/PDOS integration | R: DOS data/file; O: structure for element/atom selection | Fermi alignment; window; spin; orbitals; normalization | integrated DOS and long plot table |
| Band centre/filling | R: energy grid and selected DOS signal | window; spin; selection; normalization | centre, filling, empty-signal diagnostics |
| Charge-density profile | R: CHGCAR/grid and cell | axis/line/plane; spin/charge channel; normalization | profiles/slices and integrated quantities |

`ACF.dat`/Bader and nearest-atom CHGCAR integration are distinct methods and
must remain distinguishable in every output.

### 4.4 Geometry, paths, convergence and spectroscopy

| Recipe | Required source roles | User scientific configuration | Derived outputs |
|---|---|---|---|
| ASE geometry descriptors | R: ASE structure | layer axis/tolerance; neighbor cutoff; optional host/modifier | layers, coordination, distances, quality flags |
| Adsorption-site audit | R: adsorbed structure; R: clean-surface structure | reference matching; atom mapping; top-layer/site/desorption tolerances | adsorbate indices, site, distance, reconstruction/dissociation flags |
| Convergence | R: measured energy/result; R: tested parameter; R: series key; O: atom/count normalization | reference point; strict/loose limits; total/difference mode; series splitting | deviations, pass level, incomplete-series audit |
| Reaction path/barrier | R: path key; R: image/order coordinate; R: energy; O: structure | endpoint/zero; completeness; forward/reverse direction | relative profile, barriers, geometry summary |
| Vibrational/IR matching | R: frequency arrays; R: species/state key | references; scaling; tolerance; imaginary-mode policy | peak matches, unmatched modes, quality flags |

## 5. Port definitions per recipe

The graph must expose separate ports when data have different roles.

| Recipe family | Ports |
|---|---|
| Linear/formation | `targets`, optional `reservoirs` |
| Alloy formation | `alloys`, `reservoirs` |
| Surface alloy | `surface_alloys`, `clean_surfaces`, `reservoirs` |
| Adsorption | `adsorbed_states`, `clean_surfaces`, `reservoirs` |
| Reaction | `states`, `reactions` |
| Charge transfer | `targets`, `references` |
| Phase diagram | `candidates`, `reservoirs` |
| Convergence | `series`, optional `production_references` |
| Reaction path | `images`, optional `endpoint_references` |
| IR matching | `calculated_frequencies`, `reference_bands` |

These ports can connect to different outputs of the same dataframe source, but
they remain separate graph inputs so matching and provenance are visible.

## 6. Shared preflight for all recipes

Before execution, every recipe runs the same base checks:

1. all required ports are connected;
2. every required role is confirmed;
3. selected columns still exist;
4. value types, units and grains are compatible;
5. required values are non-null and finite according to policy;
6. stable row identities exist;
7. reference matching cardinality is valid;
8. output names do not collide unless overwrite was explicitly approved;
9. recipe-specific balance/geometry/method checks pass;
10. input, invalid, review and expected output row counts are shown.

Preflight returns a structured result, not a single boolean:

```text
ready
blocking_errors[]
warnings[]
row_status_table
binding_summary
reference_match_summary
scientific_assumption_summary
expected_outputs
```

## 7. UI integration of the shared model

The recipe inspector should begin with a permanent **Data contract** summary.
It shows the universal workflow information once:

- connected dataset and row identities;
- source provenance;
- row-status counts;
- output naming and overwrite policy.

Below it, the **Bindings** table shows only the recipe-specific roles. Shared
editors are used for energy quantities, structures/composition, atom-resolved
arrays, stoichiometry, reference schemes and matching.

This prevents every recipe screen from reimplementing “choose a column” while
still making differences visible. For example:

- formation energy displays target energy, composition and reservoirs;
- charge displays structure, charge method/data and atom consistency;
- convergence displays result, parameter and series identity;
- phase diagrams display candidate free energy, composition, area and scan
  variables.

The **Validate** page renders the shared preflight first, followed by
recipe-specific scientific checks.

## 8. Backend models to implement

The minimum reusable models are:

```text
DatasetBinding
SemanticBinding
QuantitySpec
EnergyQuantitySpec
StructureBinding
CompositionBinding
AtomArrayBinding
ReferenceScheme
ReferenceEntry
ReferenceMatchSpec
StoichiometrySpec
RecipeSpec
RecipeInstance
RecipePreflightResult
RecipeExecutionResult
```

`RecipeSpec` declares requirements. `RecipeInstance` stores one user's actual
bindings and configuration. Keeping them separate allows the catalogue to
describe a recipe before a dataset is connected and allows saved projects to
retain exact historical choices.

## 9. Implementation priority

The correct implementation order is driven by shared data dependencies:

1. dataset/row identity and semantic binding;
2. quantity kind, unit and grain;
3. structure/composition derivation;
4. reference schemes and matching;
5. stoichiometry and balance auditing;
6. atom-resolved arrays and atom mapping;
7. shared preflight and provenance;
8. individual recipe graph templates.

Only after steps 1–5 should adsorption, surface-alloy and reaction recipes be
implemented. Otherwise each would create incompatible reference and
stoichiometry handling.
