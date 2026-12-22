# Column-Agnostic Recipe Contracts

## Non-negotiable design rule

A recipe must never interpret a folder name or require a conventional dataframe
column name. It declares **semantic roles**. When a dataframe node is connected,
Studio asks the user to bind each role to an existing column, a scalar, a second
table, an ASE-derived value, an explicitly selected calculation file, or an
expression. The binding is saved with the graph. Folder tokens remain untrusted
data until the user assigns meaning to them.

## Lossless folder crawl

The crawl node inventories all directories beneath the selected root, not only
directories matching a known layout. Every row records:

| Field | Meaning |
|---|---|
| `source_root_id` | Stable root identifier/fingerprint |
| `path_depth` | Number of directory components |
| `folder_0` ... `folder_n` | One column per level, up to the deepest path |
| `leaf_folder` | Last component for convenience |
| file inventory | Files actually present and parse results |
| `structure` | ASE object when a supported calculation can be read |
| parse status/messages | Complete, partial, missing, or invalid; never silently dropped |
| `row_uid` | Stable identity from source and relative path |

Parsers may try `final.traj`, `CONTCAR`, `OUTCAR`, `POSCAR`, and other known
files, but parser success—not folder spelling—determines available data. A
folder with no readable calculation stays as an inventory row. `Path` is the
only calculation-location column; folder components and file-presence flags are
materialized without duplicating paths to individual files.

## Shared recipe-binding UI

Connecting a dataframe opens a requirements table:

| UI field | Content |
|---|---|
| Status | mapped, derivable, optional, invalid, or missing |
| Required role | Scientific meaning, for example `energy` |
| Source | Column, ASE-derived, scalar, reference table, file, or expression |
| Selection | Actual chosen column/file/value |
| Expected type | Number, text, ASE object, composition, array, boolean |
| Unit and grain | eV, eV/atom, eV/adsorbate, electrons/atom, Å², etc. |
| Preview | Example values and missing-value count |
| Assumption | Sign, reference convention, normalization, matching rule |

Names such as `E`, `energy`, or `Path` may generate suggestions but are never
accepted as scientific meaning without confirmation. A node cannot run until
required roles, units, reference states, and row matching validate.

## Common semantic roles

| Role | Information that must be known |
|---|---|
| structure | ASE `Atoms`, source file, parse status |
| energy | value, unit, electronic/free-energy meaning, per-cell grain |
| formula / element counts | preferably ASE-derived; user override allowed |
| row identity | stable UID and source provenance |
| state/group/reference key | user-selected identity and matching keys |
| reference energy | species/phase, value, unit, basis |
| normalization | per cell, atom, modifier, adsorbate, formula unit, area, or site |
| surface area | area and number of equivalent exposed surfaces |
| temperature | K and correction model |
| chemical potential | reservoir, reference state, value/expression, unit |
| charge | method, sign, atom order, data source, electron reference |
| magnetic moment | atomic/total, component, unit, atom order |
| calculation path | provenance or file base only; not chemistry |

## Inputs required by current OnePiece operation families

| Operation | Roles to bind | User decisions beyond columns | Current backend |
|---|---|---|---|
| ASE descriptors | structure | axes, tolerances, cutoffs; optional host/modifier | `ase_analysis.add_ase_analysis_descriptors`, `add_alloy_pair_descriptors` |
| Generic energy expression | energy/state values | coefficients, sign, unit, normalization | workflow expression operations |
| Formation/mixing energy | product energy, composition, elemental references | reservoir phases and basis | generic expression machinery |
| Alloy formation | alloy energy, host/modifier counts and references | bulk/atomic reservoirs; per-atom/modifier/formula basis | `convergence.build_alloying_energy_convergence` |
| Surface-alloy formation | alloy slab, clean slab, modifier count, reservoirs, area/site count | clean matching, exposed surfaces, coverage/site basis, geometry eligibility | phase/alloy validators |
| Adsorption energy | adsorbed energy, clean reference, adsorbate composition/count, reservoirs | reference equation, sign, basis, surface matching | adsorption energy functions |
| Reaction energy | state energies/free energies | balanced stoichiometry, direction, reference convention | generic energy expression |
| Gibbs/free energy | electronic energy, structure/formula, entropy/ZPE/thermal data | T, pressure/chemical potentials, missing-term policy | `thermo` functions |
| Surface phase diagram | candidate free energies, composition changes, area, label | reservoirs, scan ranges, T, candidate rules | `phase_diagrams.build_surface_phase_diagram` |
| Phase-aware screen | phase/facet group, stability, adsorption result | coverage, reference scheme, comparison cohort | `phase_adsorption.build_phase_adsorption_screen` |
| Atomic charge | structure, ACF or CHGCAR, optional path, valence reference | method, coordinate check, missing-file policy | `vasp.add_atomic_charge_descriptors` |
| Charge transfer | target and reference charges/structures, atom groups | reference match, atom map, adsorbate definition, tolerance | VASP reference-difference functions |
| Magnetism | structure or mapped moment array | atom grouping and aggregation | `vasp.add_atomic_magnetic_moment_descriptors` |
| DOS/PDOS | DOS source, optional structure/atom selection | orbitals, Fermi-relative window, spin, normalization | projected-DOS and d-band functions |
| Geometry/site | target and reference structures | atom map, layer/site/desorption/bond tolerances | ASE comparison functions |
| Convergence | energy, tested parameter, series key, atom count | production reference, thresholds, energy type | `convergence` module |
| Reaction path | ordered image energies/structures | grouping, order, endpoints, energy zero | `adsorption.copt`, path geometry |
| IR | frequencies and species | references, scaling, tolerance | `ir.add_ir_peak_matches` |
| Curation/validation | selected value columns and row identity | physical limits and include/exclude/review policy | `validation`, `automation` |

### Charge caveat

`ACF.dat` is Bader-derived only when produced by the external Bader workflow.
The current CHGCAR nearest-atom integration is a different, simpler method and
must not be labelled Bader charge. The method must be stored, and absolute
values from different methods must not be treated as equivalent. Charge
differences also require explicit atom mapping and electronic references.

## Recipe catalogue

### Executable recipe catalogue

1. Folder inventory/calculation parse: lossless crawl, relative path expansion,
   ASE object where readable, and parse diagnostics.
2. Table editing: rename/select/cast, constants, expressions, split filters,
   concatenate, and explicit-key joins.
3. Semantic role assignment: saved role-to-column bindings with unit and grain.
4. ASE descriptors: formula, counts, cell, area, layers, quality checks.
5. Generic linear energy expression: arbitrary signed energy combinations.
6. Formation/alloy energy: explicit reservoirs and normalization.
7. Adsorption energy: one use of the same reference machinery, not Studio's
   organizing center.
8. Atomic charge import/summary: ACF or CHGCAR chosen explicitly; no implicit
   reference matching.

Items 1–4 are preparation nodes. Items 5–8 are scientific recipes.

### Declared now for later implementation

- reaction energies and reaction networks;
- Gibbs/free-energy, gas, and electrochemical corrections;
- surface-alloy formation and coverage normalization;
- bulk formation, convex-hull, and phase stability;
- surface/oxide/adsorbate phase diagrams and reservoir scans;
- charge transfer, layer and adsorbate summaries;
- atomic/total magnetization;
- DOS/PDOS, d-band, and charge-density profiles;
- adsorption geometry, sites, reconstruction, dissociation;
- total, adsorption, formation, and alloy convergence;
- constrained-optimization/NEB-style paths and barriers;
- vibrational/IR matching and thermochemistry;
- CHE, pH/potential, OER and reduction workflows;
- phase-aware adsorption screening;
- validation, curation, provenance/export, and plot tables.

## Saved node state and failure behavior

Each recipe saves its version, upstream ports, semantic bindings, source kinds,
units/grains, scalar parameters, reference convention, matching keys,
duplicate/null policies, output names, row accounting, changed columns,
diagnostics, and software version.

If an upstream rename removes a bound column, the node becomes **unresolved**;
it never guesses a replacement. Reconnecting a dataframe revalidates bindings
and previews the consequences before execution.

The recipe palette and internal graph topology can stay predefined. The node
inspector is primarily the shared semantic-binding table followed by the few
parameters unique to that recipe. This keeps code small while supporting
arbitrary folder structures and column names.
