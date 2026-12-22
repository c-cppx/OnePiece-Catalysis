# Phase-Aware Adsorption Screening

OnePiece can compare a deliberately small adsorption descriptor set on matched
surface-alloy phases. The initial supported scientific question is how
approximately one-third modifier coverage on `(111)` and `(211)` changes
`OH*`, `O*`, `H*`, `CO*`, and `HCOO*` adsorption across CuGa, CuZn, NiGa, and
NiZn.

This is a descriptor analysis, not a rate or selectivity model. In particular,
adsorption energies do not determine the barriers for CO2 activation, formate
hydrogenation, CO hydrogenation/desorption, oxygen removal, or H transfer.

```python
from onepiece import PhaseAdsorptionScreenConfig, build_phase_adsorption_screen

config = PhaseAdsorptionScreenConfig(
    facets=("111", "211"),
    target_modifier_fraction=1 / 3,
    coverage_tolerance=0.03,
)
result = build_phase_adsorption_screen(frame, config)

print(result.row_accounting)
print(result.cohort_summary)
print(result.alloy_comparison)
print(result.conclusions)
print(result.barrier_priorities)
```

The audit also materializes `screen_adsorbate_count`,
`screen_surface_site_capacity`, and `screen_adsorbate_coverage_ML`. Adsorbate
coverage uses the exposed surface-layer site count on flat facets and the
step-edge-row site count on `(211)`. This convention must be stated whenever
the two facets are compared.

## Scientific contract

- Coverage is derived only from materialized dataframe identity and element
  counts. Evaluation never reopens calculation folders.
- `(211)` coverage uses the step-edge row convention.
- Each adsorbate uses its explicit `E_ads_<adsorbate>_eV` column.
- Missing, invalid, or physically implausible energies are excluded with a
  reason rather than clipped or silently repaired.
- If most matched-cohort values for one adsorbate fail the physical range, the
  common reference scheme is treated as suspect and that entire adsorbate is
  withheld from the alloy comparison.
- Binding ranks are calculated only within a matched facet and adsorbate.
- Cohort summaries preserve the median, minimum, maximum, and distinct modeled
  adsorbate coverages instead of mixing different coverages silently.
- A five-descriptor conclusion is emitted only when all five adsorbates survive
  validation for the system/facet cohort.
- The conclusion remains qualitative even when the descriptor set is complete.

The barrier-priority table is the bridge to microkinetics. Numerical activity
or selectivity should not be reported until those elementary-step barriers and
a site-balanced kinetic model are available.

`operating_coverage_tendency` is only a conditional class derived from the
adsorption-energy sign and magnitude. It is not a numerical equilibrium
coverage: predicting that requires adsorbate chemical potentials, competitive
adsorption, lateral interactions, and a site balance.
