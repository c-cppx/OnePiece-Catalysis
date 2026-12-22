# CO/CO2 Methanol-Feed Thermodynamic Transition

## Scope and result

This note records the ideal-gas thermodynamic model used to compare the two
endpoints of a constrained CO/CO2/H2 methanol-synthesis feed at total pressures
from 1 to 30 bar. The result is a thermodynamic comparison of prescribed inlet
and outlet states. It is not an equilibrium-conversion, rate, activity, or
selectivity prediction.

At 30 bar, the endpoint Gibbs energies cross at **557.521 K**. At lower
temperatures the pure-CO endpoint at 55% carbon conversion is lower. At higher
temperatures the pure-CO2 endpoint at 18% carbon conversion is lower.

Across 1--30 bar, the crossing temperature rises from 443.502 K to 557.521 K,
a shift of 114.019 K relative to 1 bar.

## Reactions and feed constraint

The only reactions are

```text
CO2 + 3 H2 -> CH3OH + H2O
CO  + 2 H2 -> CH3OH
```

The inlet stoichiometric number is fixed at

\[
M = \frac{n_{H_2}-n_{CO_2}}{n_{CO}+n_{CO_2}}=2.
\]

Use a basis of one initial carbon-feed unit,
\(n_{CO}+n_{CO_2}=1\), and let \(z\) be the inlet CO2 fraction. The inlet is

\[
n_{CO_2}=z,\qquad n_{CO}=1-z,\qquad n_{H_2}=2+z.
\]

The corrected composition--conversion line joins pure CO at 55% conversion to
pure CO2 at 18% conversion:

\[
X(z)=0.55-0.37z,\qquad 0\le z\le1.
\]

The outlet amounts, assuming equal fractional conversion of CO and CO2 and
100% methanol selectivity, are

\[
\begin{aligned}
n_{CO_2}&=z(1-X), & n_{CO}&=(1-z)(1-X),\\
n_{H_2}&=(2+z)(1-X), & n_{CH_3OH}&=X,\\
n_{H_2O}&=zX.
\end{aligned}
\]

The outlet total is \(n_{out}=3+z-2X\), and each partial pressure is

\[
p_i=P\frac{n_i}{n_{out}}.
\]

For \(z>0\),

\[
\frac{p_{H_2O}}{p_{H_2}}=\frac{zX}{(2+z)(1-X)}.
\]

At the corrected pure-CO endpoint, \(z=0\), no water is produced. Therefore
\(p_{H_2O}/p_{H_2}=0\) and \(\log_{10}(p_{H_2O}/p_{H_2})=-\infty\). The earlier
finite value -2.216 applied to a 1% CO2 endpoint and must not be assigned to
the corrected pure-CO endpoint.

## Gas-phase data and temperature treatment

The electronic energies come from the canonical rows in
`/Users/dk2994/Desktop/git/OnePieceApplications/local/output/calculations_workflow/splits/gas_phases_summary.csv`:

| Species | DFT energy (eV) |
| --- | ---: |
| CO2 | -18.39376161 |
| CO | -12.06482250 |
| H2 | -7.16386955 |
| H2O | -12.81029355 |
| CH3OH | -27.74199745 |

Temperature-dependent ideal-gas thermochemistry was reconstructed from the
vibrational spectra and structures stored under
`/Users/dk2994/Desktop/Uni/Calculations/gasphases/<species>/`. The calculation
uses ASE `IdealGasThermo`, linear geometry for CO2, CO, and H2, nonlinear
geometry for H2O and CH3OH, electronic spin zero, symmetry numbers 1 for CO2,
CO, H2O, and CH3OH and 2 for H2, and a 1 bar standard state. As in the source
workflow, the magnitudes of the very small imaginary modes reported for the
isolated molecules were used as real frequencies.

The database entropy columns themselves were evaluated at 500.15 K. They were
not held constant during the temperature scan; the underlying vibrational data
were used to reevaluate enthalpy and entropy at each trial temperature.
The legacy vibration cache is not directly readable by the current ASE cache
format, so the reconstruction used the frequency tables printed in each
`out.txt`, which report energies to 0.1 meV. Reported transition temperatures
should therefore be interpreted at roughly the displayed 0.001 K numerical
precision only within this reconstructed model, not as experimental accuracy.

## Gibbs-energy objective

For an ideal-gas mixture,

\[
\mu_i(T,p_i)=G_i^\circ(T)+k_BT\ln\left(\frac{p_i}{p^\circ}\right).
\]

The compared quantity is the total outlet-minus-inlet Gibbs change per initial
carbon-feed unit:

\[
\Delta G(T,P,z)=\sum_i n_{i,out}\mu_{i,out}
                -\sum_i n_{i,in}\mu_{i,in}.
\]

The transition temperature at each pressure solves

\[
\Delta G(T,P,z=0)=\Delta G(T,P,z=1).
\]

At 30 bar this equality occurs at 557.521 K, where both endpoints have
\(\Delta G=0.082924\) eV per initial carbon-feed unit.

## Pressure scan

The transition shift is defined relative to the 1 bar result:

\[
\Delta T_{transition}(P)=T_{transition}(P)-T_{transition}(1\,\mathrm{bar}).
\]

| P (bar) | Transition T (K) | Shift from 1 bar (K) |
| ---: | ---: | ---: |
| 1 | 443.502 | 0.000 |
| 2 | 462.947 | 19.444 |
| 3 | 475.093 | 31.590 |
| 4 | 484.086 | 40.584 |
| 5 | 491.289 | 47.787 |
| 6 | 497.329 | 53.826 |
| 7 | 502.547 | 59.044 |
| 8 | 507.152 | 63.650 |
| 9 | 511.283 | 67.780 |
| 10 | 515.032 | 71.530 |
| 11 | 518.470 | 74.967 |
| 12 | 521.647 | 78.144 |
| 13 | 524.602 | 81.100 |
| 14 | 527.368 | 83.866 |
| 15 | 529.968 | 86.465 |
| 16 | 532.422 | 88.920 |
| 17 | 534.747 | 91.245 |
| 18 | 536.958 | 93.455 |
| 19 | 539.065 | 95.563 |
| 20 | 541.079 | 97.576 |
| 21 | 543.008 | 99.505 |
| 22 | 544.859 | 101.357 |
| 23 | 546.640 | 103.137 |
| 24 | 548.355 | 104.853 |
| 25 | 550.010 | 106.508 |
| 26 | 551.609 | 108.107 |
| 27 | 553.157 | 109.654 |
| 28 | 554.656 | 111.153 |
| 29 | 556.110 | 112.607 |
| 30 | 557.521 | 114.019 |

## Interpretation and limitations

Increasing pressure stabilizes the higher-conversion pure-CO endpoint more
strongly because both methanol reactions reduce the gas amount by two molecules
per converted carbon, while the imposed conversions differ: 55% for pure CO and
18% for pure CO2. More temperature is consequently required before the entropy
penalty makes the lower-conversion pure-CO2 endpoint preferable.

The transition is model-specific. It depends on the selected DFT calculations,
vibrational treatment, ideal-gas assumption, pressure convention, imposed
composition--conversion line, proportional conversion, and 100% methanol
selectivity. It is not a phase transition or a kinetic prediction. Nonideal
fugacities, a catalyst, competing reactions, independently varying CO and CO2
conversions, or an equilibrium extent would change the result.
