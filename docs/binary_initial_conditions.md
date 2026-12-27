# Binary initial conditions

Choose the mass-ratio, orbit and eccentricity laws separately. The
default combination is `uniform`, `sana2012`, `zero`. To sample the full
joint POPKIN distribution and its conditional eccentricities use

```python
from popkin import POPBINConfig, POPSINConfig

population = dict(
    imf_scheme="kroupa2001",
    binary_fraction="offner2023",
    binary_mass_ratio_scheme="popkin2026",
    binary_orbit_scheme="popkin2026",
    binary_ecc_scheme="moe2017",
    sampling_seed=1,
)
singles = POPSINConfig(**population, m_range=(0.08, 150.0))
binaries = POPBINConfig(**population, m1_range=(0.08, 150.0), q_range=(0.0, 1.0))
```

The example covers the full support of the default IMF and joint law.
POPSIN uses the mass-ratio law for its mass budget and ignores the
other two choices. In POPBIN the default POPKIN period interval is
0.15–8.0 in log10 days. Set `log10_period_range` to select a subset.
An explicit `orbit_param_range` on a period grid uses days.

## Sampling one primary

Use the same model that the population drivers use to inspect the
conditional distributions without running stellar evolution.

```python
from popkin.config import PopulationConfig
from popkin.population import StellarPopulationModel

config = PopulationConfig(binary_mass_ratio_scheme="popkin2026",
                          binary_orbit_scheme="popkin2026",
                          binary_ecc_scheme="moe2017", sampling_seed=7)
model = StellarPopulationModel(config)
binary = model.binary

m1 = 5.0
m2, w2 = binary.sample_m2(m1, n=10, q_range=(0.2, 0.8))
periods, wp = binary.sample_periods(m1, m2, n=10, period_range=(10.0, 1000.0))
ecc = binary.sample_eccentricities(m1, periods)
weights = w2[:, None] * wp
assert m2.shape == w2.shape == (10,)
assert periods.shape == wp.shape == ecc.shape == weights.shape == (10, 10)
```

The example produces 100 binaries. Each of ten secondaries has ten
periods and each period gets one eccentricity. For a single pair use
`binary.sample_periods(m1, m2[0], n=10)` to get two length-ten arrays.
The eccentricity sampler accepts a single primary mass or one primary
mass per period. It preserves the shape of the period array and
returns only eccentricities. Masses use solar units and periods use days.
The independent Sana and Raghavan laws also use `sample_periods()`.

The independent Hurley law samples semi-major axes in solar radii.
Use `sample_separations()` for the orbital step.

```python
from popkin.config import PopulationConfig
from popkin.population import StellarPopulationModel

config = PopulationConfig(binary_orbit_scheme="hurley2002", binary_ecc_scheme="thermal")
binary = StellarPopulationModel(config).binary
m1 = 5.0
m2, w2 = binary.sample_m2(m1, n=10, q_range=(0.2, 0.8))
sep, wa = binary.sample_separations(m1, m2, n=10, sep_range=(10.0, 1000.0))
ecc = binary.sample_eccentricities(m1, separations=sep)
weights = w2[:, None] * wa
assert sep.shape == wa.shape == ecc.shape == weights.shape == (10, 10)
```

The thermal law draws one value per binary. For `moe2017` also supply
`m2=m2` to the eccentricity sampler when passing separations. The Hurley grid stays in solar radii.
There is one orbital weight per binary. Calling the wrong orbital method raises an error
that identifies the correct method and units. For the separate behavior
of POPBIN configuration windows, see [configuration](configuration.md).

Standalone methods use the explicit ranges above independently of
catalogue cuts. Companion weights include the intersection of q limits
with the stellar mass floor and orbital support. Without an orbital
cut, POPKIN and Sana cover their model
support, Hurley covers its separation support and Raghavan uses the
standard finite window of 0.15–5.5 in log10 days. Its weights therefore
sum to about 0.5655. All draws use the configured method and seed. An
optional NumPy generator can be passed as `rng=` to any stage.

The sum of `w2` is the retained probability of the companion interval
given a binary at M1. Each row of `wp` sums to the conditional probability
of the period window for that particular M1 and M2. Their product
approximates the joint integral by evaluating that conditional law at
the sampled M2 in each cell. Refine the companion grid to check convergence.
For absolute population weights use `model.create_binary_star_parameter_space()`.
It integrates cuts in the primary cells and includes the IMF and binary
fraction once. Its final weight column already accounts for the selections.

## What one system represents

Let M be the primary mass in solar masses, q = M2/M and x = log10(P/day).
For the combined POPKIN laws the uncut binary probability per dM dq dx de is

```text
phi(M) f_binary(M) J(q,x | M) p(e | M,x)
```

Here phi integrates to one system by number. The default f_binary is
POPKIN's fit to the multiplicity fraction in Offner et al. (2023),
Table 1. It is the probability of at least one companion. In contrast,
the frequency of companions per primary in Moe & Di Stefano (2017)
can exceed one. The model uses that frequency to obtain a conditional
shape. It normalizes J to one at each primary mass before multiplying
by the configured fraction. This avoids counting an outer tertiary as
an additional binary. No outer orbit, third-star mass or triple dynamics
enters either the evolution or the mass budget.

The native support is 0.15 ≤ x ≤ 8 and max(0.1, IMF minimum / M) ≤ q ≤ 1. At
the IMF floor q is exactly one. POPKIN assigns the chosen multiplicity
fraction to this support. In particular, it does not model companions
below q = 0.1 even when their mass exceeds the hydrogen-burning limit.
The selection is an approximation to the heterogeneous survey limits.

## Combining mass ratios and periods

The mass-ratio choice `popkin2026` uses the marginal
`g(q | M) = integral J(q,x | M) dx` over the entire period support.
The orbit choice `popkin2026` uses `J(q,x | M) / g(q | M)` at fixed q.
Their product recovers J. With a different mass-ratio law h, the product
is `h(q | M) J(q,x | M) / g(q | M)`. This changes the population period
histogram while retaining the same conditional law at each q.

The full-grid builder integrates the selected period probability against
the chosen q law before drawing conditional cells. Uniform mass ratios
allow q below 0.1 if the secondary is massive enough. The native POPKIN period
law excludes those pairs from the grid and leaves their probability
unassigned. The full mass budget still uses the entire uniform distribution.
The analytic orbit laws apply their own windows independently of q.

### Low mass ratios

Set `binary_low_q_scheme="survey"` for the optional [low-q extension](low_q.md).
The following flat continuation is a separate sensitivity test. It has a
different normalization from the survey extension.

The fitted lower limit q = 0.1 is a model boundary. The underlying surveys
have different detection limits. To assess a flat extension in linear q,
run [check_low_q.py](../validation/population/check_low_q.py). Holding the
binary fraction fixed, take the normalized marginal density at 0.1 and
continue it down to the stellar floor. The added area is
`A = max(0, 0.1 - m0/M) p(0.1 | M)`. Dividing all densities by `1+A`
gives a trial fraction `A/(1+A)` below 0.1. For a ten-solar-mass primary
and a 0.08-solar-mass floor, the trial fractions are 10.65% for Sana and
21.12% for POPKIN. These figures test an assumption. They do not measure
the true abundance or specify the missing conditional periods.

Sana et al. (2012, supplementary material and Table S3) assumed a
measurement threshold of q = 0.2 and modeled the parent population down
to 0.1. Moe & Di Stefano (2017, §9.4) used a common limit of 0.1 to compare
spectral types. Short-period B-star systems reach measured q near 0.07
(Moe & Di Stefano 2015, arXiv:1410.8138). At intermediate periods, the
A-star sample of Murphy et al. (2018, §5.2.4, arXiv:1712.00022) shows
a decline below q = 0.1.

Offner et al. (2023, §2.1) report that OBA multiplicity surveys typically
count companions above q = 0.1. For a fixed number of effective binaries,
the flat extension reduces the predicted number above that threshold by
the factor 1/(1+A). A physical extension must revisit the multiplicity
normalization and the conditional period law together. The same caveat
applies when interpreting the uniform law with a survey-based binary fraction.

## Joint density

### M dwarfs

For M ≤ 0.6, the distribution in log10(a/au) is normal. The separation
anchors are the fits in Offner et al. (2023), Table 2, based on Winters
et al. (2019) and Raghavan et al. (2010). The center in log separation
and its dispersion are interpolated in log primary mass using geometric
bin centers. The solar-type anchor constrains the extrapolation above
the early-M bin.

| Primary bin in solar masses | Central separation in au | Dispersion in dex |
| --- | ---: | ---: |
| 0.075–0.15 | 4 | 0.7 |
| 0.30–0.60 | 25 | 1.3 |
| 0.75–1.25 | 40 | 1.5 |

The mass-ratio density scales as q raised to a power. Offner et al.
(2023), Table 1 reports slopes of 0.7 ± 0.5 and 0.1 ± 0.4 at 1–100 au
for the 0.15–0.30 and 0.30–0.60 solar-mass bins, respectively.
There is no reported slope in the 0.075–0.15 bin. POPKIN interpolates
in log mass, holds 0.7 below the first measured center and 0.1 above
the second, and extends the fits below q = 0.4 and to all separations.
Those extensions and the use of field stars at birth are assumptions.
Kepler's law transforms each separation distribution using the actual
total mass M(1+q). The mean of x is log10(365.25) + 1.5 log10(a_center/au)
− 0.5 log10(M(1+q)), and its dispersion is 1.5 times the tabulated value.
The joint law is normalized on the period bounds above. The original
survey's separation limits and total companion frequency are not reused.

### Solar-type through massive primaries

At M ≥ 0.8 the prescription uses the continuous fits of Moe & Di Stefano
(2017). Their analysis combines multiple surveys, including the solar-type
and O-star samples. Raghavan and Sana remain separate orbital choices.

1. Equations 20–23 supply the number of companions with q > 0.3 per
   primary per dex in period. The short-period plateau extends from
   x = 0.2 down to the POPKIN lower edge of 0.15.
2. Equations 5–7 and 9–15 define the twin excess and slopes. The upper
   power law integrated from q = 0.3 to 1 carries the fraction 1 − F_twin.
   A uniform excess over 0.95–1 carries F_twin. The lower power law
   continues the density at q = 0.3 down to the floor. Slopes interpolate
   linearly in mass between 1.2, 3.5 and 6 solar masses.
3. The approximate probability that a companion belongs to the inner
   pair follows the Moe sampler distributed with COMPAS. On this branch
   each frequency is multiplied by

```text
max(0, 1 - 0.11 max(x - 1.5, 0)^1.43 (M/10)^0.56).
```

This last factor is an empirical approximation to the inner-pair
selection. It suppresses long periods most strongly at high masses.
It is distinct from the published frequency law in Eq. 23. Above
40 solar masses the orbital and mass-ratio parameters are held at
40. The actual masses still enter the IMF, q limits and stellar evolution.
The Offner multiplicity fit extrapolates beyond 50 solar masses.

Between 0.6 and 0.8 solar masses the two normalized joint densities are
mixed with upper-branch weight log(M/0.6) / log(0.8/0.6). The upper
branch takes its 0.8-solar-mass parameters there. The transition interval,
interpolation rule and extrapolations are POPKIN choices.

### Eccentricity

Selecting `binary_ecc_scheme="moe2017"` uses the ceiling
1 − (P / 2 days)^(-2/3) and the
late- and early-type exponents in Moe & Di Stefano (2017), Eqs. 3,
17 and 18. It interpolates the exponent linearly in mass over 3–7
solar masses. Long-period slopes freeze at x = 6 and 5 respectively.
For x ≤ 0.5 or an exponent ≤ −1 the orbit starts circular. Below
0.8 solar masses POPKIN extrapolates the late-type law. Following the
Moe sampler, the density is a power law to 80% of the ceiling, then
declines linearly to zero. A single random draw per system is used in
both grid modes. The ceiling cannot guarantee detached components at
every mass and metallicity. Initial contact is left to binary evolution.

## Integration and normalization

[The density](../src/popkin/population/popkin2026.py) integrates the two
power laws and twin contribution analytically in q. The logarithmic
limit is included for slope −1. For M dwarfs it integrates the Gaussian
in x first. The remaining integrals use Gauss–Legendre quadrature with
panels split at changes of slope, support and selection.

[The grid](../src/popkin/population/parameter_space.py) first integrates the
joint probability of both cuts at each primary mass. It then draws q
conditional on the selected period interval, followed by x conditional
on M and q. This order allows the period to remain the fastest-varying
array axis. The conditional weights sum to one within their parent.
Jitter inverts an integrated local polynomial within each cell. Fixed
grids include feasible endpoints. If the upper primary endpoint admits
no period interval, the geometric center of its last half-cell represents
that cell. Eccentricity introduces no additional weight.

The expected formed mass per system uses the full mass-ratio law in both
programs, including companions excluded by catalogue cuts.

```text
mean mass = integral phi(M) M [1 + f_binary(M) E(q | M)] dM
```

For the default IMF and multiplicity law this gives 0.755124 solar
masses for POPKIN mass ratios and 0.768533 for uniform mass ratios.
Orbit and eccentricity choices leave this normalization unchanged.

## Validation and limitations

Run [the period comparison](../validation/population/compare_period_models.py)
to integrate the density directly in q and x and compare with the fraction
of primaries hosting a companion within 10 au. This comparison uses each
bin's tabulated multiplicity fraction and geometric center to isolate
the conditional orbit model. It shares survey inputs with the model.

The denominator counts all primaries, including singles. Each system
with at least one companion inside 10 au counts once in the numerator.
For a primary mass M and mass ratio q, the limiting period in days
is 365.25 times the square root of 1000 / [M(1+q)]. Integrate J over
q and all periods below that limit, then multiply by the multiplicity
fraction. Eccentricity integrates out because the cut is on semi-major
axis. Dividing this close fraction by the multiplicity fraction gives
the conditional fraction among multiples.

The Sana comparison uses uniform q from 0.08/M to 1, with a further
floor of 0.1 for the A/B/O bins. The POPKIN column uses its full
joint law and a floor of max(0.1, 0.08/M) in every bin. The 0.08
stellar floor approximates the typical 0.075 survey limit for FGKM
companions. Both columns cover the full period range of their own law.

| Primary mass in solar masses | Offner et al. (2023) in % | POPKIN in % |
| --- | ---: | ---: |
| 0.075–0.15 | 16 ± 3 | 13.59 |
| 0.15–0.30 | 14 ± 2 | 11.54 |
| 0.30–0.60 | 15 ± 2 | 11.79 |
| 0.75–1.25 | 20 ± 2 | 17.06 |
| 1.6–2.4 | 37 ± 5 | 34.16 |
| 3–5 | 46 ± 7 | 46.71 |
| 5–8 | 54 ± 8 | 56.65 |
| 8–17 | 61 ± 10 | 68.18 |
| 17–50 | 70 ± 11 | 82.73 |

The script also averages across each mass bin with the Kroupa IMF and
the fitted Offner multiplicity curve. This second calculation includes
all stellar companions on each birth model's support, with no catalogue
cuts. The first bin starts at the IMF minimum of 0.08. For 17–50 solar
masses the resulting fractions are 70.89% for the extended Sana law and
80.72% for POPKIN. A birth IMF need not reproduce the age distribution
or selection function of a survey of surviving main-sequence systems.

### Sensitivity to inner orbits

The separation fits in Table 2 describe all companions. The measured
inner medians in Table 1 are smaller for M dwarfs. In the lowest bin,
the inner median is 3.1 au. The extended Sana law gives 0.17 au and
POPKIN gives 4.00 au. Using the three observed inner medians as
trial lognormal centers at fixed dispersion gives 14.56%, 13.51% and
13.84% inside 10 au, in order of increasing M-dwarf mass.

For the 17–50 solar mass bin, the Sana and POPKIN fractions are
47.59% and 48.55% within 1 au, then 23.03% and 34.19% between 1 and
10 au. Changing only the coefficient in the inner-pair approximation
from 0.11 to 0.07421 matches the 1.7 au median at the bin center and
gives 71.85% within 10 au. Both trials use the same surveys as the
comparison. They are diagnostics only and do not alter the adopted laws.

Close fractions tend to fall low for low-mass stars and high for O
stars. The model has no metallicity, cluster density or birth epoch
dependence. The inner-pair correction, unmodeled outer companions and
conversion from field to birth statistics matter for absolute rates.
Use [the Galactic comparison](../validation/population/compare_binary_yields.py)
to evaluate the sensitivity of a target to the assumed model, grid
resolution and seed.

### Historical Galactic comparison at 32 grid cells per axis

These results predate the change to a fixed q interval. The original
absolute M2 cut cannot be reproduced by one constant q interval over a
range of M1. The updated comparison script uses q = 0.1–1 for both
prescriptions. The historical label `adaptive` denotes the joint POPKIN
laws with Moe eccentricities and `independent` denotes the default laws.

Four paired runs with seeds 1–4 used the same input ranges
(M1 = 1–50, M2 = 0.5–50, x = 0.15–5.5), the default Milky Way
model, ten workers, no orbit integration and no GW SNR. The comparison
includes 192,640 completed tracks. The first two seeds used the normal
20,000-step limit. One independent track in seed 3 reached this limit.
Seeds 3 and 4 used 60,000 steps for both models in the final comparison.
These runs start at one solar mass, so correcting the M-dwarf slopes
leaves their tracks and birth weights unchanged. The adaptive counts
below were rescaled by 0.756173392 / 0.755124028 for the corrected
mean system mass, without repeating the evolution.

Each entry below is a sum of present-day `num` over detached rows
matching the target. Values are in thousands of systems. Repeated seeds
use different physical coordinates across prescriptions.

| Target | Initial model | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean ± sample standard deviation |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| WD + companion | independent | 750 | 772 | 396 | 452 | 593 ± 196 |
| WD + companion | adaptive | 565 | 352 | 336 | 356 | 402 ± 109 |
| Double WD | independent | 558955 | 535040 | 521308 | 566901 | 545551 ± 21085 |
| Double WD | adaptive | 578095 | 552955 | 587324 | 576191 | 573641 ± 14623 |
| Double NS | independent | 44 | 73 | 75 | 13 | 51 ± 29 |
| Double NS | adaptive | 93 | 75 | 229 | 32 | 107 ± 85 |

The WD + companion target is the existing WD_Be benchmark proxy. It
accepts nondegenerate companions of at least three solar masses without
testing rotation or emission lines. Only 1–9 simulated tracks per run
contributed to the double NS estimates. These figures measure sensitivity
within the chosen birth window. They cannot establish converged Galactic
abundances or isolate the effect of any single birth parameter.

## Sources

- Offner et al. (2023), *The Origin and Evolution of Multiple Star Systems*,
  §§2.1–2.2 and Tables 1–2, ADS 2023ASPC..534..275O, arXiv:2203.10066.
- Moe & Di Stefano (2017), *Mind Your Ps and Qs*, §§2 and 9, Tables 1
  and 13, DOI 10.3847/1538-4365/aa6fb6, arXiv:1606.05347.
- Moe's correlated binary sampler, Python adaptation by Sørensen and
  Willcox distributed in COMPAS, `compas_python_utils/preprocessing/sampleMoeDiStefano.py`.
  The inner-orbit approximation and eccentricity taper are specified above
  so reproducing them requires no external code.
- Raghavan et al. (2010), §5.3.3, DOI 10.1088/0067-0049/190/1/1.
- Sana et al. (2012), DOI 10.1126/science.1223344.
