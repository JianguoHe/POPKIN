# Scientific validation

These scripts reproduce model inputs, comparisons and publication figures.
Run them separately from pytest, from the repository root in the POPKIN
environment. For plotting, install `python -m pip install -e ".[plots]"`.
Some calibration scripts require external observations or local orbit files.

| Area | Starting point |
| --- | --- |
| Galactic model | [Calibration data and figure guide](galaxies/README.md) |
| Stellar evolution | [HR diagram](evolve/plot_hrd.py), [remnant types](evolve/plot_remnant_type.py), [stellar mass relation](evolve/plot_stellar_mass_relation.py) |
| Single-star checks and timing | [Full tracks and warmed JIT benchmark](evolve/check_single_star.py) |
| Binary track consistency | [Shared clocks, component records and extreme inputs](evolve/check_binary_star.py) |
| Stable transfer and collapse | [Timestep sensitivity of system 8324](evolve/check_mass_transfer.py) |
| Supernova recoil and escape | [Direct integration of 48 encounters](evolve/check_supernova_orbits.py) |
| Initial distributions | [Multiplicity fractions](population/plot_multiplicity_fraction_comparison.py) |
| Period models | [Close binary fraction by primary mass](population/compare_period_models.py) |
| Galactic counts | [Compare binary initial conditions](population/compare_binary_yields.py) |
| Population weights | [Full and restricted birth probabilities](population/check_weights.py) |
| POPBIN performance | [Independent JIT runs](population/benchmark_popbin.py) |
| Cosmic enrichment | [Metallicity distribution](cosmos/Metallicity_Distribution.py) |

The galaxy reference tables live under `galaxies/data/`. Intermediate
orbit catalogues in `galaxies/qdf_results/` are local and ignored by Git.
The [automated tests](../tests/README.md) can be run without regenerating
these catalogues.

Run `python validation/evolve/check_single_star.py` to check complete
tracks at 16 metallicities, including masses just above and below the
SSE transition masses. The script checks the clock, the remaining
envelope, the core, and the spin fraction and counts phase transitions.
Use `--benchmark` for five timed passes over 1,024 isolated hydrogen-rich
stars in one process. Each pass includes initialization and evolution
through 13 Gyr. JIT warm-up is timed separately. File output and
population selection are outside this measurement.

Run `python validation/evolve/check_binary_star.py` in a fresh process
to check 3,220 binary initial conditions. The grid combines 23 stellar
pairs, four metallicities, seven periods and five eccentricities.
It checks the two component tracks against the binary, the Kepler
relations, the available mass, age-window boundaries and the final
stellar update after disruption. The script reports failed radius fits
for the 150 + 120 solar mass pair at Z = 0.0001 separately from complete
tracks. Those mergers can produce a nonpositive fitted terminal radius.
All other failures stop the check and identify the initial conditions.

Run `python validation/population/check_weights.py` to compare the
single and binary grid totals with direct integration in linear mass.
The script exercises three IMFs, both analytic mass-ratio laws, four selections
including a solar-type period window, four resolutions, fixed grids
and four jitter seeds. Its errors are absolute probability
differences. This checks the initial weights only. Selected evolutionary
channels need separate convergence tests.

Run `python validation/population/compare_period_models.py` to compare
the fraction of primaries with a companion inside 10 au with Offner et al.
(2023), Table 1. Each bin uses its reported multiplicity fraction and
geometric central mass. The trial mixes the two full period distributions
linearly in log primary mass from 1.25 to 17 solar masses. It assumes
uniform mass ratios with approximate survey cuts. The POPKIN column
instead integrates POPKIN's joint distribution over the separation cut.
The script also reports conditional fractions among multiples, median
inner separations, predictions averaged over the IMF with the fitted
multiplicity law, and sensitivity to the inner-orbit model at both
mass extremes. It checks the analytic q integrals by direct quadrature.

Run `python validation/population/calibrate_low_q.py` for the new grid
predictions. See [low-q calibration](../docs/low_q.md) for the optional
VizieR input and the full fit and sensitivity checks.

Run `python validation/population/check_low_q.py` to assess a flat
continuation of the marginal mass-ratio density below 0.1. It reports
the trial share of low-q systems and the shift in mean q at fixed
multiplicity. It leaves the production laws unchanged.

Run `python validation/population/compare_binary_yields.py --workers 10`
for a seeded comparison of Galactic detached systems with both initial
models at q = 0.1–1 and log10(P/day) = 0.15–5.5. The default four seeds and two combinations run eight POPBIN simulations
in temporary directories. The script uses a 60,000-step capacity to
accommodate long tracks and stops on any incomplete evolution.
The WD_Be benchmark selects a white dwarf plus a nondegenerate companion
of at least three solar masses without checking Be emission or rotation.
DWD and DNS select detached double white dwarfs and double neutron stars.
The effective sample size uses the squared sum of contributions divided
by the sum of their squares, grouping matching rows by system first.
Small effective samples require more realizations before interpreting ratios.

Run `python validation/population/benchmark_popbin.py --workers 10 --repeats 3`
to compare independent Python launches on the same seeded Galactic binary grid.
Each run uses a temporary workspace and includes selection and Parquet output.
The rate covers the processing phase. Compare sampling, JIT warm-up and total
time separately, and check that the system and output counts agree across versions.

### Eccentric overflow following accretion-induced collapse

In the seeded Galactic benchmark, system 8324 becomes eccentric after
accretion-induced collapse. This track previously exhausted the standard
step budget by repeatedly entering and leaving Roche-lobe overflow.
To inspect it without redrawing the population, run the following in a
separate Python process.

```python
from popkin.stars import BinaryStar, SingleStar

z = 0.019124753240980726
limits = dict(index=8324, max_evolution_time_myr=6000., max_evolution_steps=20000)
primary = SingleStar(1, z, 9.257050616570917, **limits)
secondary = SingleStar(1, z, 4.230681629687624, **limits)
binary = BinaryStar(primary, secondary, period=6.689126884576987, ecc=0., **limits)
binary.evolve()
rows = binary.data
print(len(rows), rows["time"][-1], (rows["event"] == b"RLOF begin").sum())
```

The track should reach 6000 Myr with one continuous transfer episode
after collapse. Compare the saved `R2_div_RL2` with `1 - ecc` near first
contact. The contact check and donor rate both use periastron.
The regression in `tests/evolve/test_binary_orbits.py` checks the
episode count, sign of the donor rate and pre-collapse mass inferred
from the last net accretion rate and elapsed time.

Run `python validation/evolve/check_mass_transfer.py --factors 1 2 4 8 16`
to repeat the track in Python with successively tighter limits on
noncompact stellar phase steps, GW losses and net mass changes during
transfer. The script increases the row budget with the refinement
factor. It reports the ONe WD mass and age at the start of double-WD
transfer, the AIC age, the mass error at collapse and the final
eccentricity. The local event limits remain active, so the factors
do not scale every accepted step equally.

Small changes in the first HG donor's stripped core alter the later
ONe WD mass. Near the end of double-WD transfer the accretion rate is
very low, so these differences can shift the AIC age substantially.
Landing exactly on the collapse mass tests the event handler.
Assess the sensitivity of the full history separately by comparing
the ages and masses across the refinement series.

### Common-envelope checks

Run `python -m pytest -q tests/evolve/test_common_envelope.py`
to exercise the binding-energy fits, the residual eccentricity rule,
the merger mass equation and direct collisions. The test constructs
one star of each type from 0 through 14 at two metallicities and
reverses the two inputs for every pair. It compares the product
types, masses, cores, ages, radii and temperatures.

Two tracks probe the event rows. In system 805442, an HG donor absorbs
a main-sequence star. Compare its core at CE entry, merger and the
first isolated step. In system 131047 the stripped helium star is
larger than the former embedded core and fills its lobe again.
The recorded radius is the fitted radius. Its temperature uses
the Roche-limited surface.

### Supernova escape velocities

Run `python validation/evolve/check_supernova_orbits.py` to compare the
two analytic runaway velocities with an independent two-body integration.
Each case prescribes a post-explosion radial, transverse and vertical
velocity at a known initial eccentric anomaly. The script checks momentum
in the original barycentric frame and compares the full relative velocity
vector with a late-time extrapolation of the numerical trajectory.
The maximum discrepancy includes the finite integration and extrapolation
errors. This test assumes point masses and instantaneous ejection.

The tests in `tests/evolve/test_supernova_orbits.py` cover the
zero-energy boundary, the impulse reference frame, simultaneous
explosions and the transition from secular evolution to mass ejection.
`tests/orbits/test_supernova_offsets.py` checks how these event
rows are used during Galactic orbit integration.
