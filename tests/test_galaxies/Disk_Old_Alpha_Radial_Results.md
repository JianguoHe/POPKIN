# Old high-alpha disk: radial sensitivity

The existing observational calibration, panel (b), assigns 58.84% and 9.58%
of the selected high-alpha disk mass to 3–5 and 7–9 kpc, respectively. The
fit released by Imig et al. (2025, ApJ 990, 203, DOI
`10.3847/1538-4357/adf723`) gives 48.25% and 16.04%. This experiment uses the
same 7.94–12.59 Gyr range and fitted age–[M/H] support. Present-day cylindrical
annuli cover 3–13 kpc at |z| < 5 kpc. The sample is a new draw, stratified by
birth annulus and one-Gyr birth window: 1,508 parent disk draws, 1,026 within
the comparison's age and abundance support. Integrate without kicks, using
ages drawn uniformly within each one-Gyr window and galpy's `dop853_c`.
The absolute weights below are sums of **formed-mass weights** at current
locations. They diagnose transport without a changing radial denominator;
they do not estimate present surviving stellar mass.

| Experiment | 3–5 kpc | 7–9 kpc | 7–9 kpc weight (10^9 formed solar masses) | RMS(ΔLz)/220 (kpc) |
| --- | ---: | ---: | ---: | ---: |
| Nominal evolving background, bar, and spiral | 55.27% | 9.73% | 0.930 | 1.017 |
| Evolving axisymmetric field, same births | 78.65% | 3.71% | 0.372 | <0.000001 |
| Constant bar speed 39 → 35.5 km/s/kpc, same births | 63.11% | 9.82% | 0.899 | 0.901 |
| Spiral force ratio 0.01 → 0.025, same births | 58.89% | 9.21% | 0.902 | 0.997 |
| Broader 9–13 Gyr birth profile, same orbit field | 47.85% | 8.51% | 0.863 | 0.998 |
| Stronger background growth, same births | 37.60% | 12.63% | 1.410 | 1.572 |
| Stronger growth, with qDFs and birth weights rebuilt | 45.04% | 10.10% | 0.767 | 1.344 |

Here ΔLz is the change in signed cylindrical angular momentum. The ratio to
220 km/s expresses it in convenient length units; it is not the exact change
in guiding radius. Relative to the nominal case, the axisymmetric-only test
changes the 7–9 kpc share by −6.02 percentage points (paired Monte Carlo 95%
interval −9.32 to −2.85). In the nominal run about 61% of the selected 7–9 kpc
weight was born inside 6 kpc, compared with 13% in the axisymmetric run.
The tests at 35.5 km/s/kpc and higher spiral force do not show a reliable gain
in this annulus. A constant slow bar is not a model of secular bar slowdown.

The broader profile moves six percentage points of the birth mass from
2–6 kpc to 6–8 and 8–10 kpc in **each** of the 9–11 and 11–13 Gyr parent
profiles, without changing the age mass budget, marginal MDFs, or adopted
qDF length and dispersion parameters. Refit the guiding-radius weights and
copula for the changed radial targets. The 3–5 kpc share falls by 7.42 points
(paired Monte Carlo interval −12.88 to −2.06); the 7–9 kpc change is −1.22
points (−4.54 to +1.93). The 9–13 kpc share rises from 3.94% to 10.03%.
This is a radial sensitivity test, not an uncertainty interval on Ratcliffe
et al. (2026, A&A 706, A103, DOI `10.1051/0004-6361/202557057`), Figure 7.
Their quoted precision of about 1.5 kpc concerns reconstructed stellar
birth radii. The oldest cohort also remains sensitive to age systematics.
Neither fact gives independent errors on the adopted annular fractions.

The nominal axisymmetric history starts at 45% of today's disk mass and
65% of today's halo amplitude. The stronger variant starts at 20% and 40%,
keeping the interpolation anchors, today's field, and the absolute bar and
spiral force conventions fixed. The weaker early mean force therefore also
changes the relative importance of the perturbations and the resonance
locations. Axisymmetric growth by itself cannot change Lz. The fixed-birth
replay looks more promising at 7–9 kpc, but mixes a shallow early force field
with birth velocities from a different field. When the birth qDFs are rebuilt
in the stronger history, the 7–9 kpc fraction changes by only +0.37 points
(paired Monte Carlo interval −3.72 to +4.56), with a lower central estimate
of absolute weight there. The radial angular-momentum changes remain larger;
a larger migration amplitude does not guarantee deposition in the desired
annulus. The 3–5 kpc fraction moves closer to the observed fit, but these
results do not support replacing the nominal background. No combination is
selected on the basis of the two annular fractions alone.

## Central tracer

The central tracer is distinct from both the fixed spheroidal term in the
axisymmetric gravity field and the rotating bar perturbation. The bar is
already included at 5 kpc half-length. Orbits drawn from the disk can respond
to it; this calculation does not impose a separate mass of stars on bar
orbits or show that the bar and box/peanut density are reproduced.

- With a 5 kpc cutoff and 100 km/s velocity scale, the tracer uses 2.946 ×
  10^9 solar masses, half of the 12–13 Gyr parent. Exact birth-annulus mass
  conservation limits that allocation to 2.990 × 10^9 solar masses (50.75%),
  set by the 0–2 kpc donor. Taking the maximum scarcely changes either
  radial share. Omitting the tracer does not add weight at 7–9 kpc in this
  realization, although it changes the normalized disk share.
- At fixed mass, a Wagg-inspired extended age trial uses a 6–12 Gyr
  Beta(2,3) proposal, capped by exact donor availability per age and
  renormalized. The 6–7 Gyr bin has no central donor supply. The practical
  allocation in 7–8, 8–9, 9–10, 10–11, and 11–12 Gyr is, respectively,
  0.175, 0.301, 1.256, 1.036, and 0.177 in units of 10^9 solar masses. The
  7–9 kpc share changes by −0.06 points for the disk alone and −0.04 points
  for the disk plus tracer. This is not Wagg et al.'s (2022, ApJ 937, 118,
  DOI `10.3847/1538-4357/ac8675`) full spatial/age model or mass convention.
- At fixed mass and age, a lowered-isothermal cutoff of 6 rather than 5 kpc
  increases the birth 90th percentile radius from 2.10 to 2.32 kpc. The
  7–9 kpc share changes by +0.01 points for the disk alone and +0.03 points
  for disk plus tracer. The tiny gain in normalized fraction does not add
  absolute weight to 7–9 kpc. At a cutoff of 7 kpc, the 90th percentile is
  still only 2.49 kpc and the donor capacity is 3.21 × 10^9 solar masses;
  only the spatial distribution and capacity were calculated at 7 kpc.
  A cutoff radius should not be interpreted as the length of a stellar bar.

Monte Carlo intervals resample within the age-by-birth-annulus strata,
using aligned draws for fixed-birth replays and shared random numbers where
possible across changed birth distributions. They exclude uncertainties in
the observed fit, stellar ages, the inferred birth radii, and the potential.

## Reproduction

From the repository root, using the POPKIN environment with the galpy C
extension and Imig's released `mw_density_params.fits`:

```sh
export PYTHONPATH=src OMP_NUM_THREADS=4
script=tests/test_galaxies/Disk_Old_Alpha_Radial_Diagnostics.py
imig=/path/to/mw_density_params.fits
out=tests/test_galaxies/qdf_results/old_alpha_radial
mkdir -p "$out"
python "$script" draw "$out/nominal.npz"
for force in full axis slowbar spiral25 growth20; do
    python "$script" integrate "$out/nominal.npz" "$out/$force.npz" --force "$force" --imig "$imig"
done
python "$script" integrate "$out/nominal.npz" "$out/central.npz" --component central --imig "$imig"
python "$script" draw "$out/tail.npz" --kind tail
python "$script" integrate "$out/tail.npz" "$out/tail_full.npz" --imig "$imig"
python "$script" draw "$out/growth_birth.npz" --kind growth20
python "$script" integrate "$out/growth_birth.npz" "$out/growth_consistent.npz" --force growth20 --imig "$imig"
python "$script" report "$out/nominal.npz" "$out/full.npz" "$out/full_report.json" --central "$out/central.npz" --imig "$imig"
python "$script" report "$out/growth_birth.npz" "$out/growth_consistent.npz" "$out/growth_consistent_report.json" --imig "$imig"
for width in 5 6; do
    python "$script" width "$out" "$imig" "$width"
done
python "$script" width "$out" "$imig" 7 --capacity-only
python "$script" uncertainty "$out" "$imig"
```

The intermediate orbit catalogs and the detailed JSON reports stay in the
chosen output directory. This diagnostic does not change the POPKIN defaults
or the paper figures.
