# Does shifting the 7–9 Gyr high-alpha birth profile fill the solar ring?

The 6 percentage point shift increases the weighted mass of 7.94–10 Gyr
stars at today's 7–9 kpc in both samples. It closes only 9–15% of the deficit
in the fraction of the full old aperture, and both paired Monte Carlo
intervals include zero. It increases the excess at 9–13 kpc. The 3 point
shift does not help in the smaller sample. Keep the production birth profile.

## Experiment

Move 3 or 6 percentage points of the **formed** mass of the high-alpha
**7–9 Gyr** cohort from birth radii 2–6 kpc, in proportion to its two donor
annuli, and add equal amounts to the 6–8 and 8–10 kpc birth annuli. The
nominal target mass in 6–10 kpc is 27.75%; with the stronger adjustment the
target is 33.75%, and the actual fitted CDF moves from 27.32% to 32.92%.
The maximum CDF error at input annulus edges grows from 0.97 to 1.61
percentage points. The input SFR, marginal MDF, target abundance gradient,
qDF scale parameters, central tracer, and orbit potential are fixed. The
runtime sampler recalibrates the guiding-radius weights and the copula
(`rho` moves from −0.369 to −0.388 for the stronger shift).

Compare stars inside today's 3–13 kpc and |z| < 5 kpc, on the fitted native
age–abundance support of Imig et al. (2025, ApJ 990, 203, DOI
10.3847/1538-4357/adf723), reconstructing normalized formed-mass shares with
annular volumes as in the previous comparison. These are birth masses carried
on orbits into today's aperture; the FITS reconstruction is used only for
relative shares. No additional age scatter is applied. We change the profile
inferred from Ratcliffe et al. (2026, A&A 706, A103, DOI
10.1051/0004-6361/202557057) for a sensitivity test; the shifts are not
observed corrections or estimates of its uncertainties.

Use the evolving background, bar and spirals in all runs, with galpy's C
`dop853_c` integrator and no kicks. Reintegrate only the changed strata and
the previously unsolved adjacent younger comparison. The reference samples
use seeds 112945 and 320978 (1,508 and 3,016 parent draws at ages 6–13 Gyr).
Each paired comparison shares its age, azimuth, and stratified random inputs.
The bootstrap resamples jointly within one-Gyr birth and birth-annulus strata.
Its 95% intervals describe finite orbit sampling; they do not include
observational, inferred birth radius, potential or age-scale uncertainties.

## Present-day radial response

Table entries are for the **7.94–10 Gyr** stars. The first numeric column
uses all high-alpha mass at ages 7.94–12.59 Gyr in the comparison aperture as
denominator. The next two columns normalize within the 7.94–10 Gyr group.
The last two are orbit weights in units of 10^9 solar masses, not an
absolute observational mass comparison.

| Run | 7–9 kpc / whole old aperture | 7–9 kpc / same age group | 9–13 kpc / same age group | 7–9 kpc weight | 9–13 kpc weight |
| --- | ---: | ---: | ---: | ---: | ---: |
| Imig density fit | 10.75% | 19.11% | 5.14% | — | — |
| Seed 1 reference | 3.93% | 8.89% | 7.58% | 0.375 | 0.320 |
| Seed 1, 7–9 Gyr shifted 3 points | 3.46% | 7.76% | 8.92% | 0.334 | 0.384 |
| Seed 1, 7–9 Gyr shifted 6 points | 4.51% | 10.20% | 10.66% | 0.431 | 0.450 |
| Seed 2 reference | 3.86% | 9.05% | 10.09% | 0.370 | 0.413 |
| Seed 2, 7–9 Gyr shifted 6 points | 4.90% | 11.36% | 11.92% | 0.474 | 0.497 |
| Seed 1, 9–11 Gyr shifted 6 points | 3.81% | 8.68% | 10.68% | 0.376 | 0.463 |
| Seed 1, both cohorts shifted 6 points each | 4.37% | 9.95% | 13.68% | 0.432 | 0.593 |

- The stronger 7–9 Gyr shift increases the first column by +0.58 and +1.04
  percentage points. Paired 95% intervals are [−1.12, +2.36] and
  [−0.25, +2.35] points. Its change in actual 7–9 kpc formed-mass weights is
  +0.056 and +0.104 × 10^9 solar masses. At fixed age-group aperture mass,
  matching 19.11% would require roughly 0.41–0.43 × 10^9 solar masses more
  than the reference in that ring. As a separate check, applying only the
  new birth-annulus weights to the old orbits (holding within-annulus
  velocities and chemistry fixed) predicts gains of just +0.045 and
  +0.036 × 10^9 solar masses.
- The present 3–5 kpc weights in the target age group move from 1.733 to
  1.700 and 1.902 to 1.692 × 10^9 solar masses. Those modest improvements
  come with a penalty outside 9 kpc. At ages 6.31–7.94 Gyr the solar-ring
  share moves in opposite directions (18.32→19.85% and 18.71→16.75%,
  versus 14.34% in the fit). The excess beyond 9 kpc grows in both draws.
- Splitting the model at age 9 Gyr shows where the gain comes from. At ages
  7.94–9 Gyr the solar weights rise from 0.284→0.339 and 0.293→0.397;
  at ages 9–10 Gyr the absolute weights stay at 0.0915 and 0.0769.
  Imig's 7.94–10 Gyr density fit is a single age bin; there is no separate
  observational target for those two subranges in this comparison.
- The earlier experiment shifted 9–11 and 11–13 Gyr together. Reusing only
  its 9–11 Gyr orbits adds less than 0.001 × 10^9 solar masses at 7–9 kpc
  for age 9–10 Gyr but adds 0.143 × 10^9 solar masses at 9–13 kpc. Combining
  both shifts also trades a reduced inner excess in the full old sample for
  a larger outer excess. Its solar-ring deficit remains.
- At ages 7.94–10 Gyr in the solar ring, the 6 point shift lowers the model
  share with `Rg < 7 kpc` from 62–64% to 52–59%. The radial dispersion remains
  high (69→69 and 59→63 km/s). The ring becomes more metal poor
  (−0.33→−0.41 and −0.41→−0.45 dex; Imig: approximately −0.32 dex using
  abundance bin centers). These diagnostics show the effect of the shift,
  rather than supplying a measurement of the transport mechanism.

Age–abundance density alone does not decide between birth profiles and
subsequent changes in angular momentum or radial excursions. A better next
constraint is an age- and abundance-matched APOGEE–Gaia comparison of
`Lz`, `vR` and `z`, including the age error model and adjacent radial bins.
The tests above do not warrant changing the default SFR, qDF, tracer or
potential settings, or replacing the paper's calibration plots.

## Reproduction

Use the POPKIN environment with its galpy C extension, from the repository
root. The Imig release archive is Zenodo DOI 10.5281/zenodo.16423243. The
following commands write only diagnostic caches and JSON to the ignored
`qdf_results/` directory:

```sh
export PYTHONPATH=src OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1
imig=/path/to/mw_density_params.fits
radial=validation/galaxies/Disk_Old_Alpha_Radial_Diagnostics.py
shift=validation/galaxies/Disk_Old_Alpha_Birth_Shift.py
out=validation/galaxies/qdf_results/old_alpha_birth_shift
mkdir -p "$out/ref1" "$out/ref2"
python "$radial" draw "$out/ref1/nominal.npz" --seed 112945
python "$radial" draw "$out/ref2/nominal.npz" --seed 320978 --factor 2
for ref in "$out/ref1" "$out/ref2"; do
    python "$radial" integrate "$ref/nominal.npz" "$ref/full.npz" --imig "$imig"
done
python "$radial" draw "$out/ref1/tail.npz" --kind tail --seed 112945
python "$radial" integrate "$out/ref1/tail.npz" "$out/ref1/tail_full.npz" --imig "$imig"
python "$shift" "$out/ref1" "$imig" "$out/seed1" --use-archived-tail
python "$shift" "$out/ref2" "$imig" "$out/seed2" --shift .06
```

`report.json` contains annular weights, conditional and whole-aperture shares,
paired intervals, and solar-ring phase-space and abundance statistics.
`--report-only` regenerates it from the same orbit caches.
