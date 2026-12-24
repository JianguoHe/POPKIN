# Early background growth and old high-alpha radial dispersion

## Model comparison

Compare the existing POPKIN early disk/halo amplitudes (0.45/0.65) to
0.20/0.40, inspired by Wagg et al. (2026), Appendix A (arXiv:2607.22814).
The latter numbers describe mass inside 50 kpc of the FIRE analogue m12i.
We use them as two amplitude anchors in POPKIN, retaining our disk scales,
smooth growth, fixed bulge term, the shared 0.88 halo anchor at 9 Gyr, and
present-day `MWPotential2014`. The imposed bar and spiral forces are fixed
in absolute units across both backgrounds. Their strength relative to the
instantaneous mean field can therefore vary. No SMBH or stellar kicks are
included.

The control uses high-alpha birth `sr=36 km/s` at the 8 kpc reference radius.
The cold and warm alternatives use 28 and 44 km/s in the 7–9 and 9–11 Gyr
high-alpha qDF windows only. All variants hold `sz`, the SFH, birth-radius
annular targets, MDF, target gradients, and the bulge-transfer fraction
fixed. The qDF is constructed in its own background at the midpoint of the
two-Gyr age window. The production calibration refits the guiding-radius
weights and the radius–metallicity copula; the continuous within-annulus CDF
can consequently differ while the annular mass targets remain unchanged.

The seeds share stratified age and azimuth draws and radius percentiles
inside the birth annuli. The sampled phase-space coordinates may differ.
We integrate from the individual drawn birth times to the present with
`dop853_c` (relative/absolute tolerance 1e-7/1e-9). The reference comparison
against the reconstructed Imig et al. (2025) density uses formed-mass
weights and normalizes the five 2-kpc annuli over `3 <= R < 13 kpc`,
`|z| < 5 kpc`. TV is half the sum of the absolute differences of the
five annular shares. For the main 7.94–10 Gyr comparison we require
`[M/H] > -0.7`, and check both exact ages and 0.15 dex scatter in log age.
The paper's wider 7.94–12.59 Gyr comparison uses its original abundance
support and no scatter. Model sampling intervals resample tracers within
matched birth-year/radius strata for both variants together; they do not
include uncertainty in the reconstructed Imig density or in the history of
the bar or spiral arms.

## Results

Each high-alpha variant uses 5,604 tracers pooled from two stratified draws;
each low-alpha vertical comparison uses 5,856. Both backgrounds use their
own birth potential. The refitted birth samples conserve the disk formed-mass
budget, and their maximum boundary CDF error stays below 2 percentage points.
At fixed moderate growth, changing `sr` leaves the matched birth radii almost
unchanged (median absolute shift below 0.01 kpc in the four changed years),
while the birth radial dispersions in the solar annulus are about 27, 35, and
43 km/s, respectively. Thus the trials do change the intended velocity scale.

For the apparent 7.94–10 Gyr high-alpha bin with 0.15 dex age scatter, the
local velocity comparison uses 2,525 quality-cut APOGEE–Gaia stars. The model
is reweighted to match their present `R`, `|z|`, and `[M/H]` cells, and all
eight cells are shared across the models. The radial shares are computed
separately from the reconstructed Imig mass profile and the un-reweighted
formed-mass orbit weights.

| Early disk / halo | Birth `sr` (km/s) | Solar share (7–9 kpc) | Five-annulus TV | Matched present `sigma_R` (km/s) |
| --- | ---: | ---: | ---: | ---: |
| Imig fit / APOGEE–Gaia | — | 19.43% | — | 57.97 |
| 45% / 65% | 28 | 10.74% | 9.94 pp | 56.73 |
| 45% / 65% | 36 | 10.45% | 10.58 pp | 56.36 |
| 45% / 65% | 44 | 10.04% | 12.37 pp | 61.14 |
| 20% / 40% | 28 | 10.03% | 12.31 pp | 72.25 |
| 20% / 40% | 36 | 10.86% | 8.68 pp | 74.65 |

On the moderate background, the changes in solar share from `sr=36` are
+0.29 and −0.40 percentage points, with 95% paired sampling intervals of
[−1.08, +1.71] and [−1.79, +1.00] percentage points. The residual is about
9 points. Raising `sr` does not supply the missing population. The colder
moderate model has a 2.18-point gain if no age scatter is included; the
paired interval [−0.85, +5.09] includes zero, and the gain falls to 0.29
points under the age scatter. The test does not establish a preferred
new `sr`.

Changing only the growth anchors increases the scattered solar share by
0.41 points [−1.56, +2.23], with a lower point estimate of TV (change −1.91
points [−4.44, +1.56]). The original solar share gain with no age scatter is
3.13 points [0.12, +6.59], but full-profile TV is 11.59 rather than 10.67
points. On the broader 7.94–12.59 Gyr window with the paper's selection,
the solar shares are 7.96% (moderate), 9.28% (strong), and 16.04% (Imig).
The stronger model places 67.8% rather than 59.7% of the selected formed
weight at `R<3 kpc`, `|z|<5 kpc`. Its solar formed weight is 0.703 rather
than 0.762 in units of 10^9 solar masses; the higher solar fraction is not
an increase in the population in that annulus under this selection.

The matched solar velocities give a clearer distinction. With age scatter,
the moderate model's offset from the matched observed `sigma_R` is −1.6 km/s
(95% interval [−6.7, +4.8]); the stronger model is +16.7 km/s
([+8.6, +24.1]). Reducing `sr` to 28 in the stronger model still leaves a
+14.3 km/s excess ([+6.8, +19.3]) and reverses its radial TV improvement.
The stronger model is also too hot without age scatter in the shared
kinematic cells. This trade-off is specific to the adopted growth shape
and fixed non-axisymmetric perturbations.

| Solar mean absolute height (kpc) | Imig | 45% / 65%, `sr=36` | 20% / 40%, `sr=36` |
| --- | ---: | ---: | ---: |
| Low alpha, 2.51–5.01 Gyr | 0.244 | 0.240 | 0.235 |
| Low alpha, 5.01–7.94 Gyr | 0.327 | 0.298 | 0.309 |
| High alpha, 3.16–7.94 Gyr | 0.599 | 0.563 | 0.580 |

The heights give no clear reason to prefer 45% / 65%. The moderate growth
and `sr=36` are retained because they agree better with the measured radial
velocities without a demonstrated loss of full-profile agreement. This is
a comparison of prescriptions in the current POPKIN model, not a direct
measurement of the Galaxy's early mass. It does not test a literal transplant
of Wagg et al.'s Gala field or their piecewise-linear time dependence.

## Reproduction

Prepare the two high-alpha `model_<seed>.npz` controls and the optional
local APOGEE–Gaia crossmatch as described in
[the prior kinematic diagnostic](Disk_Imig_Gaia_Kinematics_Results.md#reproduction).
Use the POPKIN environment with Agama and the galpy C extension. From the
repository root, with paths adjusted for the release and prepared controls:

```sh
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
run=validation/galaxies/Disk_Growth_Radial_Dispersion.py
out=validation/galaxies/qdf_results/growth_sr
base=validation/galaxies/qdf_results/imig_gaia_kinematics
root=/path/to/Imig_DR17_release
for g in moderate wagg; do
    python "$run" --output "$out" --baseline "$base/model" --seeds 112945 320978 --growth "$g"
    python "$run" --output "$out" --seeds 112945 320978 --growth "$g" --population low
done
for sr in 28 44; do
    python "$run" --output "$out" --baseline "$base/model" --seeds 112945 320978 --growth moderate --sr "$sr"
done
python "$run" --output "$out" --baseline "$base/model" --seeds 112945 320978 --growth wagg --sr 28
python "$run" --output "$out" --seeds 112945 320978 --imig "$root/results/mw_density_params.fits" \
    --sample "$root/data/apogee_sample.fits" --catalog "$base/public"
```

The comparison writes `report.json` and cached orbits below the ignored
`qdf_results/` directory. It does not alter the package defaults or the
paper figures.
