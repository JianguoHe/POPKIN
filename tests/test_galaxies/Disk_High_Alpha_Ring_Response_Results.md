# Joint radial test for old high-alpha stars

The target is the present-day high-alpha population in the native Imig et al.
(2025, ApJ 990, 203) age bin `7.94–10 Gyr` on their fitted `[M/H] > −0.7`
support. The target age bin crosses the model's 7–9 and 9–11 Gyr birth
windows. The Imig density fit supplies the mass profile; the locally joined
[APOGEE–Gaia sample](Disk_Imig_Gaia_Kinematics_Results.md) supplies the
kinematics. The fitted radial shares use the annular area element `2πR dR`.
Fractions use the mass in `3 ≤ R < 13 kpc, |z| < 5 kpc` in the same age and
metallicity sample as their denominator. The near-plane share uses the same
denominator, with numerator `7 ≤ R < 9 kpc, |z| < 0.5 kpc`.

## Fixed-trajectory screen

Keep the background evolution, bar, spirals, SFR, MDF, and the central tracer
allocation fixed. For each model birth window, measure the contribution of
each birth annulus to the present comparison regions. Divide by the actual
annular fraction represented by the fitted qDF. A linear combination of
these responses estimates the effect of conserving formed mass while moving
at most 3, 6 or 12 percentage points per birth window. The screen uses
supported birth annuli below 10 kpc and allows removal of at most half the
mass in any donor annulus. It fits seed 112945 and evaluates the same
transfers on seed 320978 without reselection.

In the joint screen, each non-target radial share is constrained to be at
least as close to Imig as in the original run, with a 0.5 percentage point
allowance. That includes 3–5, 5–7, 9–11 and 11–13 kpc in the target age bin
and all five annuli in the adjacent native bins (6.31–7.94 and 10–12.59 Gyr).
Apply these checks with no extra age error and with 0.15 dex log-age scatter.
The scatter is an illustrative forward error model. The screen also requires
that absolute solar-ring mass in the target age bin does not fall. Optimize
solar-ring mass and its near-plane subset in separate runs, and also check
what happens if the objective is their fraction of aperture mass. All mass
estimates here are **formed-mass weights selected at the endpoint**, not
present surviving mass in gravitating stars and remnants.

For a 6 point budget, optimizing near-plane mass without the annulus and age
constraints adds about 0.89 and 0.38 percentage points near the plane in the
two seeds, but adds about 2.12 and 1.52 points beyond 9 kpc. The joint version
adds only 0.31 and 0.04 points near the plane. Both fixed-library estimates
leave the approximately 6 point near-plane deficit largely intact. These
are sensitivities within the sampled orbit library, not bounds on changes to
the potential or birth DF. Optimizing the near-plane *share* instead of its
mass yields gains of 0.35 and 0.15 points. Doubling the allowed degradation to
1 point (`--allowance 0.01`, same 6 point transfer budget) still yields only
0.58 and 0.25 points. The small gains are not explained by the choice of the
0.5 point allowance alone.

## Refit and reintegrate

Replay the joint near-plane mass solution at the 6 point budget. For birth
annuli `0–2, 2–4, 4–6, 6–8, 8–10 kpc`, the input changes in percentage points
are approximately `(0, +2.37, +0.25, −6.00, +3.38)` at 7–9 Gyr and
`(−6.00, +3.97, 0, 0, +2.03)` at 9–11 Gyr. Fit the guiding-radius weights and
Gaussian copula again with the production sampler, holding the qDF scale
and dispersion parameters fixed to isolate the change in the target radial
histogram. Draw with the same seeded uniforms within birth-year and annulus
strata, and integrate the two changed birth windows anew with `dop853_c`.
The age windows, formed masses, and other trajectories remain fixed. The
largest discrepancy of the calibrated radial CDF at the input annulus edges
is 3.21 and 0.83 points at 7–9 and 9–11 Gyr, respectively. The realized
annular fractions, rather than the input target fractions, enter the orbit
comparison.

## Result

The 2,619 fresh orbit integrations give a small improvement in the target
bin, with tradeoffs in neighbouring rings and kinematics. Retain the current
birth fractions and orbit settings for the first-release model. The columns
below use the mean of the two Monte Carlo mass estimates and 0.15 dex
additional age scatter in the model.

| Current radius and height | Imig fit | Baseline | Refit and replay |
| --- | ---: | ---: | ---: |
| 3–5 kpc | 42.11% | 51.47% | 51.11% |
| 5–7 kpc | 33.38% | 32.01% | 30.55% |
| 7–9 kpc | 19.43% | 10.45% | 11.45% |
| 9–11 kpc | 4.30% | 4.07% | 4.42% |
| 11–13 kpc | 0.78% | 2.00% | 2.47% |
| 7–9 kpc, $\lvert z\rvert < 0.5$ kpc | 10.61% | 4.64% | 5.77% |

- At 7–9 kpc the change is +1.00 percentage point (paired 95% Monte Carlo
  interval −0.57 to +2.64). Below 0.5 kpc it is +1.13 points (+0.15 to +2.22),
  closing about one fifth of the original gap. The two direct estimates of
  the near-plane gain are +0.17 and +2.11 points. Model formed-mass weights
  in the near-plane bin rise from approximately `1.29e8` to `1.66e8 M_sun`,
  so the gain is not just a change in the aperture denominator. Without
  extra age scatter the total solar-ring share is 8.76% → 10.52%, and the
  near-plane share is 4.16% → 5.75%; the paired intervals for both changes
  include zero. These intervals capture finite orbit sampling within strata;
  they do not capture age or density-fit systematics.
- The replay does not preserve all the constraints imposed on the fixed
  trajectories. The 5–7 kpc deficit and 11–13 kpc excess grow. The outermost
  annulus also increases in both adjacent apparent age bins, where it already
  exceeds the fit. The candidate changes in the action weights and copula
  make the physical replay a distinct check from the linear screen.
- Matching APOGEE–Gaia and the model in radius, height and [M/H] with 0.15 dex
  age scatter shows a mixed change. In the solar ring the share of `Rg < 7`
  goes from 66.6% to 58.7% (observed 58.7%), but `sigma_z` goes from 33.8 to
  30.9 km/s (observed 37.0). In the 5–7 kpc ring, `sigma_R` drops from 51.4 to
  46.1 km/s (observed 61.2); the mean rotation remains about 13 km/s too fast.
  At 9–11 kpc the mean rotation moves closer to the data (171 → 177 km/s,
  observed 181), but the 7–9 kpc guiding-radius fraction rises from 61.7% to
  75.0% (observed 44.6%). These are comparisons of conditional distributions
  within each present annulus. A guiding radius here describes current
  angular momentum, not birthplace.

The joint test supports reporting the 7.94–10 Gyr residual explicitly rather
than selecting a new birth histogram from this Imig bin alone. A better
measurement of the joint present age, chemistry, angular momentum, and
height distribution would distinguish a birth-profile change from errors
in the age selection or transport model. This test made no package-default,
potential, or manuscript changes.

## Reproduction

Generate `model_112945.npz` and `model_320978.npz` with
[`Disk_Imig_Gaia_Kinematics.py`](Disk_Imig_Gaia_Kinematics.py) as described
in the corresponding results note. Set `$imig` to the released
`mw_density_params.fits`, `$sample` to `apogee_sample.fits`, and `$catalog`
to the public DR17 partitions from the same local join. Set `$models` to the
directory containing the baseline orbit files. Keep the screen and replay
archives in an ignored directory:

```sh
out=tests/test_galaxies/qdf_results/high_alpha_ring_response
script=tests/test_galaxies/Disk_High_Alpha_Ring_Response.py
candidate=7-9_low_z_joint_0.06
python "$script" "$imig" "$out/screen.json" "$models/model_112945.npz" "$models/model_320978.npz"
python "$script" "$imig" "$out/screen.json" "$models/model_112945.npz" "$models/model_320978.npz" --replay "$candidate"
python "$script" "$imig" "$out/screen.json" "$models/model_112945.npz" "$models/model_320978.npz" --compare "$candidate" --sample "$sample" --catalog "$catalog"
```
