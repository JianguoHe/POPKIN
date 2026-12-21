# Joint calibration of the Imig radius and abundance comparison

This supersedes the low-alpha recommendation in `Disk_Birth_Radius_Calibration_Results.md`. Those earlier radius-only trials did not vary the birth chemistry at the same time. Keep the Imig global MDF and SFR used by production; revise the low-alpha **3–5 Gyr** birth annuli and set its target gradient to **−0.060 dex/kpc** (was −0.0455). All other birth windows, the qDF scales, the central tracer, and the orbit options are unchanged. The base `hr=3.53 kpc` remains the fit to the Ratcliffe prior. The guiding-radius weights are refitted to the adopted fractions, and the Gaussian copula is recomputed from the resulting CDF; reference static `rho=-0.889` is a diagnostic, not a sampler input.

## Mass and selection checks

We use 186 fitted cells from the released Imig table. The released notebook stores `NU_0 = log10(exp(log10(1/V_eff)))`; the density amplitudes here use the corresponding linear inverse volume. The release also applies a radial line integral in its total-mass calculation. The reconstructed amplitudes instead give the model's global MDF with the cylindrical Jacobian `2πR` and the same inner cap used at production. The old values are reproduced before making either correction (0.032% median and 1.2% maximum relative discrepancy). This checks the interpretation of the archived products; it does not provide an independently calibrated absolute mass scale.

Apply the same native age and abundance support and `|z|<5 kpc` in the five present-day comparison annuli (3–5, 5–7, 7–9, 9–11, 11–13 kpc). Replacing formed-mass weights with Imig survival-weighted reference masses gives 22.10% instead of 22.07% for the low-alpha solar radial fraction and 13.00% instead of 13.02% for its local metal-rich fraction. It has negligible effect on the high-alpha 7.94–10 Gyr radial shape. Panel (c) divides by each annulus's own mass; `rich_joint` in the diagnostic uses the full five-ring aperture as denominator for the same numerator.

The retained absolute SFH uses the release mass column (with the preexisting inner correction), while the MDF uses the reconstructed cell masses. With a common reconstruction, the native 7.94–10 Gyr mass is 35.1% rather than 22.2% of the high-alpha sequence before annual rebinning. Renormalizing the reconstructed annual SFRs to the existing sequence totals mostly rescales both overlapping birth years in this comparison. The model solar share changes by less than 0.1 percentage point. For low alpha it changes by less than 0.1 percentage point in the archive; adding native-age MDFs also leaves the solar rich fraction about 35%. This is a sensitivity test with a fixed absolute normalization per sequence. Replacing the absolute SFH requires an independent mass normalization and review of other age bins; this calibration does not attempt it.

A repeat check reconstructed the 11 tabulated age-window MDFs directly from the FITS density parameters, using `density_weights`, `spatial_integrals` and `as_marginal` in `Disk_Imig_Chemical_Calibration.py`. The integrated probabilities agree with both the POPKIN model-input CSV and `metallicity_marginal()` to rounding (largest absolute difference against the reconstructed values: `5.2e-11`). The `0–1 Gyr` low-alpha Gaussian is a separate prescription. Recomputing the copula changes the conditional MDF at a given radius, not the whole-disk marginal for a tabulated window.

## Low alpha: 2.51–5.01 Gyr (panels a, c, f)

The corrected Imig and nominal models have roughly 47% metal-rich material in this age selection when integrated over the full radial range. That does not imply the rich material is distributed correctly. With the nominal birth radii, making the 3–5 Gyr copula steeper reduces the solar metal-rich excess but leaves the radial deficit. Fitting radius alone with conditional chemistry frozen does not conserve the MDF; recalculating radial ranks restores the marginal. The joint trial moves some birth mass inside 4 kpc and from the outermost tail of the birth profile into intermediate rings, and then recalculates the link to metallicity. The calibrated gradient is intermediate between the former effective sequence-specific value and the steeper combined-disk literature prior.

The birth fractions for 3–5 Gyr are `0.1077387630, 0.3024410137, 0.1649051149, 0.1822473792, 0.1569953153, 0.0476874314, 0.0379849825`. We screened radius changes on the response library and refit the production qDF and copula, then integrated 2,732 and 3,240 fresh tracers in the two draws of the changed window with `dop853_c`. The first draw targets `rho=-0.875`, corresponding to `g_m=-0.0595 dex/kpc`; the second uses the final `-0.060` target through the production preparation path. The unchanged years use common tracks. Altering the 1–3 Gyr window in addition brought little gain for the target and worsened the younger adjacent age profile. No younger window was changed.

The following historical comparison changed both the birth annuli and the gradient. It is retained as a record of the fit; Figure 9 instead varies only the birth annuli.

| Ring (kpc) | Imig mass (%) | Earlier mass (%) | Adopted mass (%) | Imig rich (%) | Earlier rich (%) | Adopted rich (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3–5 | 32.7 | 25.2 | 31.9 | 59.8 | 64.5 | 61.3 |
| 5–7 | 24.7 | 24.3 | 24.5 | 35.9 | 49.8 | 35.6 |
| 7–9 | 22.1 | 14.4 | 21.0 | 13.0 | 34.0 | 12.4 |
| 9–11 | 13.0 | 23.5 | 16.5 | 2.1 | 19.9 | 4.6 |
| 11–13 | 7.5 | 12.7 | 6.1 | 0.2 | 11.6 | 4.6 |

The first replay gives 20.4% solar mass and 12.6% solar rich fraction. A separate nominal replay with approximately 3,200 trajectories per birth year gives 16.2% and 34.7%, respectively. The normalized solar MDF total variation to Imig is 0.26 before the joint calibration and 0.10 after it; the magnitude and sign of the two main discrepancies are not an artifact of plotting separate ratios. The mean solar height is 0.253–0.257 kpc (Imig: 0.244). The solar velocity dispersion of these tracers changes from about 27 to 29–30 km/s. This latter comparison checks for a large kinematic shift; it is not a calibration of observed low-alpha velocities. We use all five annuli to calibrate this cohort—the solar annulus is not held out. The second trajectory draw tests numerical robustness, not independence from the observational fit.

### Sensitivity to smoothing the adopted low-alpha birth fractions

As a one-parameter test, move 2.00 percentage points of the 3–5 Gyr formed mass from 2–4 to 4–6 kpc. The 2–4 and 4–6 kpc birth fractions become 28.24% and 18.49% (adopted: 30.24% and 16.49%). The global MDF, SFR, target gradient, qDF scales and potential are fixed. Refit the qDF weights and the copula for both cases and integrate 6,585 birth draws per year for each of the 3–4 and 4–5 Gyr cohorts with `dop853_c`. Use the evolving background, bar and spirals, the same realization seed (492161), and common tracks for the other birth years. Compare over the Figure 9 age, abundance, and spatial support.

Across the five present-day annuli, the mean absolute error in radial mass shares is 1.44 percentage points for the adopted fractions and 1.88 for the smoothed case. The solar mass share falls from 21.37% to 20.60% (Imig: 22.07%), while the solar metal-rich share is nearly unchanged (11.72% versus 11.86%; Imig: 13.02%). A paired bootstrap within age and birth-radius strata gives a 95% Monte Carlo interval of +0.15 to +0.70 percentage points for the increase in radial-share error; it does not include uncertainty in the Imig fits. The existing 4–6, 6–8, and 8–10 kpc birth fractions are not monotone, but their annulus-averaged surface densities decrease because annular area increases with radius. Retain the adopted fractions.

### Radius-only comparison in Figure 9

For the curve labelled **Ratcliffe birth radii**, restore the low-alpha 3–5 Gyr
birth annular fractions from `data/Disk_Birth_Radial.csv` (Ratcliffe et al. 2026,
Figure 7). Keep the adopted target `g_m = -0.060 dex/kpc`, global MDF, SFR, qDF
parameters, and evolving background + bar + spirals. Fit new guiding-radius
weights and solve for the copula in the changed radial CDF before drawing the
orbits. All other annual cohorts use the same tracks. The solar mass share
is 15.4% (adopted 21.0%, Imig 22.1%); the metal-rich share within that annulus
is 22.0% (adopted 12.4%, Imig 13.0%). The normalized solar MDF total variation
from Imig is 0.2635 (adopted 0.1047).

## High alpha: 7.94–10 Gyr (panel b)

| Same born tracers; changed orbital terms | 3–5 | 5–7 | 7–9 | 9–11 | 11–13 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Imig fit (%) | 42.6 | 33.1 | 19.1 | 4.3 | 0.8 |
| Birth positions (%) | 52.2 | 28.9 | 13.4 | 4.7 | 0.8 |
| Evolving background only (%) | 62.2 | 28.2 | 7.6 | 1.9 | 0.1 |
| Evolving + spiral (%) | 64.0 | 26.7 | 7.7 | 1.5 | 0.1 |
| Evolving + bar (%) | 44.7 | 36.4 | 9.9 | 5.3 | 3.7 |
| Evolving + bar + spiral (%) | 46.5 | 34.4 | 9.1 | 6.2 | 3.9 |
| Full, half bar torque (%) | 50.0 | 35.3 | 10.7 | 2.4 | 1.5 |
| Full, bar speed 35 km/s/kpc (%) | 50.5 | 29.8 | 13.9 | 2.8 | 3.1 |

The smaller bar speed improves one ring but decreases `sigma_R` on these orbits from about 59 to 49 km/s before any kinematic selection reweighting. The fixed-orbit birth-radius screen raises the solar mass to 11–12% while overfilling the outer disk. Another test tilts birth angular momentum at fixed orbits: a half-strength bar plus a tilt can reach 18.6% in the sampled library, but overfills 11–13 kpc. The tilt is a fit on the same finite library, not a new DF or an independent orbit replay. Retain the high-alpha prescription until a joint action and potential fit reproduces the solar and outer annuli together with the observed kinematics. The result does not favor adding central tracer mass to fill this age range.

### Restoring a weaker early bar to today's strength

Keep the same 973 high-alpha birth draws of age 7.94–10 Gyr, the same background, spiral episodes and bar pattern speed. At bar birth the perturbation is half that of the fiducial bar at each instant. Beginning at 8 Gyr lookback a smooth taper restores full amplitude by either 6 or 4 Gyr lookback. This only changes orbit integration. The model's five-ring and solar weights are in $10^9$ solar masses; they use identical age and metallicity support and are not an independent absolute-mass estimate.

| Model | 3–5 (%) | 5–7 (%) | 7–9 (%) | 9–11 (%) | 11–13 (%) | Five-ring weight | Solar weight | Solar raw sigma_R (km/s) | Solar mean \|z\| (kpc) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Imig density fits | 42.6 | 33.1 | 19.1 | 4.3 | 0.8 | — | — | — | — |
| Fiducial full | 46.5 | 34.4 | 9.1 | 6.2 | 3.9 | 4.090 | 0.370 | 59.2 | 0.677 |
| Restored by 6 Gyr | 46.5 | 34.9 | 11.4 | 3.8 | 3.5 | 4.086 | 0.465 | 58.1 | 0.658 |
| Restored by 4 Gyr | 50.0 | 31.2 | 10.6 | 5.1 | 3.2 | 4.201 | 0.444 | 58.7 | 0.610 |

For restoration by 6 Gyr, the gain in solar weight is 26% with virtually no change in the aperture's total weight. An indicative paired resampling by birth year (1,600 resamples) gives a 95% interval of −1.0 to +5.5 percentage points for the solar share difference; it is only a finite-library check. The listed dispersions are raw, not standardized to the APOGEE–Gaia spatial and abundance selection used in Figure 9(e). A smooth bounded tilt of the initial $L_z$ weights within the 7–9 and 9–11 Gyr qDF windows brought the solar share to 13.5% (6 Gyr restoration) or 13.3% (4 Gyr restoration), but the outermost ring then held 4.7% or 4.2%, respectively. The tilt preserves the annual mass but is a sensitivity test on fixed tracks, not a new qDF or a production option. These trials do not support a new fiducial setting. Restoration by 6 Gyr would leave the 2.51–5.01 Gyr low-alpha comparison identical, since that population is born after the two forcing histories have converged.

## Reproduction

The checked-in compact JSON reproduces the exact plotted values without the
orbit library or FITS. From the repository root, use the following to regenerate
the radius comparison from the calibration archive. `archive` contains the common
`low-*.npz` and `high-*.npz` files. If starting from the `moderate_36_320978`
tracks made by `Disk_Growth_Radial_Dispersion.py`, import them with the optional
loop below. `--axisymmetric` requires separate perturbation branches in both
sequences; these are additional orbit replays on the same births.

```sh
export PYTHONPATH=src MPLBACKEND=Agg OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
gal=tests/test_galaxies
out="$gal/qdf_results/radius_comparison"
imig=/path/to/mw_density_params.fits
archive="$out/common"
source=/path/to/growth_sr
# Skip this loop if the common library already has all four orbit branches.
for alpha in low high; do
    python "$gal/Disk_Imig_Orbit_Responses.py" "$archive" --alpha "$alpha" \
        --archive "$source/${alpha}_moderate_36_320978.npz" --models full axisym bar spiral
done
python "$gal/Disk_Imig_Orbit_Responses.py" "$out/adopted" \
    --alpha low --years 3 4 --seed 923857 --n 1600
python "$gal/Disk_Imig_Orbit_Responses.py" "$out/ratcliffe" \
    --alpha low --years 3 4 --seed 923857 --n 1600 --ratcliffe-radii
python "$gal/Disk_Imig_Joint_Response.py" --imig "$imig" --orbits "$archive" \
    --output "$out/comparison.json" --compare-only --axisymmetric \
    --overlay "$out/adopted" --ratcliffe-overlay "$out/ratcliffe"
python "$gal/Plot_Milky_Way_Reference.py" --joint-report "$out/comparison.json" \
    --output-dir "$out"
```

The plotter uses `comparison.low.refit_and_replay` (or `adopted`) and
`comparison.low.ratcliffe_radii` for the low-alpha curves, and
`comparison.high.axisym` for the no-bar, no-spiral comparison. `--overlay`
and `--ratcliffe-overlay` replace only the provided years. Use the committed
JSON to reproduce the paper when the original common archive is unavailable.
Raw orbit banks are ignored by Git.

To replay the early-bar tests on the same births, add `--alpha high --years 7 8 9 --target-ages-only --bar-restoration-gyr 6 4` in archive mode of `Disk_Imig_Orbit_Responses.py`. The output arrays `early6` and `early4` are accepted as the `end` argument of `Disk_Imig_Joint_Response.load_epochs()`. The replays use C `dop853_c`; the torque at the present equals the fiducial value.
