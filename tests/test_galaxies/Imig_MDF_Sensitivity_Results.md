# Sensitivity of the low-alpha birth metallicity distribution

This test uses the same Imig age–metallicity–alpha cells and density fits as
POPKIN. It changes the **relative metallicity weights inside an age window**.
The absolute one-Gyr formation rates, the analytic 0–1 Gyr prescription, the
high-alpha sequence and central tracer assignment are unchanged. The candidate
has not been promoted to the default.

## Geometry and the inner cap

Reference inputs: Imig et al. (2025), especially Section 4.3 and Fig. 12
([paper](https://doi.org/10.3847/1538-4357/adf723),
[FITS and code](https://doi.org/10.5281/zenodo.16423243),
[public mass integration cell](https://github.com/astrojimig/mw_density_imig2025/blob/06ae695/results/make_results_file.ipynb#L651-L692));
Zasowski et al. (2025), §II.3.2 ([paper](https://arxiv.org/abs/2507.17637));
Ratcliffe et al. (2025), Fig. 5 ([paper](https://doi.org/10.1051/0004-6361/202452658)).

For metallicity and native age cell \(c\), let \(W_c\) be its released initial
mass times its linear overlap with the POPKIN age window. The current code
weights the cell by \(W_c C_c\), where \(C_c\) is the existing approximation to
the Zasowski inner cap. The audited Imig notebook integrates the vertical
column of each fit over `r_samp` with no explicit annular factor in that
calculation. Reconstructing the FITS mass column this way reproduces all 186
usable fits (median relative error 0.032%, maximum 1.19%). These observations
apply to the audited public release; they do not establish an erratum or a
new absolute disk mass.

For an axisymmetric volume integral use \(2\pi R\,dR\). For the normalized MDF
\(2\pi\) cancels. Starting from the released mass weights, the consistent test
therefore replaces \(C_c\) by

\[
\frac{\int R\,\Sigma_{c,\mathrm{cap}}(R)\,dR}
     {\int \Sigma_{c,\mathrm{raw}}(R)\,dR}.
\]

Here \(\Sigma_c\) is the vertical integral of the fitted present-day density
shape for the cell; \(R\) is not the birth radius. The result weights an
inferred global distribution of formed stellar mass across metallicity cells,
used as a birth marginal in the model. It does not infer the joint natal
radius–metallicity distribution from the Imig fits. The Ratcliffe gradient is
a separate input to the copula. With finite age bins and a finite metallicity
marginal, changing the marginal at fixed \(\rho\) can change the OLS slope.

Only five low-alpha fitted cells receive the existing cap. They are all
centered at `[M/H] = +0.45` and at ages 2.82, 3.55, 4.47, 5.62 or 7.08 Gyr.
Their cap factors from a common cylindrical integration agree with the
existing approximate factors within \(10^{-5}\) absolute. This explains why
multiplying the old cap by the raw effective radius gives virtually the same
MDF here; the direct integral avoids mixing definitions for new inputs.

### Birth window: low alpha, 3–5 Gyr

All rows have the same formed mass, \(4.394\times10^9\,M_\odot\).

| Weighting | Mean [M/H] (dex) | Formed mass at [M/H] ≥ +0.4 | Formed mass at Z > 0.03 |
| --- | ---: | ---: | ---: |
| FITS weights with current 2.5 kpc cap (baseline) | +0.276 | 43.6% | 63.0% |
| Cylindrical with no cap | +0.039 | 30.7% | 40.5% |
| Cylindrical with current cap | −0.036 | 18.0% | 29.6% |
| Cylindrical, cap radius 1.5 kpc | +0.009 | 25.7% | 36.2% |
| Cylindrical, cap radius 3.5 kpc | −0.079 | 10.9% | 23.5% |
| Cylindrical with current cap, 0–20 kpc | −0.035 | 18.1% | 29.7% |
| Cylindrical with current cap, 3–15 kpc | −0.171 | 9.3% | 15.4% |

For example, the bin centered at −0.35 dex goes from 2.07% to 7.67% and the
+0.45 dex bin from 43.58% to 18.03%. Their effective geometric multipliers,
relative to their own baseline (capped) masses, are 8.32 and 0.93 kpc. This
is a difference in the shapes of the measured cohorts. The 3–15 kpc row
changes the spatial population being integrated, so it is a sensitivity
check and does not estimate the whole disk. Lowering the vertical bound
from 10 to 5 kpc changes the capped cylindrical mean by 0.0012 dex in this
window. At fixed rho in 3–5 Gyr the calibrated birth slope changes from
−0.063 to −0.102 dex/kpc. The candidate's refit to the −0.091 dex/kpc prior
uses rho ≈ −0.900 rather than −0.995.

## Same orbits, different chemistry

The script recovers the original birth percentile for each saved low-alpha
birth using the mass and random stream for its stratum. It verifies the saved
age, angle, baseline metallicity and earlier geometry metallicity arrays. It
then marginalizes analytically over the conditional metallicity instead of
sampling it again. Current coordinates come from the existing historical
Agama births integrated with `dop853_c` in the mildly evolving background
with bar and spiral arms. The comparison uses Imig's native fitted cells in
five present annuli (3–13 kpc, |z| < 5 kpc), at zero extra age scatter. The
numbers for the 7–9 kpc annulus here use present stellar ages, not the qDF
window definitions. Total variation (TV) is half the sum of absolute
histogram differences, with smaller values indicating a closer MDF.

| Present age (Gyr) | Imig mean [M/H] | Baseline mean / TV | Cylindrical with cap at same rho: mean / TV | Cylindrical with cap and refit: mean / TV |
| --- | ---: | ---: | ---: | ---: |
| 1–2.51 | −0.217 | +0.173 / 0.670 | −0.221 / 0.195 | −0.236 / 0.306 |
| 2.51–5.01 | −0.210 | +0.310 / 0.871 | −0.268 / 0.357 | −0.207 / 0.186 |
| 5.01–7.94 | −0.124 | −0.014 / 0.322 | −0.329 / 0.367 | −0.329 / 0.367 |

With the previously tested weaker 5–9 Gyr gradient priors (−0.072 and −0.088
dex/kpc) the third row instead gives −0.171 / 0.094, and TV averaged over the
five annuli using the Imig annular masses improves from 0.298 (baseline) to
0.172. The paired model-only 95% interval for the decrease in **solar** TV is
0.185–0.277; it does not include uncertainties in the observed selection,
the density fits or the birth and orbit models. Fixed-rho geometry improves
all five comparisons in both younger age bands. It does not solve the older
band on its own. Nor does it solve the low-alpha vertical discrepancy: at
2.51–5.01 Gyr model and fitted mean |z| in the solar annulus remain 0.244 and
0.346 kpc. Age–metallicity distributions from GALAH (e.g., Sahlholdt et al.
2022, [paper](https://doi.org/10.1093/mnras/stab3681)) use a different sample
and selection and cannot serve as a matched global formed-mass MDF here.

Adoption: keep the common-volume 2.5 kpc calculation as the candidate.
Treat the size of the inner cap and the 5–9 Gyr gradient as separate model
uncertainties. Before publishing a default, check survey-matched MDFs with
an external sample or a held-out footprint and assess the impact on black
holes, since the fraction born above the evolution limit changes markedly.
Fit the vertical structure separately; the high-alpha radial and tracer
questions are not constrained by this experiment.

To reproduce from the repository root:

```sh
imig=/path/to/mw_density_params.fits
replay=tests/test_galaxies/qdf_results/imig_candidate/validation
export PYTHONPATH=src:tests/test_galaxies
python tests/test_galaxies/Disk_Candidate_Calibration.py --alpha low --n 850 --static \
  --imig "$imig" --output "$replay"
python tests/test_galaxies/Disk_Candidate_Calibration.py --alpha low --analyse-only --probe-low \
  --imig "$imig" --output "$replay"
python tests/test_galaxies/Disk_Imig_MDF_Sensitivity.py --imig "$imig" --replay "$replay" \
  --gradient-probe "$replay/comparison.json" --output "$replay/low_mdf_sensitivity.json"
```

If the orbit replay already exists, use only the last command. The
`--gradient-probe` input is optional; geometry and the original-gradient
refit can also be checked without it.
