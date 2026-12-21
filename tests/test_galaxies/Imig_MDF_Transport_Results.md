# Low-alpha metallicity: birth profiles versus orbital transport

Figure 9(f) compares the 2.51–5.01 Gyr low-alpha cohort in present-day
annuli to the Imig et al. (2025) fitted formed-mass MDF, matched in age and
abundance support and restricted to `|z| < 5 kpc`. We keep the adopted global
MDF, birth gradient, SFR, and initial phase-space points fixed during the
transport test. The same 2,143 historical-qDF tracers are replayed with the
fiducial evolving axisymmetric background and the indicated perturbations.
The birth row applies the radial aperture to their birth coordinates and
provides a model diagnostic, not a fit to a birth-location observation.

| Test | MDF TV at 3–5 kpc | 5–7 kpc | 7–9 kpc | 9–11 kpc | 11–13 kpc | Radial mass TV within 3–13 kpc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Birth positions | 0.118 | 0.143 | 0.275 | 0.390 | 0.430 | 0.110 |
| Evolving background only | 0.108 | 0.129 | 0.252 | 0.342 | 0.378 | 0.096 |
| Background and bar | 0.088 | 0.165 | 0.268 | 0.364 | 0.405 | 0.149 |
| Background and spirals | 0.105 | 0.128 | 0.244 | 0.355 | 0.387 | 0.073 |
| Background, bar and spirals | 0.084 | 0.159 | 0.263 | 0.363 | 0.430 | 0.114 |

TV is half the sum of absolute bin probability differences. The full replay
matches the stored chemistry calibration. For the full replay, the fraction
with `[M/H] >= +0.2` across the five rings is 65%, 52%, 34%, 20%, and 12%;
Imig's fits give 60%, 36%, 13%, 2%, and 0.2%. Of the metal-rich mass in the
7–9 and 9–11 kpc rings, about 60% in each was born in that same ring in the
model. In the solar ring only 22% of that mass came from birth radii below
7 kpc. The excess therefore cannot be attributed mainly to export of stars
from the inner disk by the tested torques. For final solar tracers the RMS
of `delta L_z / V_O` is 0.665 kpc with both perturbations, versus
`5.4e-8 kpc` in the axisymmetric run. The non-axisymmetric terms do change
angular momentum; they simply do not remove, or account for most of, the
MDF residual in this experiment.

The mass budget constrains possible chemistry fixes. The fraction above
`[M/H]=+0.2` is 47.6% over the full model age group, close to the 46.9%
obtained by integrating the Imig fitted density to 30 kpc (`|z| < 5 kpc`).
Inside 3–13 kpc, the fractions are 41.3% and 31.6%. The model puts 20.0%,
72.3%, and 7.7% of its cohort mass at `R < 3`, `3 <= R < 13`, and
`R >= 13` kpc today, versus 33.3%, 64.4%, and 2.3% for the extended density
fit. The central and outer fitted fractions involve spatial extrapolation
and are used only as a budget check. At fixed model orbit endpoints and
with the same global MDF, matching the 31.6% Imig aperture fraction would
require at least 62% of model stars beyond 13 kpc to be metal rich, even
if *every* model star inside 3 kpc were rich. That would reverse the outer
trend in the Imig fits. This bound does not rely on a particular copula.

As a sensitivity, we reweighted the birth radii by `exp(-beta*R_birth)`,
renormalizing the mass in each one-Gyr cohort and recomputing the birth
radius rank and copula correlation at the original MDF and gradient.
Minimizing the squared residuals in **relative radial mass**, normalized
across just 3–5, 5–7 and 9–11 kpc, on the original replay gives
`beta = 0.1077 kpc^-1`. This first test retains the original velocities and
reweights the corresponding orbit endpoints. It improves 3–13 kpc radial
TV from 0.114 to 0.066, and the held-out solar MDF TV from 0.263 to 0.196.
The radial share of the solar annulus within 3–13 kpc moves from 18.2% to
16.3%, farther from the 22.1% fitted share. This exposes a tradeoff that a
fit to the normalized MDF alone would miss.

The follow-up reruns the fiducial qDFs with fresh phase-space draws, using the
taper to adjust only the 1–3 and 3–5 Gyr low-alpha birth annuli, then refits
guiding-radius weights and the copula at the unchanged birth slopes. The
small contribution from the 5–7 Gyr window shares the same realization in
both runs. Each run uses 1,830 selected tracers (359 and 401 effective solar
tracers). The maximum birth-ring CDF errors are below 0.00024.

| New qDF draws | Original radii | More compact radii | Imig reference |
| --- | ---: | ---: | ---: |
| Solar MDF TV | 0.272 | 0.194 | 0 |
| Solar mean [M/H] (dex) | +0.076 | +0.004 | −0.024 |
| MDF TV at 9–11 kpc | 0.354 | 0.278 | 0 |
| Radial mass TV within 3–13 kpc | 0.130 | 0.076 | 0 |
| Mass at 7–9 kpc as a fraction of 3–13 kpc | 16.5% | 14.5% | 22.1% |

The more compact variant moves the birth mass inside 4 kpc from 12.6% to
21.8% at 1–3 Gyr and from 29.9% to 43.7% at 3–5 Gyr. In the present-day
orbit sample it moves the mass at `R < 3 kpc` from 18.9% to 30.0%. It
improves the normalized solar MDF without changing the adopted global MDF,
but reduces the number of solar tracers relative to the inner and outer rings.
Treat the taper as a diagnostic, not a new default. A replacement should
fit the radial mass profile and MDF jointly, verify neighboring age windows,
and retain the solar annulus as a check. No POPKIN model defaults or
manuscript figures were changed.

The compact-birth pilot was superseded by the [joint calibration](Disk_Imig_Joint_Response_Results.md). Reproduce the transport control with:

```sh
export PYTHONPATH=src:tests/test_galaxies OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
imig=/path/to/mw_density_imig2025/results/mw_density_params.fits
replay=tests/test_galaxies/qdf_results/imig_candidate/validation
out=$(mktemp -d)
python tests/test_galaxies/Disk_Imig_MDF_Transport.py \
  --imig "$imig" --replay "$replay" --output "$out/transport.json"
```
