# Milky Way birth chemistry calibration

The adopted update changes the MDFs and their correlation with physical birth
radius. It does not change how much mass forms in each 1 Gyr window. The
0–1 Gyr low-alpha window still uses the analytic relation with gradient
−0.074 dex/kpc and intrinsic scatter 0.05 dex. The table use and reproduction
commands are in the [test guide](README.md#adopted-mdf-and-birth-gradient-calibration).

## From fitted density to MDF

Imig et al. (2025, ApJ 990, 203, doi:10.3847/1538-4357/adf723) fit the
present stellar density in age, [M/H] and alpha cells. Their public release
(doi:10.5281/zenodo.16423243; Git revision `06ae695`) includes the fitted
shape, with unit normalization at the solar midplane. Multiplying that
shape by `N_obs / V_eff` and the isochrone initial-mass conversion gives a
relative formed-mass density. For the radial integral, the volume element
is `2π R dR dz`: after integrating in height, integrate the resulting
surface density against `2π R dR`. The factor `2π` cancels from a normalized
MDF, but `R` does not.

The release notebook `results/make_results_file.ipynb` stores
`NU_0 = log10(exp(log10(1 / V_eff)))` and uses the logarithmic normalizer in
the exported mass calculation. Recover the linear `1 / V_eff` as
`10**(ln(10) * NU_0)`. From the notebook's `SMD_0` calculation, recover
`N_obs` times the isochrone mass factor by dividing by the one-sided solar
column of `PARAMS_MAX` on the original grid (including its kpc-to-pc area
conversion). As an audit, these terms reproduce the published mass column
with the *original* radius-only integral to a median error of 0.032% and a
maximum error of 1.2% across 186 populated cells. Final weights use the
linear amplitude, `PARAMS_MED`, and cylindrical integration to 30 kpc and
`|z| = 10 kpc`. The five metal-rich low-alpha cells retain the existing
inner cap at 2.5 kpc. The diagnostic also compares a 20 kpc outer cutoff
and removing the cap. These are weights inferred from the present fitted
populations and converted to initial mass, rather than an inference of the
birth-radius distribution from those present radii.

The low-alpha 3–5 Gyr window keeps its 4.394 billion solar masses of adopted
formation. Its mean birth [M/H] changes from +0.276 to +0.114 dex, and its
fraction above `Z_birth = 0.03` from 63.0% to 20.2% (23.6% without the inner
cap). Across the entire low-alpha history the latter fraction falls from
about 37% to 16.6%. The synthesis still caps the metallicity passed to stellar
evolution at 0.03. The oldest high-alpha window has mean birth [M/H] −0.402
instead of −0.500 dex.

## Birth gradient and present-day comparison

We use the combined-disk birth ISM [Fe/H] gradient in Fig. 5 of Ratcliffe et
al. (2025, A&A 698, A267, doi:10.1051/0004-6361/202452658) to guide a grid
search in effective birth [M/H] slopes. The starting point is half that
slope for high alpha, two thirds for low alpha at 5–9 Gyr, and the original
value for other low-alpha windows. The fit penalizes departures from this
starting point and disallows a scale below 0.15, which sets the old-age
floor. The oldest slopes are therefore weak negative model choices. We
solve for the copula correlation separately for each final qDF radial CDF;
none of the new fits reach the correlation cap.

Calibrate in present-day annuli 3–5, 5–7 and 9–11 kpc and check 7–9 and
11–13 kpc without fitting them. The orbit replay uses an evolving
axisymmetric background, bar and spiral arms, and the same historical-qDF
orbits for all chemistry variants. Each qDF uses the axisymmetric background
frozen at the midpoint of its birth window; orbit integration then starts at
each tracer’s own age in the evolving field with the bar and spiral arms.
This isolates the chemistry change. The replay uses warmer birth velocities
than the runtime defaults. The table below uses the native fitted age and
abundance support, `|z| < 5 kpc`, and no
additional age scatter. TV is half the sum of absolute MDF probability
differences. The report also saves a sensitivity with 0.1 dex age scatter.

| Chemistry and fitted age | Imig mean [M/H] at 7–9 kpc | Previous → revised model | MDF TV, previous → revised |
| --- | ---: | ---: | ---: |
| Low alpha, 1–2.51 Gyr | −0.032 | +0.173 → +0.060 | 0.609 → 0.284 |
| Low alpha, 2.51–5.01 Gyr | −0.024 | +0.310 → +0.071 | 0.823 → 0.263 |
| Low alpha, 5.01–7.94 Gyr | −0.004 | −0.014 → −0.030 | 0.119 → 0.058 |
| High alpha, 7.94–12.59 Gyr | −0.321 | −0.694 → −0.363 | 0.622 → 0.064 |

These checks use an unused radius in the *same* fitted survey. They do not
independently validate the mass scale, birth gradient, or dynamics.

## Further low-alpha MDF sensitivity

Using the same orbits and age/abundance support as Figure 9(f), we refit
against the final normalized annular MDFs for three age ranges (1–2.51,
2.51–5.01 and 5.01–7.94 Gyr). The mean training loss gives equal weight to
each age range and each of the three training annuli. The same two annuli
remain held out. The birth windows from 1 to 9 Gyr can vary; 0–1 Gyr and
windows starting at 9 Gyr or later retain their original chemistry.

| Chemistry sensitivity | Training mean TV | Held-out mean TV | Solar 2.51–5.01 Gyr TV | Solar 2.51–5.01 Gyr mean [M/H] |
| --- | ---: | ---: | ---: | ---: |
| Adopted sequence-specific calibration | 0.165 | 0.278 | 0.263 | +0.071 dex |
| Joint fit of negative or zero slopes | 0.160 | 0.275 | 0.264 | +0.071 dex |
| Mixture of two Gaussian copulas with fixed marginals | 0.160 | 0.274 | 0.264 | +0.071 dex |
| Shared metallicity tilt at 1–9 Gyr, slopes held fixed | 0.144 | 0.238 | 0.208 | +0.024 dex |
| Shared metallicity tilt at 1–5 Gyr, slopes held fixed | 0.133 | 0.229 | 0.202 | +0.012 dex |

The slope fit searches `-0.995 <= rho <= 0` per window, using a grid of
201 correlations to interpolate the predicted bin masses. The mixture has
one weight shared across age windows and two correlations per window; its
optimization reached the iteration limit and is only a sensitivity. A fit
of the single copula to the solar 2.51–5.01 Gyr MDF alone reached TV 0.231
but worsened the mean training TV from 0.165 to 0.271. This last fit is an
in-sample diagnostic and was not used for model selection.

The tilt changes the birth-bin probabilities by multiplying by
`exp(beta * m_mid)` within each affected window and renormalizing. The
training fit gives `beta = -0.590 dex^-1` when shared across 1–9 Gyr.
We recompute each correlation to retain its adopted birth gradient.
This leaves the orbit weights and total formed mass unchanged. It shifts
the 3–5 Gyr global birth mean by −0.040 dex; the Imig fitted mean for the
present-day solar 2.51–5.01 Gyr cohort is −0.024 dex. The solar 5.01–7.94
Gyr TV worsens from 0.058 to 0.100, however. Restricting the tilt to the
1–3 and 3–5 Gyr birth windows gives `beta = -0.740 dex^-1`. It retains
TV 0.058 for the older solar cohort without age scatter. With 0.1 dex age
scatter, the solar 2.51–5.01 Gyr TV is 0.218 for the adopted model and 0.177
with this younger tilt. For births at 3–5 Gyr, the fraction with
`Z_birth > 0.03` falls from 20.2% to 16.4% with the younger tilt.

As a check against differences in transport, applying the same younger tilt
without refitting to the paired `snapshot` and `moderate` replays improves
solar 2.51–5.01 Gyr TV from 0.270 and 0.275 to 0.205 in both. These replays
resample birth velocities for subsets of the same parent births (about 67–69
effective solar tracers), so they do not provide an independent validation.
No default has been changed. Changing the global MDF requires checks on a
fresh fiducial replay and on the global abundance budget, since the Imig fits
supply both the reconstructed input MDF and the annular targets.

The [fixed-MDF transport comparison](Imig_MDF_Transport_Results.md)
tests what changes when only orbital transport or the birth radial profile
is varied.

## Retained settings and remaining differences

- **Radial distribution and potential.** For high alpha at 7.94–12.59 Gyr,
  the 7–9 kpc annulus contains 8.2% of the modeled mass within 3–13 kpc, vs.
  5.0% in the static replay and 16.0% in the matched Imig fits. Moving 4%
  of the 9–11 Gyr birth cohort from 2–6 kpc to 6–10 kpc increased that share
  to 10.2%, with little chemical change (TV 0.064 → 0.070). It did not solve
  the radial deficit, so we retain the existing birth-radius tables,
  perturbation parameters, and the 50% transfer within 12–13 Gyr.
- **Vertical velocities.** In the warmer replay the young and intermediate
  low-alpha windows respond differently: mean `|z|` at 7–9 kpc is 0.154,
  0.244 and 0.367 kpc, against 0.198, 0.244 and 0.327 kpc in the fitted
  populations. Raising all birth dispersions by one factor is therefore
  poorly motivated. A fit should constrain `sigma_z` with heights and
  vertical velocities jointly, and `sigma_R` with in-plane velocities. A
  separate draw from the production qDF (900 births per one-Gyr cohort, all
  three potential options on) gives low-alpha mean `|z|` of 0.049, 0.091, and
  0.166 kpc in those three age bands. It retains the improvement in solar
  chemistry (mean [M/H] +0.067, +0.087, +0.029), but the vertical deficit
  is larger with the current default birth dispersions.
- **SFH and alpha budgets.** The cylindrical reconstruction divided by its
  own local column gives a present-mass effective area. For illustration,
  normalizing the fitted cohorts to 33.4 solar masses/pc² locally gives
  about 31.5 billion solar masses in living stars plus remnants, with low/high
  shares 65%/35%. The local normalization is an illustrative choice; the
  ratio of the reconstructed columns is separate from the published mass
  columns. This is a sensitivity of the fitted cohorts (without the young
  extension), not a new measured range or an absolute SFH fit. The current
  POPKIN initial masses, 18.0 billion low-alpha and 32.8 billion high-alpha
  including the central tracer, remain provisional. In particular the mass
  split is not established by the successful MDF tests. Chiu et al. (2026,
  arXiv:2612.00209) infer low-alpha dominance in living stellar mass; a
  comparison must match the chemistry cuts and distinguish living mass from
  remnant mass and initial mass before replacing the SFR table.
