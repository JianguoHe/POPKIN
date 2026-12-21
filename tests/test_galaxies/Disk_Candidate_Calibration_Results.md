# Candidate Milky Way disk calibration

This is a test of separable changes to birth chemistry and the high-alpha
birth-radius profile. The one-Gyr SFH, the unrestricted 50% transfer from the
12–13 Gyr high-alpha cohort, and the tracer model were held fixed. The
production controls and manuscript were not changed. The orbits are stellar
tracers without kicks; this is not an isolated-BH population calculation.

For the follow-up that separates the radial integration measure from the
inner cap and tests both on these saved orbits, see
[Imig MDF sensitivity](Imig_MDF_Sensitivity_Results.md).

## Design and scope

- **Low alpha:** recompute the Imig formed-mass MDF for each qDF epoch, multiplying
  each fitted cell by its relative cylindrical area factor
  `integral(R * column * dR) / integral(column * dR)`. Retain the inner-disk cap
  and normalize inside each epoch; preserve its existing annual formed mass.
  The 0–1 Gyr model is unchanged. Compare fixed `rho` and refitting `rho` to the
  original gradient prior. The change is to the *shape* of the MDF; this does
  not assign a new absolute integrated mass to either alpha sequence.
- **High alpha:** retain the original MDF, halve the age-dependent Ratcliffe
  gradient targets and solve for `rho` from the parent birth-radius and
  metallicity marginals, before splitting the tracer. The half factor is a
  trial, not an independently measured high-alpha birth slope. To test a radial
  change separately, move 4% of the 9–11 Gyr parent mass from 2–6 kpc to
  6–10 kpc: two percentage points each to the 6–8 and 8–10 kpc target bins.
  Refit the guiding-radius weights for that target. Neither 11–12 nor 12–13 Gyr
  changes its birth-radius profile or allocation.
- **Orbits and comparison:** use 1 Gyr age strata and strata in physical birth
  radius, with fixed total formed-mass weights. Sample chemistry conditional
  on birth radius. Sample the other phase-space coordinates with Agama's
  weighted qDF, frozen at the midpoint of each qDF epoch in a mild evolving
  background. Integrate to today with galpy `dop853_c` in that background with
  bar and spirals, and compare with a static, axisymmetric `MWPotential2014`
  run using the same nominal birth phase space. Verify CDF fits, test integrated
  Imig support across 3–13 kpc with `|z| < 5 kpc`, and repeat the comparison
  with and without additional 0.15 dex scatter in age. The scatter is a
  sensitivity, since the fit already uses estimated ages. Within each stratum,
  bootstrap the model tracers without varying the mass or the observed fit;
  those intervals quantify Monte Carlo uncertainty only.

The Imig et al. (2025, ApJ 990, 203, doi:10.3847/1538-4357/adf723) comparison
uses their fitted present-day profiles in *formed-mass units* and exactly
matches the fitted abundance support for each native age bin. The public FITS
and notebook are doi:10.5281/zenodo.16423243. The alternative low-alpha MDF and
this reference both derive from Imig's fits; their agreement is an internal
consistency check. Ratcliffe et al. (2025, A&A 698, A267,
doi:10.1051/0004-6361/202452658, Fig. 5) infer the combined disk's birth ISM
[Fe/H] gradient; this is distinct from a present stellar [M/H] distribution
or separately measured birth gradients for each alpha sequence. The older
part of their DistMass curve is extrapolated from 8.6–9.6 Gyr.

The exploratory independent context is Sun et al. (2026, ApJ 1012, 123,
doi:10.3847/1538-4357/aeb87b), who find a dominant high-alpha age–[Fe/H]
component near (10.6 Gyr, −0.38 dex) and an older one near (12.4 Gyr, −0.79 dex)
in local Gaia subgiants. Their model is for a kinematically and chemically
selected subgiant population and is not a direct estimate of the same full
annular mass MDF or the birth slope. The output includes an approximate
spatial/Lz comparison only, without equating [M/H] to [Fe/H], peaks to means,
or the two survey selections.

## Low alpha: the MDF weight is the main correction

Comparison in the present 7–9 kpc annulus, with fitted abundance support and
no extra age scatter. Total variation (TV) is half the sum of absolute
probability differences across the metallicity bins (zero is an exact MDF
match). The aperture TV compares the combined 3–13 kpc MDFs rather than
averaging annular distances.

| Fitted age (Gyr) | Low-alpha change | Mean [M/H], baseline → trial | Imig mean | Solar MDF TV | Aperture MDF TV |
| --- | --- | ---: | ---: | ---: | ---: |
| 1–2.51 | Reweight, fixed correlation | +0.202 → −0.194 | −0.217 | 0.700 → 0.173 | 0.510 → 0.126 |
| 2.51–5.01 | Reweight, refit correlation | +0.311 → −0.197 | −0.210 | 0.867 → 0.198 | 0.575 → 0.154 |
| 5.01–7.94 | Reweight, refit against full prior | −0.015 → −0.328 | −0.124 | 0.333 → 0.359 | 0.276 → 0.211 |
| 5.01–7.94 | Reweight, test two-thirds of the prior at 5–9 Gyr | −0.015 → −0.172 | −0.124 | 0.333 → 0.133 | 0.276 → 0.111 |

This last sensitivity uses the same new orbits and the same low-alpha MDF;
only the parent copula changes. At 5–7 and 7–9 Gyr its targets are −0.072 and
−0.088 dex/kpc and its fitted correlations are −0.681 and −0.746. The older
low-alpha solar TV also improves with 0.15 dex of additional age scatter
(0.330 → 0.123); all five annuli improve at zero additional scatter. For
2.51–5.01 Gyr, removing Imig's richest fit bin still gives a large improvement
in solar TV (0.878 → 0.195 with the original prior refit). For 1–2.51 Gyr, the
fixed-correlation and refitted versions trade off local MDF shape against the
full aperture; matching only the solar mean does not choose between them.

At 2.51–5.01 Gyr the shared-birth static and full-force *baseline* means are
+0.314 and +0.311 dex. The chemistry change is much larger than the difference
between those force models. The measured present vertical structure is not
automatically restored: for 2.51–5.01 Gyr the corrected model gives mean
`|z| = 0.244 kpc` in the 7–9 kpc band vs 0.346 kpc in the fit. It remains too
thin in this comparison. The test does not by itself constrain which birth
velocity dispersions or aspects of the potential should be changed.

The low-alpha 3–5 Gyr *birth* window retains its initial mass of
`4.394e9 Msun`. The baseline and area-weighted theoretical means are +0.276
and −0.036 dex; in the new weighted draw, the share born above `Z = 0.03`
changes from approximately 63% to 29%. This motivates rechecking the impact
on `Z_birth` and on the fraction of systems using the capped evolution
metallicity before running a black-hole comparison.

## High alpha: chemistry improves more broadly than the radial deficit

In the 7.94–12.59 Gyr band, lowering the birth-gradient prior improves MDF TV
in all five present annuli. The solar mean moves from −0.699 to −0.636 dex,
compared with Imig's −0.455 dex. Solar TV improves from 0.487 to 0.415 as a
point estimate, but its paired model-only 95% interval for the change spans
zero (−0.208 to +0.039). The aperture MDF improvement, 0.379 to 0.222, is
stronger: its paired interval is −0.200 to −0.128. It persists with 0.15 dex
extra age scatter and on a common fitted metallicity range (aperture TV
0.368 to 0.184). For 3.16–7.94 Gyr, the solar MDF improves, while the aperture
TV changes only from 0.101 to 0.110. This favors trying separate sequence
priors, without fixing the factor of one-half from the solar mean.

| High-alpha variant, 7.94–12.59 Gyr | Mass share now at 7–9 kpc | Matched radial TV (3–13 kpc) | Matched solar MDF TV | Matched aperture MDF TV |
| --- | ---: | ---: | ---: | ---: |
| Static force, baseline chemistry | 5.0% | 0.223 | 0.875 | 0.415 |
| Full force, baseline chemistry | 8.2% | 0.073 | 0.487 | 0.379 |
| Full force, weaker gradient | 8.2% | 0.073 | 0.415 | 0.222 |
| Full force, radial tail only | 10.2% | 0.043 | 0.480 | 0.390 |
| Full force, weaker gradient and radial tail | 10.2% | 0.043 | 0.380 | 0.252 |
| Imig reference | 14.0% | — | — | — |

The radial share is normalized to 3–13 kpc. The model share in this age range
is the same to the shown precision with or without the [M/H] fit-support cut.
In the 10–12.59 Gyr bin it rises from 5.8% to 8.2%, versus 10.9% in the fit,
with roughly 28 and 52 effective solar tracers, respectively. In the combined
old band the uncut model-only 95% intervals are 7.0–10.0% and 8.8–12.1%.
Both interleaved half-catalogues improve. With 0.15 dex extra age scatter the
combined values instead go from 9.1% to 10.7%, still short of 14.0%. The tail
helps the radial profile, but adds little to the chemical correction and
slightly worsens the aperture MDF relative to the chemistry-only trial. A
single old radial redistribution cannot identify the true birth profile or
separate the effects of unmodeled migration from the birth distribution.

The thinner near-solar model is mainly a low-alpha finding in this run. In
old high alpha the combined-age mean `|z|` is 0.796 kpc against 0.834 kpc;
for 10–12.59 Gyr the baseline has 0.900 kpc against 0.855 kpc, with much lower
effective support. There is no evidence here for raising all dispersions
together. In the approximate Gaia-subgiant footprint with `Lz < 1500`, the
weaker-gradient-plus-tail trial gives mean [M/H] of −0.62 and −0.68 dex for
10–11.2 and 11.8–13 Gyr; the latter has only about eight effective tracers.
Those means are not a quantitative test of Sun et al.'s [Fe/H] component peaks.

## Tracer and adoption checks

The full-support 11–12 Gyr disk mass is `8.156e9 Msun`. In 12–13 Gyr,
`2.946e9 Msun` remains in the disk and `2.946e9 Msun` goes to the tracer,
independent of the chemical alternative. In the calibrated donor profile the
inner 0–2 kpc ring has 44.77% of the parent mass and 88.20% of the tracer's
radial mass; about 98.51% of the parent ring is assigned to the tracer. Taking
more mass first from the inner ring therefore has little headroom and changes
the tracer profile. The radial tail used here affects neither the one-Gyr rates nor the radial fractions of the donor epoch.

For `−0.75 ≤ [M/H] < −0.35`, the baseline retains 85.45% of its 12–13 Gyr disk
and 57.65% of its tracer; the weaker parent copula retains 78.16% and 64.95%.
Since each has half the unrestricted parent mass, both versions retain 71.55%
of the parent. The complementary metal-rich check and the exact ring-by-ring
mass budget pass as well. Do not assume that the full-range 50% tracer
fraction also applies after a narrow metallicity selection.

The results motivate keeping the area-reweighted low-alpha MDF and separate,
weaker high-alpha birth gradients as candidates. Refine low-alpha gradients
only where the full annular MDFs call for it, and use an independent survey
with matched selection before choosing factors or dropping the existing MDF.
Retain the 9–11 Gyr tail as a sensitivity until tests can improve the radial
profile without sacrificing aperture chemistry. Keep the current tracer
allocation and do not tune the vertical dispersions or the bar based on this
comparison. The high-alpha cohort is still underrepresented locally, so it is
too early to use these changes as the default for a full isolated-BH run.

The nominal results use 9,855 low-alpha and 9,906 high-alpha new tracers. The
radial-tail branch integrates 2,142 replacement traces for 9–11 Gyr. The
largest fitted cumulative annulus discrepancy is below 0.019. Forty existing
Milky Way, Agama and orbit unit tests pass. The PDF under `figures/diagnostics/`
shows the MDFs and present radial distributions; check `comparison.json` for
annular details and the fixed-age, age-scatter, and two independent halves
of the simulated catalogue at the same qDF calibration.
