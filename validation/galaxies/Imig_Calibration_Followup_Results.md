# Follow-up: MDF input, tracer allocation and the force comparison

## Interpret the two papers at their stated scope

- Ratcliffe et al. (2025), A&A 698 A267, sections 2.3 and 4.2 and Fig. 5
  (doi:10.1051/0004-6361/202452658), infer the time-dependent radial **birth ISM**
  [Fe/H] gradient from a combined APOGEE disk sample. They use the metallicity
  spread at a given age and a star-forming width correction from simulations.
  The oldest part of their DistMass result extends the fit to 8.6–9.6 Gyr.
  That curve does not measure either sequence's separate gradient.
- Imig et al. (2025), ApJ 990 203, sections 2 and 5, Figs. 9 and 12
  (doi:10.3847/1538-4357/adf723; FITS archive doi:10.5281/zenodo.16423243), fit
  the **present-day locations** of populations indexed by age, [M/H] and alpha
  sequence. Their data section says the two ASPCAP quantities [M/H] and [Fe/H]
  differ typically by less than 0.01 dex in their comparison. This is not a
  plausible explanation for differences of several tenths of a dex here.
  Both studies use APOGEE; the fits are useful complementary constraints, not
  independent measurements of a single birth gradient.
- At 7.94–12.59 Gyr, the native Imig high-alpha global MDF has mean −0.494 dex;
  its 7–9 kpc fitted mean is −0.455 dex. The reweighted global estimate in the
  geometry check is −0.483 dex. There is no substantial global high-alpha MDF
  offset from that particular weighting choice. The smaller mean in POPKIN's
  present solar annulus is mainly a failure to reproduce the local age–radius–
  chemistry mixture. Weakening the high-alpha coupling at fixed trajectories
  improves it. That is evidence against treating the combined Ratcliffe curve
  as a strict prescription for both sequences, not a refutation of the curve.
  Two effective slopes may differ even for a single underlying ISM gradient
  when populations sample different parts of the disk. Do not infer that the
  two slopes must differ in every individual age window.

## Paired forces at fixed initial phase space

These samples use the same historical snapshot birth coordinates, metallicities,
ages and mass weights. The full model has the mild evolving disk and halo
(early amplitudes 0.45 and 0.65) with the optional rotating bar and spirals.
The static control integrates those very same initial coordinates in
`MWPotential2014`, with neither perturbation. That is a force comparison;
it is not a separately equilibrated static birth model. The other high-alpha
controls all use the same evolving background. The static endpoints for 9,235
low-alpha and 8,208 high-alpha tracers were integrated with `dop853_c`.

The following values compare all model abundances, using no extra age scatter
and `|z| < 5 kpc`. For a matched-Imig-support, same-age MDF comparison see
`fixed_orbit_mdf_trial` and the preceding global analysis. In particular,
+0.30 dex here corresponds to +0.31 dex in that abundance-bin comparison.

| Sequence and age | Birth solar mean [M/H] | Static endpoint | Full endpoint | Imig fitted present |
|---|---:|---:|---:|---:|
| Low alpha, 1–2.51 Gyr | +0.19 | +0.19 | +0.19 | −0.22 |
| Low alpha, 2.51–5.01 Gyr | +0.31 | +0.30 | +0.30 | −0.21 |
| High alpha, 7.94–12.59 Gyr | −0.87 | −0.88 | −0.77 | −0.45 |

For the combined old high-alpha band, the 7–9 kpc share of the mass in
3–13 kpc is 5.7% (static), 4.8% (growth only), 4.4% (growth + spirals), 12.8%
(growth + bar) and 7.4% (full), versus 14.0% in the Imig fit. The bar-only
point helps in this comparison, but it has 21.6 effective solar tracers
versus 56.5 in the full case; the largest orbit carries 11% of the bar-only
solar mass. In the 10–12.59 Gyr subrange it has just 9.6 effective tracers.
This is not enough to conclude that spirals suppress migration or that the bar
alone accounts for the missing population. The annular mass depends on orbit
phases as well as the distribution of guiding radii.

## The low-alpha issue begins with the birth MDF

The Imig FITS `SMD_0` describes a fitted stellar cohort in current coordinates
in initial-mass units. `LOG_STELLAR_MASS` gives their published global formed
mass for that cohort. The `# TOTAL mass` cell of the release notebook
`results/make_results_file.ipynb` integrates the vertical column over `dR`;
`combined_exp_profile_nonsmoothed_linear` in `mw_density/density_profiles.py`
provides a broken exponential midplane shape times a vertical exponential
and does not multiply by `R`. Reconstructing that calculation from the
published table gives median mass error 0.032%, maximum 1.20%, across all 186
fitted cells. The residual includes using the analytic vertical integral
instead of the notebook's finite vertical grid. An annular volume integral
instead uses `2*pi*R*dR`. The constant `2*pi` cancels in an MDF, but the
relative `R` factor does not. In this exercise the alternative cell weight is
the published mass times `integral(R*column*dR)/integral(column*dR)`.
This is a sensitivity test of **relative** weights, not a new absolute mass
estimate or a claim that multiplying the published totals by a constant
would fix their normalization. The impact on the absolute SFH, inner
extrapolation, tracer donor mass and disk mass ratio requires separate review.

For the low-alpha 3–5 Gyr *birth* window, the raw FITS mass weights give a
mean of +0.330 dex; the existing inner-disk cap lowers it to +0.276 dex,
which matches the production table. Combining the cap with the relative
annular weighting gives −0.036 dex; the [M/H] >= +0.4 fraction drops from
43.6% to 18.0%. High alpha changes by no more than 0.02 dex in the three old
birth windows tested. This identifies a much more selective intervention than
altering either sequence's velocity dispersions or forcing them to share a slope.

We also retagged the same low-alpha orbits with conditional MDFs, enforcing
the trial annual MDF at fixed birth radial ranks and mass weights. For ages
2.51–5.01 Gyr at today's 7–9 kpc, using the published MDF and effective
`rho=-0.9` gives +0.285 dex. Using the annular MDF at the same `rho` gives
−0.203 dex, compared with −0.210 dex in the Imig fit. In the common fitted
age/abundance support the local MDF total-variation distance drops from
0.87 for the original run (0.77 for the retagged published MDF) to 0.20.
The 3–13 kpc MDF distance drops from 0.57 to 0.14. The change is not just an
adjusted local mean. Still, this uses the same Imig density release on both
sides and holds the orbit/SFH weights fixed. It is a controlled diagnostic,
not external validation of a new formation history or of `rho=-0.9`.

## The tracer is already assigned from the inside preferentially

At fixed tracer mass and fixed tracer radial profile, the assignment from
ring `j` is forced by annular conservation: `take[j] = eta_b*b[j]/f[j]`.
Here `f` is the parent high-alpha annular fraction and `b` the desired tracer
fraction. The present rule does not take the same percentage of each ring,
and once a row is assigned, the birth radius is redrawn from the tracer
profile inside the same ring. Values below use the existing pre-fit profile.

| Birth annulus (kpc) | Fraction of parent in annulus | Fraction of that annulus assigned to tracer |
|---|---:|---:|
| 0–2 | 44.77% | 98.51% |
| 2–4 | 41.67% | 14.03% |
| 4–5 | 8.26% | 0.61% |
| 5 and above | 5.30% | 0% |

At eta_b=0.5 only 0.665 percentage points of the parent can additionally
be taken from the 0–2 kpc ring. Draining rings inside to outside would mostly
return stars to the 2–4 kpc disk, and can return only 0.10 percentage points
of remaining disk mass at birth radii beyond 4 kpc. It does not create any
births beyond 5 kpc. Given the same-ring sampling rule it would also change
the implied tracer profile. One could decouple the donor radius from the
tracer birth radius, but then the combined birth radial distribution is no
longer being conserved ring by ring; that is a different model.

## Recommended implementation order

1. Validate the low-alpha MDF construction first. Reconstruct the cylindrical
   profile weighting directly from the release, propagate the fit and inner
   cap uncertainties, and compare against an independent observed MDF if
   available. Test the relative chemistry change with each age window's SFH
   frozen before deciding whether the overall formed mass history must change.
2. Fit separate effective birth radius–chemistry relations. Keep the
   Ratcliffe trend as a soft prior for the combined ages or as a weak
   reference for each sequence. Compare both sequences in the same present
   age–radius–abundance cells. The preliminary low-alpha result favors
   keeping a substantial anticorrelation while fixing its MDF; the high-alpha
   experiments favor weakening the birth coupling. Neither trial directly
   specifies the new parent `rho` values.
3. If the old high-alpha radial deficit survives new independent orbit samples,
   adjust the **parent** 9–11 or 11–13 Gyr ring fractions, retaining Ratcliffe
   et al. (2026), Fig. 7 as the prior. Start with 9–11 Gyr, which has no tracer
   allocation, and test 11–13 separately without reducing the 0–2 kpc donor
   below its capacity margin. For 12–13 Gyr use `f[j]-eta_b*b[j]` as the disk
   remainder at full abundance, and verify disk + tracer mass under narrow
   Z cuts. Refit the action weights if the target radius profile or qDF
   changes; an MDF-only change does not require a new action-weight fit.
   Draw new samples from the joint birth distribution before a fresh replay.
4. Keep the current production defaults and manuscript until the candidate
   survives those checks. Only then calibrate dispersions and optionally
   compare potential histories on paired births with stronger local support.
