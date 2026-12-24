# Joint Milky Way calibration: what to change first

Keep the present production defaults while testing a calibrated candidate. The
results favor two separate high-alpha changes: a weaker negative birth
radius–abundance coupling and a limited outer tail for the oldest births. The
low-alpha chemistry needs its own check before the result can be accepted as a
joint calibration. There is no evidence here to justify strengthening the bar
or the spirals, changing the star-formation history, or changing the nominal
bulge transfer solely to improve the solar annulus.

## What was compared

The reference is the public Imig et al. `mw_density_params.fits` release
(arXiv:2507.17629). The reference density shape was reconstructed from the
median fit and normalized to the released `SMD_0`. The release notebook
`results/make_results_file.ipynb` derives this quantity with the initial-mass
conversion from its synthetic stellar population; it is distinct from
`AGED_LOG_STELLAR_MASS`. Accordingly, the model orbits represent **formed**
mass and the comparison is of shapes in present-day coordinates. Integrating
`R × surface density` between 3 and 13 kpc with `|z| < 5` kpc avoids conflating
local surface density, annular mass, and total Galaxy mass. Using the alternative
published radial and height profiles with the same normalization gives the same
main solar-annulus results to the precision reported below. It does not
account for survey or fitted-model systematics.

Native Imig age and [M/H] cells are combined into the displayed age ranges;
model comparisons of chemistry use the same fitted support. An age-only
model diagnostic checks what happens without this abundance restriction.
Estimates use no additional age blur as the main case because the input SFH
and MDF already use estimated ages. Adding 0.10 or 0.15 dex in log age probes
sensitivity, but does not solve the inverse age problem. The 12.59–15.85 Gyr
reference is not a fit target: the adopted model merges tabulated mass above
13 Gyr into its oldest window. Bootstrap intervals quantify Monte Carlo noise
of the model samples only; the confidence in a conclusion cannot be inferred
from those intervals alone.

The high-alpha baseline uses birth snapshots and an evolving axisymmetric
potential plus the default optional bar and spirals. The growth-only comparison
keeps the axisymmetric evolution and drops the bar and spirals. An alternative
birth realization instead draws from today's qDF with a circular-speed scaling;
partial tighter integration repeats the supplemental orbits. The low-alpha
kinematic comparison changes the birth radial dispersion by a factor of 1.5.
These are diagnostics; they do not redefine the production potential or birth DF.

## Results

Solar-annulus share means mass at 7–9 kpc **divided by mass at 3–13 kpc in the
same sequence and age band**. The table uses no model abundance cut. The numbers
in parentheses use 0.15 dex of additional age scatter.

| High-alpha age (Gyr) | Imig fitted share | Snapshot baseline | Older outer tail |
|---|---:|---:|---:|
| 3.16–7.94 | 14.3% | 14.8% (12.5%) | 14.8% (12.5%) |
| 7.94–10 | 18.1% | 12.5% (9.2%) | 12.0% (9.9%) |
| 10–12.59 | 10.9% | 3.1% (7.4%) | 6.3% (8.7%) |
| 7.94–12.59 combined | 14.0% | 7.4% (8.3%) | 8.5% (9.3%) |

The older outer-tail experiment reuses trajectories with 30% of disk formed
mass moved outward by up to 2.5 kpc in each eligible annual birth cohort, after
the tracer split. The table sets the true birth-age threshold to 9 Gyr. The
oldest main case has only 5.6 effective model tracers at 7–9 kpc, compared with
38.5 with the trial tail, so individual oldest-bin percentages are noisy.
The tail helps the oldest group but gives only a modest gain in the combined
window and does not improve the whole radial profile in every age treatment.
Neither the tested tail fraction nor its displacement is a recommended default.

The high-alpha chemistry deficit survives partial tighter integration. At 7–9
kpc and 7.94–12.59 Gyr, the reference mean is −0.45 dex and 48.9% of the
local age band lies in `−0.6 ≤ [M/H] < −0.3`. Without added age blur, the
baseline gives −0.76 dex and 13.8%; the effective disk-only `rho = −0.4`
trial gives −0.60 dex and 31.4%. The total-variation distance between the
local MDFs falls from 0.58 to 0.28 (0.50 to 0.27 with extra age scatter).
The partially tighter replay gives 0.52 to 0.27. Restricting all fitted ages
in that band to common abundance support and excluding the bins below
−0.7 dex leaves the same direction: with 0.15 dex of extra age scatter, the
local MDF distance drops from 0.24 to 0.14, although the radial deficit within
this restricted sample persists. Its baseline chemistry without extra scatter
has too little effective local support to interpret.

For young low alpha the discrepancy is in the opposite direction. At 7–9 kpc,
the baseline means at 1–2.51 and 2.51–5.01 Gyr are +0.18 and +0.31 dex;
the Imig fits give −0.22 and −0.21. Excluding the `[+0.4,+0.5)` abundance bin
from both samples leaves +0.30 versus −0.22 dex in the latter age band, so
the excess cannot be assigned to that bin alone. Its 3–13 kpc mean is +0.27
dex in the model and −0.16 dex in the fit. Reducing the coupling to −0.4
or increasing `s_R` does not close the gap. At 5.01–7.94 Gyr the same smaller
absolute `rho` moves the solar mean farther from Imig. Future checks should
split the low-alpha comparison by the original Imig age bins and test the
formation-mass rebinning, the radial selection, and the inner-disk correction
separately. Confirm the reference with independently selected age/abundance
data before replacing the production MDF. Keep the 0–1 Gyr recipe separate.

## Preferred implementation and acceptance checks

1. **High-alpha chemistry.** Treat Ratcliffe et al.'s combined-sequence birth
gradient (Fig. 5, doi:10.1051/0004-6361/202452658) as a prior. Start with a
single multiplicative attenuation of the high-alpha gradient targets and
convert each target to a parent `rho` with its own marginals. Fit low alpha
separately. Test candidates around the effective disk-only −0.6
and −0.4 probes. Do not copy those numbers to the parent table: the probes
joined annual, post-transfer disk radius and abundance ranks, holding both
empirical marginals and all trajectories fixed. Production joins the parent
marginals before assigning the tracer. Compare the whole MDF in multiple
present annuli against the baseline; an improved solar mean alone is not a fit.
Confirm the result on independent trajectories, with the same age and
abundance support, including the restricted-metallicity check above.

2. **Old high-alpha radial tail.** Keep Ratcliffe's birth ring fractions as
priors, particularly for birth ages below 9 Gyr. Test small redistributions
only in the 9–11 and 11–13 Gyr parent windows. For 11–13, preserve the
12–13 Gyr tracer's ring budget: a proposed parent fraction `f[j]` must exceed
or equal `eta_b × b[j]`, where `b[j]` is the tracer fraction, including the
partial ring at its cutoff. Redistribute mass available to the disk, with a
single common parent profile for 11–13 in the initial test; 11–12 remains a
disk-only birth window. Leading candidates can keep 0–2 kpc fixed and source
any extra outer mass from less constrained rings. Refit the Agama guiding-radius
weights and regenerate the joint sample. Compare all five present-day annuli
without a model abundance cut and with the matched fit support; accept a tail
only if both the old solar deficit and the overall profile improve without
materially degrading the younger populations. Increase independent old local
support before selecting the amplitude.

3. **Mass bookkeeping.** The pre-fit donor profile in the current model has
44.77% of parent mass at 0–2 kpc, while 88.20% of the tracer lies there. This
limits `eta_b` to 50.75%, close to the default 50%. Keep the nominal total
transfer fixed and verify capacity against the fully prepared sampler. Where
chemistry changes, recompute disk and tracer fractions under each Z cut. For
example in the pre-fit check, at `−0.6 ≤ [M/H] < −0.3` the fraction of selected
donor mass assigned to the tracer goes from 62.4% with parent `rho = −0.995`
to 53.9% for an illustrative parent `rho = −0.4`; the joint parent retention
remains 54.5% and the unrestricted transfer remains 50%. Verify ring mass,
full and restricted-Z parent conservation, and the one-Gyr birth-window
normalization before any synthesis. The illustrative parent response quantifies
a bookkeeping consequence; it is not the effective disk-only fit above.

4. **Kinematics and potential.** Only after the radial and MDF checks pass,
fit present-day radial and vertical velocity dispersions and vertical profiles
in matched age, abundance and radial cells. Use `s_R` to constrain in-plane
kinematics and `s_z` to constrain heights and vertical velocities, with both
observables checked together. E.g., even the coupled old high-alpha trial
gives `mean |z| ≈ 0.69 kpc` at 7–9 kpc versus 0.83 kpc in the full 7.94–12.59
Gyr Imig fit, so chemical improvement does not establish a kinematic fit.
Use fixed-birth force replays for the static, evolving axisymmetric, bar/spiral
alternatives and check velocity and angular-momentum change in both sequences
before changing strengths. In this experiment the growth-only comparison
worsens the old high-alpha local chemistry and radial deficit, but performs
better for parts of the younger radial profile. A single present-day ring
cannot identify the force history. Keep the production defaults and paper
unchanged until the joint candidate passes these checks.
