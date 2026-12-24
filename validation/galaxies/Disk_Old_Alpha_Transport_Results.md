# What is missing from the old high-alpha disk at 7–9 kpc?

Use the same age–metallicity support, |z| < 5 kpc cut and 3–13 kpc present-day
normalization as panel (b) of the Imig comparison. The production model uses
its evolving background, bar and spirals. The reference sample contains 1,508
high-alpha parent draws, of which 1,026 pass the age–abundance cut. The
independent reference has 3,016 draws and 2,045 passing that cut. Both samples
use the same birth distribution; ages, velocity draws and azimuths are
independent. All runs use the galpy C `dop853_c` integrator with no kicks.

The table gives the contribution to the **whole aperture mass** from each age
range at present-day 7–9 kpc. Brackets are 95% Monte Carlo intervals, based on
resampling within one-Gyr birth age and radial strata; neither the qDF fit nor
observational uncertainties are propagated by those intervals.

| Age (Gyr) | Imig | Reference | Independent reference |
| --- | ---: | ---: | ---: |
| 7.94–10 | 10.75% | 3.93% [2.60, 5.40] | 3.86% [2.87, 4.95] |
| 10–12.59 | 5.29% | 5.80% [3.24, 8.83] | 2.34% [1.61, 3.18] |
| 7.94–12.59 | 16.04% | 9.73% [6.84, 13.07] | 6.20% [4.98, 7.58] |

The 7.94–10 Gyr deficit persists if one normalizes within that age group:
8.89% and 9.05% in the runs, versus 19.11% from Imig. So the mix of ages within
the aperture cannot account for the discrepancy. The deficit appears in all
three broad metallicity ranges within this age group. The two largest terms
change order between draws: for −0.5 to −0.2 dex the contribution to the
aperture is 2.17% or 1.91%, versus 4.81%; above −0.2 dex it is 0.94% or 0.51%,
versus 3.42%. Individual metal-rich estimates have small effective sample
sizes. The 10–12.59 Gyr contribution is sensitive to the draw, even though
its compact birth distribution is identical in both runs. Do not infer a
specific adjustment for the oldest cohort from the smaller run alone.

## Angular momentum and brief visits to the solar ring

For model stars aged 7.94–10 Gyr ending at 7–9 kpc, 62% and 64% of the
weighted draws have present-day guiding radius below 7 kpc (defined by
`Lz = Rg vc(Rg)` in present-day `MWPotential2014`). This is a diagnostic in
the axisymmetric reference field, rather than an exact invariant in the
barred field. Simulated radial/vertical dispersions are (69, 40) and (59, 32)
km/s, respectively. Removing nonaxisymmetric forces from exactly the same
initial draws lowers the group's contribution to 2.99%, compared with 3.93%
in the full reference, and eliminates the change in Lz. In the oldest group
it drops from 5.80% to 0.72% in this controlled comparison. Torques and radial
excursions can both play a role for the same star; being at 8 kpc today does
not imply that the guiding centre moved to 8 kpc.

The Imig released fit and its input `apogee_sample.fits` do not include
velocities. They cannot validate the present-day Lz or velocity distributions.
As a separate scale check, high-alpha data around the 9.25 Gyr bin in
Mackereth et al. (2019, MNRAS 489, 176, Figure 5, arXiv:1901.04502) have
radial dispersions of about 47–68 km/s across the available [Fe/H] bins.
The aperture, chemistry scale and selection are different. Use an
APOGEE–Gaia cross-match with age and selection matched before fitting a
transport model to the joint distribution of [M/H], Lz, vR and z.

## Bar history and other dynamics

Chiba, Friske & Schönrich (2021, DOI `10.1093/mnras/staa3585`) show how a
slowing bar can trap stars and carry them along as corotation moves out.
Zhang et al. (2025, arXiv:2502.02642) use a test-particle calculation to
interpret the local age–metallicity distribution and investigate this
mechanism. Here the fiducial bar, qDFs, disk and halo growth, spiral histories,
and bar amplitude convention are retained for the reference. In the new
runs the bar is shorter when faster, with size following corotation at each
step. Adjacent steps preserve its angular phase. The current bar returns to
5 kpc, 39 km/s/kpc and the fiducial orientation. The illustrative fast
history shares the 80 km/s/kpc initial speed and constant derivative of
inverse speed with the main part of the Zhang model, but has a different
present-day speed, growth law, background field and bar shape.

| Run with the same births | Present 3–5 kpc, inclusive old sample | Present 7–9 kpc, inclusive old sample | 7.94–10 Gyr contribution at 7–9 kpc | 7–9 kpc radial dispersion, inclusive (km/s) |
| --- | ---: | ---: | ---: | ---: |
| Fiducial constant pattern speed | 55.27% | 9.73% | 3.93% | 56.6 |
| 52 → 39 km/s/kpc, 1 Gyr force steps | 43.94% | 8.54% | 4.33% | 67.1 |
| 52 → 39 km/s/kpc, 0.5 Gyr force steps | 35.66% | 10.51% | 5.29% | 70.5 |
| 80 → 39 km/s/kpc, 0.5 Gyr force steps | 27.56% | 11.28% | 5.56% | 105.8 |

For the fast case the gain at 7–9 kpc is +1.55 percentage points for the full
old sample (paired Monte Carlo interval −2.83 to +6.05). The model draws at
this radius gain more Lz: the share with ΔLz > 440 kpc km/s grows from 45% to
84%. The large velocity dispersion, central depletion and variation with
step size are reasons to keep this as a mechanism check. The step change
here concerns the force history, not the error tolerance of the C integrator.
Neither result shows that a smoothly evolving bar would resolve the profile;
a continuous phase and length law, time convergence, and other cohorts are
needed before considering it as an option or a default.

External satellite tides and mergers can heat the disk and redistribute
angular momentum. Sagittarius perturbations have clear phase-space signatures
(e.g. Laporte et al. 2019, DOI `10.1093/mnras/stz583`); a Gaia–Enceladus-like
event is relevant to the early disk (e.g. Helmi et al. 2018, DOI
`10.1038/s41586-018-0625-x`). Neither establishes how much mass in this
specific age–abundance sample reached the solar ring. Molecular-cloud
scattering or early gas turbulence can increase random motion and change
height and radial excursions (Mackereth et al. 2019; Aumer et al. 2016, DOI
`10.1093/mnras/stw1639`). Adding a generic random kick to this calculation
would conflate heating with transport and could double count dispersion
already represented in the calibrated birth qDF. It is more useful first to
constrain the distribution of Lz jointly with present-day velocity dispersions
and height. Those other mechanisms were not simulated in this follow-up.

## Reproduction

Start from the reference catalogues in
[the previous sensitivity analysis](Disk_Old_Alpha_Radial_Results.md), with
`$out` and `$imig` set as there. Run:

```sh
birth=validation/galaxies/Disk_Old_Alpha_Radial_Diagnostics.py
transport=validation/galaxies/Disk_Old_Alpha_Transport.py
mkdir -p "$out/replicate"
python "$birth" draw "$out/replicate/nominal.npz" --seed 320978 --factor 2
python "$birth" integrate "$out/replicate/nominal.npz" "$out/replicate/full.npz" --imig "$imig"
python "$transport" "$out" "$imig" --step 1
python "$transport" "$out" "$imig" --step .5
python "$transport" "$out" "$imig" --step .5 --history fast
python "$transport" "$out" "$imig" --analyze
```

The detailed output is `transport.json` in the diagnostic directory. The test
does not modify the package defaults or the paper figures.
