# The solar-ring deficit by angular momentum and height

Cross-matching the Imig APOGEE DR17 sample with Gaia EDR3 proper motions
shows that **both** small guiding radii and guiding radii close to the Sun
contribute to the present-day 7–9 kpc mass deficit. The conditional
kinematics in the solar ring are much closer to the observed sample than
its total density. About two-thirds of the deficit is below `|z| = 0.5 kpc`.
Neither a global increase in radial migration nor a change to the vertical
dispersion alone follows from these measurements.

## Matching the samples

- Use Imig et al. (2025, ApJ 990, 203; DOI 10.3847/1538-4357/adf723, public
  archive 10.5281/zenodo.16423243) for `apogee_sample.fits` and
  `mw_density_params.fits`. Retain their high-alpha classification, native
  age bins, distances, and ASPCAP [M/H]. Require `[M/H] > −0.7` so the ages
  are not the metal-poor ages reassigned by the authors. This makes the
  density fit numbers slightly different from the preceding all-metallicity
  comparison. Select fitted age and abundance cells only.
- Pull DR17 APOGEE velocities and Gaia EDR3 proper motions from the public
  `apogeeStar` table (Abdurro'uf et al. 2022, ApJS 259, 35; DOI
  10.3847/1538-4365/ac4414). Select two fixed public ID hash buckets, 0 and 3
  of 8, with the same broad giant selection in the `aspcapStar` table. Query
  all right ascensions in both buckets (59,120 rows total); nothing from the
  local Imig catalogue is sent to the server. Match locally by ID and within
  1 arcsec on the sky, selecting the closest position (highest SNR if tied).
  Require SNR ≥ 30, radial velocity error ≤ 5 km/s, combined proper-motion
  velocity uncertainty < 10 km/s using the Imig distance, and a unique valid
  Gaia source. These error cuts use reported statistical errors with no
  distance-error term. Across all three native age bins (6.31–12.59 Gyr) in
  3–13 kpc, |z| < 5 kpc, 10,443 of 10,569 matches pass. In the target age
  and solar-radius window there are 2,525 (1,356 and 1,169 from the two
  public hash buckets).
- Check the converted positions against Imig's columns. Use
  `R_sun = 8.122 kpc`, `z_sun = 20.8 pc`, and solar velocity
  `(12.9, 245.6, 7.78) km/s` in the Astropy Galactocentric frame.
  Convert to positive prograde `v_phi`, outward positive `v_R`, and
  `Lz = R v_phi`. Define a common reference guiding radius with
  `Lz = Rg v_circ(Rg)` in `MWPotential2014`. The thresholds at 7 and 9 kpc
  are 1559 and 1955 kpc km/s. `Rg` here summarizes present angular momentum;
  it is not a conserved action of a star in the nonaxisymmetric potential
  and does not give the star's birth radius.
- Use the two preceding reference samples and extend them to cover all
  high-alpha true birth ages (3–13 Gyr) for the age-error test. Integrate
  all missing selected tracks with the same evolving background, bar,
  spirals and `dop853_c` settings. Test true ages directly and apparent
  ages with 0.10/0.15 dex Gaussian noise in log age; the scatter is an
  illustrative forward model, not a reconstruction of the catalog's
  individual age errors or an additional fit to the SFR. The model SFR
  already uses estimated ages.
- Compare velocities after standardizing the model's split in radius,
  absolute height, and [M/H] to that of the measured giants within each
  age and radial annulus. Split each annulus at its midpoint, height at
  0.65 kpc and metallicity at −0.4 dex. There must be ≥ 8 observed stars and
  ≥ 3 effective model tracers per cell. All 8 cells in the solar ring pass
  for the target group. The intervals resample observations and model
  strata; they do not capture distance and age systematics, the survey
  field/isochrone selection, or the uncertainty of the potential. Matching
  coarse bins does not fully remove within-cell trends or azimuthal bias.

## Conditional kinematics at 7–9 kpc

These fractions and velocities are conditional on being in the solar
annulus and in the 7.94–10 Gyr apparent age group. POPKIN columns are
standardized to the observed geometry and abundance mixture.

| Observable | APOGEE–Gaia | POPKIN, no extra age error | POPKIN, 0.15 dex age error |
| --- | ---: | ---: | ---: |
| Rg < 7 kpc | 58.7% | 60.5% | 66.6% |
| 7 ≤ Rg < 9 kpc | 34.5% | 34.2% | 30.6% |
| Mean v_phi (km/s) | 184.0 | 192.5 | 186.3 |
| sigma_R (km/s) | 58.0 | 63.6 | 56.4 |
| sigma_z (km/s) | 37.0 | 34.6 | 33.8 |

With 0.15 dex of age scatter, the paired density-cell comparison yields
an 8 point nominal excess of `Rg < 7 kpc` (95% sampling interval −0.7 to
+14.1 points), and a nominal 4 point deficit at `7 ≤ Rg < 9 kpc` (−9.8 to
+4.0 points). The two public hash buckets give 58.8% and 58.6% at
`Rg < 7 kpc`; the 0.10 dex age-scatter comparison gives 66.5% in the model.
A ±10% distance-scale test gives 56.1–60.4% in the observations. Reducing
just the solar azimuthal velocity to 232.24 km/s as a frame sensitivity
would raise it to 69.6%; this is not a second estimate of the solar speed.
The lower-azimuth-only comparison remains underpowered in the model
(effective sample size ≈20). The modest solar-annulus kinematic residual
cannot uniquely identify a missing class of orbits. In the adjacent rings
and the same age band, the matched model rotates about 13 km/s faster
at 5–7 kpc, and about 10 km/s slower at 9–11 kpc (0.15 dex scatter). Hence a
single coherent positive velocity or angular-momentum offset is unlikely
to improve all three rings.

## Where the mass is missing

For this table, weight the observed kinematics to the R, |z|, [M/H] cell
mixture of the Imig fitted density. Multiply the conditional fractions by
the fitted solar-annulus share. The POPKIN column uses formed-mass orbit
weights with no geometry reweighting, with 0.15 dex of age scatter. The
values are percent of the age group's mass within **3–13 kpc, |z| < 5 kpc**;
using raw APOGEE counts to infer these shares would be inappropriate. The
joint Imig + Gaia column is an approximate decomposition. It assumes the
observed giants trace kinematics within each of the eight comparison cells.

| Stars at 7–9 kpc today | Imig + Gaia | POPKIN |
| --- | ---: | ---: |
| All guiding radii | 19.43% | 10.45% |
| Rg < 7 kpc | 11.24% | 7.07% |
| 7 ≤ Rg < 9 kpc | 6.83% | 3.06% |
| Rg ≥ 9 kpc | 1.37% | 0.31% |
| `\|z\| < 0.5 kpc` (all guiding radii) | 10.61% | 4.63% |
| `0.5 ≤ \|z\| < 1 kpc` | 4.57% | 3.17% |
| `1 ≤ \|z\| < 2 kpc` | 3.14% | 2.47% |
| `2 ≤ \|z\| < 5 kpc` | 1.11% | 0.18% |

The height decomposition uses only the density fit and the model orbit
weights. At fixed age the model lacks mass both near and away from the
plane in this annulus, with the largest contribution near the plane (5.98
points of the overall 8.98 point deficit). The no-scatter result has the
same sign and also puts most of the missing mass below 0.5 kpc. The highest
bin is poorly sampled in the model. The result is a spatial density
mismatch with comparable in-plane kinematics in the solar ring, rather
than evidence that adding random velocities or moving the entire birth
cohort out would repair it. Keep the synthesis defaults. For quantitative
calibration, fit radial density and kinematics together (with height and
chemistry dependence), apply the survey field selection and individual
age/distance likelihoods, and use additional independent model draws
before choosing how to modify the birth profiles or the transport model.

## Reproduction

Use the same POPKIN and galpy C environment and the two baseline catalogues
from [the previous birth shift test](Disk_Old_Alpha_Birth_Shift_Results.md).
From the repository root:

```sh
export PYTHONPATH=src OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1
run=validation/galaxies/Disk_Imig_Gaia_Kinematics.py
root=/path/to/Imig_DR17_release
out=validation/galaxies/qdf_results/imig_gaia_kinematics
refs=validation/galaxies/qdf_results/old_alpha_birth_shift
python validation/galaxies/Fetch_SDSS_DR17_Kinematics.py "$out/public"
python "$run" prepare-model "$root/results/mw_density_params.fits" "$out/model" "$refs/ref1" "$refs/ref2"
python "$run" compare "$root/data/apogee_sample.fits" "$root/results/mw_density_params.fits" \
    "$out/public" "$out/report.json" "$out"/model/model_*.npz
python "$run" plot "$out/report.json" "$out/solar_ring_mass.png"
```

The derived report is aggregate only. Keep the public catalog downloads
and model replay files under the ignored `qdf_results/` directory.
