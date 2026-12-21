# Birth-radius calibration and the v1 decision

**Historical baseline.** The subsequent [joint radius–chemistry calibration](Disk_Imig_Joint_Response_Results.md) revises the low-alpha 3–5 Gyr window. The values below describe the prior tests.

Keep the adopted birth annuli from Ratcliffe et al. (2026), Figure 7, and the
Elia et al. profile for low alpha at 0–1 Gyr. Keep the proxy rows and all
physical defaults. The radial trials improve some observables but do not
support a replacement that also improves the withheld solar mass and is
stable to the treatment of age errors. This comparison is conditional on the
adopted growth, bar and spiral history and is not an independent recovery of
birth radii.

The oldest low-alpha row (11–13 Gyr) borrows the 9–11 Gyr profile; the youngest
high-alpha row (3–5 Gyr) borrows the 5–7 Gyr profile. They account for 2.06% and
1.45% of their parent sequences' formed masses. These are imputed profiles,
including their zeros. Ratcliffe et al. (2026, A&A 706, A103,
DOI `10.1051/0004-6361/202557057`) infer birth radii from ages and metallicity;
the approximately 1.5 kpc precision is for reconstructed birth radii, not an
error bar for each 2 kpc annular fraction. Their young high-alpha age
reassignment differs from Imig et al. (2025, ApJ 990, 203,
DOI `10.3847/1538-4357/adf723`). Most of the adopted 11–13 Gyr low-alpha mass
comes from the 10–12.59 Gyr Imig bin; only 1.75% of this window's adopted mass
comes from the separate above-13 Gyr redistribution.

## Forward comparison

- Match the fitted native age and metallicity cells and integrate the Imig
  density fits with the cylindrical annular volume element at `|z| < 5 kpc`.
  The model tracer weights are formed masses, compared at present-day positions.
  Mass shares are conditional on `3 ≤ R < 13 kpc` and fitted cell support;
  MDFs are normalized within each annulus. Native age bins, not POPKIN's
  qDF windows, define the comparisons.
- Use the evolving axisymmetric background (45% disk, 65% halo at 12 Gyr), bar
  and spirals, snapshot Agama qDFs and the galpy C integrator `dop853_c`.
  Hold the SFR, marginal MDFs, birth metallicity slope, qDF scales and
  tracer prescription fixed. Refit the guiding-radius weight and copula
  after changing the target birth fractions.
- Screen smooth tilts and broad radial shoulders for low-alpha 1–3 and 3–5
  Gyr and high-alpha 7–9 and 9–11 Gyr. The quick pilot changes birth-ring
  weights on existing orbit endpoints, so it only screens candidates.
  Score the joint radius–abundance total variation (TV) within the training
  annuli 3–5, 5–7, and 9–11 kpc, plus half the radial mass TV there and a
  penalty equal to 0.30 times the mean birth-fraction TV. Leave out 7–9 and
  11–13 kpc and use other age groups as checks. In the two validation runs,
  both variants of the changed low-alpha 3–5 Gyr window use fresh phase-space
  points and new integrations. The unchanged strata use common archive
  orbits, mostly from the production-qDF growth runs; the older diagnostic
  archive supplies missing years for age-mixing sensitivity calculations.
- Repeat using Gaussian kernels of 0.10 and 0.15 dex in log age. This is a
  sensitivity check; the input Imig history is already based on inferred ages
  and has not been deconvolved. It does not correct ages systematically biased
  by binary interaction. No error bars on the observational profiles are
  inferred, and changes between draws measure Monte Carlo variability only.

## Results

The selected candidate only makes the low-alpha 3–5 Gyr birth distribution
more compact (the `exp(-0.11 R/kpc)` pilot); roughly 44% rather than 30% is born
inside 4 kpc. The leading high-alpha option is the existing profile. The
best low-alpha trial is assessed below for apparent ages 2.51–5.01 Gyr without
added age scatter. TV is half the sum of absolute differences of normalized
bin masses.

| Low-alpha statistic | Draw 1: v1 → trial | Draw 2: v1 → trial | Imig fit |
| --- | --- | --- | --- |
| Joint radius–MDF TV over 3–13 kpc | 0.229 → 0.189 | 0.225 → 0.169 | 0 |
| Radial mass TV over 3–13 kpc | 0.143 → 0.109 | 0.143 → 0.082 | 0 |
| Solar MDF TV | 0.273 → 0.209 | 0.256 → 0.203 | 0 |
| Solar mass share | 16.2% → 15.2% | 15.9% → 13.9% | 22.1% |

At 0.15 dex the joint improvements are weaker and differ in sign between draws;
the mass/MDF tradeoff at 7–9 kpc persists. In the fiducial run, high-alpha
7.94–10 Gyr stars put about 9.1% in the same radial aperture, versus 19.1%
in the Imig reconstruction. The existing targeted 7–9 Gyr outward shift
([separate test](Disk_Old_Alpha_Birth_Shift_Results.md)) increases the solar
share in some draws but also increases excess mass beyond 9 kpc. The velocity
comparison still favors the milder growth history; the radial result does not
justify changing the dispersion scale, growth, or perturbations by themselves.

For the two proxy windows, mix 20% of each sequence's own 7–9 Gyr birth profile
into the nominal proxy, allowing some mass in previously empty birth rings.
With no extra age scatter this reduces 10–12.59 Gyr low-alpha radial TV from
0.240 to 0.225. At 0.15 dex the change is 0.101 to 0.099, and the remaining
solar discrepancy is larger. For 3.16–5.01 Gyr high alpha, radial TV worsens
from 0.174 to 0.201 without scatter and from 0.114 to 0.119 at 0.15 dex.
There is no strong reason to replace either proxy. These experiments do not
constrain the true ages or the radial support of these small populations.

## Frozen reference settings

The table lists physical birth qDF scales at 8 kpc. Both dispersion scale
lengths are 10 kpc; the copula coefficient is solved at runtime from the
listed gradient, radial CDF and MDF. Use the source `controls_default.py`
for the complete annular fractions and SFRs. The percentage below for the
central tracer refers to the 12–13 Gyr high-alpha formed mass.

| Sequence | Age (Gyr) | $h_R$ (kpc) | $s_R$ (km/s) | $s_z$ (km/s) | $g_m$ (dex/kpc) |
| --- | --- | ---: | ---: | ---: | ---: |
| low alpha | 0–1 | 3.06 | 7 | 4 | -0.074 |
| low alpha | 1–3 | 4.96 | 9.1 | 16 | -0.041 |
| low alpha | 3–5 | 3.53 | 13.4 | 20 | -0.0455 |
| low alpha | 5–7 | 2.31 | 17.7 | 22 | -0.054 |
| low alpha | 7–9 | 1.68 | 22 | 22 | -0.0352 |
| low alpha | 9–11 | 0.97 | 22 | 22 | -0.01995 |
| low alpha | 11–13 | 0.97 | 22 | 22 | -0.0183 |
| high alpha | 3–5 | 3.05 | 36 | 36 | -0.02275 |
| high alpha | 5–7 | 3.05 | 36 | 36 | -0.036 |
| high alpha | 7–9 | 2.47 | 36 | 36 | -0.0396 |
| high alpha | 9–11 | 1.58 | 36 | 36 | -0.009975 |
| high alpha | 11–13 | 1.18 | 36 | 36 | -0.00915 |

- Central tracer: 50% of the 12–13 Gyr high-alpha formed mass, using the
  lowered-isothermal model with a 100 km/s velocity scale and 5 kpc cutoff.
  The high-alpha parent mass budget is conserved.
- Force reference: `MWPotential2014`. The comparison enables the evolving
  background (disk 0.45 and halo 0.65 at 12 Gyr; halo 0.88 at 9 Gyr; early
  disk radial scale 1.95 kpc compared with 3.00 kpc today), the 5 kpc bar
  (39 km/s/kpc, angle 28°, force ratio 0.20, growth 9–8 Gyr, vertical
  thickening 8–7 Gyr), and the four-arm spiral episodes (peak lookbacks
  7.5, 4.5, 1.5 Gyr; pattern speeds 38, 30, 24 km/s/kpc; pitch 15°;
  width 0.35 Gyr, force ratio 0.01). No SMBH is used in the comparison.
- Package switches remain opt-in. To replay the observational reference,
  set `enable_orbital_integration`, `enable_evolving_background`,
  `enable_galactic_bar`, and `enable_galactic_spiral` to `True` in `inlist.py`.

## Reproduce

`Disk_Birth_Radius_Calibration.py` reads the released `mw_density_params.fits`.
The quick pilot uses the local `growth_sr` and `imig_candidate/validation`
orbit archives. A full `--mode fit` recomputes the entire grid from the FITS
file and the source defaults, but is much slower. The small figure summary
includes the displayed model and observation values; the large archives and
intermediate pickles do not belong in the distributed package.

```sh
export PYTHONPATH=src:tests/test_galaxies OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
imig=/path/to/mw_density_params.fits
script=tests/test_galaxies/Disk_Birth_Radius_Calibration.py
out=/tmp/popkin-radius-v1
python "$script" "$imig" "$out/pilot" --mode pilot
python "$script" "$imig" "$out/validation" --mode test --trained "$out/pilot.pkl" \
  --reuse-unchanged --archive-seed 320978 --seed 1847957 --n 650
python "$script" "$imig" "$out/repeat" --mode test --trained "$out/pilot.pkl" \
  --reuse-unchanged --archive-seed 320978 --seed 4189691 --n 500
python "$script" "$imig" "$out/proxy" --mode proxy \
  --reuse-unchanged --archive-seed 320978 --seed 171853 --n 360
python tests/test_galaxies/Plot_Milky_Way_Reference.py \
  --radius-report "$out/validation.json" --output-dir "$out/figures"
```
