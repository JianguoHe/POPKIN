# V1 evolving Milky Way reference

The parameters below are the package defaults. Use the
[configuration switches in the root README](../../README.md) to enable the evolving
model for POPSIN and POPBIN. With background evolution off, the model uses
the same qDF velocity parameters in the static `MWPotential2014` field.

| Part | V1 evolving reference |
| --- | --- |
| Switches | Orbit integration, evolving axisymmetric background, bar and spiral on; SMBH off. |
| Mean field | `MWPotential2014` at present. Freeze the axisymmetric field at each qDF age-window midpoint for birth sampling. Integrate the continuous potential with `dop853_c`. The population drivers use a representative launch at the older edge of each one-Gyr birth window. |
| Growth | At 12 Gyr: 0.45 of present disk mass and 0.65 of present NFW amplitude; halo amplitude 0.88 at 9 Gyr; both reach one today. Quintic interpolation; growth held fixed before 12 Gyr. The early fractions define a mild-growth scenario. Use 0.20/0.40 at 12 Gyr as a stronger-growth sensitivity inspired by Wagg et al. (2026), Appendix A. |
| Shapes | Disk mass transitions from a compact Miyamoto–Nagai profile (`a=1.95` kpc) to the present profile (`a=3.00` kpc), both with `b=0.28` kpc. Fixed spheroidal bulge and NFW scale radius of 16 kpc. The disk growth is for the *gravitating* disk, independent of the stellar SFR. |
| Bar | 5 kpc half-length, 28° angle, 39 km/s/kpc pattern speed, force ratio 0.20, 0.50 kpc in-plane softening, and 0.18 to 0.50 kpc vertical softening. Growth at 9–8 Gyr lookback and thickening at 8–7 Gyr. |
| Spiral | 4 arms; 15° pitch; force ratio 0.01; radial/vertical scales 7/0.30 kpc. Gaussian time envelopes with width 0.35 Gyr and `(lookback Gyr, pattern speed km/s/kpc, phase rad)` of `(7.5, 38, 0.25)`, `(4.5, 30, 1.12)`, and `(1.5, 24, 2.10)`. |
| Formation history | 1 Gyr bins. Unrestricted formed mass: low alpha 18.019, high-alpha parent 32.839, total 50.858, all in units of 10⁹ solar masses. Transfer 2.946 to the central tracer; the remaining high-alpha disk has 29.893 in the same units. |
| Central tracer | Only the 12–13 Gyr high-alpha parent can donate, with `eta_b=0.50` integrated over the parent before a Z cut. The ring-level split and lowered-isothermal distribution are unchanged: velocity scale 100 km/s, cutoff 5 kpc, static `MWPotential2014` for tracer births. This tracer is a phenomenological population, separate from the bulge term in the field. |
| Birth radius and chemistry | Keep the adopted annular fractions, cylindrical Imig MDFs, and the sequence-specific target slopes in `milky_way_birth_metallicity_gradients`. Refit the guiding-radius weights and fit the Gaussian-copula correlation from the actual radial CDF and MDF once per qDF age window, for static or evolving birth potentials. Allow `0.0001–0.06` for `Z_birth`; stellar evolution still caps `Z` at `0.03`. |

The [birth-radius calibration](Disk_Birth_Radius_Calibration_Results.md)
checks the existing radial profiles against independent orbit realizations
and records the v1 settings by age window.

The early mass fractions are modeling choices; the late endpoint is set by
`MWPotential2014`. Wagg et al. (2026), Appendix A, fit baryonic and dark-matter
mass inside 50 kpc in the FIRE galaxy analogue **m12i**. Their fits reach 0.20
and 0.40 at 12 Gyr lookback and the dark-matter fit passes through 0.88 at
9 Gyr. These are simulation-based anchors. The Wagg prescription maps them to
a different Galactic potential (Gala), uses linear segments, and holds the
component shapes fixed. The POPKIN 0.45/0.65 early anchors test milder growth
while retaining the 9-Gyr halo anchor. The two fitted amplitudes are neither a
stellar mass history obtained by integrating the SFH nor directly measured
fractions of the early Milky Way. In particular, the gravitating early disk
can include gas and the fixed-shape NFW amplitude has a normalization set at
present, rather than being a measured virial assembly curve. In this
specific potential, the mild and strong histories give circular speeds of
168 and 126 km/s at 8 kpc and 12 Gyr lookback, respectively; both give 220
km/s today. These are model predictions that show why the two histories
require different birth qDFs. See the [old high-alpha sensitivity
analysis](Disk_Old_Alpha_Radial_Results.md) for the controlled comparison.

The solar reference radius is 8 kpc. Keep all `hr` values and both dispersion
scale lengths (10 kpc) from `model_defaults.py`. Keep the radial dispersion
parameters below. Values are qDF input velocity scales at 8 kpc in km/s,
not the directly measured or present-day dispersions.

| qDF window (Gyr) | Low alpha `(s_R, s_z)` | High alpha `(s_R, s_z)` |
| --- | ---: | ---: |
| 0–1 | (7.0, 4) | — |
| 1–3 | (9.1, 16) | — |
| 3–5 | (13.4, 20) | (36, 36) |
| 5–7 | (17.7, 22) | (36, 36) |
| 7–9 | (22, 22) | (36, 36) |
| 9–11 | (22, 22) | (36, 36) |
| 11–13 | (22, 22) | (36, 36) |

The low-alpha 9–13 Gyr plateau continues the oldest tested value; it is not
fit separately. Use a constant high-alpha vertical scale as a minimal model;
the oldest bins do not constrain an independent age trend. The youngest low-alpha age/abundance model is unchanged.

The correlations in `data/Disk_Birth_Chemistry.csv` are reference values for the paper figures. Production
sampling uses the correlation fitted from the prepared radial CDF and the
full MDF, before a metallicity cut. In a local check, the 11 fits took about
0.12 s in either mode, out of 28.5 s to prepare the static sampler and 34.7 s
for the evolving sampler. Both recovered all 11 target slopes without clipping
and reused those fits when drawing 5,000 births per mode.

## Orbit comparisons

All paired variants hold ages, physical birth radii, azimuths, assigned
chemical probabilities and tracer masses fixed. Only the conditional
`(z, v_R, v_phi, v_z)` are redrawn. They evolve in the same time-dependent
potential including the bar and spiral, with no stellar kicks. The chemistry
is kept fixed in these controls to separate the kinematic effect. The actual
population sampler instead recalibrates and draws both radius and chemistry.

In the low-alpha check with 1,544 tracers (a new random draw from the same
parent replay as the 1,230-tracer pilot), the original `s_z` in the historical
field is too cold. At current `R=7–9` kpc, the moderate series substantially
improves the vertical thickness. Relative to the colder qDF, the annular
mass fractions across `R=3–13` kpc change by only a few percentage points in
total variation. The MDF still has a metal-rich residual in the two younger
solar cohorts. The broad older pilot made the old cohort too hot; keeping the
new series at 22 km/s from 5 Gyr avoids that increase.

| Present age (Gyr) | Imig model mean absolute height (kpc) | Historical qDF, old → new (kpc) | Additional age error 0.10 dex, old → new (kpc) | Present-day solar sigma_z old → new (km/s) |
| --- | ---: | ---: | ---: | ---: |
| 1–2.51 | 0.198 | 0.058 → 0.163 | 0.069 → 0.189 | 4.4 → 13.3 |
| 2.51–5.01 | 0.244 | 0.092 → 0.255 | 0.102 → 0.266 | 8.2 → 17.7 |
| 5.01–7.94 | 0.327 | 0.142 → 0.306 | 0.133 → 0.298 | 14.7 → 23.5 |

The heights use `|z|<5` kpc and matched Imig abundance support; the velocity
statistics use `|z|<2` kpc. The latter are consistent with the order of
magnitude of Mackereth et al. (2019), Figure 5. The survey selection, age
errors, and detailed `[Fe/H]` cuts are not forward modeled in these tables.

The high-alpha `s_z=36` trial improves the height of the adequately sampled
3.16–7.94 Gyr solar cohort in both replays: 0.275 → 0.505 kpc in the 1,080-tracer
check and 0.327 → 0.473 kpc in the 840-tracer check, versus 0.599 kpc from
Imig's fits. The present vertical dispersions are 30.5 and 34.7 km/s after
raising `s_z`; the radial dispersions are about 50 km/s. The corresponding
radial TV across 3–13 kpc changes from 0.157 → 0.161 and 0.207 → 0.137,
respectively. At older ages the vertical data are much noisier (the oldest
solar bins have fewer than ten effective tracers in both replays). We keep
one vertical scale rather than infer a separate age trend there. The change
is motivated by the vertical structure and does not fix the old radial profile.

The 840-tracer paired historical birth comparison puts 6.5% (milder history)
or 21.0% (stronger history) of the 7.94–12.59 Gyr high-alpha mass at 7–9 kpc,
measured relative to its mass at 3–13 kpc, versus 16.0% in the reconstructed
Imig fits. The effective solar sample sizes are about 12 and 11 for the two
runs. A different draw with the milder history gives 14.3%, even after
omitting birth ages above 11 Gyr. Those comparisons use the original qDF velocity scales. These estimates cannot choose the early
amplitudes or an added outer tail. In an earlier forward run, moving 4% of the 9–11 Gyr cohort from 2–6
to 6–10 kpc raised the old solar fraction from 8.2% to 10.2%, still short
of the 16.0% comparison. This does not establish an outer-tail correction. Keep the annular target and the bar and
spiral settings fixed. Choose the milder early field as a reference so the
model does not depend on the strong growth of one simulated analogue.

## Fresh production draw

The full-metallicity sampler built all 12 qDF windows in 35.2 s in one
local run and fit their annular-boundary cumulative fractions within 1.38
percentage points. It reproduced all 2,100 sampled births after serialization
and returned finite kick-free orbit endpoints. The orbit replay took about
400 s in this local run (with other tests running), so this is a functional
check rather than a single-process throughput benchmark. The formed masses
inside the default metallicity interval were 18.016, 29.894, and 2.946 in
units of 10⁹ solar masses for low alpha, high-alpha disk, and the tracer.

In this independently sampled catalogue, the low-alpha solar heights at
2.51–5.01 and 5.01–7.94 Gyr are 0.206 and 0.319 kpc, against Imig's 0.244 and
0.327 kpc. The high-alpha solar height at 3.16–7.94 Gyr is 0.578 kpc, against
0.599 kpc; the 7.94–12.59 Gyr solar mass fraction is 9.6% against 16.0%.
Two separate 3,072-tracer checks with identical seeds and the same milder
background give low-alpha heights of 0.099 → 0.247 kpc and 0.170 → 0.271
kpc in the same two cohorts when only low-alpha `s_z` is changed. Their radial
fractions at 7–9 kpc vary by under 0.2 percentage points in those cohorts.
Sampling support is too low for a height estimate in the youngest matched
low-alpha cohort in the production draws. The physical tracer ages for this validation are uniform
within each one-Gyr window; in a synthesis catalogue the orbit of each system
uses its assigned window's older edge as the reference for stellar age zero.

Both population drivers also completed end-to-end runs with the exact settings
above (16 single tracks, 27 binary tracks). These exercised kicks and binary
disruption as well as the continuous clock. A reproduced fast escaper exposed
an overflow in the native galpy spiral radial-force formula far from the disk.
The orbit integrator keeps `dop853_c` but checks distances on fast or weakly
bound segments, omitting the spiral beyond `256 H` (76.8 kpc for the reference)
and restoring it when the orbit returns. At that height the largest spiral
force is less than `3e-11` of the static axisymmetric force on a radius and
azimuth grid at the three episode peaks. The original kick and escape remain
in the calculation.

## Reproducing the tests

These commands use the public `mw_density_params.fits` of Imig et al. (2025)
and the [candidate replay](README.md#candidate-disk-chemistry-and-old-high-alpha-radial-tail)
under the ignored `qdf_results/` directory. Use a galpy build with its C
extension and an Agama build that supports the fixed-radius sampler.

```sh
export PYTHONPATH=src:validation/galaxies
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MPLBACKEND=Agg
base=validation/galaxies/qdf_results/imig_candidate
imig=/path/to/mw_density_imig2025/results/mw_density_params.fits
run=validation/galaxies/Disk_Birth_Potential_Comparison.py
python "$run" --alpha low --replay "$base/validation" --imig "$imig" \
    --models present snapshot moderate --seed 59068243 --per-stratum 18 --ages 1 9 \
    --output "$base/paired_low_validation.json"
python "$run" --alpha high --replay "$base/validation" --imig "$imig" \
    --models present snapshot moderate --seed 58729184 --per-stratum 15 --ages 3 11 \
    --output "$base/paired_high_validation.json"
for history in mild strong; do
    python "$run" --alpha high --replay "$base/validation" --imig "$imig" \
        --history "$history" --models present snapshot --per-stratum 10 \
        --output "$base/paired_high_${history}.json"
done
run=validation/galaxies/Disk_Birth_Potential_Production.py
for model in original warm_low; do
    python "$run" "$model" "$imig" "$base/production_${model}.json" --size 3072
done
python "$run" warm_both "$imig" "$base/production_warm_both.json" --size 2100
```

A basis for the adopted heights and chemistry: Imig et al. (2025),
ApJ 990, 203, DOI `10.3847/1538-4357/adf723`. The gradient prior comes from
Ratcliffe et al. (2025), A&A 698, A267, DOI `10.1051/0004-6361/202452658`;
the published prior describes the combined disk. The radial data are from
Ratcliffe et al., arXiv `2509.02691`. Mackereth et al. (2019), MNRAS 489, 176,
provide kinematic context. The stronger-growth mode is motivated by the FIRE
analogue in Wagg et al., arXiv `2607.22814`.
