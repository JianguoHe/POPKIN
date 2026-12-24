# Milky Way tests and publication figures

Run these commands from the repository root in the POPKIN environment. Paths
in the tables are relative to this directory. Runtime inputs live in
[`model_defaults.py`](../../src/popkin/config/model_defaults.py) and the
[`MW` module](../../src/popkin/galaxies/MW/). The small files in `data/` record
published inputs and derived diagnostics. `Disk_Birth_Radial.csv` is the
Ratcliffe-based starting profile, not the final adopted annular fractions.

## Reproduce the paper figures

| Figures | Script | Inputs and outputs |
| --- | --- | --- |
| 3–5 | [`Plot_Disk_Birth_Figures.py`](Plot_Disk_Birth_Figures.py) | Plots the adopted SFH, birth annuli, and MDF. Use `--runtime` so the conditional MDF panel uses the CDF and copula prepared by Agama. |
| 6 | [`Plot_Milky_Way_Reference.py`](Plot_Milky_Way_Reference.py) | Writes `Galactic_Background_History.pdf` from the current background parameters and the stronger growth comparison. |
| 7–8 | [`Galactic_Perturbation_Cohorts.py`](Galactic_Perturbation_Cohorts.py) | Runs fixed-radius orbits and writes `Galactic_Radial_Migration.pdf`, `Galactic_Vertical_Dispersion.pdf`, and `summary.json`. These experiments use their own controlled initial conditions and are distinct from the production fit. |
| 9 | [`Plot_Milky_Way_Reference.py`](Plot_Milky_Way_Reference.py) | Plots the three radial comparisons and three solar-annulus comparisons from [`data/Galactic_Observation_Calibration.json`](data/Galactic_Observation_Calibration.json). The JSON is sufficient to redraw the figure without the original observations or orbit tracks. |
| C1–C2 | [`Plot_Milky_Way_Reference.py`](Plot_Milky_Way_Reference.py) | With `--refresh-birth`, prepares the static sampler and calls [`Disk_Birth_Action_Calibration.py`](Disk_Birth_Action_Calibration.py) to plot guiding-radius weights and annular checks. Also writes the MDF figure and `Galactic_Birth_Sampler_Reference.csv`. |
| C3 | [`Disk_Birth_Orbit_Stability.py`](Disk_Birth_Orbit_Stability.py) | Integrates the calibrated disk qDFs for 2 Gyr in their frozen axisymmetric birth snapshots. Shows the range of mean heights across age windows and the change in annular tracer shares for the two Figure C2 cohorts. Writes `SFH_QDF_Orbit_Stability.pdf` and a compact JSON summary; use `--from-summary data/SFH_QDF_Orbit_Stability.json` to redraw (path relative to this directory). |
| ISM | [`Filling_fraction.py`](Filling_fraction.py) | Plots the midplane volume filling fractions of the five ISM phases. |

For Figures 3–6, 9, and C1–C2:

```sh
export PYTHONPATH=src MPLBACKEND=Agg OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
gal=validation/galaxies
out="$gal/qdf_results/paper"
python "$gal/Plot_Disk_Birth_Figures.py" --runtime --output-dir "$out"
python "$gal/Plot_Milky_Way_Reference.py" --refresh-birth --output-dir "$out"
```

For Figure C3 (pass `--from-summary "$gal/data/SFH_QDF_Orbit_Stability.json"`
to redraw without reintegrating the orbits):

```sh
python "$gal/Disk_Birth_Orbit_Stability.py" --output-dir "$out"
```

For Figures 7–8 (36 local NPZ files with default settings):

```sh
cohorts="$gal/qdf_results/matched_background_cohorts"
for sequence in low high; do
    python "$gal/Galactic_Perturbation_Cohorts.py" run "$sequence" --output "$cohorts"
done
python "$gal/Galactic_Perturbation_Cohorts.py" plot --output "$cohorts"
```

The `plot` subcommand also writes the background figure used in the controlled
experiment. Use the reference plotter above for the main-text Figure 6.

[`SFR.py`](SFR.py), [`CDF_radial.py`](CDF_radial.py), and
[`Metallicity_Grid.py`](Metallicity_Grid.py) plot the current model's SFR after
tracer allocation, analytic target radial CDFs, and age–metallicity SFR density,
respectively. Their PDFs are in `figures/diagnostics/`. The separate isolated
black hole manuscript has its own figure copies. Keep both the code and PDFs.

## Provenance and diagnostics

- [`Imig_Disk_SFH.py`](Imig_Disk_SFH.py) rebins the published FITS masses to
  1 Gyr, assigns ages above 13 Gyr to 11–13 Gyr, and adds the youngest
  low-alpha bin. `one_gyr_sfr()` in [`Disk_Birth_Chemistry.py`](Disk_Birth_Chemistry.py)
  additionally applies the inner density cap. [`data/Disk_Birth_SFR.csv`](data/Disk_Birth_SFR.csv)
  records rates before and after the cap.
- [`Disk_Birth_Radial.py`](Disk_Birth_Radial.py) reconstructs the Ratcliffe
  (2026) Figure 7 input profiles and supplies the youngest profile. Use
  `Plot_Disk_Birth_Figures.py` for the adopted model in Figure 4.
- [`Imig_Chemical_Calibration_Results.md`](Imig_Chemical_Calibration_Results.md)
  describes the cylindrical reconstruction from the Imig FITS. The normalized
  MDF bins are in [`data/Disk_Birth_Metallicity_Bins.csv`](data/Disk_Birth_Metallicity_Bins.csv).
  [`data/Disk_Birth_Chemistry.csv`](data/Disk_Birth_Chemistry.csv) and
  [`data/Galactic_Birth_Sampler_Reference.csv`](data/Galactic_Birth_Sampler_Reference.csv)
  report fitted gradients and correlations for reference; runtime fits the
  copula after building each radial CDF.
- [`Disk_Imig_Joint_Response_Results.md`](Disk_Imig_Joint_Response_Results.md)
  gives the final calibration, the replay instructions for the Ratcliffe
  radius comparison, and the remaining old high-alpha deficit.
  [`Disk_Imig_Gaia_Kinematics_Results.md`](Disk_Imig_Gaia_Kinematics_Results.md)
  describes the matched kinematics. [`Milky_Way_Time_Dependent_Model.md`](Milky_Way_Time_Dependent_Model.md)
  records the adopted growth and birth settings and the supporting experiments.
- Earlier radius, growth, and MDF experiments are described in the individual
  `*_Results.md` notes. Their intermediate catalogs go under `qdf_results/`,
  which is ignored by Git. Keep those catalogs out of the package.

Calibration scripts and `*_Results.md` notes in this directory record research and reproducibility work; they are not package-runtime modules or automatically discovered tests. Only the figure scripts and their direct dependencies listed above are needed to regenerate the paper figures. The three modules in [the galaxy test directory](../../tests/test_galaxies/) provide the automated Milky Way regression checks.

## Regression tests

`test_milky_way_birth_model.py` checks the adopted histories, tracer mass
conservation, and radial and abundance probabilities. `test_evolving_background.py`
checks the potential and its time dependence. `test_agama_birth_integration.py`
checks physical units, radial calibration, conditional phase-space sampling,
and the central tracer with Agama. See [the test suite instructions](../../tests/README.md)
for running these together with the orbit and population regressions.
