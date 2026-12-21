# POPKIN: Population Synthesis and Stellar Kinematics

[![Python 3.14+](https://img.shields.io/badge/python-3.14+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![arXiv](https://img.shields.io/badge/arXiv-2609.29211-b31b1b)](https://arxiv.org/abs/2609.29211)
<!-- [![DOI](https://img.shields.io/badge/DOI-10.xxxx/xxxxx-blue)](https://doi.org/10.xxxx/xxxxx) -->

POPKIN is a modular Python framework for rapid single-star evolution, 
binary-star evolution, population synthesis, and stellar kinematics. 
It was developed to connect compact-object formation physics with the
present-day positions, velocities, and observable signatures of stellar
populations in the Milky Way.

The code builds on the classic Binary Star Evolution (BSE) framework and
reorganizes the calculation into an inspectable, object-oriented Python
codebase. In addition to intrinsic stellar and binary evolution, POPKIN couples
synthetic populations to Galactic birth environments, star-formation and
metallicity histories, orbit integration in the Galactic potential,
interstellar-medium properties, and observable post-processing such as
compact-binary gravitational-wave signal-to-noise ratios, isolated black-hole
accretion, and microlensing observables.

> Version 1.0.0: POPKIN's first stable release. Development continues on `main`.
> For reproducibility, use a tagged release and record the version in your work.

## 💡 Why POPKIN
Modern compact-object surveys increasingly require models that do more than
evolve binaries in isolation. For Galactic isolated black holes (IBHs), neutron
stars, compact binaries, and runaway systems, the observable population is
shaped jointly by stellar evolution, binary disruption, natal kicks, Galactic
star-formation history, chemical enrichment, orbital motion, and survey
selection.

POPKIN is designed for this coupled problem. It provides:

- **Stellar evolution**: rapid single-star and binary-star evolution 
  from the zero-age main sequence to remnants.
- **Population synthesis**: population synthesis for single- and binary-star systems with statistical weights.
- **Galactic evolution history**: a Milky Way model with thin-disk, thick-disk, 
  and bulge star formation, chemical enrichment, and interstellar-medium phases.
- **Orbital motion tracking**: piecewise Galactic orbit integration for systems 
  whose velocities change after supernovae, binary disruption, or mergers.
- **Post-processing**: tools for turning synthetic populations into observable
  quantities.

These components can be used to study compact-object populations, Galactic
compact binaries, runaway and disrupted systems, isolated black-hole accretion,
X-ray binaries, electromagnetic transients, microlensing, compact-binary
gravitational-wave sources, and related survey predictions.


## 🏗️ Architecture

The architecture of POPKIN is shown below:

![POPKIN structure](POPKIN_structure.png)

POPKIN is organized around four connected layers.

- **Galactic model**: star-formation history, chemical enrichment, Galactic
   components, birth positions, and interstellar-medium phases.
- **Stellar physics**: single-star evolution, binary-star evolution, winds,
   magnetic braking, mass transfer, common-envelope evolution, remnant
   formation, and natal kicks.
- **Kinematic evolution**: orbit integration in the Galactic potential using
   `galpy`, including velocity changes caused by supernovae and disrupted
   binaries.
- **Observable post-processing**: compact-binary gravitational-wave
   signal-to-noise ratios, accretion from the ISM, and microlensing quantities
   for compact lenses.

The current framework treats non-single stellar systems as binaries. Multiple
systems and star clusters remain planned extensions. The Milky Way model
already supports an optional evolving axisymmetric background; more detailed
survey models are future extensions.


## ⚡ Main Features

### ✨ Stellar and Binary Evolution

- Single-star evolution from the ZAMS to white dwarfs, neutron stars, and black
  holes.
- Binary evolution with Roche-lobe overflow, tides, stable and unstable mass
  transfer, common-envelope evolution, supernova mass loss, natal kicks, binary
  disruption, and mergers.
- Configurable prescriptions for stellar winds, remnant masses, natal kicks,
  common-envelope binding energy, magnetic braking, and accretion efficiency.
- Core `SingleStar` and `BinaryStar` classes that can be used directly for
  detailed evolutionary-track studies.

### 📊 Population Synthesis

- Single-star population synthesis over stellar initial mass.
- Binary population synthesis over primary mass, secondary mass, and orbital
  period or separation.
- Mass-dependent binary fractions, configurable initial distributions, and
  statistical weights for synthetic populations.
- Constant-metallicity calculations and Galactic chemical-enrichment based
  calculations.
- User-defined source-selection criteria and output columns.

### 💫 Galactic Kinematics

- Birth positions and formation rates tied to the Milky Way star-formation and
  metallicity model.
- Orbit integration with `galpy` and `MWPotential2014`; an optional Galactic
  center supermassive black hole contribution can be added for inner-Galaxy studies.
- Piecewise orbit integration when supernovae, natal kicks, or binary
  disruption change a system's velocity state.
- Present-day Galactocentric and sky-coordinate outputs for synthetic sources.

To use the v1 evolving Milky Way reference for a population run, set the
following in `inlist.py`:

```python
enable_orbital_integration = True
enable_evolving_background = True  # False by default
enable_smbh = False           # Set True to include Sgr A*
enable_galactic_bar = True     # False by default
enable_galactic_spiral = True  # False by default
```

The default early disk mass and halo amplitude are 45% and 65% of their
present values at 12 Gyr lookback. The default qDF vertical velocity scales
were selected against present-day disk heights with the evolving model;
the youngest low-alpha window is unchanged. See the
[calibration and reproduction notes](tests/test_galaxies/Milky_Way_Time_Dependent_Model.md).

Overrides fill in only the specified keys. See `milky_way_disk_qdf_parameters`,
`milky_way_evolving_background_parameters`, `milky_way_bar_parameters`, and
`milky_way_spiral_parameters` in `controls_default.py`.
The evolving background grows the disk and halo, shifts the disk from compact to
extended, and recovers `MWPotential2014` today. If enabled, the disk qDF, its
circular angular momentum curve and its guiding-radius weights use the smooth
axisymmetric field frozen at the midpoint of each qDF age window. The birth
radius targets and tabulated MDFs are retained. In both static and evolving
models, sampler preparation fits the copula correlation once per qDF age
window to match the adopted gradient where attainable, using the calibrated
radial CDF and the full MDF before any metallicity cut. The youngest low-alpha
window uses a separate analytic model. The population drivers integrate in the
continuous field, with each representative orbit starting at the older edge
of its one-Gyr birth window.
When background evolution is disabled, disk birth sampling uses `MWPotential2014`.

Bar, spiral and Sgr A* terms affect only orbit integration. The separate central
birth tracer still uses `MWPotential2014`. Circular and escape speeds reported
along the orbit use the present-day axisymmetric reference, including Sgr A*
if `enable_smbh` is on. Time-dependent orbit integration requires `galpy` with
its C extension (tested with 1.12.1).

The separate old central birth tracer is controlled by
`milky_way_bulge_transfer_fraction` (default `0.5`): it takes that fraction of
all high-alpha mass formed at 12–13 Gyr. Tracer births keep
their age and chemical sequence and receive lowered-isothermal positions and
velocities within their original annulus. Each annulus must supply its share of
the tracer mass. Setting the fraction to `0.0` disables the separate tracer.

### 🔭 Observable Modules

- Compact-binary GW SNR estimates, currently configured for LISA-style
  calculations through `LEGWORK`.
- Accreting IBH post-processing using ISM phase information, Bondi-Hoyle gas
  capture, radiatively inefficient accretion-flow corrections, luminosities,
  and fluxes.
- Compact-object microlensing quantities, including relative proper motion,
  angular Einstein radius, Einstein crossing time, and event-rate weights for
  user-selected lens catalogues.


## 🚀 Installation

We recommend installing POPKIN in a dedicated Conda environment.

Run the clone command in the directory where you want to place the POPKIN
source tree:

```bash
# Choose ONE of the following commands.

# Stable release (recommended for reproducible calculations)
git clone --branch v1.0.0 https://github.com/JianguoHe/POPKIN.git POPKIN

# Development version (latest changes on main)
git clone https://github.com/JianguoHe/POPKIN.git POPKIN
```

Check the [latest stable release](https://github.com/JianguoHe/POPKIN/releases/latest)
for the current version tag and replace `v1.0.0` above if needed.

After cloning, create and activate the Conda environment with the runtime
and build prerequisites:

```bash
cd POPKIN
conda env create -f environment.yml
conda activate popkin
```

Install [Agama](https://github.com/GalacticDynamics-Oxford/Agama) and then POPKIN
from the repository root in the activated Conda environment. Building Agama
requires a C++ compiler and `make` (Xcode Command Line Tools on macOS or
`build-essential` on Debian/Ubuntu).

```bash
# Install Agama from source.
CFLAGS="-I${CONDA_PREFIX}/include ${CFLAGS:-}" \
LDFLAGS="-L${CONDA_PREFIX}/lib -Wl,-rpath,${CONDA_PREFIX}/lib ${LDFLAGS:-}" \
MAKEFLAGS=-j1 \
python -m pip install --no-build-isolation --config-settings=--build-option=--yes \
    https://github.com/GalacticDynamics-Oxford/Agama/archive/refs/heads/master.zip

# Install POPKIN from this checkout.
python -m pip install -e .
```

Install [galpy](https://docs.galpy.org/en/stable/), which is required for
Galactic kinematics:

```bash
# macOS
conda install -c conda-forge galpy

# Linux
python -m pip install --only-binary galpy galpy
```

Verify the installation:

```bash
python -c "import agama, galpy, popkin; assert callable(agama.sampleNdim); print(popkin.__version__)"
```

### Optional Dependencies

Matplotlib is only needed for the publication and diagnostic figure scripts,
not for population synthesis itself. Install it with:

```bash
python -m pip install -e ".[plots]"
```

Synthetic photometry uses `pyphot`; install it with
`python -m pip install -e ".[photometry]"` when needed.

The experimental `gala`-based orbit module is kept in the source tree for users
who want to test it, but the default orbit integration path uses `galpy`.
Install that optional module's dependency with
`python -m pip install -e ".[dev]"`.

## 📖 Quick Start

POPKIN is designed to run from a user workspace. A workspace contains the main
configuration file, program-specific configuration files, a `run.py` entry
script, and output directories. Start a new calculation by copying the template
workspace:

```bash
cp -r work_template my_popkin_run
cd my_popkin_run
python run.py
```

The selected program is controlled by `program` in `inlist.py`:

```python
program = "sse"  # "sse", "bse", "popsin", or "popbin"
```

Program-specific settings are placed in the corresponding configuration file:

- `inlist_sse.py` for single-star evolution.
- `inlist_bse.py` for binary-star evolution.
- `inlist_popsin.py` for single-star population synthesis.
- `inlist_popbin.py` for binary population synthesis.

Runtime logs are written to `logs/`, and simulation outputs are written under
`data/` unless a custom output directory is configured.

## ⚙️ Configuration Model

Default parameters are defined in
`src/popkin/config/controls_default.py`. User workspaces override these defaults
through local configuration files.

### Main Configuration

`inlist.py` controls global runtime and physical settings, including:

- selected program (`sse`, `bse`, `popsin`, or `popbin`);
- metallicity model;
- initial mass function, binary system fraction, and initial binary distributions;
- multiprocessing and JIT options;
- Galactic orbit integration and gravitational-wave SNR switches;
- common-envelope, mass-transfer, stellar-wind, magnetic-braking, and
  supernova prescriptions;
- natal-kick models, including a Maxwellian CCSN kick model with the
  Disberg & Mandel 2025 correction to the Hobbs et al. scale parameter, and an
  optional Disberg & Mandel 2025 lognormal CCSN kick model.

### Program-Specific Configuration

Program-specific files control settings that depend on the selected calculation:

- initial stellar or binary parameters;
- population-synthesis grids and initial distributions;
- source-selection criteria;
- output columns;
- output format and precision;
- optional custom data directories for population-synthesis runs.

Because these files are Python modules, users can define variables, lists,
dictionaries, and expressions directly.

## 🧭 Running Modes

### Single-Star Evolution

Use `program = "sse"` in `inlist.py`, set the metallicity in `inlist.py`,
and configure the stellar mass and output options in `inlist_sse.py`.

The underlying class can also be used directly:

```python
from popkin.stars.single_star import SingleStar

star = SingleStar(type=1, mass=10.0, Z=0.02, index=0)
star.evolve()
star_track = star.data
```

### Binary-Star Evolution

Use `program = "bse"` in `inlist.py`, set the metallicity in `inlist.py`,
and configure the initial binary in `inlist_bse.py`.

The core binary class can be used directly:

```python
from popkin.stars.single_star import SingleStar
from popkin.stars.binary_star import BinaryStar

star1 = SingleStar(type=1, mass=20.0, Z=0.02, index=0)
star2 = SingleStar(type=1, mass=10.0, Z=0.02, index=0)
binary = BinaryStar(star1, star2, ecc=0.0, sep=1000.0, index=0)
binary.evolve()
binary_track = binary.data
```

### Population Synthesis

Use `program = "popsin"` or `program = "popbin"` in `inlist.py`.

Both programs default to `binary_fraction = "offner2023"`. This is POPKIN's
fit to the total multiplicity fractions in Table 1 of Offner et al. (2023).
Systems with companions are represented as binaries. The fit extrapolates
above the highest mass bin, which ends at 50 solar masses. Set
`binary_fraction = "haaften2013"` to reproduce the previous prescription, or
use a number in `[0, 1]` for a constant fraction.

`popsin` evolves a one-dimensional grid of single-star initial masses.
`popbin` evolves a multi-dimensional binary initial-parameter grid. POPKIN
applies the configured source-selection criteria, writes batch outputs
asynchronously, and merges a final catalogue for each run.

Set `binary_mass_ratio_scheme`, `binary_ecc_scheme`, and `binary_orbit_scheme`
in `inlist.py` alongside the IMF and binary fraction. These choose the underlying
population distributions. In `inlist_popbin.py`, set the grid size and the ranges
to sample: `m1_range`, `m2_range`, and either `log10_P_range` for `sana2012` or
`sep_range` for `hurley2002`. An existing `inlist_popbin.py` that still sets a
scheme takes precedence over `inlist.py`; remove the old assignment when moving it.

Population synthesis reads `metallicity_range_for_pop[population_environment]`.
With no environment (`None`), it runs the full initial-parameter grid at each
listed metallicity (by default `0.01`, `0.02`, and `0.03`). The `"cosmos"` entry requires a `(Z_min, Z_max)` tuple and samples a
continuous metallicity distribution. The `None` entry accepts a scalar or a
list for fixed or separate evolution runs. An omitted environment entry falls
back to its configured `metallicity_range_for_pop` default.

The Milky Way requires a continuous `(Z_min, Z_max)` interval and defaults
to `(0.0001, 0.06)`. For a narrower sample, set, for example,
`metallicity_range_for_pop = {"milky_way": (0.002, 0.003)}`.
Milky Way and cosmic POPSIN and POPBIN catalogues record `Z_birth` (the sampled birth
metallicity) and `Z` (the metallicity used in evolution, clipped to the
stellar fit range of 0.0001–0.03).

For Milky Way POPBIN, set `enable_gw_snr = True` in `inlist.py` to calculate
compact-binary SNRs through LEGWORK. This setting replaces `calculate_gw_snr`.
The default (LISA, four years, Robson et al. foreground) is unchanged. For a
six-year run without the foreground, use
`gw_snr_parameters = {"t_obs_yr": 6.0, "confusion_noise": None}`. See the GW
configuration block in `controls_default.py` for other LEGWORK options.

In Milky Way POPSIN and POPBIN, each system gets one birth component, age window,
metallicity, and initial phase-space point before evolution. The component
and window are drawn in proportion to the stellar mass formed within the
requested metallicity interval. Within that window, the sampler draws metallicity
and birth radius from their joint distribution. For the low-alpha disk at
0–1 Gyr, [M/H] at a fixed birth radius has a Gaussian scatter of 0.05 dex.
Its mean is zero at 8 kpc and decreases outward by 0.04 dex per kpc. Older disk windows use
a Gaussian copula. The calibrated qDF supplies each disk's phase space at
the sampled radius, and the bulge uses its own tracer distribution.
Each system has one Galactic orbit history. Both drivers count forward steps
only in the assigned one-Gyr window `[tau_min, tau_max)`. `dt` remains the
original step duration in Myr, so `num = rate * dt * 1e6`.
The default Galactic output also records `tau_min` and `tau_max` in Gyr.
`max_evolution_time_myr` must cover the oldest birth window with mass in the
chosen metallicity interval.

POPSIN uses the IMF weight multiplied by the single-star fraction. A star
that is completely disrupted contributes no present-day count, but an
explicitly selected transient can still be recorded in the track.

For stellar evolution, POPSIN and POPBIN in every population environment
limit the input to the fixed range `0.0001` to `0.03` supported by the
BSE-style fits.
Birth metallicities outside this range use the nearest boundary as an
approximation for the entire evolution track. The output column `Z` records
the value used for evolution. These limits do not affect standalone SSE/BSE
runs.

For standalone Galactic birth samples, `MilkyWay()` also defaults to
enrichment. You can choose a different range at construction, then prepare
the sampler once:

```python
from popkin.galaxies import MilkyWay

mw = MilkyWay(Z=(0.002, 0.003))
mw.prepare_birth_sampler()
sampled = mw.generate_star(tau=[3.5, 8.5], rng=42)
specified = mw.generate_star(tau=[3.5, 8.5], Z=0.0025, rng=42)
```

In `prepare_birth_sampler()`, `bulge_spatial_grid=(48, 48)` sets the base
resolution of the bulge density table in radius and height. For the disk,
Agama evaluates the calibrated qDF at each system's actual birth radius and
samples height and velocity there. For each low-alpha disk model, radial
calibration starts with 50,000 global qDF samples; for each high-alpha model,
it starts with 100,000. It doubles the draw size if the total mass or radial
coverage check fails. The accepted batch supplies both the guiding-radius
weight fit and the weighted radial CDF.

A pair sets the allowed enrichment interval. If `generate_star` receives no
`Z`, it draws a metallicity and the corresponding conditional birth radius. An
explicit `Z` conditions the component and radius draw on that value; the model
does not invert a deterministic age-radius-metallicity relation. A requested
age/metallicity combination with no support in the adopted MDF has
`valid=False`. The construction argument `MilkyWay(Z=...)` must be a tuple;
`generate_star(tau=..., Z=...)` can still condition on one specific birth
metallicity.

For developers, `galaxy.py` exposes the Milky Way model, and `component.py`
contains its star-formation histories. `birth_sampling.py` connects the age
windows, chemistry, and phase-space draws. `agama_sampling.py` calibrates the
disk qDFs and samples their conditional phase space. `bulge_sampling.py` handles the bulge. Their metallicity
and radial distributions are defined in `birth_chemistry.py` and
`birth_radial.py`. The evolving axisymmetric background can define disk birth
qDFs when enabled; bar and spiral terms affect only post-birth orbit
integration. ISM properties are configured separately.

Population-synthesis runs are best launched from the workspace:

```bash
python run.py
```

## 📊 Outputs

The output structure is workspace based. A new workspace copied from
`work_template/` has the following layout:

```text
my_popkin_run/
├── data/             # simulation catalogues and intermediate batches
├── logs/             # runtime logs
├── inlist.py
├── inlist_sse.py
├── inlist_bse.py
├── inlist_popsin.py
├── inlist_popbin.py
└── run.py
```

Output columns are configured in the program-specific inlist files. Large
binary-population outputs are handled by `OutputManager`, which writes
intermediate batches and merges the final catalogue after the worker pool
finishes.

For population-synthesis runs (`popsin` and `popbin`), merged catalogue outputs
support `parquet`, `csv`, `hdf5`, and `npy` formats, controlled by the relevant
inlist file. `parquet` is the default and is recommended for large catalogues
because it is compact and fast to read, while `csv` is mainly useful for small,
human-readable outputs. Single-track `sse` and `bse` runs write CSV evolution
tracks.

The target's `filename` in `target_popsin` or `target_popbin` sets the base
name. Both Milky Way modes use this name without a metallicity suffix (e.g.
`BH.parquet`). Runs without an environment and `cosmos` runs add a suffix
for each metallicity (e.g. `BH_Z002.parquet` for `Z=0.02`). To keep separate
Milky Way runs in the same output directory, give their targets different
base names.

## 🏗️ Project Structure

```text
POPKIN/
├── src/popkin/
│   ├── config/              # user configuration, paths, logging, output manager
│   ├── drivers/             # sse, bse, popsin, and popbin entry points
│   ├── stars/               # single-star and binary-star evolution physics
│   ├── galaxies/            # Milky Way model and planned external-galaxy modules
│   ├── kinematics/          # orbit integration and astrometry utilities
│   ├── binding_energy/      # common-envelope binding-energy prescriptions
│   ├── metallicity/         # metallicity-dependent stellar fitting coefficients
│   ├── physics/             # reusable physics relations
│   ├── observables/         # GW, accretion, microlensing, and survey utilities
│   ├── constants.py         # physical constants and structured output dtypes
│   └── utils.py             # shared utility functions
├── tests/                   # development tests and validation scripts
├── work_template/           # user workspace template
├── environment.yml
├── pyproject.toml
└── README.md
```

## 🔭 Observables and Post-processing

Current observable and post-processing modules include:

- `observables/gravitational_waves.py`: LISA SNR estimates for compact binaries
  and helpers for selecting sources above a precomputed SNR threshold.
- `observables/isolated_bh_accretion.py`: post-processing summaries for
  isolated black holes accreting from different ISM phases.
- `observables/microlensing.py`: compact-lens microlensing quantities, including
  relative proper motion, angular Einstein radius, Einstein crossing time, and
  event-rate weights.
- `observables/survey_selection.py`: shared flux, luminosity, and threshold
  selection utilities.
- `observables/xray_binaries.py`: basic luminosity, flux, and candidate-selection
  helpers for X-ray binaries and related accreting systems.
- `observables/electromagnetic_transients.py`: lightweight event-selection and
  compact-merger classification utilities.

The X-ray binary and electromagnetic-transient modules are intentionally
lightweight at this stage. More detailed prescriptions for duty cycles, spectral
states, beaming, ejecta properties, light curves, and survey-specific selection
functions can be added in future versions.

## 🛠️ Development Notes

POPKIN uses Numba conditionally. If `jit_enabled = True`, the stellar-evolution
classes are compiled before large population-synthesis calculations. On
Unix-like systems, the population-synthesis drivers use the `fork`
multiprocessing start method so worker processes can inherit warmed-up compiled
state through copy-on-write memory sharing.

Binary population synthesis can generate very large catalogues. Prefer selecting
only the columns needed for a scientific application and use program-specific
source-selection criteria to keep outputs manageable.

## 🧪 Testing and Validation

Run the automated regression tests from the repository root with:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m unittest -v tests/*/test_*.py
```

The Milky Way birth-integration tests need Agama and galpy and skip when either
is unavailable. Figure-generation and calibration scripts are run separately;
they may need the optional plotting dependency and may write figures or
diagnostic files. See [`tests/README.md`](tests/README.md) and the
[Milky Way figure guide](tests/test_galaxies/README.md).

## 📝 Citation

If you use POPKIN in a publication, please cite the following paper, which
describes the framework and its first application:

```bibtex
@ARTICLE{He2026POPKIN,
       author = {{He}, Jian-Guo and {Shao}, Yong and {Nie}, Yu-Dong and
                 {Wang}, Gui-Yu and {Xu}, Xiao-Tian and {Wang}, Chen and
                 {Xu}, Xiao-Jie and {Li}, Xiang-Dong},
        title = "{A Census of Stellar-mass Black Holes in the Milky Way with POPKIN. I. Isolated Black Holes}",
      journal = {arXiv e-prints},
     keywords = {Astrophysics of Galaxies, High Energy Astrophysical Phenomena, Solar and Stellar Astrophysics},
         year = 2026,
        month = sep,
          eid = {arXiv:2609.29211},
        pages = {arXiv:2609.29211},
 archivePrefix = {arXiv},
       eprint = {2609.29211},
 primaryClass = {astro-ph.GA},
          url = {https://arxiv.org/abs/2609.29211},
      adsurl = {https://ui.adsabs.harvard.edu/abs/2026arXiv260929211H},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```

For the underlying BSE framework, cite:

```bibtex
@ARTICLE{Hurley2002,
       author = {{Hurley}, Jarrod R. and {Tout}, Christopher A. and {Pols}, Onno R.},
        title = "{Evolution of binary stars and the effect of tides on binary populations}",
      journal = {\mnras},
     keywords = {METHODS: ANALYTICAL, METHODS: STATISTICAL, BINARIES: GENERAL, STARS: EVOLUTION, STARS: VARIABLES: OTHER, GALAXIES: STELLAR CONTENT, Astrophysics},
         year = 2002,
        month = feb,
       volume = {329},
       number = {4},
        pages = {897-928},
          doi = {10.1046/j.1365-8711.2002.05038.x},
archivePrefix = {arXiv},
       eprint = {astro-ph/0201220},
 primaryClass = {astro-ph},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2002MNRAS.329..897H},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```

Please also cite the relevant physical prescriptions and third-party packages
used in a given calculation, such as `NumPy`, `SciPy`, `Astropy`, `Numba`,
`galpy`, and `LEGWORK`, where appropriate.

## 📄 License

POPKIN is released under the MIT License. See `LICENSE` for the license text.

## 📬 Contact

Maintainer: Jianguo He (`hejg@smail.nju.edu.cn`)

Repository: https://github.com/JianguoHe/POPKIN

Issue tracker: https://github.com/JianguoHe/POPKIN/issues

The paper citation will be updated with the journal reference and DOI when available.
