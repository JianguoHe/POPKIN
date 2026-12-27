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

> This guide describes the development checkout and its Python configuration
> API. When reproducing a published calculation, use the matching revision
> of the code and its documentation.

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

The evolving Milky Way reference uses the following options. The
[Galactic example](examples/milky_way/run.py) demonstrates the background
with the optional bar and spiral switched off.

```python
from popkin import MilkyWayConfig, POPBINConfig

config = POPBINConfig(
    environment="milky_way",
    milky_way=MilkyWayConfig(
        enable_orbital_integration=True,
        enable_evolving_background=True,
        enable_smbh=False,
        enable_bar=True,
        enable_spiral=True,
    ),
)
```

The default early disk mass and halo amplitude are 45% and 65% of their
present values at 12 Gyr lookback. The default qDF vertical velocity scales
were selected against present-day disk heights with the evolving model;
the youngest low-alpha window is unchanged. See the
[calibration and reproduction notes](validation/galaxies/Milky_Way_Time_Dependent_Model.md).

The `milky_way=MilkyWayConfig(...)` field holds SFH, birth-radius, chemistry,
qDF, bulge, output-column and orbit settings. Model dictionaries accept
partial overrides. See the [population parameter reference](docs/parameters/population.md)
and the [Milky Way parameter reference](docs/parameters/milkyway.md).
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
if `milky_way.enable_smbh` is on. Time-dependent orbit integration requires `galpy` with
its C extension (tested with 1.12.1).

The separate old central birth tracer is controlled by
`milky_way.bulge_transfer_fraction` (default `0.5`): it takes that fraction of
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

Clone the development branch to follow this guide.

```bash
git clone https://github.com/JianguoHe/POPKIN.git POPKIN
```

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

Choose one [example](examples/README.md) and copy its directory. This small
binary population calculation uses a fixed metallicity and two workers.

```bash
cp -R examples/popbin work_binaries
python work_binaries/run.py
```

Edit `work_binaries/run.py` to change the calculation. The example writes
`data/popbin/binaries_Z002.parquet` and `logs/popkin.log` inside the copy.
For all four modes in one file, copy [work_template/run.py](work_template/run.py)
into your working directory. Run `python run.py` for the default single star,
or choose a mode with `python run.py bse`, `python run.py popsin` or
`python run.py popbin`. The population sections use Milky Way births and
select black holes. The file also gives settings for a small fixed-Z test.

## ⚙️ Configuration Model

**Where does a parameter go?** Open the [parameter index](docs/parameters/index.md)
or open [the searchable reference](docs/parameters/index.html) locally.
Look up a keyword from the terminal without starting a simulation.

```bash
python -m popkin describe max_evolution_time
python -m popkin describe fryer2012_rapid
python -m popkin describe n_grid --mode popbin
python -m popkin describe jit_enabled --mode popsin
python -m popkin search wind
```

`max_evolution_time` goes directly on any of the four run classes.
`wind_model` belongs inside `evolution=EvolutionConfig(...)`.
In Python, use `popkin.describe("wind_model")` or `popkin.search("wind")`.
Look up a model by its value with `popkin.describe("fryer2012_rapid")`
or compare the [four remnant prescriptions](docs/parameters/evolution.md#ccsn_remnant_prescription).

One Python file defines a calculation. Choose a configuration class, supply
the parameters you want to change and pass the object to `run`. The returned
path points to the output directory.

```python
from popkin import BSEConfig, EvolutionConfig, run

config = BSEConfig(
    m1=20.0, m2=2.0, period=1000.0, metallicity=0.02,
    evolution=EvolutionConfig(ce_alpha=0.8),
)

if __name__ == "__main__":
    output = run(config, workspace="work_binary")
    print(output)
```

| Configuration | Calculation | Example |
| --- | --- | --- |
| `SSEConfig` | One star | [Metallicity comparison](examples/sse/run.py) |
| `BSEConfig` | One binary | [Binary evolution](examples/bse/run.py) |
| `POPSINConfig` | Single-star population | [Remnants](examples/popsin/run.py) · [Galactic orbits](examples/milky_way/run.py) |
| `POPBINConfig` | Binary population | [Fixed Z](examples/popbin/run.py) · [Cosmic births](examples/cosmos/run.py) |

See the [configuration guide](docs/configuration.md) for defaults, target
filters, output columns and parameter scans. Stellar prescriptions and JIT
are fixed when the stellar kernels first load. Use a fresh process for
different `EvolutionConfig` values or a different `jit_enabled` setting.
Only run Python scripts you trust.

## 🧭 Running Modes

### Single-Star Evolution

Use `SSEConfig(mass=10.0, metallicity=0.02)` to evolve a ten-solar-mass star.

The underlying class can also be used directly:

```python
from popkin.stars.single_star import SingleStar

star = SingleStar(type=1, mass=10.0, Z=0.02, index=0)
star.evolve()
star_track = star.data
```

### Binary-Star Evolution

Use `BSEConfig(m1=20., m2=10., period=1000.)` for a binary with an initial
period of 1000 days. Alternatively, specify `sep` in solar radii.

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

Use `POPSINConfig` for single stars or `POPBINConfig` for binaries.

Both programs use `imf_scheme="kroupa2001"` by default. The slopes of
`dN/dM` are −1.3 and −2.3 with a break at 0.5 solar masses. Use the same
IMF, binary fraction and `binary_mass_ratio_scheme` in POPSIN and POPBIN
when combining their rates. All three determine the mass formed per system.

Both programs default to `binary_fraction = "offner2023"`. This is POPKIN's
fit to the total multiplicity fractions in Table 1 of Offner et al. (2023).
Systems with companions are represented as binaries. The fit extrapolates
above the highest mass bin, which ends at 50 solar masses. Set
`binary_fraction = "haaften2013"` to reproduce the previous prescription, or
use a number in `[0, 1]` for a constant fraction.

`popsin` samples single-star initial masses, and `popbin` samples the binary
initial parameter space. POPKIN applies the configured source-selection criteria,
writes batch outputs asynchronously, and merges a final catalogue for each run.

Both programs default to `sampling_method="jitter"`. Each draw follows the
model distribution within its logarithmic cell. The default
`sampling_seed=1` makes the draws repeatable for a given implementation.
Use `sampling_method="grid"` for fixed coordinates. The cell weights integrate
the IMF and system fractions together. A restricted companion or orbit range
keeps its probability relative to the full population.
See [sampling and weights](docs/configuration.md#sampling-and-weights).

Choose the mass-ratio, orbit and eccentricity laws separately in
[PopulationConfig](docs/parameters/population.md). The defaults are
`uniform`, `sana2012` and `zero`. For the
[joint binary model](docs/binary_initial_conditions.md) choose
`binary_mass_ratio_scheme="popkin2026"`, `binary_orbit_scheme="popkin2026"`
and `binary_ecc_scheme="moe2017"`. POPSIN ignores the orbit and eccentricity.

Set `n_grid`, `m1_range` and `q_range` on `POPBINConfig`. The latter selects
`q = M2/M1`, with default `(0., 1.)`. The grid also enforces the stellar
mass floor and model limits. Use `log10_period_range` for periods or
`sep_range` for the Hurley semi-major axis. Omit both to use the chosen
model's default interval. You can also [sample a single primary](docs/binary_initial_conditions.md#sampling-one-primary)
and inspect the conditional probabilities.

For stellar companions below q = 0.1 with Sana or POPKIN ratios, set
`binary_low_q_scheme="survey"` in both population programs. See the
[experimental calibration, assumptions and limitations](docs/low_q.md).
The default `"native"` retains the original distributions.

For `environment=None`, supply one Z or a list of Z values as `metallicity`.
The default runs the full grid at Z = 0.01, 0.02 and 0.03. The `"cosmos"`
and `"milky_way"` environments use a continuous interval. The respective
defaults are `(0.0001, 0.03)` and `(0.0001, 0.06)`. Use
`metallicity=(0.002, 0.003)` to select a narrower interval.

Milky Way and cosmic POPSIN and POPBIN catalogues record `Z_birth` (the sampled birth
metallicity) and `Z` (the metallicity used in evolution, clipped to the
stellar fit range of 0.0001–0.03).

For Galactic binaries, set `enable_gw_snr=True` on `POPBINConfig` to calculate
compact-binary SNRs through LEGWORK. The default uses LISA, four years and
the Robson et al. foreground. For a
six-year run without the foreground, use
`gw_snr_parameters = {"t_obs_yr": 6.0, "confusion_noise": None}`. See the [GW settings](docs/parameters/popbin.md#gw_snr_parameters) for other LEGWORK options.

In Milky Way POPSIN and POPBIN, each system gets one birth component, age window,
metallicity, and initial phase-space point before evolution. The component
and window are drawn in proportion to the stellar mass formed within the
requested metallicity interval. Within that window, the sampler draws metallicity
and birth radius from their joint distribution. For the low-alpha disk at
0–1 Gyr, [M/H] at a fixed birth radius has a Gaussian scatter of 0.05 dex.
Its mean is zero at 8 kpc and decreases outward by 0.074 dex per kpc
with the default gradient. Older disk windows use
a Gaussian copula. The calibrated qDF supplies each disk's phase space at
the sampled radius, and the bulge uses its own tracer distribution.
Each system has one Galactic orbit history. Both drivers count forward steps
only in the assigned one-Gyr window `[tau_min, tau_max)`. `dt` remains the
original step duration in Myr, so `num = rate * dt * 1e6`.
The default Galactic output also records `tau_min` and `tau_max` in Gyr.
`max_evolution_time` must cover the oldest birth window with mass in the
chosen metallicity interval.

For Galactic counts, a track contributes zero after its last surviving
component disappears. An explicitly selected transient can still be
recorded at its original time with zero present-day weight.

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

A workspace contains a single `run.py` plus the `data/` and `logs/`
directories created during execution. The default output directory is
`data/<program>/`. Set `data_dir` to choose another location.

Check [the run report](docs/configuration.md#run-records) in `logs/run_summary.json`
if a catalogue is missing. The status distinguishes an empty selection from
incomplete tracks. Each run saves the effective inputs and software versions in
`logs/run_config.json`. Individual failures appear in `logs/failed_systems.csv`.

Select fields with `output_columns`. Population runs also accept
`output_format` with choices `"parquet"` (default), `"csv"`, `"hdf5"` and
`"npy"`. The output manager writes intermediate batches and merges them
after all workers finish. Individual evolution tracks are CSV files.

In the default stellar columns, `spin_ratio` follows `spin`. It gives
the angular velocity as a fraction of the surface Keplerian value.
For example, `spin_ratio >= 0.8` selects stars rotating at or above
80% of critical rotation. The fraction lies in [0, 1] and is zero for
a massless remnant. In POPBIN, select `spin_ratio` under `star1` or
`star2` to write `star1_spin_ratio` or `star2_spin_ratio`.

Each entry in `targets` needs a unique base
`filename`. Both `milky_way` and `cosmos` use that name directly, for example
`BH.parquet`. With `environment=None`, each metallicity gets
its own suffix, such as `BH_Z002.parquet` for `Z=0.02`. Use distinct output
directories or base names to keep previous results.

## 🏗️ Project Structure

```text
POPKIN/
├── src/popkin/
│   ├── config/              # parameter definitions, validation and lookup
│   ├── drivers/             # workspace entry point and simulation workflows
│   ├── runtime/             # logging, JIT and parallel execution
│   ├── io/                  # record selection, writers and catalogue merging
│   ├── stars/               # stellar and binary evolution
│   │   ├── binding_energy/  # common-envelope prescriptions and tables
│   │   └── metallicity/     # metallicity-dependent stellar coefficients
│   ├── population/          # distributions, sampling, metallicity and selection
│   ├── galaxies/            # Milky Way and experimental galaxy models
│   ├── cosmos/              # cosmic formation history and event rates
│   ├── kinematics/          # orbit integration, rotations and astrometry
│   ├── physics/             # reusable physics relations
│   ├── observables/         # GW, accretion, lensing, photometry and surveys
│   ├── constants.py         # physical constants and unit conversions
│   └── tracks.py            # evolution record types and conversions
├── docs/                    # configuration, parameter reference and architecture
├── scripts/                 # parameter manual generator
├── examples/                # small runnable calculations
├── tests/                   # automated regression tests
├── validation/              # physical calibration and research figures
├── work_template/           # user workspace template
├── environment.yml
├── pyproject.toml
└── README.md
```

See the [architecture guide](docs/architecture.md) for the driver workflow,
environment-specific outputs and module responsibilities.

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

Set `jit_enabled` directly on the program configuration. SSE and BSE default
to `False` to avoid compilation overhead for a single track. POPSIN and
POPBIN default to `True` to share compiled code across the grid. For a small
test, try `POPBINConfig(jit_enabled=False, environment=None, metallicity=0.02, n_grid=3)`.
With JIT enabled, population drivers warm up Numba before starting workers. On
Unix-like systems, the population-synthesis drivers use the `fork`
multiprocessing start method so worker processes can inherit warmed-up compiled
state through copy-on-write memory sharing.

Binary population synthesis can generate very large catalogues. Prefer selecting
only the columns needed for a scientific application and use program-specific
source-selection criteria to keep outputs manageable.

## 🧪 Testing and Validation

In the POPKIN environment, install the optional test dependencies and run
pytest from the repository root.

```bash
python -m pip install -e ".[test,photometry]"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m pytest -q
```

See the [test guide](tests/README.md) for focused runs and the
[validation guide](validation/README.md) for research scripts, calibration
data and figure reproduction.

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
