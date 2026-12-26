# POPKIN architecture

The workspace selects a calculation. The drivers combine independent physics
models and arrange the output. A model can also be used directly from Python.

## Running a calculation

```text
run.py
    └── popkin.run(config, workspace=...)
        ├── runtime/logger.py         attach run-specific log handlers
        ├── runtime/report.py         run status, software, inputs and counts
        ├── drivers/_preflight.py     check requests and prepare population draws
        ├── config/stellar.py         bind physics and JIT before loading a kernel
        └── drivers/
            ├── sse.py, bse.py        individual tracks
            └── popsin.py, popbin.py
                ├── _population.py   batches and target catalogues
                ├── _environment.py  birth samples and track metadata
                ├── runtime/parallel.py   indexed worker tasks
                └── io/output_manager.py  writer processes and final merge
```

This is a call diagram. All module paths are relative to `src/popkin/`.
The public function in `drivers/workspace.py` resolves the output directory,
selects a driver by configuration type and returns the result path.
It leaves the working directory, Python search path and root logger unchanged.

### Two configuration lifetimes

- **Per run.** `config/controls_default.py` declares the keyword-only configurations.
  Each instance receives its own default mutable values. The run function
  resolves paths on a copy. Initial conditions, integration duration, step
  limits, grid settings, targets and output choices can vary between calls.
- **Per process.** `config/stellar.py` binds the program's `jit_enabled` flag
  and its `EvolutionConfig` together before the first kernel loads.
  `stars/_parameters.py` exposes the physical values to the compiled classes.
  `runtime/jit.py` uses the flag for decorators and population warm-up.
  Direct model imports bind default physics with JIT off.
  A later request for different physics or JIT raises an error before writing
  outputs. Start another interpreter for that calculation.

See [Configuring a run](configuration.md) for the public API and a parameter scan.

## Population synthesis

1. Preflight checks columns, target expressions, required packages and the
   metallicity plan. It builds a weighted initial grid with
   `StellarPopulationModel`. The last column contains the initial probability
   weight. The parent process prepares environmental draws once with a
   separate random stream.
2. `drivers/_population.py` reuses these arrays across metallicities. The
   selected driver supplies its evolution function and JIT warm-up routine.
3. `PopulationBatch` holds the run settings, grid, birth arrays, metallicity,
   targets and queues. The worker initializer receives the task once. Each
   pool job passes a range of grid indices. Writers and workers use the same local
   `fork` context, leaving the host application's start method alone.
4. Each worker resolves a `TrackBirth`, evolves the system, checks its endpoint
   and evaluates target conditions. POPSIN accounts for destroyed stars and
   requested transients. POPBIN matches both component assignments and can
   compute gravitational-wave signal-to-noise ratios.
5. Matched tracks receive their metadata and optional orbit history.
   Simplified catalogues keep the initial state, type transitions, event
   rows and each target's own matches. Full catalogues keep complete tracks.
6. Each task returns a small `TrackResult` to the parent. The parent counts
   outcomes, looks up initial conditions for failures and writes the failure
   CSV. The stellar integration loop has no logging or coordination work.
7. Workers finish flushing their queues before writers stop. The output
   manager merges batches only after a successful pool and writer shutdown.
   File row order can vary across parallel runs. Group by system index
   while preserving the order of rows within each track for comparisons.

### Environment contracts

| Environment | Birth information | Interpretation |
| --- | --- | --- |
| `None` | One fixed Z per grid pass | Separate catalogue for each configured Z |
| `cosmos` | Continuous birth Z and its proposal density | Reweight events in `Cosmos.event_rate` during analysis |
| `milky_way` | A single component, age window, birth Z and phase-space point per system | Forward steps in the assigned window contribute to present-day counts |

`population/metallicity.py` distinguishes the sampled `Z_birth` from the
clipped `Z` used for stellar fits. In the Galactic path,
`drivers/_galactic_births.py` handles the mass normalization and count
calculation. Age-window bounds are in Gyr, track times and `dt` in Myr,
and `rate` in inverse years. Thus `num = rate * dt * 1e6`.

## Parameter definitions and generated reference

A typed `parameter(...)` field on the owning class supplies the default,
description, unit, numerical limits or allowed names and optional example.
Declare named options as a mapping from each accepted value to
`Choice("Meaning in POPKIN", doi="…")`. The DOI is optional. The keys
provide the accepted values for validation, and the descriptions feed
the Python, terminal, Markdown and browser references.
Use `RunConfig` for all programs, `PopulationConfig` for both population
modes and `EvolutionConfig` for shared kernel settings. Put mode-specific
defaults on the corresponding concrete classes. Shared model tables and
column lists live in `model_defaults.py` and `output_defaults.py`.

`config/_fields.py` validates declared types and field constraints.
Keep relationships between multiple fields in the relevant class's
`__post_init__`. The underlying physical models validate detailed model
inputs. `config/reference.py` derives ownership and supported modes from
the same dataclass fields, grouping inherited fields and preserving
different definitions of the same name.

After changing a field, regenerate the [manual](parameters/index.md)
from the repository root in the editable POPKIN environment.

```bash
python -m scripts.generate_parameters
python -m scripts.generate_parameters --check
python -m pytest -q tests/test_drivers/test_parameters.py
```

The generator writes Markdown pages and a standalone HTML search page.
The regression suite checks their contents and constructs all documented
examples without starting a simulation.

## Where to make changes

| Change | Main implementation |
| --- | --- |
| Add a driver option | Declare the field once on its owning class in `config/controls_default.py` |
| Add a process-wide stellar prescription | Add it to `EvolutionConfig`, expose the scalar in `stars/_parameters.py` and import it in the kernel |
| Change an initial distribution or target filter | `population/` |
| Change the environment model | `galaxies/` or `cosmos/` |
| Connect an environment to population runs | `drivers/_environment.py`, the environment validation and the metallicity plan |
| Change a native stellar record or its labelled conversion | `tracks.py` |
| Add a catalogue format | `io/output_manager.py` |
| Change orbital or observational calculations | `kinematics/` or `observables/` |

Stellar coefficient tables and binding-energy prescriptions live in
`stars/metallicity/` and `stars/binding_energy/`. Population metallicity
sampling and stellar fit limits live in `population/metallicity.py`.

Run the [regression suite](../tests/README.md) from the repository root.
[Galaxy validation and figure scripts](../validation/galaxies/README.md)
have separate inputs and reproduction commands.
