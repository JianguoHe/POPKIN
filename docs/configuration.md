# Configuring a run

Copy the [four-mode template](../work_template/run.py) and set `MODE` near the
top. You can override it for one run with `python run.py popbin`. Only the
chosen program is constructed. For a small grid, try this script or a
[runnable example](../examples/README.md).
The file can live anywhere in a Python environment with POPKIN installed.

```python
from pathlib import Path
from popkin import POPBINConfig, run

config = POPBINConfig(
    jit_enabled=False,
    environment=None,
    metallicity=0.02,
    n_grid=3,
    m1_range=(5.0, 30.0),
    m2_range=(0.5, 20.0),
    sampling_seed=11,
    parallel=2,
    max_evolution_time=120.0,
    targets=[{"filename": "binaries", "binary": "bound"}],
)

if __name__ == "__main__":
    output = run(config, workspace=Path(__file__).resolve().parent)
    print(output)
```

The example saves a Parquet dataset at `data/popbin/binaries_Z002.parquet`.
The small grid illustrates the workflow. Check convergence before using
a grid for population estimates.

## Choosing a calculation

| Class | Input fields | Units and interpretation |
| --- | --- | --- |
| `SSEConfig` | `mass`, `metallicity`, `star_type`, `index` | Solar masses, metal mass fraction, initial type code and random seed |
| `BSEConfig` | `m1`, `m2`, `metallicity`, `period` or `sep`, `ecc`, `type1`, `type2`, `index` | Masses in solar masses. Supply exactly one orbit size in days or solar radii. |
| `POPSINConfig` | `m_range`, `n_grid` | Initial mass interval and number of cells |
| `POPBINConfig` | `m1_range`, `m2_range`, `n_grid`, `log10_period_range` or `sep_range` | Primary and orbital grid sizes equal `n_grid`. The companion grid depends on primary mass. |

All four accept `data_dir`, `max_evolution_time`, `max_evolution_steps`,
`output_columns`, `output_precision` and `evolution`. The defaults allow
13,000 Myr and 20,000 saved steps. For individual binaries, set
`star_output_columns` for the two component CSV files.

### Starting at an evolved phase

`SSEConfig.star_type` and `BSEConfig.type1` / `type2` use the same codes.

| Code | Starting model |
| --- | --- |
| 0, 1 | Hydrogen main sequence. The mass and metallicity determine the MS subtype. |
| 2, 3, 4 | Hertzsprung gap, first giant branch, core helium burning |
| 5, 6 | Early AGB, thermally pulsing AGB |
| 7, 8, 9 | Helium main sequence, helium Hertzsprung gap, helium giant branch |
| 10, 11, 12 | He, CO, ONe white dwarf |
| 13, 14 | Neutron star, black hole |

For example, `SSEConfig(mass=3., metallicity=0.02, star_type=3)`
starts at the base of the giant branch. Output time starts at zero
and measures elapsed Myr from that point. The input mass sets both
the current mass and the initial track mass. No earlier wind loss,
mass transfer or spin history is reconstructed. In a binary the two
starting phases are independent and do not imply coeval progenitors.
To model coeval evolution from birth, start both stars on the MS.
If a track skips the requested giant phase, initialization reports
an error in the run summary and failure CSV.

### Choosing JIT compilation

Set `jit_enabled` directly on the program configuration. You can reuse the
same `EvolutionConfig` for the physical prescriptions in every mode.

| Program | Default `jit_enabled` | When to change it |
| --- | --- | --- |
| SSE, BSE | `False` | Enable for many tracks in the same Python process. |
| POPSIN, POPBIN | `True` | Disable for small tests to skip the initial compilation. |

For example, `POPSINConfig(jit_enabled=False, n_grid=20, environment=None, metallicity=0.02)`
runs a small fixed-metallicity grid. The first log line records the JIT setting.
Each invocation of `python run.py` starts a fresh process.

## Find where a parameter goes

Use the [alphabetical index](parameters/index.md) or open
[the searchable reference](parameters/index.html) locally. Filter by
calculation and placement, then select a field to see its example.
Each location in the reference corresponds to a keyword in a run script.

```python
import popkin

popkin.describe("max_evolution_time")
popkin.describe("jit_enabled", mode="popbin")
popkin.describe("ce_alpha", mode="bse")
popkin.describe("ccsn_remnant_prescription")
popkin.describe("fryer2012_rapid")
popkin.describe("n_grid", mode="popbin")
popkin.search("wind")
popkin.search(mode="popsin")
```

`describe` prints the declaring class, available modes, type, default,
units where applicable, constraints and a constructor example. The
optional `mode` accepts a program name or its class. A keyword can have
several definitions. For example, `n_grid` defaults to 10,000 for POPSIN
and 50 for POPBIN. Omitting `mode` shows both.

### Understand a model choice

Use `popkin.describe("ccsn_remnant_prescription")` to compare all four
[remnant prescriptions](parameters/evolution.md#ccsn_remnant_prescription).
To look up a value directly, use `popkin.describe("fryer2012_rapid")`.
The rapid and delayed models refer to the onset of a supernova explosion
after core bounce. Both use fits to estimate the final remnant mass.
The natal kick is controlled separately by `ccsn_kick_prescription`.

When an option belongs to several parameters, the lookup shows each use.
For example, `popkin.describe("mandel2020")` explains remnant formation
and natal kicks separately. In the offline reference, select a value
to update the Python example for the active calculation.

`search` lists parameter paths. A bare keyword belongs on the outer
configuration. POPSIN and POPBIN accept inherited fields like `environment`
directly. The selected class supplies `program` automatically. A path starting
with `evolution.` goes inside `EvolutionConfig`, and `milky_way.` goes inside
`MilkyWayConfig`. For example, a limit on total duration and a limit
on an individual compact-star step have different scopes.

```python
from popkin import POPBINConfig, EvolutionConfig

config = POPBINConfig(
    max_evolution_time=13000.0,
    evolution=EvolutionConfig(compact_star_max_timestep=100.0),
)
```

You can also query an installed package without a Python session.

```bash
python -m popkin describe max_evolution_time
python -m popkin describe fryer2012_rapid
python -m popkin describe n_grid --mode popbin
python -m popkin search kick
python -m popkin search --mode bse
```

The [parameter declarations](../src/popkin/config/controls_default.py)
define the accepted keywords. The [model tables](../src/popkin/config/model_defaults.py)
include internal calibration constants. Use the documented override
dictionaries for individual Galactic model settings. The
[output definitions](../src/popkin/config/output_defaults.py) list column
units and default selections.

## Population settings

| `environment` | Example `metallicity` | Default when omitted |
| --- | --- | --- |
| `None` | `0.02` or `[0.002, 0.02]` | `[0.01, 0.02, 0.03]` |
| `"milky_way"` (default) | `(0.002, 0.003)` | `(0.0001, 0.06)` |
| `"cosmos"` | `(0.001, 0.02)` | `(0.0001, 0.03)` |

A list gives separate grid passes. A tuple specifies a continuous
birth interval. Continuous runs report `Z_birth` and the fit-limited `Z`.
Cosmic runs also report `metallicity_pdf` for event-rate reweighting.

Set `sampling_method="jitter"` for one draw inside each cell, or `"grid"`
for fixed coordinates. The default `sampling_seed=1` makes the draws
repeatable for a fixed configuration. Set `sampling_seed=None` for fresh draws.
For binaries, `binary_orbit_scheme="sana2012"` uses `log10_period_range`
with periods in days. The `"hurley2002"` scheme uses `sep_range` in solar radii.

Milky Way settings belong inside `milky_way=MilkyWayConfig(...)`. This is where
you set the star-formation history, birth-radius fractions, chemistry, qDF,
bulge model and orbit options. An SFR replacement supplies all 13 age bins for
one sequence. A radial override supplies seven fractions for each selected
sequence and age window. Unspecified sequences and windows keep their defaults.

```python
from popkin import MilkyWayConfig, POPSINConfig

config = POPSINConfig(
    environment="milky_way",
    milky_way=MilkyWayConfig(
        disk_star_formation_rate={"low_alpha_disk": (1.9,) + (0.5,) * 12},
        birth_radial_fractions={"low_alpha_disk": {
            (0.0, 1.0): (.05, .10, .35, .25, .15, .07, .03),
        }},
        galactic_columns=["origin", "tau_min", "tau_max", "ini_rho"],
    ),
)
```

Use `milky_way.enable_orbital_integration=True` to add the selected orbit
quantities from `milky_way.orbit_columns`. The [Milky Way example](../examples/milky_way/run.py)
shows additional chemistry and evolving-background settings. Only Galactic
binary runs support `enable_gw_snr`.

### Targets and columns

Each target is a dictionary with a unique base `filename`. A target with
only a filename accepts all eligible rows. Single-star targets can use
`star` and an `events` list. Binary targets can use `star1`, `star2`,
`binary` and an `events` dictionary. The two component assignments are
tested in both orders.

```python
targets = [
    {"filename": "BH", "star1": "type == 'BH'"},
    {"filename": "bound_NS", "star1": "type == 'NS'", "binary": "bound"},
]
```

Filters are Python expressions over labelled track columns. Use parentheses
with `&`, `|` and `~`. Only run trusted expressions. With
`simplify_output=True`, each selected system also retains its initial row,
type changes and events. Reapply the scientific selection before counting
objects. For Galactic counts use `num` on the relevant rows.

For `POPSINConfig`, `output_columns` is a list. For `POPBINConfig`, it is
a dictionary with a `binary` list and optional `star1` and `star2` lists.
See the [binary grid example](../examples/popbin/run.py) for field names.
`output_format` accepts `"parquet"`, `"csv"`, `"hdf5"` or `"npy"`.

## Run records

All four modes write records automatically under the workspace's `logs/`.
The public call still returns the output directory. Before population JIT
warm-up and catalogue cleanup, POPKIN checks the chosen grid, targets, fields
and required packages. The console shows the grid size multiplied by the
number of metallicity batches. For filters with calls or indexing, some
checks must wait until the expression runs on a real track.

| File | What to check |
| --- | --- |
| `popkin.log` | Run ID, progress, timing, warnings and fatal errors |
| `run_config.json` | Effective `config` including defaults and resolved paths, plus `software` versions and Git information when available |
| `run_summary.json` | Status, timings, counts, failed weight and per-target row counts for each batch |
| `failed_systems.csv` | One row per failed system, created only if a failure occurs |

Start with the summary when a catalogue is empty.

| Status | Meaning |
| --- | --- |
| `completed` | All tracks completed and the requested output was written. |
| `no_matches` | Every population track completed but none met the selection. |
| `partial` | Some systems failed. Check the CSV before using the remaining sample. |
| `failed` | All systems failed or a run-level error stopped the calculation. Inspect `error` and the log. |
| `running` | The final summary has yet to be written. A forcibly terminated process can leave this status behind. |

When only some tracks hit the step limit and all others finish normally,
the summary uses `INFO` and retains the `partial` status and failure CSV.
Evolution and postprocessing errors or a failed run still trigger a warning.

For example, to check a population run from the workspace directory,

```python
import json
from pathlib import Path

summary = json.loads(Path("logs/run_summary.json").read_text())
print(summary["status"], summary["matched_systems"], summary["output_rows"])
for batch in summary["batches"]:
    print(batch["label"], batch["failed_weight"], batch["outputs"])
```

Each fixed metallicity repeats the grid. Within a batch, a system counts
once toward `matched_systems` even if it meets several targets. Each target
has its own count. `output_rows` includes all rows written to all files,
including retained history and the three BSE tables. A match can precede
an orbit failure. Use the per-file row counts to check what was saved.

`successful_evolutions` counts tracks that saved the requested endpoint,
including those with a later counting or orbit failure. Evolution errors,
step limits and postprocessing failures are separate categories.
`failed_weight` and `initial_weight` are grid weights for that metallicity
batch. For Galactic present-day counts, apply the scientific selection
and sum `num` in the catalogue.

The failure CSV records the track index, mass and orbit inputs, birth
and stellar-fit metallicities, weight, stage, reason and step counter.
`time_myr` is the internal clock. The last saved state can be earlier,
so compare `last_saved_time_myr` with `end_time_myr`. SSE and BSE retain
the available rows of a truncated track. Population runs skip that system.
Run-level exceptions still propagate to the caller.

`systems_per_second` uses `processed_systems / seconds.processing`. In a
population run this covers the worker pool, including selection, orbits
and queue waits. Sampling, explicit JIT warm-up, writer startup and
shutdown (`output`), and file merging are timed separately. Single-track
JIT is lazy and has no explicit warm-up. The two `*_worker_sum` durations
add elapsed times across workers and can exceed wall time. Use
`seconds.total` for the whole run.

The parent process prepares the Milky Way birth sampler before starting
the `parallel` evolution workers. Agama can use OpenMP threads during that
preparation. When comparing sampling times, check `software.thread_env`
in `run_config.json`. It records the OpenMP and OpenBLAS thread settings.
A null value means the environment variable was unset.

For a fresh random draw, `sampling_seed=None` generates a concrete seed
in `run_config.json`. Copy that integer into your configuration to repeat
the sampling. Track randomness uses `index`. Compare parallel output by
index within a batch because file order can vary. The JSON is a record
of the run. Age-window keys are strings such as `"(0.0, 1.0)"`, and custom
callables are identified by name. Keep their Python definitions and any
uncommitted source changes alongside your research inputs.

Reusing a workspace moves earlier JSON and failure records to a dated
subdirectory of `logs/history/`. The text log appends across runs. Keep
separate workspaces for concurrent runs and separate output paths to
preserve the catalogues themselves.

## Exploring several configurations

Use distinct output paths to keep previous results. Reusing a directory
and target base name replaces earlier catalogues for that name. Paths
are relative to `workspace` unless absolute. Omitting `workspace` uses
the current directory. Logs go to `logs/popkin.log` under the workspace.

```python
from dataclasses import replace
from popkin import EvolutionConfig, SSEConfig, run

settings = SSEConfig(metallicity=0.02, evolution=EvolutionConfig(wind_model="hurley2000"))
for mass in (10.0, 20.0):
    run(replace(settings, mass=mass, data_dir=f"data/mass_{mass:g}"))
```

Runs in the same Python process must use the same `EvolutionConfig` values
and `jit_enabled` setting. Directly importing a stellar class first binds the
default physics with JIT off. To change either choice, start a fresh process
and call `run` before importing the stellar classes.
