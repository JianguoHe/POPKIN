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
