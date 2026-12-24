# Runnable calculations

Each example contains a single editable Python file. Copy one directory
before experimenting so its results stay separate from the source tree.

```bash
cp -R examples/popsin work_remnants
python work_remnants/run.py
```

| Example | What it demonstrates | Output inside the copied directory |
| --- | --- | --- |
| [sse](sse/run.py) | Three metallicities at fixed initial mass | `data/Z_*/star.csv` |
| [bse](bse/run.py) | Period, component masses and common-envelope efficiency | `data/bse/binary.csv`, `star1.csv`, `star2.csv` |
| [popsin](popsin/run.py) | A neutron-star and black-hole filter at two Z values | `data/popsin/remnants_Z*.csv` |
| [popbin](popbin/run.py) | Binary grid with selected columns from each star | `data/popbin/binaries_Z002.parquet/` |
| [cosmos](cosmos/run.py) | Continuous birth metallicity and proposal density | `data/popbin/cosmic_binaries.npy` |
| [milky_way](milky_way/run.py) | Birth sampling and orbits in the evolving Galactic field | `data/popsin/galactic_stars.csv` |

Use a fresh interpreter for each script. These small population examples
set `jit_enabled=False` to skip compilation. Omit that override for the
standard POPSIN and POPBIN setting on larger grids. The Galactic example requires
Agama and galpy with its C extension. Preparing the Galactic sampler can
take longer than evolving these small grids. Population examples use
the Unix `fork` multiprocessing context. Their sample sizes are for checking
the workflow. Increase the grid resolution and check convergence before
drawing scientific conclusions.

For the binary grid, read the Parquet dataset directory directly.

```python
import pandas as pd

tracks = pd.read_parquet("examples/popbin/data/popbin/binaries_Z002.parquet")
print(tracks.groupby("index").size())
```

If you copied the example, replace `examples/popbin` with your workspace path.
See the [configuration guide](../docs/configuration.md) for the meaning of
the selected rows and how to change the calculation.
