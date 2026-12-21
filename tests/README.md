# Tests and publication figures

Run the regression tests from the repository root in the POPKIN environment:

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m unittest -v tests/*/test_*.py
```

The Milky Way birth integration tests need both Agama and galpy and skip in
minimal environments where either is missing. The other scripts are run manually
to prepare figures or reproduce input tables.

The figure scripts require Matplotlib. Install the optional plotting extra from
the repository root with `python -m pip install -e ".[plots]"` if it is not
already available in the environment.

See the [Milky Way tests and figures](test_galaxies/README.md) for each script's
inputs, outputs, and commands to reproduce the publication figures.
