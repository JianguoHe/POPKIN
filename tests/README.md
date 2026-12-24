# Automated tests

Use the POPKIN environment described in the [installation guide](../README.md).
The galaxy and orbit tests require galpy at collection time. Install Agama
and the optional photometry dependencies to exercise all features.

```bash
python -m pip install -e ".[test,photometry]"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m pytest -q
python -m pytest -q tests/test_drivers
python -m pytest -q -m "not integration"
python -m pytest -q -m integration
```

The default command includes all tests. The integration marker selects
the full Galactic sampler and the orbit test modules. The other tests
include stellar physics, configuration, selection, counts, photometry
and cosmological event rates.

Pytest collects both test functions and `unittest.TestCase` methods.
Keep new automated tests in `tests/test_*/test_*.py` and write generated
outputs to a temporary directory. The disk chemistry regression uses the
reference CSV files from [validation](../validation/galaxies/data/).
For manual calibration and publication plots, see the
[validation guide](../validation/README.md).

The parameter tests check that every constructor keyword is discoverable,
the example expressions construct the expected classes and the manual
matches the definitions. Regenerate it with `python -m scripts.generate_parameters`
after editing a field. See the [architecture guide](../docs/architecture.md).
