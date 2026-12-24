# Scientific validation

These scripts reproduce model inputs, comparisons and publication figures.
Run them separately from pytest, from the repository root in the POPKIN
environment. For plotting, install `python -m pip install -e ".[plots]"`.
Some calibration scripts require external observations or local orbit files.

| Area | Starting point |
| --- | --- |
| Galactic model | [Calibration data and figure guide](galaxies/README.md) |
| Stellar evolution | [HR diagram](evolve/plot_hrd.py), [remnant types](evolve/plot_remnant_type.py), [stellar mass relation](evolve/plot_stellar_mass_relation.py) |
| Initial distributions | [Multiplicity fractions](population/plot_multiplicity_fraction_comparison.py) |
| Cosmic enrichment | [Metallicity distribution](cosmos/Metallicity_Distribution.py) |

The galaxy reference tables live under `galaxies/data/`. Intermediate
orbit catalogues in `galaxies/qdf_results/` are local and ignored by Git.
The [automated tests](../tests/README.md) can be run without regenerating
these catalogues.
