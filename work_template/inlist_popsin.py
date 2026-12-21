# inlist_popsin.py - single-star population synthesis configuration
# Edit this file to customize popsin parameters.
# For detailed descriptions and defaults, see src/popkin/config/controls_default.py.


# ==================================================================================================================
#                        Initial parameter-space sampling for single-star population synthesis
# ==================================================================================================================

# Number of single-star mass grid points.
n_grid_popsin = 10000

# Stellar mass range [unit: M_sun].
m_range = (0.1, 150.0)


# ==================================================================================================================
#                                  Target objects for single-star population synthesis
# ==================================================================================================================

# Target source list.
target_popsin = [
    {
      'filename': "BH",
      'star': "type == 'BH'",
      'events': []
    },
]

# Available target types:
#   Hydrogen-rich stars: MS, HG, GB, CHeB, EAGB, TPAGB
#   Helium-rich stars: HeMS, HeHG, HeGB
#   Compact objects: HeWD, COWD, ONeWD, NS, BH
#   Massless remnant: massless


# ==================================================================================================================
#                                Evolution output for single-star population synthesis
# ==================================================================================================================

# popsin_data_dir = '~/'

# Base columns independent of the population environment.
# Milky Way and cosmos output both include Z_birth (sampled) and Z (used for evolution).
# Environment columns are configured through population_environment_columns in inlist.py.
popsin_output_columns = [
    'index', 'time', 'type', 'mass', 'M_core', 'R', 'L',
    'event', 'weight', 'dt', 'Z', 'v_kick_x', 'v_kick_y', 'v_kick_z',
]

# Whether to simplify output.
# simplify_output = True

# Output format: ['parquet', 'csv', 'hdf5', 'npy'].
# output_format = 'parquet'

# Number of significant digits retained in output.
# output_precision = 6
