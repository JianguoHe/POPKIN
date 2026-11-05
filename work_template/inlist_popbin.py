# inlist_popbin.py - binary-star population synthesis configuration
# Edit this file to customize popbin parameters.
# For detailed descriptions and defaults, see src/popkin/config/controls_default.py.


# ==================================================================================================================
#                        Initial parameter-space sampling for binary-star population synthesis
# ==================================================================================================================

# Number of primary-mass and orbital grid points; maximum companion-grid size.
n_grid_popbin = 50

# Primary-star mass range [unit: M_sun].
m1_range = (5, 100.0)

# Secondary-star mass range [unit: M_sun].
m2_range = (0.1, 100.0)

# Log10 orbital-period range [unit: days].
# log10_P_range = (0.15, 5.5)

# Orbital-separation range [unit: R_sun].
# sep_range = (3.0, 10000.0)

# Initial binary mass-ratio distribution. Currently supports 'uniform'.
# binary_mass_ratio_scheme = 'uniform'

# Initial binary orbit model. Options: 'hurley2002', 'sana2012'.
# binary_orbit_scheme = 'sana2012'

# Initial binary eccentricity distribution. Options: 'zero', 'uniform', 'thermal'.
# binary_ecc_scheme = 'zero'


# ==================================================================================================================
#                                  Target objects for binary-star population synthesis
# ==================================================================================================================

target_popbin = [
    # Select all black-hole systems, including isolated black holes and BH binaries.
    {
      'filename': "BH",
      'star1': "type == 'BH'",
      'star2': "",
      'binary': "",
      'events': {}
    },
]


# Available target types:
#   Hydrogen-rich stars: MS, HG, GB, CHeB, EAGB, TPAGB
#   Helium-rich stars: HeMS, HeHG, HeGB
#   Compact objects: HeWD, COWD, ONeWD, NS, BH
#   Massless remnant: massless


# ==================================================================================================================
#                                Evolution output for binary-star population synthesis
# ==================================================================================================================

# popbin_data_dir = '~/'

# Base columns independent of the population environment.
# Environment columns are configured through population_environment_columns in inlist.py.
popbin_output_columns = {
    'binary': [
        'index', 'time', 'ecc', 'period', 'sep', 'type1', 'type2', 'm1', 'm2', 'mc1', 'mc2',
        'R1_div_RL1', 'R2_div_RL2', 'event', 'bound', 'state', 'weight', 'dt', 'Z',
        'v_offset_x', 'v_offset_y', 'v_offset_z',
        'v1_offset_x', 'v1_offset_y', 'v1_offset_z', 'v2_offset_x', 'v2_offset_y', 'v2_offset_z',
        'v1_kick_x', 'v1_kick_y', 'v1_kick_z', 'v2_kick_x', 'v2_kick_y', 'v2_kick_z',
    ],
    'star1': [],
    'star2': [],
}

# Whether to simplify output.
# simplify_output = True

# Output format: ['parquet', 'csv', 'hdf5', 'npy'].
# output_format = 'parquet'

# Number of significant digits retained in output.
# output_precision = 6
