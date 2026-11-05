# inlist.py - user configuration file
# Edit this file to customize global POPKIN parameters.
# For detailed descriptions and defaults, see src/popkin/config/controls_default.py.


# ==================================================================================================================
#                                              Program runtime configuration
# ==================================================================================================================

# Evolution program:
#   - 'sse':     single-star evolution
#   - 'bse':     binary-star evolution
#   - 'popsin':  single-star population synthesis
#   - 'popbin':  binary-star population synthesis
program = 'sse'

# Whether to enable numba JIT acceleration. Recommended mainly for popbin.
jit_enabled = False

# Number of worker processes. Used only by population synthesis drivers.
parallel = 4


# ==================================================================================================================
#                                                    Stellar metallicity
# ==================================================================================================================

# Metallicity for single/binary star evolution and population synthesis with constant metallicity model
Z = 0.02

# Metallicity model for population synthesis:
#   - 'constant':   fixed metallicity
#   - 'enrichment': enrichment metallicity list
metallicity_model = 'constant'

# Metallicity range for population synthesis (enrichment model)
Z_list = [
    # 0.03,
    0.01, 0.02, 0.03,
    0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009,
    0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.0007, 0.0008, 0.0009
]


# ==================================================================================================================
#                                             Stellar population models
# ==================================================================================================================

# Initial mass function. Options: 'kroupa2002', 'kroupa1993', 'weisz2015'.
imf_scheme = 'kroupa2002'

# Binary system fraction: a number in [0, 1] or 'haaften2013'.
binary_fraction = 'haaften2013'


# ==================================================================================================================
#                                               Population environment
# ==================================================================================================================

# Environment for the evolved stellar population. Options: None, 'milky_way', 'cosmos'.
# 'cosmos' saves evolution tracks; cosmological rates are calculated in post-processing.
population_environment = 'milky_way'


# ==================================================================================================================
#                                             Orbit integration configuration
# ==================================================================================================================

# Whether to enable Galactic orbit integration.
enable_orbital_integration = False


# ==================================================================================================================
#                                      Gravitational wave calculation configuration
# ==================================================================================================================

# Whether to calculate gravitational-wave SNR for double compact objects.
calculate_gw_snr = False


# ==================================================================================================================
#                                      Initial conditions for stellar evolution
# ==================================================================================================================

# Initial stellar spin model:
# 'fitting' (single and binary stars), 'spin-orbit-resonance' (binaries only).
ini_spin_scheme = 'fitting'


# ==================================================================================================================
#                                Initial parameter-space sampling for population synthesis
# ==================================================================================================================

# Shared by popsin and popbin; program-specific inlists may override these values.
# 'grid': fixed coordinate points; 'jitter': one random coordinate point per cell.
parameter_space_sampling_method = 'grid'

# Controls jitter point placement and random binary eccentricities.
# Use a non-negative integer for reproducibility, or None for fresh random draws.
parameter_space_random_seed = 1


# ==================================================================================================================
#                                                   Supernovae
# ==================================================================================================================

# Core-collapse supernova remnant prescription ('fryer2012_rapid', 'fryer2012_delayed', 'mandel2020', 'maltsev2025').
ccsn_remnant_prescription = 'maltsev2025'

# Fallback fraction used by the Maltsev remnant prescription.
ccsn_remnant_maltsev_fallback = 0.5

# Natal-kick prescription for CCSNe ('zero', 'maxwellian', 'lognormal', 'mandel2020').
ccsn_kick_prescription = 'maxwellian'


# ==================================================================================================================
#                                                     Wind parameters
# ==================================================================================================================

# Wind mass loss model ('hurley2000', 'belczynski2010', 'merritt2026')
wind_model = 'merritt2026'


# ==================================================================================================================
#                                                Mass transfer parameters
# ==================================================================================================================

# Mass accretion model ('rotation dependent', 'half accretion', 'thermal equilibrium').
mass_accretion_model = 'rotation dependent'


# ==================================================================================================================
#                                              Common envelope parameters
# ==================================================================================================================

# Common-envelope ejection efficiency.
ce_alpha = 1.0

# Binding-energy parameter model ('xl2010', 'wjl2016').
ce_lambda_prescription = 'xl2010'
