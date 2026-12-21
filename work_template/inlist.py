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

# Optional evolution limits for SSE, BSE, POPSIN, and POPBIN.
# max_evolution_time_myr = 13000.0  # Maximum duration, in Myr.
# max_evolution_steps = 20000      # Maximum number of steps.


# ==================================================================================================================
#                                                    Stellar metallicity
# ==================================================================================================================

# Metallicity for standalone single/binary evolution only.
Z = 0.02

# Metallicity configuration for population synthesis.
# The Milky Way requires a (Z_min, Z_max) tuple and draws birth Z continuously.
# Cosmos requires a (Z_min, Z_max) tuple and samples birth Z continuously.
# With population_environment=None, a scalar or list selects discrete tracks.
# metallicity_range_for_pop = {
#     'milky_way': (0.0001, 0.06),
#     'cosmos': (0.0001, 0.03),
#     None: [0.01, 0.02, 0.03],
# }


# ==================================================================================================================
#                                             Stellar population models
# ==================================================================================================================

# Initial mass function. Options: 'kroupa2002', 'kroupa1993', 'weisz2015'.
# imf_scheme = 'kroupa2002'

# Binary system fraction: 'offner2023', 'haaften2013', or a number in [0, 1].
binary_fraction = 'offner2023'

# Eccentricity distribution: 'zero' (circular), 'uniform', or 'thermal'.
# binary_ecc_scheme = 'zero'

# Orbital distribution: 'sana2012' (log period) or 'hurley2002' (separation).
# Choose the corresponding sampling range in inlist_popbin.py.
# binary_orbit_scheme = 'sana2012'


# ==================================================================================================================
#                                               Population environment
# ==================================================================================================================

# Environment for the evolved stellar population. Options: None, 'milky_way', 'cosmos'.
# 'cosmos' saves evolution tracks; cosmological rates are calculated in post-processing.
population_environment = 'milky_way'


# ==================================================================================================================
#                                               Galactic configuration
# ==================================================================================================================
# Fraction of total 12–13 Gyr high-alpha formed mass assigned to the old bulge.
# milky_way_bulge_transfer_fraction = 0.5

# Use evolving axisymmetric snapshots for birth qDFs and the continuous
# background if Galactic orbits are integrated.
enable_evolving_background = False
# Override only the desired settings; see controls_default.py for the full list.
# milky_way_evolving_background_parameters = {
#     "disk_initial_mass_fraction": 0.45,
#     "halo_initial_amplitude_fraction": 0.65,
# }

# Target birth [M/H] gradient (dex/kpc); omitted age windows keep their defaults.
# milky_way_birth_metallicity_gradients = {"high_alpha_disk": {(3., 5.): -0.030}}

# For custom disk dispersions, see milky_way_disk_qdf_parameters in controls_default.py.


# ==================================================================================================================
#                                             Orbit integration configuration
# ==================================================================================================================

# Whether to enable Galactic orbit integration.
enable_orbital_integration = False

# Optional perturbations to the Galactic background.
enable_smbh = False  # Galactic Center supermassive black hole (Sgr A*)
enable_galactic_bar = False
enable_galactic_spiral = False
# Optional overrides (other entries retain their defaults in controls_default.py).
# For the v1 evolving model, enable orbital integration, background, bar and spiral.
# milky_way_bar_parameters = {"growth_gyr": (9.0, 8.0)}
# milky_way_spiral_parameters = {"force_ratio": 0.01}


# ==================================================================================================================
#                                      Gravitational wave calculation configuration
# ==================================================================================================================

# Whether to calculate gravitational-wave SNR for double compact objects.
enable_gw_snr = False
# Optional LEGWORK overrides (unspecified keys keep their defaults).
# gw_snr_parameters = {"t_obs_yr": 4.0, "confusion_noise": "robson19"}
# See controls_default.py for detector, arm length, response, and interpolation options.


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

# Maxwellian natal-kick sigma for CCSNe [unit: km/s].
ccsn_kick_maxwellian_sigma: float = 217.0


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
