# controls_default.py - Default control parameters file

# User configuration files:
#   inlist.py        : Shared runtime, metallicity, population, sampling, and physics settings
#   inlist_sse.py    : Single-star evolution initial conditions and output settings
#   inlist_bse.py    : Binary-star evolution initial conditions and output settings
#   inlist_popsin.py : Single-star population sampling, targets, and output settings
#   inlist_popbin.py : Binary population models, sampling, targets, and output settings
#
# Drivers load defaults, then inlist.py, then the selected program's inlist file.
# For driver settings, later files override earlier values with the same name.
# Parameter groups describe their purpose; follow each group's configuration-file hint.

# ==================================================================================================================
#                                              Program runtime configuration
# ==================================================================================================================
# User config: inlist.py

# Evolution program type:
# - 'sse':     Single Star Evolution
# - 'bse':     Binary Star Evolution
# - 'popsin':  Single Population Synthesis
# - 'popbin':  Binary Population Synthesis
program: str = 'sse'

# Maximum number of evolution iterations
max_step: int = 20000

# Maximum evolution time [unit: Myr]
# Applies to SSE, BSE, POPSIN, and POPBIN, including runs without an environment.
# The default of 12000 Myr matches the adopted Milky Way age.
# Environmental processing also depends on the selected environment's
# formation history and supported age range.
max_time: float = 12000.0

# Maximum timestep for compact stars (WD/NS/BH), in Myr.
compact_star_max_timestep: float = 200.0

# Whether to use numba.jit decorator for acceleration. Recommended for binary population synthesis.
jit_enabled: bool = False

# Number of parallel processes. Only used in population synthesis.
parallel: int = 4

# ==================================================================================================================
#                                                    Stellar metallicity
# ==================================================================================================================
# User config: inlist.py

# Metallicity for single/binary star evolution and population synthesis with constant metallicity model
Z: float = 0.02

# Metallicity model for population synthesis:
# - 'constant':    constant metallicity model (assuming uniform Galactic metallicity in both time and space)
# - 'enrichment':  enrichment model (assuming Galactic metallicity evolves with time/space)
metallicity_model: str = 'constant'

# Metallicity range for population synthesis (enrichment model)
Z_list: list = [
    0.01, 0.02, 0.03,
    0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009,
    0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.0007, 0.0008, 0.0009
]

# ==================================================================================================================
#                                             Stellar population models
# ==================================================================================================================

# --------------------------------------------------
# Common population settings
# User config: inlist.py
# --------------------------------------------------

# Initial mass function:
# - 'kroupa1993':
# - 'kroupa2002':                 increased proportion of stars above 1 M_sun compared to kroupa1993
# - 'weisz2015':                  Weisz et al. (2015) three-segment IMF for the Andromeda Galaxy (M31)
imf_scheme: str = 'kroupa2002'

# Binary fraction
#
# Can be:
#     - str: predefined model name
#         - 'haaften2013': Haaften et al. (2013) model  →  f_b = clip(0.5 + 0.25 * log10(M), 0, 1)
#     - float: directly specify binary fraction in range 0-1
binary_fraction: str | float = 'haaften2013'

# --------------------------------------------------
# Binary population settings
# User config: inlist_popbin.py (model selections)
# Distribution support and coefficients: controls_default.py
# --------------------------------------------------

# Initial binary mass-ratio distribution, q = M_secondary / M_primary:
# - 'uniform': uniform in q; also uniform in secondary mass at fixed primary mass
binary_mass_ratio_scheme: str = 'uniform'

# Initial binary eccentricity distribution model:
# - 'zero':                       zero distribution, assumes initial circular orbit, no eccentricity
# - 'uniform':                    uniform distribution p(e)=1
# - 'thermal':                    thermal distribution p(e)=2e
binary_ecc_scheme: str = 'zero'

# Initial binary orbit model:
# - 'hurley2002':                 initial parameter space: primary mass + secondary mass + orbital semi-major axis
# - 'sana2012':                   initial parameter space: primary mass + secondary mass + orbital period
binary_orbit_scheme: str = 'sana2012'

# Configuration source: controls_default.py (read directly by parameter-space builders).
# These limits define the full orbital distributions used to normalize weights.
# To select a sampling window, set log10_P_range or sep_range in inlist_popbin.py.

# Sana2012 period distribution
# Minimum log10(P / day)
log10_P_min: float = 0.15

# Maximum log10(P / day)
log10_P_max: float = 5.5

# Power-law index for orbital period distribution in log space
log10_P_index: float = -0.55

# Hurley2002 separation distribution
# Minimum orbital semi-major axis [unit: R_sun]
sep_min: float = 3.0

# Maximum orbital semi-major axis [unit: R_sun]
sep_max: float = 10000.0

# ==================================================================================================================
#                                               Population environment
# ==================================================================================================================

# --------------------------------------------------
# Environment selection
# User config: inlist.py
# --------------------------------------------------

# Environment used to interpret and weight the evolved stellar population:
# - None:           evolve the population without an environment (available)
# - 'milky_way':    Milky Way formation history and spatial distribution (available)
# - 'cosmos':       evolution tracks for cosmological event-rate post-processing (available)
# - 'm31':          M31 formation history and spatial distribution (planned)
# - 'star_cluster': star-cluster population and event statistics (planned)
# Both population-synthesis drivers support 'milky_way', 'cosmos', and None.
# Planned selections raise NotImplementedError until their models are connected.
# With None or 'cosmos', rate, num, origin, and initial-position columns are omitted.
# Galactic orbit integration and GW SNR calculation are skipped in these modes.
population_environment: str | None = 'milky_way'

# --------------------------------------------------
# Environment output columns
# User config: inlist.py
# --------------------------------------------------

# Shared by POPSIN and POPBIN. The selected environment's columns are appended
# to the base output columns. None adds no environment columns.
# Set an environment's list to [] to omit its columns from the output.
# Only the Milky Way environment currently provides these fields.
population_environment_columns: dict[str, list[str]] = {
    'milky_way': [
        'rate', 'num',
        'origin', 'ini_x', 'ini_y', 'ini_z', 'ini_rho', 'ini_phi', 'ini_dist',
    ],
    "cosmos": [],
}

# Milky Way environment output-column reference
#
# Column            Type       Unit                         Physical meaning
# rate              float      yr^-1                        Birth rate represented by this grid point at the stellar formation time
# num               float      --                           Expected number of systems represented by this row
# origin            string     --                           Galactic birth component: 'thin_disk', 'thick_disk', or 'bulge'
# ini_x             float      kpc                          Initial Galactocentric Cartesian x coordinate
# ini_y             float      kpc                          Initial Galactocentric Cartesian y coordinate
# ini_z             float      kpc                          Initial Galactocentric Cartesian z coordinate
# ini_rho           float      kpc                          Initial Galactocentric cylindrical radius
# ini_phi           float      rad                          Initial Galactocentric azimuth
# ini_dist          float      kpc                          Initial distance from the Sun
#
# rate includes the grid-point weight and is calculated from the Galactic
# star-formation history. num = rate * dt * 1e6, with dt in Myr and rate in yr^-1.
# Initial positions use galpy's left-handed Galactocentric coordinate system;
# the rotation direction aligns with Galactic rotation, and the Sun is at
# (8.0, 0.0, 0.0208) kpc in this frame.

# ==================================================================================================================
#                                               Galactic configuration
# ==================================================================================================================
# User config: inlist.py

# Adopted Milky Way age [unit: Gyr].
# The current Milky Way model supports stellar ages from 0 to 12 Gyr.
# Changing this value alone does not update the model's age limits.
#
# Note:
#     Modification not recommended
MILKY_WAY_AGE: float = 12.0

# ==================================================================================================================
#                                             Orbit integration configuration
# ==================================================================================================================
# User config: inlist.py

# Whether to integrate Galactic orbits for POPSIN and POPBIN.
# Requires population_environment='milky_way'; skipped with None or 'cosmos'.
# When enabled, columns selected in info_orbit are appended automatically:
# - POPSIN: unprefixed column names for the single star (for example, x or v_pec).
# - POPBIN: unprefixed names for the binary (for example, x or v_pec), plus
#   star1_ and star2_ prefixes for the components (for example, star1_x).
# Coordinate definitions and available quantities are listed below.
enable_orbital_integration: bool = False

# Whether to include the Galactic Center supermassive black hole (Sgr A*); disabled by default
include_GC_SMBH: bool = False

# Orbit output object attributes
#
# Galactocentric (left-handed system in galpy, rotation direction aligns with Galactic rotation, Sun at [8,0,0.0208] kpc):
#   x, y, z           : cartesian coordinates
#   rho, phi          : galactocentric radial distance, azimuthal angle
#   vx, vy, vz        : velocities
#   vR, vT            : radial/tangential velocities (cylindrical)
#
# Velocity:
#   v, v_circ, v_esc  : total, circular, escape velocity
#   v_pec, v_pec_i    : peculiar, initial peculiar velocity
#
# Galactic (heliocentric, origin at Sun, +x toward GC, +z toward b=90°):
#   l, b              : longitude, latitude
#   dist              : distance from Sun
#   pm_l, pm_b        : proper motion components
#   v_radial          : radial velocity
#   helioX/Y/Z, U/V/W : coordinates and velocities
#
# ICRS (equatorial, solar system barycenter):
#   ra, dec           : right ascension, declination
#   pm_ra, pm_dec     : proper motion components
info_orbit: dict = {
    # Galactocentric Cartesian/cylindrical coordinates
    'Galactocentric': ['x', 'y', 'z', 'rho', 'phi', 'vx', 'vy', 'vz', 'vR', 'vT'],

    # Galactocentric velocity derivatives
    'velocity': ['v', 'v_circ', 'v_esc', 'v_pec', 'v_pec_i'],

    # Galactic coordinates (heliocentric)
    'Galactic': ['l', 'b', 'dist', 'pm_l', 'pm_b', 'v_radial', 'helioX', 'helioY', 'helioZ', 'U', 'V', 'W'],

    # ICRS sky coordinates (heliocentric)
    'ICRS': ['ra', 'dec', 'pm_ra', 'pm_dec'],
}

# ==================================================================================================================
#                                      Gravitational wave calculation configuration
# ==================================================================================================================
# User config: inlist.py

# Whether to calculate LISA signal-to-noise ratios for compact binaries in POPBIN.
# Requires population_environment='milky_way'; skipped with None or 'cosmos'.
calculate_gw_snr: bool = False

# Additional POPBIN output columns, appended automatically when enabled:
#
# Column            Type       Unit                         Physical meaning
# gw_snr            float      --                           LISA SNR using the initial distance (ini_dist)
# gw_snr_orbit      float      --                           LISA SNR using the orbit-integrated distance (dist)
#
# gw_snr_orbit is added only when enable_orbital_integration=True.
# Include dist in info_orbit when using both orbit integration and GW SNR.

# ==================================================================================================================
#                                      Initial conditions for stellar evolution
# ==================================================================================================================

# --------------------------------------------------
# Common evolution settings
# User config: inlist.py
# --------------------------------------------------

# Initial stellar spin model:
# - 'fitting': applies to single stars and both components of binaries
#   (SSE, BSE, POPSIN, and POPBIN), using the Hurley et al. (2000) fitting formula.
# - 'spin-orbit-resonance': applies to binaries only (BSE and POPBIN).
#   Sets both initial stellar spin angular frequencies equal to the orbital
#   angular frequency (synchronous rotation).
ini_spin_scheme: str = 'fitting'

# --------------------------------------------------
# Single-star evolution
# User config: inlist_sse.py
# --------------------------------------------------

# Initial stellar mass [unit: M_sun]
mass: float = 1.0

# Stellar type, range 0-14
star_type: int = 1

# Random number seed
index_sse: int = 10

# --------------------------------------------------
# Binary-star evolution
# User config: inlist_bse.py
# --------------------------------------------------

# Initial mass of primary star [unit: M_sun]
m1: float = 10.0

# Initial mass of secondary star [unit: M_sun]
m2: float = 5.0

# Binary orbital period [unit: days]. If None, sep is used.
period: float | None = None

# Binary orbital semi-major axis [unit: R_sun]. If None, period is used.
sep: float | None = None

# Binary eccentricity, range [0, 1)
ecc: float = 0.0

# Type of primary star, range 0-14
type1: int = 1

# Type of secondary star, range 0-14
type2: int = 1

# Random number seed
index_bse: int = 10

# ==================================================================================================================
#                                Initial parameter-space sampling for population synthesis
# ==================================================================================================================

# --------------------------------------------------
# Common sampling settings
# User config: inlist.py
# --------------------------------------------------

# Initial parameter-space sampling method:
# - 'grid':   fixed coordinate grid; includes both endpoints when n_grid > 1
# - 'jitter': one uniformly random coordinate point inside each sampling cell
parameter_space_sampling_method: str = 'grid'

# Random seed for jitter sampling and random binary eccentricities.
# Use a non-negative integer for reproducibility, or None for fresh random draws.
parameter_space_random_seed: int | None = 1

# --------------------------------------------------
# Single-star population sampling
# User config: inlist_popsin.py
# --------------------------------------------------

# Number of grid points for evolution (single stars)
n_grid_popsin: int = 1000

# Stellar mass range [unit: M_sun], allowed range: [0.1, 100.0]
m_range: tuple[float, float] = (0.1, 100.0)

# --------------------------------------------------
# Binary-star population sampling
# User config: inlist_popbin.py
# --------------------------------------------------

# Number of primary-mass and orbital grid points; maximum companion-grid size.
n_grid_popbin: int = 50

# Mass range of primary star [unit: M_sun], allowed range: [0.1, 100.0]
m1_range: tuple[float, float] = (0.1, 100.0)

# Mass range of secondary star [unit: M_sun], allowed range: [0.1, 100.0]
m2_range: tuple[float, float] = (0.1, 100.0)

# Logarithmic orbital period range [unit: days]
log10_P_range: tuple[float, float] = (0.15, 5.5)

# Orbital semi-major axis range [unit: R_sun]
sep_range: tuple[float, float] = (3.0, 10000.0)

# ==================================================================================================================
#                                             Evolution output configuration
# ==================================================================================================================
# User config: inlist_sse.py / inlist_bse.py / inlist_popsin.py / inlist_popbin.py

# SSE program output columns
sse_output_columns: list = [
    'time', 'type', 'mass', 'M_core', 'R', 'R_core', 'L', 'L_core',
    'M_conv_env', 'R_conv_env', 'spin', 'Teff', 'event', 'v_kick_x', 'v_kick_y', 'v_kick_z',
    'mdot', 'mdot_wind', 'mdot_mt', 'jspin', 'jdot', 'jdot_wind', 'jdot_tide', 'jdot_mt', 'jdot_mb'
]

# SSE output-column reference
#
# The following columns describe the processed output of the SSE program.
# Numerical quantities are output as floats, while type and event are output as strings.
#
# Column            Type       Unit                         Physical meaning
# time              float      Myr                          Evolutionary time
# type              string     --                           Stellar type:
#                                                               'MS', 'HG', 'GB', 'CHeB', 'EAGB', 'TPAGB'                                                             
#                                                               'HeMS', 'HeHG', 'HeGB'
#                                                               'HeWD', 'COWD', 'ONeWD', 'NS', 'BH'
#                                                               'massless'                                                     
# mass              float      M_sun                        Current stellar mass
# M_core            float      M_sun                        Core mass
# R                 float      R_sun                        Stellar radius used in the evolution
# R_core            float      R_sun                        Core radius
# L                 float      L_sun                        Stellar luminosity
# L_core            float      L_sun                        Core luminosity
# M_conv_env        float      M_sun                        Convective-envelope mass
# R_conv_env        float      R_sun                        Convective-envelope radius
# spin              float      yr^-1                        Stellar angular velocity
# Teff              float      K                            Effective temperature
# event             string     --                           Evolutionary event label:
#                                                               'AIC', 'ECSN', 'CCSN', 'Ia' or empty if no event
# v_kick_x          float      km s^-1                      Natal-kick velocity component along the x-axis
# v_kick_y          float      km s^-1                      Natal-kick velocity component along the y-axis
# v_kick_z          float      km s^-1                      Natal-kick velocity component along the z-axis
# mdot              float      M_sun yr^-1                  Total stellar mass-change rate
# mdot_wind         float      M_sun yr^-1                  Mass-change rate due to stellar winds
# mdot_mt           float      M_sun yr^-1                  Mass-change rate due to mass transfer
# jspin             float      M_sun R_sun^2 yr^-1          Stellar spin angular momentum
# jdot              float      M_sun R_sun^2 yr^-2          Total spin-angular-momentum change rate
# jdot_wind         float      M_sun R_sun^2 yr^-2          Contribution from stellar winds
# jdot_tide         float      M_sun R_sun^2 yr^-2          Contribution from tidal interactions
# jdot_mt           float      M_sun R_sun^2 yr^-2          Contribution from mass transfer
# jdot_mb           float      M_sun R_sun^2 yr^-2          Contribution from magnetic braking
#
# Note:
#   Stellar types are internally represented by numerical type codes, but are
#   converted to the strings listed above in the processed SSE output.
#   The kick velocity of single star could in the arbitrary reference frame.


# BSE program output columns
bse_output_columns: list = [
    'time', 'ecc', 'period', 'sep', 'type1', 'type2', 'm1', 'm2', 'mc1', 'mc2',
    'R1_div_RL1', 'R2_div_RL2', 'event', 'bound', 'state', 'v_offset_x', 'v_offset_y', 'v_offset_z',
    'v1_offset_x', 'v1_offset_y', 'v1_offset_z', 'v2_offset_x', 'v2_offset_y', 'v2_offset_z',
    'v1_kick_x', 'v1_kick_y', 'v1_kick_z', 'v2_kick_x', 'v2_kick_y', 'v2_kick_z',
    'jorb', 'jdot', 'jdot_wind', 'jdot_tide', 'jdot_mt', 'jdot_gr', 'edot', 'edot_wind', 'edot_tide', 'edot_gr',
]

# BSE output-column reference
#
# The following columns describe the processed output of the BSE program.
# Numerical quantities are output as floats, type1/type2, event, and state are
# output as strings, and bound is output as a boolean.
#
# Column            Type       Unit                         Physical meaning
# time              float      Myr                          Evolutionary time
# ecc               float      --                           Orbital eccentricity
# period            float      day                          Orbital period
# sep               float      R_sun                        Orbital semi-major axis
# type1             string     --                           Current type of star 1 (the primary); see the SSE reference for labels
# type2             string     --                           Current type of star 2 (the secondary); see the SSE reference for labels
# m1                float      M_sun                        Current mass of star 1
# m2                float      M_sun                        Current mass of star 2
# mc1               float      M_sun                        Core mass of star 1
# mc2               float      M_sun                        Core mass of star 2
# R1_div_RL1        float      --                           Radius of star 1 divided by its Roche-lobe radius
# R2_div_RL2        float      --                           Radius of star 2 divided by its Roche-lobe radius
# event             string     --                           Binary-evolution event label:
#                                                               'CE', 'RLOF begin', 'RLOF end', 'merge', 'disrupt', or empty if no event
# bound             bool       --                           True for a bound orbit (0 <= ecc < 1)
# state             string     --                           Current binary state: 'detached', 'semidetached', 'contact', or 'disrupted'
# v_offset_x        float      km s^-1                      x component of the post-SN center-of-mass velocity of a bound binary
# v_offset_y        float      km s^-1                      y component of the post-SN center-of-mass velocity of a bound binary
# v_offset_z        float      km s^-1                      z component of the post-SN center-of-mass velocity of a bound binary
# v1_offset_x       float      km s^-1                      x component of the post-disruption runaway velocity of star 1
# v1_offset_y       float      km s^-1                      y component of the post-disruption runaway velocity of star 1
# v1_offset_z       float      km s^-1                      z component of the post-disruption runaway velocity of star 1
# v2_offset_x       float      km s^-1                      x component of the post-disruption runaway velocity of star 2
# v2_offset_y       float      km s^-1                      y component of the post-disruption runaway velocity of star 2
# v2_offset_z       float      km s^-1                      z component of the post-disruption runaway velocity of star 2
# v1_kick_x         float      km s^-1                      x component of the natal kick received by star 1
# v1_kick_y         float      km s^-1                      y component of the natal kick received by star 1
# v1_kick_z         float      km s^-1                      z component of the natal kick received by star 1
# v2_kick_x         float      km s^-1                      x component of the natal kick received by star 2
# v2_kick_y         float      km s^-1                      y component of the natal kick received by star 2
# v2_kick_z         float      km s^-1                      z component of the natal kick received by star 2
# jorb              float      M_sun R_sun^2 yr^-1          Orbital angular momentum
# jdot              float      M_sun R_sun^2 yr^-2          Total orbital-angular-momentum change rate
# jdot_wind         float      M_sun R_sun^2 yr^-2          Contribution from stellar winds
# jdot_tide         float      M_sun R_sun^2 yr^-2          Contribution from tidal interactions
# jdot_mt           float      M_sun R_sun^2 yr^-2          Contribution from non-conservative mass transfer
# jdot_gr           float      M_sun R_sun^2 yr^-2          Contribution from gravitational-wave radiation
# edot              float      yr^-1                        Total eccentricity change rate
# edot_wind         float      yr^-1                        Contribution from stellar winds
# edot_tide         float      yr^-1                        Contribution from tidal interactions
# edot_gr           float      yr^-1                        Contribution from gravitational-wave radiation
#
# Notes:
#   Orbital quantities are meaningful only while the binary is bound. For a
#   disrupted system, R1_div_RL1 and R2_div_RL2 are set to -1.
#   Velocity offsets are measured in the pre-supernova center-of-mass frame;
#   they are NaN when not applicable. At the supernova, +x points from the
#   companion to the exploding star and +z follows the orbital angular momentum.


# POPSIN base output columns, independent of the population environment
popsin_output_columns: list = [
    'index', 'time', 'type', 'mass', 'M_core', 'R', 'L',
    'event', 'weight', 'dt', 'Z', 'v_kick_x', 'v_kick_y', 'v_kick_z',
    'R_core', 'L_core', 'M_conv_env', 'R_conv_env', 'spin', 'Teff',
    'mdot', 'mdot_wind', 'mdot_mt', 'jspin', 'jdot', 'jdot_wind', 'jdot_tide', 'jdot_mt', 'jdot_mb'
]

# POPSIN output-column reference
#
# POPSIN base output includes the SSE evolution columns plus population metadata.
# Environment columns are selected separately in population_environment_columns.
# For time, type, mass, M_core, R, L, event, v_kick_*, R_core,
# L_core, M_conv_env, R_conv_env, spin, Teff, mdot*, jspin, and jdot*, see the
# SSE output-column reference above.
#
# Column            Type       Unit                         Physical meaning
# index             int        --                           Index of the initial-mass grid point; also used as the random seed
# weight            float      --                           Dimensionless population weight of the initial-mass grid point
# dt                float      Myr                          Duration represented by this evolutionary-output row; zero for the final row
# Z                 float      --                           Initial metallicity used for the stellar-evolution track
#
# Optional columns:
#   See Orbit integration configuration above for additional orbit output columns.


# POPBIN base output columns, independent of the population environment
# - binary:             binary-related parameters
# - star1/star2:        single star-related parameters. Naming convention in output files: star1_R, star2_mdot, etc.
popbin_output_columns: dict[str, list[str]] = {
    'binary': [
        'index', 'time', 'ecc', 'period', 'sep', 'type1', 'type2', 'm1', 'm2', 'mc1', 'mc2',
        'R1_div_RL1', 'R2_div_RL2', 'event', 'bound', 'state', 'weight', 'dt', 'Z',
        'v_offset_x', 'v_offset_y', 'v_offset_z',
        'v1_offset_x', 'v1_offset_y', 'v1_offset_z', 'v2_offset_x', 'v2_offset_y', 'v2_offset_z',
        'v1_kick_x', 'v1_kick_y', 'v1_kick_z', 'v2_kick_x', 'v2_kick_y', 'v2_kick_z',
        'jorb', 'jdot', 'jdot_wind', 'jdot_tide', 'jdot_mt', 'jdot_gr',
        'edot', 'edot_wind', 'edot_tide', 'edot_gr',
    ],
    'star1': [
        'R', 'R_core', 'L', 'L_core', 'M_conv_env', 'R_conv_env',
        'spin', 'Teff', 'event', 'v_kick_x', 'v_kick_y', 'v_kick_z',
        'mdot', 'mdot_wind', 'mdot_mt', 'jspin', 'jdot', 'jdot_wind', 'jdot_tide', 'jdot_mt', 'jdot_mb',
    ],
    'star2': [
        'R', 'R_core', 'L', 'L_core', 'M_conv_env', 'R_conv_env',
        'spin', 'Teff', 'event', 'v_kick_x', 'v_kick_y', 'v_kick_z',
        'mdot', 'mdot_wind', 'mdot_mt', 'jspin', 'jdot', 'jdot_wind', 'jdot_tide', 'jdot_mt', 'jdot_mb',
    ],
}

# POPBIN output-column reference
#
# POPBIN base output combines binary-evolution quantities, population-synthesis
# metadata, and selected properties of each component. The unprefixed
# binary-evolution columns (time through edot_gr) follow the BSE output-column
# reference above. The population metadata columns (index, weight, dt, Z)
# follow the POPSIN output-column reference above. Environment columns are
# selected separately in population_environment_columns.
#
# Column/group                  Type       Unit                         Physical meaning
# star1_<SSE column>            varies     see SSE reference            Selected current properties of star 1 (the primary)
# star2_<SSE column>            varies     see SSE reference            Selected current properties of star 2 (the secondary)
#
# The component columns are named by prefixing an SSE output-column name with
# star1_ or star2_. For example, star1_R and star2_R are the component radii;
# star1_event and star2_event are their individual stellar-evolution events;
# and star1_v_kick_x and star2_v_kick_x are their natal-kick components.
# Their types, units, and physical definitions are otherwise identical to the
# corresponding SSE columns.
#
# Optional columns:
#   See Orbit integration configuration and Gravitational wave calculation
#   configuration above for additional orbit and LISA SNR output columns.
#
# Notes:
#   The binary columns type1/type2, m1/m2, and mc1/mc2 are the types, masses,
#   and core masses of stars 1 and 2, respectively. They are not duplicated as
#   prefixed SSE columns.
#   With simplify_output enabled, the catalogue retains the initial row, rows
#   where either component changes type, and rows containing a binary event.


# Simplify output (only for population synthesis)
# - popsin: keep only type changes and target sources
# - popbin: keep only type changes and target sources
simplify_output: bool = True

# Output format (only for population synthesis)
# - 'parquet': Parquet binary format (recommended, faster, smaller file size)
# - 'csv'    : CSV text format (human-readable, large file size, slower)
# - 'hdf5'   : HDF5 binary format (recommended, faster, smaller file size)
# - 'npy'    : NumPy binary format (fastest for structured arrays, minimal overhead)
output_format: str = 'parquet'

# Number of significant digits in output (CSV only)
output_precision: int = 6

# ==================================================================================================================
#                                        Target objects for single population synthesis
# ==================================================================================================================
# User config: inlist_popsin.py

# Single population synthesis target object list
#
# Fields:
#   filename : output filename
#   star     : filter condition using SSE program output columns
#              (supports <, >, <=, >=, ==, !=, &, |, ~)
#   events   : event list for star
#              Format: [...]
#              Available events: 'AIC', 'ECSN', 'CCSN', 'Ia'
#
# Available stellar types for star filters:
#   Hydrogen-rich : 'MS', 'HG', 'GB', 'CHeB', 'EAGB', 'TPAGB'
#   Helium-rich   : 'HeMS', 'HeHG', 'HeGB'
#   Degenerates   : 'HeWD', 'COWD', 'ONeWD', 'NS', 'BH'
#   Massless      : 'massless'
#
# Example 1: Find all black holes
#   {
#       'filename': "BH",
#       'star': "type == 'BH'",
#       'events': []
#   }
#
# Example 2: Find all helium stars
#   {
#       'filename': "HeStar",
#       'star': "(type == 'HeMS') | (type == 'HeHG') | (type == 'HeGB')",
#       'events': []
#   }
#
# Note:
#   Multiple targets can be searched simultaneously by adding multiple dictionaries to the list.
target_popsin: list = [
    {
        'filename': "data",
        'star': "",
        'events': [],
    },
]

# ==================================================================================================================
#                                          Target objects for binary population synthesis
# ==================================================================================================================
# User config: inlist_popbin.py

# Binary population synthesis target object list
#
# Fields:
#   filename : output filename
#   star1    : filter condition using SSE program output columns
#              (supports <, >, <=, >=, ==, !=, &, |, ~)
#   star2    : same as star1, for secondary star
#   binary   : filter condition using BSE program output columns
#   events   : event lists for star1/star2/binary
#              Format: {'star1': [...], 'star2': [...], 'binary': [...]}
#              Available events:
#                  star1/star2 : 'AIC', 'ECSN', 'CCSN', 'Ia'
#                  binary      : 'CE', 'RLOF begin', 'RLOF end', 'merge', 'disrupt'
#
# Available stellar types for star1/star2 filters:
#   Hydrogen-rich : 'MS', 'HG', 'GB', 'CHeB', 'EAGB', 'TPAGB'
#   Helium-rich   : 'HeMS', 'HeHG', 'HeGB'
#   Degenerates   : 'HeWD', 'COWD', 'ONeWD', 'NS', 'BH'
#   Massless      : 'massless'
#
# Available binary states for binary filters:
#   'detached', 'semidetached', 'contact', 'disrupted'
#
# Example 1: Find all black hole systems, including isolated black holes and black hole binaries
#   {
#       'filename': "BH",
#       'star1': "type == 'BH'",
#       'star2': "",
#       'binary': "",
#       'events': {}
#   }
#
# Example 2: Find bound NS-WD systems in detached state
#   {
#       'filename': "NS_WD",
#       'star1': "type == 'NS'",
#       'star2': "(type == 'HeWD') | (type == 'COWD') | (type == 'ONeWD')",
#       'binary': "bound & (state == 'detached')",
#       'events': {}
#   }
#
# Note:
#   Multiple targets can be searched simultaneously by adding multiple dictionaries to the list.

target_popbin: list = [
    {
        'filename': "data",
        'star1': "",
        'star2': "",
        'binary': "",
        'events': {
            'star1': [],
            'star2': [],
            'binary': [],
        },
    },
]

# ==================================================================================================================
#                                                   Supernovae
# ==================================================================================================================
# User config: inlist.py

# Core-collapse supernova remnant prescription:
# - 'fryer2012_rapid':              rapid model, Fryer et al. 2012 (doi:10.1088/0004-637X/749/1/91)
# - 'fryer2012_delayed':            delayed model, Fryer et al. 2012
# - 'mandel2020':                   stochastic model, Mandel et al. 2020 (doi:10.1093/mnras/staa3043)
# - 'maltsev2025':                  metallicity- and mass-transfer-history-dependent model, Maltsev et al. 2025
#
# Notes:
# - The Fryer-based prescriptions compute remnant masses and then classify NSs/BHs using the maximum NS mass
#   adopted by the code.
# - The Maltsev prescription contains complete-collapse BH, fallback BH, and NS branches that depend on metallicity
#   and the first pre-SN mass-transfer history.
ccsn_remnant_prescription: str = 'maltsev2025'

# Fallback fraction for the fallback-BH branch in the 'maltsev2025' remnant prescription [range: 0-1].
#
# Formula:
#     M_BH = M_proto_NS + (M_He - M_proto_NS) * f_fb
#
# In the current prescription, M_proto_NS is typically taken as 1.4 M_sun.
# This parameter is ignored unless ccsn_remnant_prescription == 'maltsev2025'.
ccsn_remnant_maltsev_fallback: float = 0.5

# Fallback-model choice for the successful-SN window in the 'maltsev2025' remnant prescription.
# - 'A': NS-guaranteed windows plus 15% fallback-BH probability outside them.
# - 'B': 10% fallback-BH probability throughout the intermediate region.
#
# Default: 'B' (matches the COMPAS implementation).
ccsn_remnant_maltsev_fallback_model: str = 'B'

# Core-collapse supernova natal-kick prescription:
# - 'zero':                         zero natal kick
# - 'maxwellian':                   Maxwellian kick model
# - 'lognormal':                    lognormal kick model
# - 'mandel2020':                   remnant-dependent kick model from Mandel et al. 2020
ccsn_kick_prescription: str = 'maxwellian'

# Maxwellian natal-kick sigma for CCSNe [unit: km/s].
#
# Default: 217 km/s, following the corrected single-peak Maxwellian adopted by
# Disberg & Mandel 2025 as a revision of the commonly used Hobbs et al. 2005 value.
ccsn_kick_maxwellian_sigma: float = 217.0

# Lognormal natal-kick parameters for CCSNe [unit: km/s].
#
# These correspond to the fiducial lognormal model of Disberg & Mandel 2025.
ccsn_kick_lognormal_mu: float = 5.60
ccsn_kick_lognormal_sigma: float = 0.68
ccsn_kick_lognormal_vmax: float | None = 1000.0

# Black-hole kick scaling applied when the remnant is a BH:
# - 'full':                         no reduction, v_BH = v_k
# - 'zero':                         direct-collapse limit, v_BH = 0
# - 'fallback':                     fallback-scaled kick, v_BH = v_k * (1 - f_fb)
#
# Notes:
# - This parameter only applies to BH remnants.
# - It is ignored when ccsn_kick_prescription == 'mandel2020', because that prescription 
#   already defines the BH kick behavior internally.
ccsn_kick_bh_scaling: str = 'fallback'

# Maxwellian natal-kick sigma for ECSNe [unit: km/s].
ecsn_kick_maxwellian_sigma: float = 30.0

# Maxwellian natal-kick sigma for neutron stars/black holes formed via AIC [unit: km/s].
aic_kick_maxwellian_sigma: float = 30.0

# ==================================================================================================================
#                                                     Wind parameters
# ==================================================================================================================
# User config: inlist.py

# Wind mass loss model:
# - 'hurley2000':
# - 'belczynski2010':
# - 'merritt2026':
wind_model: str = 'merritt2026'

# --------------------------------------------------
# Wind loss related constants
# User config: inlist.py
# --------------------------------------------------

# Reimers mass-loss coefficient
reimers_eta: float = 0.5

# Tidal-enhancement factor for Reimers mass loss
reimers_tidal_enhancement: float = 0.0

# Hamann-based WR mass-loss scaling factor, range 0-1
f_WR_hamann: float = 1.0

# LBV mass-loss scaling factor for the Belczynski et al. (2010) prescription
f_LBV_belczynski: float = 1.5

# --------------------------------------------------
# Wind accretion related constants
# User config: inlist.py
# --------------------------------------------------

# Bondi-Hoyle wind accretion factor (3/2)
wind_bhl_factor: float = 1.5

# Wind velocity factor: proportional to vwind**2 (1/8)
wind_velocity_scale: float = 0.125

# Transfer efficiency of specific angular momentum in wind accretion
wind_angular_momentum_efficiency: float = 1.0

# ==================================================================================================================
#                                                    Magnetic braking
# ==================================================================================================================
# User config: inlist.py

# Magnetic-braking prescription
# - 'rappaport1983':
# - 'hurley2002':
# - 'van2019':
magnetic_braking_prescription: str = 'hurley2002'

# Radius exponent in the Rappaport-style magnetic-braking law
magnetic_braking_radius_exponent: float = 4.0

# ==================================================================================================================
#                                                Mass transfer parameters
# ==================================================================================================================
# User config: inlist.py

# Mass accretion model:
# - 'rotation dependent':             rotation-dependent model, Shao & Li 2014 (doi:10.1088/0004-637X/796/1/37)
# - 'half accretion':                 half accretion model, Shao & Li 2014
# - 'thermal equilibrium':            thermal equilibrium-limited model, Shao & Li 2014
mass_accretion_model: str = 'rotation dependent'

# White dwarf super-critical accretion model:
# - 'CE-wind':                       common envelope wind model, Cui et al. 2022 (doi.org/10.1051/0004-6361/202141335)
# - 'CE':                            common envelope model
# - 'OTW':                           optically thick wind model
wd_supercritical_accretion_model: str = 'CE-wind'

# Maximum WD mass for stable mass transfer to NS/BH [unit: M_sun]. Recommended range: 0.2 - 1.25
max_wd_mass_stable_mt_to_ns_bh: float = 1.25

# Fraction of transferred material retained by a WD after nova outbursts
wd_nova_retention_fraction: float = 0.001

# Multiplicative factor applied to the Eddington accretion limit during mass transfer
mass_transfer_eddington_factor: float = 1.0

# ==================================================================================================================
#                                              Common envelope parameters
# ==================================================================================================================
# User config: inlist.py

# Common envelope ejection efficiency
ce_alpha: float = 1.0

# Binding energy parameter:
# - 'xl2010':                     λ from Nanjing group (Xu & Li 2010) (doi:10.1088/0004-637X/716/1/114)
# - 'wjl2016':                    λ from Wang et al. (2016) (doi: 10.1088/1674–4527/16/8/126)
ce_lambda_prescription: str = 'xl2010'

# Fraction of internal energy available to eject the envelope
#
# Formula: λ = α_th · λ_b + (1 - α_th) · λ_g
#
# Where:
# - λ_b : binding energy parameter including internal energy contribution
# - λ_g : binding energy parameter considering only gravitational energy
#
# Physical interpretation:
# - α_th = 0 : no internal energy contribution (conservative estimate)
# - α_th = 1 : all internal energy used to eject envelope (optimistic estimate)
#
# Reference: Xu & Li 2010, doi:10.1088/0004-637X/716/1/114
ce_internal_energy_fraction: float = 1.0

# Whether HG stars can survive common envelope evolution
ce_allow_hg_survival: bool = True

# ==================================================================================================================
#                                                    Compact objects
# ==================================================================================================================
# User config: inlist.py

# Chandrasekhar limit for white dwarfs [unit: M_sun]
M_ch: float = 1.44

# ONe core mass threshold for ECSN explosion [unit: M_sun]
M_ECSN: float = 1.38

# Maximum neutron star mass [unit: M_sun]
max_ns_mass: float = 2.5

# White dwarf cooling model:
# - True:                         use modified-Mestel cooling model
# - False:                        use standard model
wd_use_modified_mestel_cooling: bool = False
