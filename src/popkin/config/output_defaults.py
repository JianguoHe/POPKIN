"""Default field lists and target selections used by the public configurations.

The configuration constructors copy these lists separately for every run.
"""

# Galactic birth metadata appended to the base fields of both population modes.
galactic_columns = [
    "rate", "num", "origin", "tau_min", "tau_max",
    "ini_x", "ini_y", "ini_z", "ini_rho", "ini_phi", "ini_dist",
    "ini_vR", "ini_vT", "ini_vz",
]

# Milky Way environment output-column reference
#
# Column            Type       Unit                         Physical meaning
# rate              float      yr^-1                        System formation rate represented by this row
# num               float      --                           Expected number of systems represented by this row
# origin            string     --                           Galactic birth component: 'low_alpha_disk', 'high_alpha_disk', or 'bulge'
# tau_min, tau_max  float      Gyr                          Assigned birth-window bounds (adjacent to origin in the default list)
# ini_x             float      kpc                          Initial Galactocentric Cartesian x coordinate
# ini_y             float      kpc                          Initial Galactocentric Cartesian y coordinate
# ini_z             float      kpc                          Initial Galactocentric Cartesian z coordinate
# ini_rho           float      kpc                          Initial Galactocentric cylindrical radius
# ini_phi           float      rad                          Initial Galactocentric azimuth
# ini_dist          float      kpc                          Initial distance from the Sun
# ini_vR            float      km s^-1                      Initial Galactocentric radial velocity
# ini_vT            float      km s^-1                      Initial Galactocentric tangential velocity
# ini_vz            float      km s^-1                      Initial Galactocentric vertical velocity
#
# rate includes the grid-point weight and is calculated from the Galactic
# star-formation history. POPSIN and POPBIN count forward timesteps in the
# assigned 1 Gyr birth window [tau_min, tau_max); rate is zero outside it.
# POPSIN also assigns zero present-day count to a fully disrupted star;
# explicitly requested transient events can still appear as track records.
# num = rate * dt * 1e6, with dt in Myr and rate in yr^-1.
# Initial positions use galpy's left-handed Galactocentric coordinate system;
# the rotation direction aligns with Galactic rotation, and the Sun is at
# (8.0, 0.0, 0.0208) kpc in this frame.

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
#                                             Evolution output configuration
# ==================================================================================================================

# SSE program output columns
sse_output_columns: list = [
    'time', 'type', 'mass', 'M_core', 'R', 'R_core', 'L',
    'M_conv_env', 'R_conv_env', 'spin', 'spin_ratio', 'Teff', 'event', 'v_kick_x', 'v_kick_y', 'v_kick_z',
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
# M_conv_env        float      M_sun                        Convective-envelope mass
# R_conv_env        float      R_sun                        Convective-envelope radius
# spin              float      yr^-1                        Stellar angular velocity
# spin_ratio        float      --                           Spin / surface Keplerian angular velocity in [0, 1], zero for a massless remnant
# Teff              float      K                            Effective temperature
# event             string     --                           Evolutionary event label:
#                                                               'AIC', 'ECSN', 'CCSN', 'PPISN', 'PISN', 'Ia' or empty if no event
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
# R1_div_RL1        float      --                           Fitted radius of star 1 divided by its Roche-lobe radius at the semi-major axis
# R2_div_RL2        float      --                           Fitted radius of star 2 divided by its Roche-lobe radius at the semi-major axis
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
#   For bound systems, divide each saved ratio by (1 - ecc) to obtain
#   the periastron filling factor used for Roche-lobe overflow.
#   Velocity offsets are measured in the pre-supernova center-of-mass frame;
#   they are NaN when not applicable. At the supernova, +x points from the
#   companion to the exploding star and +z follows the orbital angular momentum.


# POPSIN base output columns, independent of the population environment
popsin_output_columns: list = [
    'index', 'time', 'type', 'mass', 'M_core', 'R', 'L',
    'event', 'weight', 'dt', 'Z', 'v_kick_x', 'v_kick_y', 'v_kick_z',
    'R_core', 'M_conv_env', 'R_conv_env', 'spin', 'spin_ratio', 'Teff',
    'mdot', 'mdot_wind', 'mdot_mt', 'jspin', 'jdot', 'jdot_wind', 'jdot_tide', 'jdot_mt', 'jdot_mb'
]

# POPSIN output-column reference
#
# POPSIN base output includes the SSE evolution columns plus population metadata.
# Environment columns are selected separately in galactic_columns.
# For time, type, mass, M_core, R, L, event, v_kick_*, R_core,
# M_conv_env, R_conv_env, spin, spin_ratio, Teff, mdot*, jspin, and jdot*, see the
# SSE output-column reference above.
#
# Column            Type       Unit                         Physical meaning
# index             int        --                           Index of the initial-mass grid point; also used as the random seed
# weight            float      --                           Dimensionless population weight of the initial-mass grid point
# dt                float      Myr                          Duration represented by this evolutionary-output row; zero for the final row
# Z_birth           float      --                           Sampled Milky Way or cosmic birth metallicity (added automatically)
# Z                 float      --                           Metallicity used for stellar evolution (population drivers cap at the fit limits)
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
        'R', 'R_core', 'L', 'M_conv_env', 'R_conv_env',
        'spin', 'spin_ratio', 'Teff', 'event', 'v_kick_x', 'v_kick_y', 'v_kick_z',
        'mdot', 'mdot_wind', 'mdot_mt', 'jspin', 'jdot', 'jdot_wind', 'jdot_tide', 'jdot_mt', 'jdot_mb',
    ],
    'star2': [
        'R', 'R_core', 'L', 'M_conv_env', 'R_conv_env',
        'spin', 'spin_ratio', 'Teff', 'event', 'v_kick_x', 'v_kick_y', 'v_kick_z',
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
# selected separately in galactic_columns.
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
#   where either component changes type, and events on the binary or either star.

# ==================================================================================================================
#                                        Target objects for single population synthesis
# ==================================================================================================================

# Single population synthesis target object list
#
# Fields:
#   filename : unique output base name. Only environment=None adds a Z suffix.
#   star     : filter condition using SSE program output columns
#              (supports <, >, <=, >=, ==, !=, &, |, ~)
#   events   : event list for star
#              Format: [...]
#              Available events: 'AIC', 'ECSN', 'CCSN', 'PPISN', 'PISN', 'Ia'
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

# Binary population synthesis target object list
#
# Fields:
#   filename : unique output base name. Only environment=None adds a Z suffix.
#   star1    : filter condition using SSE program output columns
#              (supports <, >, <=, >=, ==, !=, &, |, ~)
#   star2    : same as star1, for secondary star
#   binary   : filter condition using BSE program output columns
#   events   : event lists for star1/star2/binary
#              Format: {'star1': [...], 'star2': [...], 'binary': [...]}
#              Available events:
#                  star1/star2 : 'AIC', 'ECSN', 'CCSN', 'PPISN', 'PISN', 'Ia'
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
# Star conditions and events are also tried with the two components swapped.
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
