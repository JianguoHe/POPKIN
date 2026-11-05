# inlist_sse.py - single-star evolution configuration
# Edit this file to customize SSE parameters.
# For detailed descriptions and defaults, see src/popkin/config/controls_default.py.


# ==================================================================================================================
#                                      Initial conditions for single star evolution
# ==================================================================================================================

mass = 10                                  # Initial stellar mass [unit: M_sun].
star_type = 1                              # Initial stellar type, range 0-14. Optional; default is 1.
index_sse = 10                             # Random seed. Optional; default is 10.


# ==================================================================================================================
#                                       Evolution output for single star evolution
# ==================================================================================================================

# Output columns.
sse_output_columns= [
    'time', 'type', 'mass', 'M_core', 'R', 'R_core', 'L', 'L_core',
    'M_conv_env', 'R_conv_env', 'spin', 'Teff', 'event', 'v_kick_x', 'v_kick_y', 'v_kick_z',
    'mdot', 'mdot_wind', 'mdot_mt', 'jspin', 'jdot', 'jdot_wind', 'jdot_tide', 'jdot_mt', 'jdot_mb'
]


# Number of significant digits retained in output.
output_precision = 6
