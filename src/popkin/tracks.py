"""Native evolution record types and conversions to labelled catalogue rows."""

import numpy as np


# Stellar-type mapping.
type_mapping = np.array([
    'MS',      # 0
    'MS',      # 1
    'HG',      # 2
    'GB',      # 3
    'CHeB',    # 4
    'EAGB',    # 5
    'TPAGB',   # 6
    'HeMS',    # 7
    'HeHG',    # 8
    'HeGB',    # 9
    'HeWD',    # 10
    'COWD',    # 11
    'ONeWD',   # 12
    'NS',      # 13
    'BH',      # 14
    'massless' # 15
], dtype='U8')


# Structured-array dtype for binary-star evolution.
struct_dtype_binary = np.dtype([
    ('time', np.float64),
    ('ecc', np.float64),
    ('period', np.float64),
    ('sep', np.float64),
    ('type1', np.int32),
    ('type2', np.int32),
    ('m1', np.float64),
    ('m2', np.float64),
    ('mc1', np.float64),
    ('mc2', np.float64),
    ('R1_div_RL1', np.float64),
    ('R2_div_RL2', np.float64),
    ('jorb', np.float64),
    ('jdot', np.float64),
    ('jdot_wind', np.float64),
    ('jdot_tide', np.float64),
    ('jdot_mt', np.float64),
    ('jdot_gr', np.float64),
    ('edot', np.float64),
    ('edot_wind', np.float64),
    ('edot_tide', np.float64),
    ('edot_gr', np.float64),
    ('v_offset_x', np.float64),
    ('v_offset_y', np.float64),
    ('v_offset_z', np.float64),
    ('v1_offset_x', np.float64),
    ('v1_offset_y', np.float64),
    ('v1_offset_z', np.float64),
    ('v2_offset_x', np.float64),
    ('v2_offset_y', np.float64),
    ('v2_offset_z', np.float64),
    ('event', 'S20'),
    ('state', 'S20')
])


# Structured-array dtype for single-star evolution.
struct_dtype_single = np.dtype([
    ('time', np.float64),
    ('type', np.int32),
    ('mass', np.float64),
    ('M_core', np.float64),
    ('M_conv_env', np.float64),
    ('R', np.float64),
    ('R_core', np.float64),
    ('R_conv_env', np.float64),
    ('L', np.float64),
    ('spin', np.float64),
    ('Teff', np.float64),
    ('mdot', np.float64),
    ('mdot_wind', np.float64),
    ('mdot_mt', np.float64),
    ('jspin', np.float64),
    ('jdot', np.float64),
    ('jdot_wind', np.float64),
    ('jdot_tide', np.float64),
    ('jdot_mt', np.float64),
    ('jdot_mb', np.float64),
    ('v_kick_x', np.float64),
    ('v_kick_y', np.float64),
    ('v_kick_z', np.float64),
    ('event', 'S20'),
])


def evolution_reached_endpoint(track):
    """Return whether the requested end time has a saved state."""
    times = track.data["time"]
    return bool(times.size and np.isclose(
        times[-1], track.max_evolution_time_myr, rtol=0., atol=1e-8,
    ))


def process_single_star_data(star):
    """Process single star evolution data

    Args:
        star: Single star instance

    Returns:
        Structured array
    """
    star_data = star.data

    # Build new dtype
    exclude_fields = {'event', 'type'}
    new_dtype_fields = []
    for name in star_data.dtype.names:
        if name not in exclude_fields:
            new_dtype_fields.append((name, star_data.dtype[name]))

    # Add new fields
    new_dtype_fields.extend([
        ('event', 'U16'),
        ('type', 'U8'),
    ])

    # Create result array
    result = np.zeros(len(star_data), dtype=new_dtype_fields)
    for name in star_data.dtype.names:
        if name not in exclude_fields:
            result[name] = star_data[name]

    # Process events
    events = star_data['event']
    mask_event = events != b'None'
    result['event'][mask_event] = events[mask_event].astype('U16')

    # Process type mapping
    result['type'] = type_mapping[star_data['type']]

    return result


def process_binary_star_data(binary, star1, star2):
    """Process binary star evolution data

    Args:
        binary: Binary instance
        star1: Primary star instance
        star2: Secondary star instance

    Returns:
        Structured array
    """
    binary_data = binary.data
    star1_data = star1.data
    star2_data = star2.data

    # Build new dtype
    exclude_fields = {'event', 'state', 'type1', 'type2'}
    new_dtype_fields = []

    for name in binary_data.dtype.names:
        if name not in exclude_fields:
            new_dtype_fields.append((name, binary_data.dtype[name]))

    # Add new fields
    new_dtype_fields.extend([
        ('v1_kick_x', 'f8'),
        ('v1_kick_y', 'f8'),
        ('v1_kick_z', 'f8'),
        ('v2_kick_x', 'f8'),
        ('v2_kick_y', 'f8'),
        ('v2_kick_z', 'f8'),
        ('event', 'U16'),
        ('state', 'U16'),
        ('type1', 'U8'),
        ('type2', 'U8'),
        ('bound', 'bool'),
    ])

    # Create result array
    result = np.zeros(len(binary_data), dtype=new_dtype_fields)
    for name in binary_data.dtype.names:
        if name not in exclude_fields:
            result[name] = binary_data[name]

    # Copy kick velocity vectors (v1_kick/v2_kick)
    result['v1_kick_x'] = star1_data['v_kick_x']
    result['v1_kick_y'] = star1_data['v_kick_y']
    result['v1_kick_z'] = star1_data['v_kick_z']

    result['v2_kick_x'] = star2_data['v_kick_x']
    result['v2_kick_y'] = star2_data['v_kick_y']
    result['v2_kick_z'] = star2_data['v_kick_z']

    # Process events
    events = binary_data['event']
    mask_event = events != b'None'
    result['event'][mask_event] = events[mask_event].astype('U16')

    # Process state
    result['bound'] = (result['ecc'] >= 0) & (result['ecc'] < 1)
    result['state'] = binary_data['state'].astype('U16')

    # Process type mapping
    result['type1'] = type_mapping[binary_data['type1']]
    result['type2'] = type_mapping[binary_data['type2']]

    return result
