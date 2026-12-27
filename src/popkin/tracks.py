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
    ('spin_ratio', np.float64),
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
    """The last saved row must reach the requested time, even on sub-year runs."""
    times = track.data["time"]
    # Compare after the same Myr -> yr -> Myr conversion as the solver.
    # An absolute tolerance can mistake the initial row for a short track.
    endpoint = track.max_evolution_time_myr * 1.e6 / 1.e6
    return bool(times.size and times[-1] == endpoint)


def _catalogue_dtype(native, labels, extra):
    """Keep the native numeric columns in order, then add the public labels."""
    fields = [(name, native[name]) for name in native.names if name not in labels]
    return np.dtype(fields + extra)


_SINGLE_COLUMNS = _catalogue_dtype(
    struct_dtype_single, ("event", "type"), [("event", "U16"), ("type", type_mapping.dtype)],
)
_BINARY_COLUMNS = _catalogue_dtype(
    struct_dtype_binary, ("event", "state", "type1", "type2"),
    [(f"v{number}_kick_{axis}", "f8") for number in (1, 2) for axis in "xyz"]
    + [("event", "U16"), ("state", "U16"), ("type1", type_mapping.dtype),
       ("type2", type_mapping.dtype), ("bound", "?")],
)


def _catalogue_rows(native, dtype):
    """Copy scalar columns and translate internal event flags once per track."""
    rows = np.zeros(len(native), dtype=dtype)
    for name in native.dtype.names:
        if native.dtype[name].kind == 'f':
            rows[name] = native[name]
    events = native['event']
    active = events != b'None'
    rows['event'][active] = events[active]
    return rows


def process_single_star_data(star):
    """Label an SSE track or one component of a BSE track."""
    rows = _catalogue_rows(star.data, _SINGLE_COLUMNS)
    rows['type'] = type_mapping[star.data['type']]
    return rows


def process_binary_star_data(binary, star1, star2):
    """Keep kick vectors in their original component slots on the shared clock."""
    native = binary.data
    if len(star1.data) != len(native) or len(star2.data) != len(native):
        raise ValueError('Binary and component tracks must have the same number of rows')
    rows = _catalogue_rows(native, _BINARY_COLUMNS)
    for number, star in ((1, star1), (2, star2)):
        field = f'type{number}'
        rows[field] = type_mapping[native[field]]
        for axis in 'xyz':
            rows[f'v{number}_kick_{axis}'] = star.data[f'v_kick_{axis}']
    rows['state'] = native['state']
    rows['bound'] = (native['ecc'] >= 0.) & (native['ecc'] < 1.)
    return rows
