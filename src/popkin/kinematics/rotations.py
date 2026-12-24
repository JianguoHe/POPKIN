"""Velocity offsets in the local Galactocentric frame."""

import numpy as np


def random_rotation_matrix(random_seed=None):
    """Generate a Haar-uniform random rotation matrix."""
    rng = np.random.default_rng(random_seed)

    q = rng.normal(size=4)
    q /= np.linalg.norm(q)

    w, x, y, z = q

    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
    ])


def rotate_velocity_offset_to_galactocentric(v_offset, random_seed=None):
    """Rotate an offset velocity into local Galactocentric cylindrical components."""

    # If input offset velocity is invalid
    if np.isnan(v_offset).any():
        return np.zeros(3)

    # Generate random rotation matrix
    rotation_matrix = random_rotation_matrix(random_seed=random_seed)

    # Rotate the pre-SN center-of-mass-frame offset into the local (vR, vT, vz) basis.
    v_gal = rotation_matrix @ v_offset

    return v_gal
