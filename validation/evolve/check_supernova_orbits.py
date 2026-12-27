"""Compare the outgoing velocities against direct Newtonian two-body integration."""

import numpy as np
from scipy.integrate import solve_ivp

from popkin.constants import G, M_sun, R_sun, km
from popkin.stars.sn_binary import post_supernova_orbit


def relative_motion(_, state):
    position = state[:3]
    return np.r_[state[3:], -position / np.linalg.norm(position)**3]


def check_case(ecc, anomaly, velocity):
    """Start from a known eccentric anomaly and prescribe the post-SN velocity."""
    axis = 50.
    before, after = 10., 6.4
    gm = G * M_sun / (R_sun * km**2)
    radius = axis * (1. - ecc * np.cos(anomaly))
    speed_unit = np.sqrt(gm * after / radius)
    # Project the Cartesian velocity in the initial orbital plane onto
    # the instantaneous radial and transverse directions.
    radius_vector = axis * np.array([np.cos(anomaly) - ecc, np.sqrt(1. - ecc**2) * np.sin(anomaly), 0.])
    orbital = np.sqrt(gm * before * axis) / radius * np.array(
        [-np.sin(anomaly), np.sqrt(1. - ecc**2) * np.cos(anomaly), 0.])
    radial = radius_vector / radius
    initial = np.array([orbital @ radial, orbital @ np.cross([0., 0., 1.], radial), 0.])
    kick = velocity * speed_unit - initial
    result = post_supernova_orbit(axis, ecc, 5., 5., 1.4, 5., kick=kick,
                                  mean_anomaly=anomaly - ecc * np.sin(anomaly))
    if result[0] != 'disrupted':
        raise AssertionError('Expected escape')
    # In r0 and sqrt(GM/r0) units the relative motion has GM = 1.
    # Extrapolate the leading 1/t velocity correction at large distances.
    times = [5.e5, 1.e6]
    solution = solve_ivp(relative_motion, (0., times[-1]), np.r_[1., 0., 0., velocity],
                         method='DOP853', t_eval=times, rtol=2.e-12, atol=1.e-13)
    if not solution.success:
        raise RuntimeError(solution.message)
    infinity = (2. * solution.y[3:, 1] - solution.y[3:, 0]) * speed_unit
    first, second = result[6:8]
    momentum = 1.4 * (0.5 * initial + kick) - 5. * 0.5 * initial
    np.testing.assert_allclose(1.4 * first + 5. * second, momentum, rtol=2.e-12, atol=1.e-10)
    np.testing.assert_allclose(first - second, infinity, rtol=1.e-8, atol=1.e-6)
    return np.linalg.norm(first - second - infinity)


if __name__ == '__main__':
    errors = []
    for eccentricity, phase in [(0., 0.), (0.6, 1.2), (0.95, -0.4), (0.9999, 0.003)]:
        for radial in (-1.8, 0., 1.8):
            for transverse in (1.7, -1.7):
                for vertical in (0., 0.6):
                    vector = np.array([radial, transverse, vertical])
                    errors.append(check_case(eccentricity, phase, vector))
    print(f"{len(errors)} encounters, maximum relative-velocity vector error {max(errors):.3g} km/s")
