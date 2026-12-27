"""Instantaneous mass loss and velocity impulses in the pre-SN barycentric frame."""

import numpy as np

from popkin.constants import G, M_sun, R_sun, km, sec_per_year
from popkin.runtime.jit import conditional_njit

# Distances in R_sun, masses in M_sun, velocities in km/s.
_GM = G * M_sun / (R_sun * km**2)
_J_UNIT = km * sec_per_year / R_sun
_EPS = np.finfo(np.float64).eps


@conditional_njit
def _solve_kepler_anomaly(e, M):
    """Solve E - e sin E = M or e sinh H - H = M with a bracketed Newton step."""
    if not (0. <= e < np.inf and e != 1. and np.isfinite(M)):
        raise ValueError("Kepler's equation requires finite M and e >= 0 with e != 1")
    if e == 0. or M == 0.:
        return M

    # Both equations are odd. Reflect the ellipse about apastron as well.
    target = abs(M)
    turns = 0.
    reflect = False
    if e < 1.:
        phase = target % (2. * np.pi)
        if phase == 0. or phase == np.pi:
            return M
        turns = target - phase
        reflect = phase > np.pi
        target = 2. * np.pi - phase if reflect else phase
        lower, upper = target, min(np.pi, target + e, target / (1. - e))
        x = min(upper, target + 0.85 * e)
    else:
        lower = np.arcsinh(target / e)
        upper = min(lower + 1., target / (e - 1.))
        x = upper

    for _ in range(64):
        # Near periapsis, evaluate x - sin(x) or sinh(x) - x without
        # subtracting two nearly equal numbers when e is close to one.
        if x < 0.1:
            y = -x*x if e < 1. else x*x
            correction = x**3 * (1./6. + y * (1./120. + y * (1./5040. + y * (1./362880. + y/39916800.))))
            residual = abs(1. - e) * x + e * correction - target
        elif e < 1.:
            residual = x - e * np.sin(x) - target
        else:
            residual = e * np.sinh(x) - x - target

        if residual == 0. or upper - lower <= 4. * _EPS * x:
            break
        if residual < 0.:
            lower = x
        else:
            upper = x
        half = np.sin(0.5 * x) if e < 1. else np.sinh(0.5 * x)
        slope = abs(1. - e) + 2. * e * half**2
        trial = x - residual / slope
        if trial == x:
            break
        x = trial if lower < trial < upper else 0.5 * (lower + upper)
    else:
        raise ValueError("Kepler anomaly did not converge")

    if reflect:
        x = 2. * np.pi - x
    return np.copysign(turns + x, M)


@conditional_njit
def _initial_state(a, ecc, mass, reff, mean_anomaly):
    """Separation and relative velocity in the radial and prograde directions."""
    if ecc < 1.:
        # Keep one phase draw even on circular orbits for reproducible tracks.
        mean = np.random.uniform(0., 2. * np.pi) if mean_anomaly is None else mean_anomaly
        # Use the small signed angle near periapsis, including after a
        # complete revolution. A residual sin(2 pi) is amplified by 1/(1-e).
        phase = np.fmod(mean, 2. * np.pi)
        if abs(phase) > np.pi:
            phase -= np.copysign(2. * np.pi, phase)
        anomaly = _solve_kepler_anomaly(ecc, phase)
        ratio = (1. - ecc) + 2. * ecc * np.sin(0.5 * anomaly)**2
        radial = ecc * np.sin(anomaly)
    else:
        if mean_anomaly is None:
            if reff is None or not (0. < reff < np.inf and reff >= a * (ecc - 1.)):
                raise ValueError("Hyperbolic sampling requires reff at least as large as periapsis")
            # Uniform time inside the requested radius, on both branches.
            h_max = np.arccosh(max(1., (reff / a + 1.) / ecc))
            m_max = ecc * np.sinh(h_max) - h_max
            mean = np.random.uniform(-m_max, m_max)
        else:
            mean = mean_anomaly
        anomaly = _solve_kepler_anomaly(ecc, mean)
        ratio = (ecc - 1.) + 2. * ecc * np.sinh(0.5 * anomaly)**2
        radial = ecc * np.sinh(anomaly)

    scale = np.sqrt(_GM * mass / a) / ratio
    transverse = np.sqrt(abs(1. - ecc) * (1. + ecc))
    return a * ratio, np.array([scale * radial, scale * transverse, 0.])


@conditional_njit
def _kick_velocity(kick, sigma):
    if kick is not None:
        if kick.shape != (3,) or not np.isfinite(kick).all():
            raise ValueError("A surviving star requires a finite three-component kick")
        return kick.astype(np.float64)
    if sigma is not None:
        if not 0. <= sigma < np.inf:
            raise ValueError("Kick dispersion must be finite and non-negative")
        return sigma * np.random.standard_normal(size=3)
    return np.zeros(3)


@conditional_njit
def _outgoing_velocity(velocity, transverse, potential, speed, ex, et):
    """Relative velocity on the outgoing asymptote, including gravitational deflection."""
    # In the (radial, transverse) basis the eccentricity vector is (ex, et).
    # Rotate its unit vector by the outgoing true anomaly at infinity:
    # cos(nu_inf) = -1/e, sin(nu_inf) = h v_inf / (GM e).
    w = speed * transverse / potential
    scale = speed / (ex * ex + et * et)
    radial = scale * (-ex - w * et)
    tangential = scale * (-et + w * ex)
    if transverse == 0.:
        return np.array([speed, 0., 0.])
    return np.array([radial, tangential * (velocity[1] / transverse),
                     tangential * (velocity[2] / transverse)])


@conditional_njit
def post_supernova_orbit(
    a, ecc, m1_pre, m2_pre, m1_post=None, m2_post=None, kick=None, sigma=None,
    impact=0., reff=None, kick2=None, mean_anomaly=None,
):
    """Apply both impulses at a single orbital phase.

    Masses use M_sun. The positive magnitude of the semi-major axis and
    the hyperbolic sampling radius reff use R_sun. Velocities use km/s.
    +x points from body 2 to body 1, +y is prograde and +z follows the
    initial orbital angular momentum. Both kicks use this same frame.
    The companion impact acts along -x. If kick is absent, sigma gives
    the one-dimensional Gaussian dispersion. Optional mean_anomaly is
    in radians. Otherwise sample uniformly in time.

    Return (state, |a|, e, J, closest_future_distance, recoil, v1, v2, trend).
    J is the total orbital angular momentum in M_sun R_sun²/yr. All
    velocities refer to the original barycentre. Bound pairs return
    their recoil. Disrupted pairs return individual velocities at
    infinity and a radial trend. Marginal escape has infinite |a| and
    zero relative speed at infinity. Complete destruction gives state
    None and only the surviving velocity, if any.
    """
    if not (0. < a < np.inf and 0. <= ecc < np.inf and ecc != 1.):
        raise ValueError("Initial orbit requires finite a > 0 and e >= 0 with e != 1")
    if m1_post is None:
        m1_post = m1_pre
    if m2_post is None:
        m2_post = m2_pre
    if not (0. < m1_pre < np.inf and 0. < m2_pre < np.inf
            and 0. <= m1_post < np.inf and 0. <= m2_post < np.inf):
        raise ValueError("Initial masses must be positive and remnant masses non-negative and finite")
    if not 0. <= impact < np.inf:
        raise ValueError("Impact speed must be finite and non-negative")

    initial_mass = m1_pre + m2_pre
    mass = m1_post + m2_post
    # A destroyed star has no kick. In particular its saved kick may be NaN.
    dv1 = _kick_velocity(kick, sigma) if m1_post > 0. else np.zeros(3)
    dv2 = _kick_velocity(kick2, None) if m2_post > 0. else np.zeros(3)
    dv2[0] -= impact
    radius, initial = _initial_state(a, ecc, initial_mass, reff, mean_anomaly)
    if m1_post == 0. or m2_post == 0.:
        v1 = (m2_pre / initial_mass) * initial + dv1 if m1_post > 0. else None
        v2 = -(m1_pre / initial_mass) * initial + dv2 if m2_post > 0. else None
        return None, None, None, None, None, None, v1, v2, None

    # Momentum balance, including the recoil from symmetric mass loss.
    blaauw = (m1_post * m2_pre - m2_post * m1_pre) / initial_mass
    recoil = (blaauw * initial + m1_post * dv1 + m2_post * dv2) / mass
    impulse = dv1 - dv2
    velocity = initial + impulse
    transverse = np.hypot(velocity[1], velocity[2])
    h = radius * transverse
    angular_momentum = (m1_post * m2_post / mass) * h * _J_UNIT

    # Twice the specific energy. Advance from the known pre-SN energy
    # to avoid catastrophic cancellation for very eccentric initial orbits.
    before = (-1. if ecc < 1. else 1.) * _GM * initial_mass / a
    loss = 2. * _GM * (initial_mass - mass) / radius
    work = np.dot(impulse, initial + velocity)
    energy = before + loss + work
    if abs(energy) <= 16. * _EPS * (abs(before) + abs(loss) + abs(work)):
        energy = 0.
    potential = _GM * mass / radius
    ex = transverse**2 / potential - 1.
    et = -velocity[0] * transverse / potential
    eccentricity = np.hypot(ex, et)
    periapsis = h**2 / (_GM * mass * (1. + eccentricity))

    if energy < 0.:
        if transverse == 0.:
            raise ValueError("A radial bound collision has no regular binary orbit")
        if initial_mass == mass and impulse[0] == 0. and impulse[1] == 0. and impulse[2] == 0.:
            return 'bound', a, ecc, angular_momentum, a * (1. - ecc), recoil, None, None, None
        axis = -_GM * mass / energy
        # Only clip rounding at the representable upper end of an ellipse.
        eccentricity = min(eccentricity, np.nextafter(1., 0.))
        return 'bound', axis, eccentricity, angular_momentum, periapsis, recoil, None, None, None

    closing = velocity[0] < 0.
    closest = periapsis if closing else radius
    trend = 'closing' if closing else 'leaving'
    axis = _GM * mass / energy if energy > 0. else np.inf
    eccentricity = max(1., eccentricity) if energy > 0. else 1.
    relative = _outgoing_velocity(velocity, transverse, potential, np.sqrt(energy), ex, et)
    v1 = recoil + (m2_post / mass) * relative
    v2 = recoil - (m1_post / mass) * relative
    return 'disrupted', axis, eccentricity, angular_momentum, closest, None, v1, v2, trend
