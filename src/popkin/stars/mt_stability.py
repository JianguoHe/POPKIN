"""Shao & Li (2014) stability fits for donors with an unevolved companion."""

from popkin.runtime.jit import conditional_njit


@conditional_njit
def stable_ms_transfer(donor_type, initial_mass, companion_mass, period_days, current_q, model):
    """Evaluate the selected fit using birth masses in donor order and the initial period.

    The fits use the initial mass ratio. POPKIN's fallback for a CHeB donor
    outside the rotation-dependent fit uses the current ratio instead.
    See Shao & Li (2014), doi:10.1088/0004-637X/796/1/37.
    """
    q = initial_mass / companion_mass
    if model == 'rotation dependent':
        if donor_type == 4 and initial_mass < 12.:
            return current_q <= 3.
        return q <= _rotation_q_limit(initial_mass, period_days)
    if model == 'half accretion':
        return _stable_half_accretion(donor_type, initial_mass, period_days, q)
    if model == 'thermal equilibrium':
        return q <= _thermal_q_limit(donor_type, initial_mass, period_days)
    raise ValueError('Unsupported mass_accretion_model')


@conditional_njit
def _rotation_q_limit(m, period):
    """Period intervals in days, labelled by their upper mass ratio."""
    p15 = 0.548 + 0.0945 * m - 0.001502 * m**2 + 1.0184e-5 * m**3 - 6.2267e-8 * m**4
    if period <= p15:
        return 1.5
    p2 = 0.1958 + 0.3278 * m - 0.01159 * m**2 + 0.0001708 * m**3 - 9.55e-7 * m**4
    if period <= p2:
        return 2.
    p25 = 6.0143 + 0.01866 * m - 0.0009386 * m**2 - 3.709e-5 * m**3 + 5.9106e-7 * m**4
    if period <= p25:
        return 2.5
    p3 = 24.6 - 1.85 * m + 0.0784 * m**2 - 0.0015 * m**3 + 1.024e-5 * m**4
    if period <= p3:
        return 3.
    if m <= 16.:
        p35 = 1772.8 - 551.48 * m + 66.14 * m**2 - 3.527 * m**3 + 0.07 * m**4
        p4 = 46511.2 - 10670 * m + 919.88 * m**2 - 35.25 * m**3 + 0.506 * m**4
    else:
        p35 = 82.17 - 5.697 * m + 0.17297 * m**2 - 0.00238 * m**3 + 1.206e-5 * m**4
        p4 = 153.03 - 8.967 * m + 0.2077 * m**2 - 0.00204 * m**3 + 6.677e-6 * m**4
    if period <= p35:
        return 3.5
    if period <= p4:
        return 4.
    if m <= 24.:
        p5 = 86434.6 - 15494.3 * m + 1041.4 * m**2 - 31.017 * m**3 + 0.345 * m**4
    else:
        p5 = 566.5 - 33.123 * m + 0.7589 * m**2 - 0.00776 * m**3 + 2.94e-5 * m**4
    return 5. if period <= p5 else 6.


@conditional_njit
def _stable_half_accretion(donor_type, m, period, q):
    """The evolved-donor fit has disjoint stable mass intervals."""
    if donor_type <= 1:
        p2 = 0.674 + 0.2149 * m - 0.009817 * m**2 + 0.000194 * m**3 - 1.365e-6 * m**4
        if period <= p2:
            return False
        if m <= 25.:
            return q <= 2.
        return q <= (2.2 if m <= 35. else 2.5)
    if q <= 1.8:
        return True
    if q <= 2.2:
        return m <= 10. or m >= 20.
    if q <= 2.5:
        return m <= 7. or m >= 45.
    return q < 3. and m > 45.


@conditional_njit
def _thermal_q_limit(donor_type, m, period):
    """Thermal equilibrium model. No positive ratio is stable below the MS period cut."""
    if donor_type <= 1:
        if m <= 20.:
            p2 = -0.2425 + 0.9489 * m - 0.1448 * m**2 + 0.009118 * m**3 - 0.0001953 * m**4
        else:
            p2 = -8.3961 + 1.1504 * m - 0.04213 * m**2 + 0.0006666 * m**3 - 3.689e-6 * m**4
        if period <= p2:
            return 0.
        if m <= 25.:
            return 1.6
        if m <= 30.:
            return 2.
        return 2.5 if m <= 40. else 3.
    if m > 20.:
        return 1.2
    if m > 15.:
        return 1.4
    if m > 10.:
        return 1.5
    if m > 8.:
        return 1.6
    if m > 7.:
        return 1.8
    return 2. if m > 5. else 2.2
