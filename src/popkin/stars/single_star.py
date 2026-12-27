"""Rapid single-star evolution and the stellar structure shared with binaries.

SingleStar keeps the analytic fits alongside the phases that use them. The
evolution loop advances the clock in years, while the fits use ages in Myr.
"""

import numpy as np
from numba import float64, int64, types, from_dtype
from popkin.runtime.jit import conditional_jitclass
from popkin.stars.metallicity.zcnst import zcnsts_set
from popkin.stars.binding_energy import z002, z0001, z00001
from popkin.stars.binding_energy.xl2010 import XL_MASSES, lambda_XL2010
from popkin.constants import ahe, aco, tiny, period_to_sep, sec_per_year, Z_sun, R_sun, T_eff_sun
from popkin.tracks import struct_dtype_single
from popkin.config import RunConfig
from popkin.stars._parameters import (
    initial_spin_scheme, compact_star_max_timestep, radial_change_fraction,
    ccsn_remnant_prescription, ccsn_remnant_maltsev_fallback, ccsn_remnant_maltsev_fallback_model,
    ccsn_kick_prescription, ccsn_kick_maxwellian_sigma, ccsn_kick_bh_scaling,
    ccsn_kick_lognormal_mu, ccsn_kick_lognormal_sigma, ccsn_kick_lognormal_vmax, 
    ecsn_kick_maxwellian_sigma, aic_kick_maxwellian_sigma,
    ecsn_core_mass_threshold, chandrasekhar_mass, max_ns_mass, wd_use_modified_mestel_cooling,
    ce_lambda_prescription, ce_internal_energy_fraction,
    magnetic_braking_prescription, magnetic_braking_radius_exponent, 
    wind_model, reimers_eta, reimers_tidal_enhancement, wr_hamann_wind_factor, lbv_belczynski_wind_factor,
)


# Fraction of t_hook occupied by the rapid turn in the MS fits (Hurley et al. 2000, eq. 15).
_HOOK_WIDTH = 0.01

# Helium-core boundaries in M_sun used by POPKIN for the CO, ONe and CCSN channels.
_M_HE_ONE = 1.83
_M_HE_CCSN = 2.25

# OB wind temperature boundaries [K] and local wind-loss limit near a switch.
_VINK_2001_BOUNDS = (12500., 25000., 50000.)
_VINK_MIN_TEMP = 8000.
_VMS_MIN_MASS = 100.
_LBV_MIN_LUMINOSITY = 6.e5
_LBV_RADIUS_FRACTION = 0.02
_GAMMA_E_COEFFICIENT = 2.49e-5
_WIND_JUMP_MASS_FRACTION = 0.001
# Local resolution for a transferring binary sitting on an OB wind jump.
_OB_JUMP_TOLERANCE_K = 0.1
_OB_EXCHANGE_FRACTION = 1.e-6

# Maximum fractional spin loss from magnetic braking per stellar step.
_MB_SPIN_FRACTION = 0.03
_SOLAR_TURNOVER_TIME = 2.8e6 / sec_per_year  # yr, Van et al. (2019)


# Midpoints select the lower tabulated mass on an exact tie.
_WJL_MIDPOINTS = np.array([1.5, 3., 5., 7., 9., 15., 25., 35., 50.])
_XL_MIDPOINTS = 0.5 * (XL_MASSES[:-1] + XL_MASSES[1:])


# Single star class
spec = [
    ('type', int64),                        # stellar type
    ('Z', float64),                         # initial metallicity
    ('mass_zams', float64),                 # stellar mass at zams [unit: M_sun]
    ('mass0', float64),                     # effective initial mass [unit: M_sun]
    ('mass', float64),                      # current mass [unit: M_sun]
    ('_hg_envelope_merger', types.boolean),   # an absorbed MS companion did not mix into the HG core
    ('mass_pre_sn', float64),               # mass immediately before the latest supernova [unit: M_sun]
    ('R', float64),                         # radius [unit: R_sun]
    ('L', float64),                         # luminosity [unit: L_sun]
    ('dt', float64),                        # evolutionary timestep [unit: yr]
    ('Teff', float64),                      # effective temperature [K]
    ('spin', float64),                      # spin angular frequency [unit: 1/yr]
    ('jspin', float64),                     # spin angular momentum [unit: M_sun R_sun^2 / yr]
    ('M_core', float64),                    # mass of core [unit: M_sun]
    ('M_co_core', float64),                 # mass of CO core [unit: M_sun]
    ('M_conv_env', float64),                # mass of convective envelope [unit: M_sun]
    ('R_core', float64),                    # radius of core [unit: R_sun]
    ('R_conv_env', float64),                # radius of convective envelope [unit: R_sun]
    ('R_rl', float64),                      # radius of roche lobe [unit: R_sun]
    ('R_mt', float64),                      # fitted radius used to calculate the mass-transfer rate [unit: R_sun]
    ('mdot', float64),                      # mass-change rate [unit: M_sun / yr]
    ('mdot_wind', float64),                 # mass-change rate due to stellar wind [unit: M_sun / yr]
    ('mdot_wind_loss', float64),            # stellar-wind mass-loss rate [unit: M_sun / yr]
    ('mdot_wind_acc', float64),             # stellar-wind accretion rate [unit: M_sun / yr]
    ('mdot_mt', float64),                   # mass-transfer rate [unit: M_sun / yr]
    ('jdot', float64),                      # total rate of change of spin angular momentum [unit: M_sun R_sun^2 / yr^2]
    ('jdot_wind', float64),                 # rate of change of spin angular momentum due to stellar wind [unit: M_sun R_sun^2 / yr^2]
    ('jdot_tide', float64),                 # rate of change of spin angular momentum due to tides [unit: M_sun R_sun^2 / yr^2]
    ('jdot_mt', float64),                   # rate of change of spin angular momentum due to mass transfer [unit: M_sun R_sun^2 / yr^2]
    ('jdot_mb', float64),                   # rate of change of spin angular momentum due to magnetic braking [unit: M_sun R_sun^2 / yr^2]
    ('time', float64),                      # evolutionary time [unit: yr]
    ('age', float64),                       # stellar age [unit: Myr]
    ('step', int64),                        # current iteration number
    ('max_evolution_time_myr', float64),
    ('max_evolution_steps', int64),
    ('data', from_dtype(struct_dtype_single)[:]),   # Array for storing properties at each timestep
    ('zpars', float64[:]),                  # metallicity-related parameters
    ('msp', float64[:]),                    # main-sequence branch coefficients
    ('gbp', float64[:]),                    # giant branch coefficients
    ('t_ms', float64),                      # hydrogen or helium main-sequence lifetime [Myr]
    ('t_hook', float64),                    # fitted hook time [Myr], even when the amplitude is zero
    ('_inherited_co_core', float64),         # CO mass inherited from a stripped EAGB star
    ('_h_track_mass', float64),             # mass0 of the current H-rich fits, NaN for other tracks
    ('tn', float64),                        # nuclear burning timescale
    ('tscls', float64[:]),                  # timescales to reach different evolutionary stages
    ('lums', float64[:]),                   # characteristic luminosities
    ('GB', float64[:]),                     # giant branch parameters
    ('f_fb', float64),                      # fraction of fallback material after supernova explosion
    ('kick_mean', float64),                 # mean kick speed for the Mandel et al. (2020) prescription [unit: km/s]
    ('kick_sigma', float64),                # standard deviation of the kick-speed distribution [unit: km/s]
    ('rg', float64),                        # giant-branch or Hayashi-track radius [R_sun]
    ('k3', float64),                        # spin angular momentum of core is jspin_core=k3*omega*mc*rc**2
    ('k2', float64),                        # spin angular momentum of envelope is jspin_envelop=k2*omega*me*re**2
    ('tau_kh', float64),                    # Kelvin-Helmholtz timescale
    ('tau_dyn', float64),                   # dynamical timescale
    ('lambda_bind', float64),               # binding energy parameter for common envelope evolution
    ('event', types.string),                # AIC, ECSN, CCSN, PPISN, PISN, Ia, or None
    ('v_kick', float64[:]),                 # kick velocity imparted by the supernova explosion
    ('first_mt_case', int64),               # mass-transfer case of the first episode in which this star acts as the donor
    ('index', int64),                       # stellar index, used as random seed
]


@conditional_jitclass(spec)
class SingleStar:
    """Evolve one star, either in isolation or as a binary component.

    Masses are in solar units. ``mass_zams`` stores the input mass and stays
    fixed. ``mass0`` is the effective initial mass used by the SSE fits. It
    can change after mass transfer, a helium flash or envelope stripping.
    ``mass`` is the current mass, including wind and mass-transfer updates.

    The integration clock (``time``, ``dt``) uses years. The effective track
    age (``age``) and the fitted lifetimes (``t_ms``, ``tn``, ``tscls``) use Myr.
    """

    def __init__(self, type, Z, mass, index=0,
                 max_evolution_time_myr=RunConfig.max_evolution_time,
                 max_evolution_steps=RunConfig.max_evolution_steps):
        if not 0 <= type <= 15 or type != int(type):
            raise ValueError('Stellar type must be an integer in 0..15')
        if not np.isfinite(mass) or mass < 0. or (mass == 0. and type != 15):
            raise ValueError('Initial mass must be finite and positive for a surviving star')
        if not 0. < Z < 1.:
            raise ValueError('Metallicity must be a finite mass fraction between zero and one')
        if not np.isfinite(max_evolution_time_myr) or max_evolution_time_myr <= 0:
            raise ValueError('max_evolution_time_myr must be finite and positive')
        if max_evolution_steps < 1:
            raise ValueError('max_evolution_steps must be positive')
        self.type = type
        self.Z = Z
        self.mass_zams = mass
        self._hg_envelope_merger = False
        self.mass0 = mass
        self.mass = mass
        self.mass_pre_sn = np.nan
        self.R = 0.
        self.L = 0.
        self.dt = 0.
        self.Teff = T_eff_sun
        self.spin = 0.
        self.jspin = 0.
        self.M_core = 0.
        self.M_co_core = 0.
        self.M_conv_env = 0.
        self.R_core = 0.
        self.R_conv_env = 0.
        self.R_rl = 0.
        self.R_mt = 0.
        self.mdot = 0.
        self.mdot_wind = 0.
        self.mdot_wind_loss = 0.
        self.mdot_wind_acc = 0.
        self.mdot_mt = 0.
        self.jdot = 0.
        self.jdot_wind = 0.
        self.jdot_tide = 0.
        self.jdot_mt = 0.
        self.jdot_mb = 0.
        self.time = 0.
        self.age = 0.
        self.step = 0
        self.max_evolution_time_myr = max_evolution_time_myr
        self.max_evolution_steps = max_evolution_steps
        self.data = np.zeros(max_evolution_steps, dtype=struct_dtype_single)
        self.zpars = np.zeros(20)
        self.msp = np.zeros(200)
        self.gbp = np.zeros(200)
        self.t_ms = 0.
        self.t_hook = 0.
        self._inherited_co_core = 0.
        self._h_track_mass = np.nan
        self.tn = 0.
        self.tscls = np.zeros(20)
        self.lums = np.zeros(10)
        self.GB = np.zeros(20)
        self.f_fb = 0.
        self.kick_mean = 0.
        self.kick_sigma = 0.
        self.rg = 0.
        self.k3 = 0.21
        self.k2 = 0.21
        self.tau_kh = 1
        self.tau_dyn = 1
        self.lambda_bind = 0.5
        self.event = 'None'
        self.v_kick = np.full(3, np.nan)
        self.first_mt_case = 0
        self.index = index
        zcnsts_set(self)                    # set metallicity-related constants
        self._initialize_star()
        np.random.seed(index)               # set random seed

    # ------------------------------------------------------------------------------------------------------------------
    #                                                 Evolve a single star
    # ------------------------------------------------------------------------------------------------------------------
    def evolve(self, loop=True):
        """Advance an isolated star or prepare one step for a disrupted binary.

        With loop=False the binary owns the clock and saves both components
        together. Preserve an explosion and its kick for that caller.
        """
        end_time = self.max_evolution_time_myr * 1.e6
        while self.step < self.max_evolution_steps:
            self.update()
            if self.event in ('AIC', 'ECSN', 'CCSN', 'PPISN', 'PISN', 'Ia'):
                self.dt = 1.e-6
                self._clear_rates()
                if not loop:
                    return
                # The event and the first post-event row share a timestamp.
                self.save()
                self.step += 1
                if self.step >= self.max_evolution_steps:
                    return

            self.reset()
            self.magnetic_braking()
            self.stellar_wind()
            self.refresh()
            self.timestep()

            # Land exactly on each Galactic age-window boundary and the endpoint.
            boundary = min(end_time, ((self.time // 1.e9) + 1.) * 1.e9)
            remaining = boundary - self.time
            self.dt = min(self.dt, remaining)
            if not loop:
                return
            if self.time >= end_time:
                self.finish()
                return

            next_time = boundary if self.dt == remaining else self.time + self.dt
            if not next_time > self.time:
                raise ValueError('Single-star timestep did not advance the clock')
            self.save()
            self.time = next_time
            self.age += self.dt / 1.e6
            self.step += 1

    # ------------------------------------------------------------------------------------------------------------------
    #                                                     Finish evolution
    # ------------------------------------------------------------------------------------------------------------------
    def finish(self):
        self.save()
        self.data = self.data[:self.step + 1]

    # ------------------------------------------------------------------------------------------------------------------
    #                                                  Save the current state
    # ------------------------------------------------------------------------------------------------------------------
    def save(self):
        """Write the current state, including the physical spin fraction."""
        if self.step >= len(self.data):
            raise RuntimeError('No space left to save a single-star state')
        row = self.data[self.step]
        row['time'] = self.time / 1e6
        row['type'] = self.type
        row['mass'] = self.mass
        row['M_core'] = self.M_core
        row['M_conv_env'] = self.M_conv_env
        row['R'] = self.R_mt
        row['R_core'] = self.R_core
        row['R_conv_env'] = self.R_conv_env
        row['L'] = self.L
        row['spin'] = self.spin
        row['spin_ratio'] = self.spin_ratio()
        row['Teff'] = self.Teff
        row['event'] = self.event_map()
        row['mdot'] = self.mdot
        row['mdot_wind'] = self.mdot_wind
        row['mdot_mt'] = self.mdot_mt
        row['jspin'] = self.jspin
        row['jdot'] = self.jdot
        row['jdot_wind'] = self.jdot_wind
        row['jdot_tide'] = self.jdot_tide
        row['jdot_mt'] = self.jdot_mt
        row['jdot_mb'] = self.jdot_mb
        row['v_kick_x'] = self.v_kick[0]
        row['v_kick_y'] = self.v_kick[1]
        row['v_kick_z'] = self.v_kick[2]

    # ------------------------------------------------------------------------------------------------------------------
    #                                              Update the current state
    # ------------------------------------------------------------------------------------------------------------------
    def update(self):
        # Refresh the total mass-change and spin-angular-momentum-change rates.
        # 刷新变量(总的质量/自旋角动量变化率)
        self.refresh()

        # Apply the rates from the preceding step. The birth mass stays fixed.
        self.mass += self.mdot * self.dt

        # Follow the current mass track on the MS and HeMS.
        if self.type in (0, 1, 7):
            self.mass0 = self.mass
            # Fractional age within the current evolutionary phase.
            # 年龄在当前演化阶段的占比
            age_frac = self.age / self.t_ms
            self._refresh_track()
            self.age = self.t_ms * age_frac
            # For hydrogen main-sequence stars that are fully convective (<0.35) or have convective cores (>1.25),
            # mass accretion increases the core mass and makes the star effectively younger.
            # 对于全对流(<0.35)/有对流核(>1.25)的氢主序星, 增加质量会导致核增长, 从而变得更年轻
            if self.type != 7 and self.mdot > 0 and (self.mass < 0.35 or self.mass > 1.25):
                self.age = self.age * (1 - self.mdot * self.dt / self.mass)
        elif self.type == 2 and not self._hg_envelope_merger:
            self._update_hg_track()
        else:
            self._refresh_track()

        # Determine luminosity, radius, core mass, core radius, convective-envelope mass/radius, and gyration coefficients.
        # 确定恒星的光度、半径、核质量、核半径、对流包层质量/半径/转动惯量系数
        self.StellarProp()

        # A massless remnant has no spin or stellar timescales to update.
        if self.type == 15:
            return

        # The binary solver combines the natal kick with orbital motion and mass loss.
        if self.event in ('AIC', 'ECSN', 'CCSN', 'PPISN'):
            self.SN_kick()

        self._refresh_surface()
        self._update_spin()

    def _refresh_surface(self):
        """Refresh output radius, temperature and timescales after a structural change."""
        # Retain the fitted radius for mass transfer and output. Intrinsic
        # properties of a non-degenerate donor use the Roche-limited surface.
        self.R_mt = self.R
        if self.type <= 9 and self.R_rl > 0.:
            self.R = min(self.R, self.R_rl)

        if not (0. < self.R < np.inf and 0. < self.L < np.inf and 0. < self.mass < np.inf):
            raise ValueError('A surviving star needs finite positive mass, luminosity and radius')

        # Update the surface temperature.
        self.Teff = T_eff_sun * (self.L / self.R ** 2) ** (1 / 4)

        # Update the Kelvin-Helmholtz timescale.
        self.tau_kh = 3.138e7 * self.mass / (self.R * self.L)
        if self.type in (0, 1, 7) or self.type >= 10:
            self.tau_kh = self.tau_kh * self.mass
        else:
            self.tau_kh = self.tau_kh * (self.mass - self.M_core)

        # Update the dynamical timescale.
        self.tau_dyn = 5.05e-5 * np.sqrt(self.R ** 3 / self.mass)

    def _refresh_track(self):
        """Reuse H-rich fits only while the effective mass is exactly unchanged."""
        if self.type <= 6 and self.mass0 >= 0.1 and self.mass0 == self._h_track_mass:
            self._set_nuclear_time()
        else:
            self.StellarCal()

    def _update_hg_track(self):
        """Preserve HG progress when a mass change permits a new effective track."""
        # POPKIN also tries a new track for accretors and stars above M_FGB.
        # GB[9] is the core mass at the end of the HG in either mass regime.
        previous_mass0 = self.mass0
        tau = self._hg_fraction()
        self.mass0 = self.mass
        self._refresh_track()
        if self.GB[9] < self.M_core:
            # Reject only the effective track. Keep the actual mass change.
            self.mass0 = previous_mass0
            self.StellarCal()
            return
        self.age = self.t_ms + (self.tscls[1] - self.t_ms) * tau

    # ------------------------------------------------------------------------------------------------------------------
    #                                                  Refresh variables
    # ------------------------------------------------------------------------------------------------------------------
    def refresh(self):
        self.mdot_wind = self.mdot_wind_loss + self.mdot_wind_acc
        self.mdot = self.mdot_wind + self.mdot_mt
        self.jdot = self.jdot_mb + self.jdot_wind + self.jdot_mt + self.jdot_tide

    # ------------------------------------------------------------------------------------------------------------------
    #                                                   Reset variables
    # ------------------------------------------------------------------------------------------------------------------
    def _clear_rates(self):
        """End a secular step without erasing an explosion or its kick."""
        self.mdot = self.mdot_wind = self.mdot_wind_loss = self.mdot_wind_acc = self.mdot_mt = 0.
        self.jdot = self.jdot_wind = self.jdot_mb = self.jdot_mt = self.jdot_tide = 0.

    def reset(self):
        self._clear_rates()
        self.event = 'None'
        self.v_kick.fill(np.nan)
        self.mass_pre_sn = np.nan

    # ------------------------------------------------------------------------------------------------------------------
    #                                                    Event mapping
    # ------------------------------------------------------------------------------------------------------------------
    def event_map(self):
        if self.event == 'None':
            return b'None'
        if self.event == 'AIC':
            return b'AIC'
        if self.event == 'ECSN':
            return b'ECSN'
        if self.event == 'CCSN':
            return b'CCSN'
        if self.event == 'PPISN':
            return b'PPISN'
        if self.event == 'PISN':
            return b'PISN'
        if self.event == 'Ia':
            return b'Ia'
        return None

    def _initialize_star(self):
        """Start the requested track phase at elapsed time zero, before any wind loss."""
        requested = self.type
        self.StellarCal()
        if 2 <= requested <= 6:
            if requested == 2:
                self.age = self.t_ms
            elif requested == 3:
                self.age = self.tscls[1]
            elif requested == 4:
                self.age = self.tscls[2]
            elif requested == 5:
                self.age = self.tscls[2] + self.tscls[3]
            else:
                self.age = self.tscls[13]
            if self.age >= self.tn:
                raise ValueError('Requested initial giant phase is absent from this mass and metallicity track')
        elif requested in (8, 9):
            self.age = self.t_ms if requested == 8 else self._he_giant_entry_age()

        self.StellarProp()
        if requested in (2, 3, 4, 5, 6, 8, 9) and self.type != requested:
            raise ValueError('Requested initial phase is absent from this mass and metallicity track')
        if self.type == 15:
            return
        self._refresh_surface()
        # Synchronous rotation is applied later when the orbit is available.
        if initial_spin_scheme in ('fitting', 'spin-orbit-resonance'):
            vrot = 330 * self.mass0 ** 3.3 / (15 + self.mass0 ** 3.45)
            self.spin = 45.35 * vrot / self.R
        else:
            raise ValueError(
                "Unsupported initial_spin_scheme. Expected one of: 'fitting', 'spin-orbit-resonance'."
            )

        self.cal_jspin()

    def _he_giant_entry_age(self):
        """Locate the first HeGB radius crossing on the helium shell track."""
        lower, upper = self.t_ms, self.tn
        if upper <= lower:
            raise ValueError('No helium shell phase at this mass')
        # The same radius comparison selects HeHG or HeGB during evolution.
        for _ in range(64):
            mid = (lower + upper) * 0.5
            if mid == lower or mid == upper:
                break
            lum = self.l_gb(self.GB[8], mid)
            if self.r_he_hg(self.mass, lum, self.r_he_zams(), self.lums[2]) < self.r_he_gb(lum):
                lower = mid
            else:
                upper = mid
        if upper == self.tn:
            raise ValueError('Requested HeGB phase is absent from this helium track')
        return upper

    # ------------------------------------------------------------------------------------------------------------------
    #                                                spin angular momentum
    # ------------------------------------------------------------------------------------------------------------------
    def moment_of_inertia(self):
        """Core plus envelope in M_sun R_sun^2, using the physical radius."""
        return (self.k2 * (self.mass - self.M_core) * self.R ** 2
                + self.k3 * self.M_core * self.R_core ** 2)

    def critical_spin(self):
        """Keplerian angular frequency at the stellar surface in rad/yr."""
        return 2 * np.pi * np.sqrt(self.mass * period_to_sep ** 3 / self.R ** 3)

    def spin_ratio(self):
        """Fraction of critical rotation at the physical surface, zero for a destroyed star."""
        if self.type == 15 or self.mass <= 0. or self.R <= 0.:
            return 0.
        return max(0., min(1., self.spin / self.critical_spin()))

    def cal_jspin(self):
        self.jspin = self.spin * self.moment_of_inertia()

    def _update_spin(self):
        """Apply the previous torques to J, then use the new stellar structure."""
        inertia = self.moment_of_inertia()
        if inertia <= 0.:
            raise ValueError('A surviving star must have positive moment of inertia.')
        angular_momentum = self.jspin + self.jdot * self.dt
        # Keep the SSE numerical floor and the surface break-up limit. A
        # structural change can lower this limit even without a tidal torque.
        self.jspin = min(max(1.e-10, angular_momentum), inertia * self.critical_spin())
        self.spin = self.jspin / inertia

    def convective_turnover_time(self):
        """Eddy turnover time in years (Hurley et al. 2002, eq. 31)."""
        # The fitted envelope can extend beyond the Roche-lobe-limited surface.
        depth = min(self.R_conv_env, self.R - self.R_core)
        if depth <= 0. or self.M_conv_env <= 0. or self.L <= 0.:
            return 0.
        return 0.4311 * (self.M_conv_env * depth * (self.R - 0.5 * depth) / (3 * self.L)) ** (1 / 3)

    def cal_jdot_mb_rappaport1983(self):
        """Convert the cgs torque to M_sun R_sun^2 / yr^2 for spin in rad/yr."""
        return (
            -3.8e-30 * self.mass * self.R ** magnetic_braking_radius_exponent
            * self.spin ** 3 * R_sun ** 2 / sec_per_year
        )

    def magnetic_braking(self):
        """Set the magnetic torque. The phase step is chosen later in timestep()."""
        self.jdot_mb = 0.
        if self.type >= 10 or self.type == 7:
            return
        if self.type <= 1 and not 0.35 < self.mass < 1.25:
            return
        if self.M_conv_env <= 0. or self.R_conv_env <= 0.:
            return

        if magnetic_braking_prescription == 'hurley2002':
            self.jdot_mb = -5.83e-16 * self.M_conv_env * (self.R * self.spin) ** 3 / self.mass
        elif magnetic_braking_prescription == 'rappaport1983':
            self.jdot_mb = self.cal_jdot_mb_rappaport1983()
        elif magnetic_braking_prescription == 'van2019':
            boost = (self.convective_turnover_time() / _SOLAR_TURNOVER_TIME) ** 2
            self.jdot_mb = self.cal_jdot_mb_rappaport1983() * boost
        else:
            raise ValueError("Unsupported magnetic_braking_prescription.")

    # ------------------------------------------------------------------------------------------------------------------
    #                             Limit mass and radius changes before advancing the evolution.
    # ------------------------------------------------------------------------------------------------------------------
    def limit_mass_radius_change(self):
        self.mdot = self.mdot_wind_loss + self.mdot_wind_acc + self.mdot_mt

        if self.type >= 10:
            # A WD can reach the threshold by wind capture even when detached.
            if self.type <= 12 and self.mdot > 0.:
                limit = ecsn_core_mass_threshold if self.type == 12 else chandrasekhar_mass
                if self.mass < limit:
                    self.dt = min(self.dt, (limit - self.mass) / self.mdot)
            return

        # Limit mass change to 1% per timestep
        if abs(self.mdot * self.dt) > 0.01 * self.mass:
            self.dt = min(self.dt, 0.01 * self.mass / abs(self.mdot))

        # Limit net mass loss to the remaining envelope mass
        envelope_mass = max(self.mass - self.M_core, 0.0)
        if self.mdot < 0 and -self.mdot * self.dt > envelope_mass:
            self.dt = min(self.dt, envelope_mass / -self.mdot)

        if self.step <= 0:
            return
        previous = self.data[self.step - 1]
        elapsed = self.time - previous['time'] * 1e6
        if previous['type'] != self.type or elapsed <= 0. or not np.isfinite(elapsed):
            return

        previous_radius = previous['R']
        if radial_change_fraction > 0. and previous_radius > 0. and self.R_mt > 0.:
            radius_change = abs(self.R_mt - previous_radius)
            if radius_change > 0.:
                fraction = radial_change_fraction
                # The additive LBV rate grows as (R sqrt(L) / 1e5 - 1)^3.
                # Resolve rapid expansion before the wind widens the orbit.
                if wind_model == 'merritt2026' and self.is_lbv_like():
                    fraction = min(fraction, _LBV_RADIUS_FRACTION)
                dt_radius = fraction * elapsed * previous_radius / radius_change
                self.dt = min(self.dt, max(0.1, dt_radius))

        if 0 <= self.type <= 6 and wind_model != 'hurley2000':
            self._limit_wind_timestep(elapsed)

    def _limit_wind_timestep(self, elapsed):
        """Predict a change of OB wind regime from consecutive same-phase states."""
        previous = self.data[self.step - 1]
        temp, last_temp = self.Teff, previous['Teff']
        if not (0. < last_temp < np.inf and 0. < temp < np.inf):
            return

        if wind_model == 'belczynski2010':
            # The constant LBV rate replaces all OB winds. The saved R is R_mt,
            # so reconstruct the previous physical radius from L and Teff.
            if previous['L'] > 0.:
                last_hd = 1.e-5 * previous['L'] * (T_eff_sun / last_temp) ** 2
                last_gap = min(previous['L'] / _LBV_MIN_LUMINOSITY, last_hd) - 1.
                self._limit_wind_boundary(self._lbv_gap(), last_gap, elapsed)
            if not self.is_lbv_like():
                for boundary in _VINK_2001_BOUNDS:
                    self._limit_ob_jump(temp - boundary, last_temp - boundary, elapsed)
            return

        if self.Z <= 0. or self.mass <= 0. or not (0. < previous['mass'] < np.inf and 0. < previous['L'] < np.inf):
            return
        # At 8000 K the hot side includes equality. At both jumps the cooler
        # side includes equality, hence the opposite sign for this boundary.
        self._limit_wind_boundary(_VINK_MIN_TEMP - temp, _VINK_MIN_TEMP - last_temp, elapsed)
        if self.mass >= _VMS_MIN_MASS and self._sabhahit_switch()[0]:
            return

        log_z = np.log10(self.Z / Z_sun)
        t1, t2 = self._vink_jump_temperatures(self.L, self.mass, log_z)
        last_t1, last_t2 = self._vink_jump_temperatures(previous['L'], previous['mass'], log_z)
        # Only follow boundaries that separate two active formulae.
        if t1 > _VINK_MIN_TEMP:
            self._limit_ob_jump(temp - t1, last_temp - last_t1, elapsed)
        if t2 > max(_VINK_MIN_TEMP, t1):
            self._limit_ob_jump(temp - t2, last_temp - last_t2, elapsed)

    def _limit_ob_jump(self, gap, last_gap, elapsed):
        """Resolve repeated crossings during accretion without smoothing the wind law."""
        # On opposite sides of a jump the net mass change can reverse sign.
        # Once two accreting states are both within 0.1 K, a linear estimate
        # of the crossing time is unreliable. Bound both gross rates instead.
        if (self.mdot_mt > 0. and self.mdot_wind_loss < 0.
                and abs(gap) < _OB_JUMP_TOLERANCE_K and abs(last_gap) < _OB_JUMP_TOLERANCE_K
                and self.data[self.step - 1]['mdot_mt'] > 0.):
            rate = max(self.mdot_mt, -self.mdot_wind_loss)
            self.dt = min(self.dt, _OB_EXCHANGE_FRACTION * self.mass / rate)
            return
        self._limit_wind_boundary(gap, last_gap, elapsed)

    def _limit_wind_boundary(self, gap, last_gap, elapsed):
        """The sign of the gap selects the branch, with zero on the nonpositive side."""
        crossed = (gap > 0.) != (last_gap > 0.)
        rate = (gap - last_gap) / elapsed
        approaching = (gap <= 0. and rate > 0.) or (gap > 0. and rate < 0.)
        if approaching and abs(gap) <= 2. * abs(rate) * self.dt:
            # Allow for acceleration over the next step. Start protecting the
            # wind loss two steps out and leave 10% of the predicted gap.
            self.dt = min(self.dt, max(0.1, -0.9 * gap / rate))
        elif not crossed:
            return

        # Protect both the predicted crossing and the first step on the new
        # branch. Accretion can hide a strong wind in the net mass change.
        if self.mdot_wind_loss < 0.:
            self.dt = min(self.dt, _WIND_JUMP_MASS_FRACTION * self.mass / -self.mdot_wind_loss)

    # ------------------------------------------------------------------------------------------------------------------
    #                                   Stellar wind effects (mass / spin angular momentum)
    # ------------------------------------------------------------------------------------------------------------------
    def stellar_wind(self):
        # Stellar wind mass loss rate
        self.cal_mdot_wind()

        # Spin angular momentum change rate due to wind
        self.jdot_wind = self.mdot_wind_loss * self.spin * self.R ** 2 * (2 / 3)

    # ------------------------------------------------------------------------------------------------------------------
    #                                         Total stellar wind mass loss (M_sun/yr)
    # ------------------------------------------------------------------------------------------------------------------
    # Calculate the total stellar wind mass loss.
    def cal_mdot_wind(self, ecc=0):
        if not 0 <= self.type <= 9:
            self.mdot_wind_loss = 0.
            return
        if wind_model == 'hurley2000':
            self.cal_mdot_wind_hurley2000(ecc)
        elif wind_model == 'belczynski2010':
            self.cal_mdot_wind_belczynski2010(ecc)
        elif wind_model == 'merritt2026':
            self.cal_mdot_wind_merritt2026(ecc)
        else:
            raise ValueError(
                "Unsupported wind_model. Expected one of: "
                "'hurley2000', 'belczynski2010', 'merritt2026'."
            )

    # Calculate the total stellar wind mass loss (Hurley2000 model).
    def cal_mdot_wind_hurley2000(self, ecc):
        mdot_NJ = self.cal_mdot_NJ()
        mdot_KR = self.cal_mdot_KR(ecc=ecc)
        mdot_VW = self.cal_mdot_VW()
        mdot_WR = self.cal_mdot_WR_hurley2000()
        mdot_LBV_Hurley = self.cal_mdot_LBV_Hurley()

        if 0 <= self.type <= 6:
            mdot_wind = max(mdot_NJ, mdot_KR, mdot_VW, mdot_WR) + mdot_LBV_Hurley
        elif 7 <= self.type <= 9:
            mdot_wind = max(mdot_NJ, mdot_KR, mdot_WR)
        else:
            mdot_wind = 0
        self.mdot_wind_loss = -mdot_wind

    # Calculate the total stellar wind mass loss (Belczynski2010 model).
    def cal_mdot_wind_belczynski2010(self, ecc):
        # Helium star
        if 7 <= self.type <= 9:
            self.mdot_wind_loss = - self.cal_mdot_WR_belczynski2010()
        # LBV star
        elif self.is_lbv_like():
            self.mdot_wind_loss = - self.cal_mdot_LBV_Belczynski()
        else:
            mdot_OB = self.cal_mdot_OB_vink2001()
            # OB star
            if mdot_OB > 0:
                self.mdot_wind_loss = -mdot_OB
            # Other cases
            else:
                self.cal_mdot_wind_hurley2000(ecc=ecc)

    # Calculate the total stellar wind mass loss using the Merritt2026 model.
    def cal_mdot_wind_merritt2026(self, ecc):
        if 7 <= self.type <= 9:
            self.mdot_wind_loss = -self.cal_mdot_WR_Merritt2026()
            return
        if self.Teff < _VINK_MIN_TEMP:
            if 2 <= self.type <= 6 and self.mass_zams >= 8.:
                mdot_base = self.cal_mdot_RSG_Decin2024()
            else:
                self.cal_mdot_wind_hurley2000(ecc)  # Already includes the LBV term.
                return
        elif self.mass >= _VMS_MIN_MASS:
            mdot_base = self.cal_mdot_VMS_Sabhahit2023()
        else:
            mdot_base = self.cal_mdot_OB_vink_sander2021()

        self.mdot_wind_loss = -(mdot_base + self.cal_mdot_LBV_Hurley())

    def _lbv_gap(self):
        """The Humphreys-Davidson criterion requires both thresholds to be exceeded."""
        hd = 1.e-5 * self.R * self.L ** 0.5
        return min(self.L / _LBV_MIN_LUMINOSITY, hd) - 1.

    def is_lbv_like(self):
        return 0 <= self.type <= 6 and self._lbv_gap() > 0.

    # -------------------------------------------------------------------------------------------------------------------
    #                                      Various stellar wind mass loss rates (M_sun/yr)
    # -------------------------------------------------------------------------------------------------------------------
    # calculate mass loss rate for massive stars (L > 4000L_sun) over the entire HRD
    # Nieuwenhuijzen & de Jager 1990, A&A, 231, 134
    def cal_mdot_NJ(self):
        if self.L > 4000:
            term1 = 9.631e-15 * min(1.0, (self.L - 4000) / 500)
            term2 = self.R ** 0.81 * self.L ** 1.24 * self.mass ** 0.16 * (self.Z / Z_sun) ** 0.5
            mdot_NJ = term1 * term2
        else:
            mdot_NJ = 0
        return mdot_NJ

    # calculate mass loss rate on the GB and beyond
    # Hurley et al. 2000, eq 106 (based on a prescription taken from Kudritzki & Reimers, 1978, A&A, 70, 227)
    def cal_mdot_KR(self, ecc):
        if 2 <= self.type <= 9:
            mdot_KR = reimers_eta * 4e-13 * self.R * self.L / self.mass
            # Apply tidal enhancement of mdot_KR (if applicable; eccentric orbit may also need to be considered).
            # 考虑 mdot_KR 受潮汐增强(如果应用, 这里可能还需要考虑偏心轨道的情况)
            if self.R_rl > 0.0 and 0 <= ecc < 1:
                rochelobe_periastron = self.R_rl * (1.0 - ecc)
                mdot_KR = mdot_KR * (
                    1.0 + reimers_tidal_enhancement * (min(0.5, (self.R / rochelobe_periastron))) ** 6
                )
        else:
            mdot_KR = 0
        return mdot_KR

    # calculate mass loss rate on the AGB based on the Mira pulsation period
    # Hurley et al. 2000, just after eq 106 (from Vassiliadis & Wood, 1993, ApJ, 413, 641)
    def cal_mdot_VW(self):
        if 5 <= self.type <= 6:
            p0 = min(1995, 8.51e-3 * self.R ** 1.94 / self.mass ** 0.9)
            p1 = 100 * max(self.mass - 2.5, 0)
            mdot_VW = min(10 ** (-11.4 + 0.0125 * (p0 - p1)), 1.36e-9 * self.L)
        else:
            mdot_VW = 0
        return mdot_VW

    # Calculate the base WR mass-loss scaling from Hamann et al. (1995, 1998).
    def cal_mdot_WR_hamann1995(self):
        return wr_hamann_wind_factor * 1e-13 * self.L ** 1.5

    # Calculate the Hurley et al. (2000) WR-like wind.
    # This applies the Hamann-based scaling to helium stars and further suppresses it
    # for hydrogen-rich stars with non-negligible envelopes.
    def cal_mdot_WR_hurley2000(self):
        mdot_WR = self.cal_mdot_WR_hamann1995()
        if 0 <= self.type <= 6:
            lum0 = 7e4
            kap = -0.5
            mu = (self.mass - self.M_core) / self.mass * min(5.0, max(1.2, (self.L / lum0) ** kap))
            mdot_WR = mdot_WR * (1 - mu) if mu < 1.0 else 0.0
        elif 7 <= self.type <= 9:
            pass
        elif self.type > 9:
            mdot_WR = 0.0
        return mdot_WR

    # Calculate the Belczynski et al. (2010) metallicity-dependent WR wind.
    def cal_mdot_WR_belczynski2010(self):
        return self.cal_mdot_WR_hamann1995() * (self.Z / Z_sun) ** 0.86

    # Calculate mass loss rate for massive OB stars using the Vink et al. (2001) prescription.
    # Vink et al. 2001, eqs. 24 and 25; Belczynski et al. 2010, eqs. 6 and 7.
    def cal_mdot_OB_vink2001(self):
        lower, jump, upper = _VINK_2001_BOUNDS
        if not 0 <= self.type <= 6 or self.Z <= 0.:
            return 0.
        if lower < self.Teff <= jump:
            return self._vink_cool_rate(-6.688, 1.3, np.log10(self.Z / Z_sun))
        if jump < self.Teff <= upper:
            return self._vink_hot_rate(0.85, np.log10(self.Z / Z_sun))
        return 0.

    @staticmethod
    def _vink_jump_temperatures(luminosity, mass, log_z):
        """COMPAS Vink & Sander (2021) fits in K, with log_z = log10(Z / Z_sun)."""
        gamma_e = _GAMMA_E_COEFFICIENT * luminosity / mass
        log_rho = -14.94 + 3.1857 * gamma_e + 0.42 * log_z
        return (100. + 6. * log_rho) * 1000., (61.2 + 2.59 * log_rho) * 1000.

    def cal_mdot_OB_vink_sander2021(self):
        """Vink OB winds with two moving jumps and a shallower hot-side Z exponent."""
        if not 0 <= self.type <= 6 or self.Z <= 0. or self.Teff < _VINK_MIN_TEMP:
            return 0.

        log_z = np.log10(self.Z / Z_sun)
        t1, t2 = self._vink_jump_temperatures(self.L, self.mass, log_z)
        # Keep the cool branch first even if extrapolation gives T1 >= T2.
        if self.Teff <= t1:
            return self._vink_cool_rate(-5.99, 0.7, log_z)
        if self.Teff <= t2:
            return self._vink_cool_rate(-6.688, 1.3, log_z)
        return self._vink_hot_rate(0.42, log_z)

    def _vink_cool_rate(self, intercept, v_ratio, log_z):
        """Cool and intermediate branches, with v_ratio = v_inf / v_esc."""
        log_mdot = (
            intercept
            + 2.21 * np.log10(self.L / 1.0e5)
            - 1.339 * np.log10(self.mass / 30.0)
            - 1.601 * np.log10(v_ratio / 2.0)
            + 1.07 * np.log10(self.Teff / 2.0e4)
            + 0.85 * log_z
        )
        return 10.0 ** log_mdot

    def _vink_hot_rate(self, z_exponent, log_z):
        log_temp = np.log10(self.Teff / 4.0e4)
        log_mdot = (
            -6.697
            + 2.194 * np.log10(self.L / 1.0e5)
            - 1.313 * np.log10(self.mass / 30.0)
            - 1.226 * np.log10(2.6 / 2.0)
            + 0.933 * log_temp
            - 10.92 * log_temp ** 2
            + z_exponent * log_z
        )
        return 10.0 ** log_mdot

    def _sabhahit_switch(self):
        """Return whether the VMS wind is active and its luminosity and mass scales."""
        l_switch = 10.0 ** 2.36 * self.Z ** (-1.91)
        m_switch = 0.0615 * self.Z ** (-1.574) + 18.10
        gamma_switch = _GAMMA_E_COEFFICIENT * l_switch / m_switch
        gamma_e = _GAMMA_E_COEFFICIENT * self.L / self.mass
        return gamma_e > gamma_switch, l_switch, m_switch

    def cal_mdot_VMS_Sabhahit2023(self):
        """Return the VMS mass-loss rate from Sabhahit et al. (2023).

        This helper implements the very-massive-star prescription adopted by
        Merritt et al. (2026) for the VMS regime. Following the COMPAS
        implementation, the switch point is expressed through power-law fits
        to Table 2 of Sabhahit et al. (2023):

            M_switch      = 0.0615 * Z^-1.574 + 18.10
            log10(L_switch / L_sun) = 2.36 - 1.91 * log10(Z)
            log10(Mdot_switch / [M_sun yr^-1]) = -8.90 - 1.86 * log10(Z)

        The Eddington-factor threshold is then

            Gamma_switch = 2.49e-5 * L_switch / M_switch .

        If the current star satisfies ``Gamma_e > Gamma_switch``, the VMS mass
        loss is evaluated as

            Mdot = Mdot_switch * (L / L_switch)^4.77 * (M / M_switch)^-3.99 .

        Otherwise the star falls back to the default OB prescription
        ``cal_mdot_OB_vink_sander2021()``, matching the Merritt/COMPAS
        treatment.
        """
        active, l_switch, m_switch = self._sabhahit_switch()
        if not active:
            return self.cal_mdot_OB_vink_sander2021()

        mdot_switch = 10.0 ** (-1.86 * np.log10(self.Z) - 8.90)
        mdot_vms = mdot_switch * (self.L / l_switch) ** 4.77 * (self.mass / m_switch) ** (-3.99)
        return mdot_vms

    def cal_mdot_RSG_Decin2024(self):
        """Return the CO-based RSG mass-loss rate from Decin et al. (2024).

        Merritt et al. (2026) adopt the CO calibration as their default RSG
        prescription. The fitted relation is

            log10(Mdot / [10^-5 M_sun yr^-1]) = (R_SED + DeltaR)
                                              + S * (M_init / 10 M_sun)
                                              + b * log10(L / 10^5 L_sun),

        with best-fit values ``R_SED = 1.77``, ``DeltaR = 0.49``,
        ``S = -1.68``, and ``b = 3.50``.
        """
        r_sed = 1.77
        delta_r = 0.49
        s = -1.68
        b = 3.50
        log_mdot = -5.0 + (r_sed + delta_r) + s * (self.mass_zams / 10.0) + b * np.log10(self.L / 1.0e5)
        return 10.0 ** log_mdot

    # Calculate the Merritt2026 WR/stripped-helium wind.
    def cal_mdot_WR_Merritt2026(self):
        mdot_vink2017 = self.cal_mdot_WR_Vink2017()
        mdot_sander_vink2020 = self.cal_mdot_WR_SanderVink2020()
        return max(mdot_vink2017, mdot_sander_vink2020)

    # Calculate the low-luminosity stripped-helium wind.
    # Vink (2017), equation 1.
    def cal_mdot_WR_Vink2017(self):
        if not 7 <= self.type <= 9 or self.L <= 0.0 or self.Z <= 0.0:
            return 0.0

        log_luminosity = np.log10(self.L)
        log_metallicity = np.log10(self.Z / Z_sun)
        log_mdot = -13.3 + 1.36 * log_luminosity + 0.61 * log_metallicity
        return 10.0 ** log_mdot

    # Calculate the optically thick WR wind.
    # This follows the luminosity-based Sander & Vink (2020) fit used in COMPAS,
    # with the high-temperature correction from Sander et al. (2023).
    def cal_mdot_WR_SanderVink2020(self):
        if not 7 <= self.type <= 9 or self.L <= 0.0 or self.Z <= 0.0:
            return 0.0

        log_luminosity = np.log10(self.L)
        log_metallicity = np.log10(self.Z / Z_sun)

        # Sander & Vink (2020), eqs. 18-20: metallicity-dependent fit parameters.
        alpha = 0.32 * log_metallicity + 1.4
        log_luminosity_break = -0.87 * log_metallicity + 5.06
        log_mdot_one_dex_above_break = -0.75 * log_metallicity - 4.06

        # At the cutoff the limiting rate is zero and log10(0) is undefined.
        if log_luminosity <= log_luminosity_break:
            return 0.0

        # Sander & Vink (2020), eq. 13.
        log_mdot = (
            alpha * np.log10(log_luminosity - log_luminosity_break)
            + 0.75 * (log_luminosity - log_luminosity_break - 1.0)
            + log_mdot_one_dex_above_break
        )

        # Sander et al. (2023) correction for Teff > 1e5 K.
        if self.Teff > 1.0e5:
            teff_ref = 1.41e5
            log_mdot -= 6.0 * np.log10(self.Teff / teff_ref)
        return 10.0 ** log_mdot

    # Calculate LBV-like mass loss rate for stars beyond the Humphreys-Davidson limit (Humphreys & Davidson 1994)
    # Hurley+ 2000 Section 7.1 a few equation after Eq. 106 (Equation not labelled)
    def cal_mdot_LBV_Hurley(self):
        if self.is_lbv_like():
            HD = 1e-5 * self.R * self.L ** 0.5
            mdot_LBV_Hurley = 0.1 * (HD - 1) ** 3 * (self.L / _LBV_MIN_LUMINOSITY - 1)
        else:
            mdot_LBV_Hurley = 0
        return mdot_LBV_Hurley

    # Calculate LBV-like mass loss rate for stars beyond the Humphreys-Davidson limit (Humphreys & Davidson 1994)
    # Belczynski et al. 2010, eq 8
    def cal_mdot_LBV_Belczynski(self):
        return lbv_belczynski_wind_factor * 1e-4

    # ------------------------------------------------------------------------------------------------------------------
    #                                     Determine the timestep for stellar evolution
    # ------------------------------------------------------------------------------------------------------------------
    def timestep(self):
        """Choose the phase step in years, then apply all stellar limits."""
        self.dt = max(0.1, self._phase_timestep_myr() * 1.e6)
        # Apply this even on the first step, independently of any spin-up
        # from tides or mass transfer. A tighter limit may be below 0.1 yr.
        if self.jdot_mb < 0. and self.jspin > 0.:
            self.dt = min(self.dt, _MB_SPIN_FRACTION * self.jspin / -self.jdot_mb)
        self.limit_mass_radius_change()

    def _phase_timestep_myr(self):
        """Return the phase proposal capped at the next fitted age boundary."""
        pts1 = 0.02      # MS and HeMS
        pts2 = 0.01      # GB, CHeB and post-HeMS
        pts3 = 0.02      # HG and AGB

        if self.type <= 1:
            dt = pts1 * self.t_ms
            dtr = self.t_ms - self.age
            # Land on the start of the hook, then resolve its radius peak
            # with at least ten steps. The hook can end before the TMS.
            if self.mass0 > self.zpars[1] and self.age < self.t_hook:
                start = (1. - _HOOK_WIDTH) * self.t_hook
                if self.age < start:
                    dt = min(dt, start - self.age)
                else:
                    dt = min(_HOOK_WIDTH * self.t_hook / 10, self.t_hook - self.age)
        elif self.type == 2:
            dt = pts3 * (self.tscls[1] - self.t_ms)
            dtr = self.tscls[1] - self.age
        elif self.type == 3:
            if self.age < self.tscls[6]:
                dt = pts2 * (self.tscls[4] - self.age)
            else:
                dt = pts2 * (self.tscls[5] - self.age)
            dtr = np.minimum(self.tscls[2], self.tn) - self.age
        elif self.type == 4:
            dt = self._cheb_timestep(pts2 * self.tscls[3])
            dtr = np.minimum(self.tn, self.tscls[2] + self.tscls[3]) - self.age
        elif self.type == 5:
            if self.age < self.tscls[9]:
                dt = pts3 * (self.tscls[7] - self.age)
            else:
                dt = pts3 * (self.tscls[8] - self.age)
            dtr = np.minimum(self.tn, self.tscls[13]) - self.age
        elif self.type == 6:
            if self.age < self.tscls[12]:
                dt = pts3 * (self.tscls[10] - self.age)
            else:
                dt = pts3 * (self.tscls[11] - self.age)
            dt = np.minimum(dt, 0.005)
            dtr = self.tn - self.age
        elif self.type == 7:
            dt = pts1 * self.t_ms
            dtr = self.t_ms - self.age
        elif self.type == 8 or self.type == 9:
            if self.age < self.tscls[6]:
                dt = pts2 * (self.tscls[4] - self.age)
            else:
                dt = pts2 * (self.tscls[5] - self.age)
            dtr = self.tn - self.age
        else:
            dt = min(max(0.1, self.dt * 10 / 1e6), compact_star_max_timestep)
            dtr = dt

        return min(dt, dtr)

    def _cheb_timestep(self, dt):
        """Resolve a short initial contraction or blue phase after He ignition."""
        t_hei, t_he = self.tscls[2], self.tscls[3]
        steps = 10
        if self.mass0 <= self.zpars[2] or self.age >= t_hei + steps * dt:
            return dt
        blue = self.blue_loop_fraction()
        intermediate = self.mass0 <= self.zpars[3]
        duration = t_he * (1. - blue if intermediate else blue)
        if duration == 0.:
            return dt
        end = t_hei + duration
        if duration < steps * dt and self.age < end:
            dt = min(dt, duration / steps, end - self.age)
        if intermediate and self.age == t_hei:
            # At He ignition the radius limiter has no previous CHeB step.
            # Differentiate the initial luminosity decline (eq. 63) at fixed mass.
            lum = self.lums[4]
            slope = 3 * np.log(lum / self.lums[5]) * lum * self.dr_gb_dl(self.mass, lum)
            if slope > 0.:
                dt = min(dt, duration * radial_change_fraction * self.r_gb(self.mass, lum) / slope)
        return dt

    # ------------------------------------------------------------------------------------------------------------------
    #                               Resolve terminal explosions of non-degenerate cores
    # ------------------------------------------------------------------------------------------------------------------
    def SN_explosion(self, m_he):
        # H-rich stars use the BSE BAGB helium-core proxy; stripped He stars use their current mass.
        self.mass_pre_sn = self.mass
        self.age = 0.0
        if 35.0 <= m_he <= 60.0:
            self.SN_PPISN(m_he)
        elif 60.0 < m_he <= 135.0:
            self.type = 15
            self.event = 'PISN'
            self.f_fb = 0.0
            self.kick_mean = self.kick_sigma = 0.0
            self.v_kick = np.zeros(3)
        else:
            # A fitted BAGB core can exceed the remaining mass after stripping.
            self.SN_remnant(min(m_he, self.mass_pre_sn))

        self.StellarCal()
        if self.type == 13:
            self.StellarProp_NS(initialize=True)
        elif self.type == 14:
            self.StellarProp_BH()
        else:
            self.StellarProp_Massless_remnant()

    # ------------------------------------------------------------------------------------------------------------------
    #                              Marchant PPISN fit adopted by default in COMPAS
    # ------------------------------------------------------------------------------------------------------------------
    def SN_PPISN(self, m_he):
        # Marchant et al. (2019), arXiv:1810.13412; valid for 35 <= M_He <= 60 Msun.
        ratio = (((((((-1.63057326e-8 * m_he + 5.36316755e-6) * m_he
                     - 7.52206933e-4) * m_he + 5.83107626e-2) * m_he
                     - 2.69801221) * m_he + 7.45060098e1) * m_he
                     - 1.13694590e3) * m_he + 7.39643451e3)
        baryonic_mass = min(self.mass, m_he * max(0.0, min(1.0, ratio)))
        # COMPAS defaults to a fixed 0.1 Msun neutrino mass loss at BH formation.
        self.mass = max(0.0, baryonic_mass - 0.1)
        self.type = 14 if self.mass > 0.0 else 15
        self.event = 'PPISN' if self.type == 14 else 'PISN'
        self.f_fb = 1.0 if self.type == 14 else 0.0
        self.kick_mean = self.kick_sigma = 0.0
        self.v_kick = np.zeros(3)

    # ------------------------------------------------------------------------------------------------------------------
    #                    Determine the compact-remnant type (NS/BH) and remnant mass for each CCSN model
    # ------------------------------------------------------------------------------------------------------------------
    def SN_remnant(self, m_he):
        """Resolve core collapse while M_core still holds the terminal CO mass."""
        self.event = 'CCSN'
        m_co = self.M_core
        if ccsn_remnant_prescription == 'fryer2012_rapid':
            self.SN_remnant_fryer2012_rapid()
        elif ccsn_remnant_prescription == 'fryer2012_delayed':
            self.SN_remnant_fryer2012_delayed()
        elif ccsn_remnant_prescription == 'mandel2020':
            self.SN_remnant_mandel2020(m_he)
        elif ccsn_remnant_prescription == 'maltsev2025':
            self.SN_remnant_maltsev2025(m_he)
        else:
            raise ValueError(
                "Unsupported ccsn_remnant_prescription. Expected one of: 'fryer2012_rapid', 'fryer2012_delayed', 'mandel2020', 'maltsev2025'."
            )

        # Independent mass and kick prescriptions can give M_rem >= M_CO
        # even for a neutron star. Only ejected CO contributes to this kick.
        ejecta = max(0., m_co - self.mass)
        if self.type == 13:
            self.kick_mean = 520. * ejecta / self.mass
        elif self.type == 14:
            self.kick_mean = 200. * (ejecta / self.mass)
        else:
            raise ValueError("Core collapse must produce a neutron star or a black hole.")
        self.kick_sigma = 0.3 * self.kick_mean

    def _fryer_remnant(self, proto, fallback):
        """Convert fallback mass to gravitational mass for both Fryer (2012) engines."""
        available = self.mass - proto
        if available <= 0.:
            raise ValueError("Pre-collapse mass must exceed the Fryer proto-remnant mass.")
        fallback = min(available, max(0., fallback))
        self.f_fb = fallback / available
        baryonic = proto + fallback
        ns_mass = -6.6667 + 0.6667 * (100 + 30 * baryonic) ** 0.5
        if ns_mass <= max_ns_mass:
            self.type = 13
            self.mass = ns_mass
        else:
            self.type = 14
            self.mass = 0.9 * baryonic

    def SN_remnant_fryer2012_rapid(self):
        """Fryer et al. (2012), rapid engine with a fixed 1 M_sun proto-remnant."""
        m_co, proto = self.M_core, 1.
        available = self.mass - proto
        if m_co < 2.5:
            fallback = 0.2
        elif m_co < 6.:
            fallback = 0.286 * m_co - 0.514
        elif 7. <= m_co < 11. and available > 0.:
            a = 0.25 - 1.275 / available
            fallback = available * (a * m_co + (1. - 11. * a))
        else:
            fallback = available
        self._fryer_remnant(proto, fallback)

    def SN_remnant_fryer2012_delayed(self):
        """Fryer et al. (2012), delayed engine with POPKIN's inclusive upper bounds."""
        m_co = self.M_core
        if m_co <= 3.5:
            proto = 1.2
        elif m_co <= 6.:
            proto = 1.3
        elif m_co <= 11.:
            proto = 1.4
        else:
            proto = 1.6

        available = self.mass - proto
        if m_co <= 2.5:
            fallback = 0.2
        elif m_co <= 3.5:
            fallback = 0.5 * m_co - 1.05
        elif m_co <= 11. and available > 0.:
            a = 0.133 - 0.093 / available
            fallback = available * (a * m_co + (1. - 11. * a))
        else:
            fallback = available
        self._fryer_remnant(proto, fallback)

    def SN_remnant_mandel2020(self, m_he):
        """Mandel & Müller (2020). Keep both uniform draws in their original order."""
        m_co = self.M_core
        draw_bh = np.random.random()
        draw_full = np.random.random()
        if m_co >= 7. or (m_co >= 2. and draw_bh <= (m_co - 2.) / 5.):
            self.type = 14
            if draw_full <= (m_co - 2.) / 6.:
                self.mass = m_he
            else:
                self.mass = self.draw_truncated_normal(0.8 * m_co, 0.5, 2., m_he)
        else:
            self.type = 13
            if m_co < 2.:
                mean, sigma = 1.2, 0.02
            elif m_co < 3.:
                mean, sigma = 1.4 + 0.5 * (m_co - 2.), 0.05
            else:
                mean, sigma = 1.4 + 0.4 * (m_co - 3.) / 4., 0.05
            self.mass = self.draw_truncated_normal(mean, sigma, 1.13, 2.)

        # Effective fallback relative to a 1.4 M_sun seed for BH kick scaling.
        self.f_fb = max(0., (self.mass - 1.4) / (m_he - 1.4)) if m_he > 1.4 else 0.

    def _maltsev_core_thresholds(self):
        """Interpolate the five CO thresholds for the first donor episode."""
        # Map the first donor-side mass-transfer episode to the MT classes used by Maltsev et al. (2025):
        # 0 -> None, 1 -> Case A, 2 -> Case B, 3 -> Case C.
        if self.first_mt_case == 0:
            mco1_zsun, mco2_zsun, mco3_zsun = 6.6, 7.2, 13.0
            mco1_zsub, mco2_zsub, mco3_zsub = 6.1, 6.6, 12.9
            mco_ns1_zsun, mco_ns2_zsun = 9.0, 10.2
            mco_ns1_zsub, mco_ns2_zsub = 7.4, 11.0
        elif self.first_mt_case == 1:
            mco1_zsun, mco2_zsun, mco3_zsun = 7.4, 8.4, 15.4
            mco1_zsub, mco2_zsub, mco3_zsub = 6.9, 7.4, 13.7
            mco_ns1_zsun, mco_ns2_zsun = 11.1, 12.1
            mco_ns1_zsub, mco_ns2_zsub = 10.4, 11.1
        elif self.first_mt_case == 2:
            mco1_zsun, mco2_zsun, mco3_zsun = 7.7, 8.3, 15.2
            mco1_zsub, mco2_zsub, mco3_zsub = 6.9, 7.9, 13.7
            mco_ns1_zsun, mco_ns2_zsun = 9.9, 10.3
            mco_ns1_zsub, mco_ns2_zsub = 9.3, 10.3
        elif self.first_mt_case == 3:
            mco1_zsun, mco2_zsun, mco3_zsun = 6.6, 7.1, 13.2
            mco1_zsub, mco2_zsub, mco3_zsub = 6.3, 7.1, 12.3
            mco_ns1_zsun, mco_ns2_zsun = 9.6, 10.7
            mco_ns1_zsub, mco_ns2_zsub = 8.9, 9.5
        else:
            raise ValueError("Unsupported first_mt_case. Expected one of: 0, 1, 2, 3.")

        if self.Z <= 0.0:
            raise ValueError("Metallicity must be positive for the Maltsev remnant prescription.")
        if not 0.0 <= ccsn_remnant_maltsev_fallback <= 1.0:
            raise ValueError("ccsn_remnant_maltsev_fallback must lie within [0, 1].")

        # The BPS recipe takes metallicity in units of Z / Z_sun.
        # Following the practical recommendation adopted in COMPAS, freeze the critical masses
        # below Z / Z_sun = 0.05 instead of extrapolating the log-Z scaling indefinitely.
        z_ratio = max(self.Z / Z_sun, 0.05)
        logz = np.log10(z_ratio)

        # Log-Z interpolation between the tabulated values at Z_sun and Z_sun / 10.
        mco_crit_1 = mco1_zsun + logz * (mco1_zsun - mco1_zsub)
        mco_crit_2 = mco2_zsun + logz * (mco2_zsun - mco2_zsub)
        mco_crit_3 = mco3_zsun + logz * (mco3_zsun - mco3_zsub)
        mco_crit_ns1 = mco_ns1_zsun + logz * (mco_ns1_zsun - mco_ns1_zsub)
        mco_crit_ns2 = mco_ns2_zsun + logz * (mco_ns2_zsun - mco_ns2_zsub)

        return mco_crit_1, mco_crit_2, mco_crit_3, mco_crit_ns1, mco_crit_ns2

    def SN_remnant_maltsev2025(self, m_he):
        """Resolve direct collapse, guaranteed NS formation and partial fallback."""
        low, high, direct, ns_low, ns_high = self._maltsev_core_thresholds()
        m_co = self.M_core
        if low <= m_co <= high or m_co >= direct:
            self.type = 14
            self.mass = m_he
            self.f_fb = 1.
            return

        self.type = 13
        self.mass = 1.4
        self.f_fb = 0.
        if m_co < low:
            return
        if ccsn_remnant_maltsev_fallback_model == 'A':
            if ns_low <= m_co <= ns_high:
                return
            probability = 0.15
        elif ccsn_remnant_maltsev_fallback_model == 'B':
            probability = 0.10
        else:
            raise ValueError("Unsupported Maltsev fallback model.")
        if np.random.random() <= probability:
            self.f_fb = ccsn_remnant_maltsev_fallback
            self.mass = 1.4 + (m_he - 1.4) * self.f_fb
            self.type = 14 if self.mass > max_ns_mass else 13

    # ------------------------------------------------------------------------------------------------------------------
    #                                      Natal-kick velocity after supernova explosion
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _lognormal_kick_speed():
        """Sample the truncated speed without waiting for extremely rare low kicks."""
        mu, sigma = ccsn_kick_lognormal_mu, ccsn_kick_lognormal_sigma
        vmax = ccsn_kick_lognormal_vmax
        if vmax is None:
            return np.random.lognormal(mu, sigma)
        if sigma == 0.:
            # The configuration check permits equality at the cutoff.
            return min(vmax, np.random.lognormal(mu, sigma))

        # Below -2 sigma, sample the excess x of a reflected standard normal
        # beyond a. Its density is proportional to exp(-a*x) * exp(-x*x/2).
        a = (mu - np.log(vmax)) / sigma
        if a > 2.:
            while True:
                x = np.random.exponential() / a
                if np.random.random() < np.exp(-0.5 * x * x):
                    return vmax * np.exp(-sigma * x)

        speed = np.random.lognormal(mu, sigma)
        while speed > vmax:
            speed = np.random.lognormal(mu, sigma)
        return speed

    def SN_kick(self):
        # PPISN remnants receive no natal kick in the default COMPAS model.
        if self.event in ('PPISN', 'PISN'):
            self.v_kick = np.zeros(3)
        # Neutron star or black hole formed through AIC.
        elif self.event == 'AIC':
            self.v_kick = aic_kick_maxwellian_sigma * np.random.standard_normal(size=3)
        # Neutron star formed through ECSN.
        elif self.event == 'ECSN':
            self.v_kick = ecsn_kick_maxwellian_sigma * np.random.standard_normal(size=3)
        # Neutron star or black hole formed through CCSN.
        elif self.event == 'CCSN':
            if ccsn_kick_prescription == 'zero':
                self.v_kick = np.zeros(3)
            elif ccsn_kick_prescription == 'maxwellian':
                self.v_kick = ccsn_kick_maxwellian_sigma * np.random.standard_normal(size=3)
            elif ccsn_kick_prescription == 'lognormal' or ccsn_kick_prescription == 'mandel2020':
                # Draw the kick magnitude, then combine it with an isotropic direction.
                if ccsn_kick_prescription == 'lognormal':
                    v_kick_magnitude = self._lognormal_kick_speed()
                else:
                    v_kick_magnitude = self.draw_truncated_normal(self.kick_mean, self.kick_sigma)

                phi = np.random.uniform(0.0, 2.0 * np.pi)
                cos_theta = np.random.uniform(-1.0, 1.0)
                sin_theta = np.sqrt(1.0 - cos_theta * cos_theta)
                self.v_kick = v_kick_magnitude * np.array([
                    cos_theta,
                    sin_theta * np.cos(phi),
                    sin_theta * np.sin(phi),
                ])
            else:
                raise ValueError(
                    "Unsupported ccsn_kick_prescription. Expected one of: 'zero', 'maxwellian', 'lognormal', 'mandel2020'."
                )
            # Apply the requested BH kick scaling unless the Mandel prescription was used directly.
            if self.type == 14 and ccsn_kick_prescription != 'mandel2020':
                if ccsn_kick_bh_scaling == 'full':
                    pass
                elif ccsn_kick_bh_scaling == 'zero':
                    self.v_kick = np.zeros(3)
                elif ccsn_kick_bh_scaling == 'fallback':
                    self.v_kick = self.v_kick * (1 - self.f_fb)
                else:
                    raise ValueError("Unsupported ccsn_kick_bh_scaling. Expected one of: 'full', 'zero', 'fallback'.")
        else:
            raise ValueError("Unsupported supernova event. Expected one of: 'AIC', 'ECSN', 'CCSN', 'PPISN', 'PISN'.")

    # ------------------------------------------------------------------------------------------------------------------
    #                                Determine the envelope binding-energy parameter lambda
    # ------------------------------------------------------------------------------------------------------------------
    def cal_lambda(self):
        # For helium stars, simply assume lambda = 0.5.
        if self.type >= 7:
            self.lambda_bind = 0.5
            return

        # Compute the binding-energy parameter for hydrogen-rich stars.
        # 富氢恒星的结合能参数计算
        if ce_lambda_prescription == 'wjl2016':
            self.cal_lambda_WJL2016()
        elif ce_lambda_prescription == 'xl2010':
            self.cal_lambda_XL2010()
        else:
            raise ValueError("Unsupported ce_lambda_prescription. Expected one of: 'wjl2016', 'xl2010'.")

    @staticmethod
    def _wjl_lambda(table, radius):
        """Last point below the requested radius in evolutionary order."""
        # These tracks contract as well as expand. A binary search on R
        # would select the wrong branch. The last rows repeat the endpoint.
        if radius <= table[0, 0]:
            return table[0, 2]
        if radius >= table[-1, 0]:
            return table[-1, 2]
        for j in range(len(table) - 2, 0, -1):
            if table[j, 0] < radius:
                return table[j, 2]
        return table[0, 2]

    def cal_lambda_WJL2016(self):
        """Interpolate the internal-energy column between bracketing metallicities."""
        idx = np.searchsorted(_WJL_MIDPOINTS, self.mass0)
        if self.Z < 0.0001:
            raise ValueError("WJL2016 requires Z >= 0.0001")
        if self.Z >= 0.02:
            self.lambda_bind = self._wjl_lambda(z002[idx], self.R_mt)
            return
        middle = self._wjl_lambda(z0001[idx], self.R_mt)
        if self.Z > 0.001:
            w = (self.Z - 0.001) / (0.02 - 0.001)
            self.lambda_bind = (1. - w) * middle + w * self._wjl_lambda(z002[idx], self.R_mt)
        else:
            w = (self.Z - 0.0001) / (0.001 - 0.0001)
            self.lambda_bind = (1. - w) * self._wjl_lambda(z00001[idx], self.R_mt) + w * middle

    @staticmethod
    def _xl_lambda(z, stage, mass, radius, envelope):
        full, gravity = lambda_XL2010(z, stage, mass, radius, envelope)
        return full * ce_internal_energy_fraction + gravity * (1. - ce_internal_energy_fraction)

    def cal_lambda_XL2010(self):
        """Interpolate between the two metallicities at fixed track mass and stage."""
        if self.type in (2, 3):
            stage = 1
        elif self.type == 4:
            stage = 2
        elif self.type in (5, 6):
            stage = 3
        else:
            raise ValueError("XL2010 requires a hydrogen-rich giant of type 2 to 6")
        mass = XL_MASSES[np.searchsorted(_XL_MIDPOINTS, self.mass0)]
        envelope = (self.mass - self.M_core) / self.mass
        if self.Z >= 0.02:
            self.lambda_bind = self._xl_lambda(0.02, stage, mass, self.R_mt, envelope)
        elif self.Z <= 0.001:
            self.lambda_bind = self._xl_lambda(0.001, stage, mass, self.R_mt, envelope)
        else:
            w = (self.Z - 0.001) / (0.02 - 0.001)
            low = self._xl_lambda(0.001, stage, mass, self.R_mt, envelope)
            high = self._xl_lambda(0.02, stage, mass, self.R_mt, envelope)
            self.lambda_bind = (1. - w) * low + w * high

    # ------------------------------------------------------------------------------------------------------------------
    #                     Derive characteristic timescales, luminosities, and giant-branch parameters
    #                                    推导不同演化阶段的典型时标、特征光度、巨星分支参数
    #
    # Input parameters: type, mass0, mass
    #
    # Output parameters
    #       t_ms, t_hook                           # main-sequence lifetime and fitted hook time
    #       tn                                     # nuclear-burning limit [Myr]
    #       tscls, lums and GB use one-based SSE indices.
    #
    #       [tscls] 1: BGB               2: He ignition         3: He burning      (BGB is the base of giant branch.)
    #               4: Giant t(inf1)     5: Giant t(inf2)       6: Giant t(Mx)
    #               7: EAGB t(inf1)      8: EAGB t(inf2)        9: EAGB  t(Mx)
    #               10: TPAGB t(inf1)    11: TPAGB t(inf2)      12: TPAGB  t(Mx)
    #               13: TP               14: t(Mcmax)                              (TP is thermally-pulsing AGB)
    #
    #       [lums]  1: ZAMS              2: End MS              3: BGB
    #               4: He ignition       5: He burning          6: L(Mx)
    #               7: BAGB              8: TP
    #
    #       [GB]    1: effective A(H)    2: A(H,He)             3: B
    #               4: D                 5: p                   6: q
    #               7: Mx                8: A(He)               9: Mc at end of HG
    #               10: Mc at He ignition 11: Mc at BAGB         12: CO-core limit on the AGB
    #               13: CO-core mass at the BAGB
    #
    # ------------------------------------------------------------------------------------------------------------------
    def StellarCal(self):
        if self.type <= 6:
            self.StellarCal_H_star()
        elif self.type <= 9:
            self.StellarCal_He_star()
        elif self.type <= 15:
            self.StellarCal_CO()
        else:
            raise ValueError("Unsupported stellar type. Expected an integer type in the range 0..15.")

    # ------------------------------------------------------------------------------------------------------------------
    #             Derive characteristic timescales, luminosities, and giant-branch parameters for H-rich stars
    #                                      推导富氢恒星的典型时标、特征光度、巨星分支参数
    # ------------------------------------------------------------------------------------------------------------------
    def StellarCal_H_star(self):
        self._inherited_co_core = 0.
        # Main-sequence lifetime (Hurley et al. 2000, eq. 5) and endpoint luminosities.
        self.tscls[1] = self.t_bgb()
        # M_hook controls the amplitudes. Even above it, the lifetime floor
        # can put the MS/HG boundary later than the end of the hook correction.
        self.t_hook = self.t_hook_ratio() * self.tscls[1]
        self.t_ms = max(self.zpars[8] * self.tscls[1], self.t_hook)
        self.lums[1] = self.l_zams()
        self.lums[2] = self.l_tms()

        self._set_gb_parameters()

        # Helium ignition luminosity
        # 氦点燃光度
        self.lums[4] = self.l_hei()
        self.lums[7] = self.l_bagb()
        if self.mass0 < 0.1 and self.type <= 1:
            self.tscls[2] = 1.1 * self.tscls[1]
            self.tscls[3] = 0.1 * self.tscls[1]
            self.lums[3] = self.l_bgb()
            self.tn = 1e10
            self._h_track_mass = np.nan
            return

        self._set_gb_timescales()
        self._set_agb_timescales()
        self._h_track_mass = self.mass0
        self._set_nuclear_time()

    def _set_agb_timescales(self):
        """Set the first-pulse and terminal ages from the same core growth laws as the track."""
        t, gb = self.tscls, self.GB
        t_bagb = t[2] + t[3]
        gb[11] = self.mc_bagb(self.mass0)
        t[7], t[8], t[9] = self._shell_timescales(t_bagb, self.lums[7], gb[8])
        gb[13] = self._shell_core(t_bagb, gb[8], 7)
        gb[12] = self._agb_core_limit(gb[11], gb[13])

        # Eqs. 69–72. For massive stars the formal first pulse can lie
        # beyond collapse. It must never precede the start of the AGB.
        mc_du = self._mc_first_pulse()
        self.lums[8] = self.mc_to_lum_gb(mc_du, gb)
        t[13] = max(t_bagb, self._shell_age(mc_du, gb[8], 7))
        if mc_du <= gb[7]:
            t[10], t[11], t[12] = self._shell_timescales(t[13], self.lums[8], gb[2])
        else:
            # The TPAGB starts above the break. Only the high-luminosity branch is used.
            t[10], t[12] = t[7], t[9]
            t[11] = t[13] + (1 / ((gb[6] - 1) * gb[2] * gb[3])) * (
                (gb[3] / self.lums[8])**((gb[6] - 1) / gb[6])
            )

        t[14] = self._agb_age_at_core_limit(gb[12])

    def _agb_age_at_core_limit(self, limit):
        """Age at the specified CO core mass, on the appropriate AGB branch."""
        if limit <= self._mc_first_pulse():
            return max(self.tscls[2] + self.tscls[3], self._shell_age(limit, self.GB[8], 7))
        return self._tpagb_age(limit)

    def _mc_first_pulse(self):
        """He-core mass following second dredge-up (Hurley et al. 2000, eq. 69)."""
        mc = self.GB[11]
        return 0.44 * mc + 0.448 if 0.8 <= mc < _M_HE_CCSN else mc

    def _third_dredge_up_efficiency(self):
        """Fraction of shell growth returned to the envelope (eq. 73)."""
        return min(0.9, 0.3 + 0.001 * self.mass0**5)

    def _tpagb_age(self, mc):
        """Invert the net growth of the CO/ONe core after third dredge-up."""
        efficiency = self._third_dredge_up_efficiency()
        raw_core = (mc - efficiency * self._mc_first_pulse()) / (1 - efficiency)
        return self._shell_age(raw_core, self.GB[2], 10)

    @staticmethod
    def _co_core_limit(m_he):
        """POPKIN's core threshold for each helium-core mass regime."""
        if m_he < _M_HE_ONE:
            return chandrasekhar_mass
        if m_he < _M_HE_CCSN:
            return ecsn_core_mass_threshold
        return 0.773 * m_he - 0.35

    def _agb_core_limit(self, m_he, mc_co_bagb):
        """Apply SSE's 5% growth floor to the AGB terminal core mass."""
        limit = max(self._co_core_limit(m_he), 1.05 * mc_co_bagb)
        # Massive cores collapse on the EAGB, where the He core stays fixed.
        # The fitted CO core can exceed it at low Z. Lower masses can keep
        # growing on the TPAGB, so this bound does not apply to them.
        return min(limit, m_he) if m_he >= _M_HE_CCSN else limit

    def _set_nuclear_time(self):
        """Limit the H-rich track by envelope exhaustion or collapse, whichever comes first."""
        m, gb, t = self.mass, self.GB, self.tscls
        # After second dredge-up the same core mass can occur a second time.
        if self.type == 6 or m > gb[11]:
            if m >= gb[12]:
                self.tn = t[14]
                return
            if m <= self._mc_first_pulse():
                self.tn = t[13]
            else:
                self.tn = self._tpagb_age(m)
        elif m >= gb[11] - 1.e-14:
            self.tn = t[2] + t[3]
        elif m <= gb[9]:
            self.tn = t[1]
        elif m <= gb[10]:
            if self.mass0 <= self.zpars[2]:
                self.tn = self._shell_age(m, gb[1], 4)
            else:
                self.tn = t[1] + (t[2] - t[1]) * ((m - gb[9]) / (gb[10] - gb[9]))
        else:
            self.tn = t[2] + t[3] * ((m - gb[10]) / (gb[11] - gb[10]))
        self.tn = min(self.tn, t[14])

    def _set_gb_parameters(self):
        """Hydrogen-rich shell-burning rates and the two branches of L(M_core)."""
        m, gb = self.mass0, self.GB
        m_hef, log_d_low = self.zpars[2], self.zpars[6]
        gb[1] = 10 ** max(-4.8, min(-5.7 + 0.8 * m, -4.1 + 0.14 * m))  # A_H
        gb[2] = 1.27e-5  # A_H,He
        gb[8] = 8e-5     # A_He

        # Hurley et al. (2000), eq. 37. Match D * Mc**p and B * Mc**q at Mx.
        gb[3] = max(3e4, 500 + 1.75e4 * m**0.6)
        if m <= m_hef:
            log_d, p, q = log_d_low, 6., 3.
        elif m < 2.5:
            # The SSE fits transition linearly from M_HeF to 2.5 M_sun.
            delta = (0.975 * log_d_low - 0.18 * 2.5) - log_d_low
            log_d = log_d_low + delta * (m - m_hef) / (2.5 - m_hef)
            fraction = (m - m_hef) / (2.5 - m_hef)
            p, q = 6 - fraction, 3 - fraction
        else:
            log_d = max(-1., 0.975 * log_d_low - 0.18 * m, 0.5 * log_d_low - 0.06 * m)
            p, q = 5., 2.
        gb[4] = 10 ** log_d
        gb[5], gb[6] = p, q
        gb[7] = (gb[3] / gb[4]) ** (1 / (p - q))
        self.lums[6] = gb[4] * gb[7]**p

    def _shell_timescales(self, t_start, l_start, rate):
        """Return t_inf1, t_inf2 and the crossover time in Myr for a burning shell."""
        b, d, p, q = self.GB[3], self.GB[4], self.GB[5], self.GB[6]
        l_break = self.lums[6]
        t_inf1 = t_start + (1 / ((p - 1) * rate * d)) * (d / l_start)**((p - 1) / p)
        t_break = t_inf1 - (t_inf1 - t_start) * (l_start / l_break)**((p - 1) / p)
        t_inf2 = t_break + (1 / ((q - 1) * rate * b)) * (b / l_break)**((q - 1) / q)
        return t_inf1, t_inf2, t_break

    def _set_gb_timescales(self):
        """Set HG and first giant-branch endpoints and the duration of core He burning."""
        m = self.mass0
        m_hef, m_fgb = self.zpars[2], self.zpars[3]
        t, lum, gb = self.tscls, self.lums, self.GB
        if m > m_fgb:
            # The HG ends at He ignition, so the first giant branch has zero duration.
            t[2] = t[1]
            lum[3] = lum[4]
            lum[5] = lum[7]
        else:
            lum[3] = self.l_bgb()
            t[4], t[5], t[6] = self._shell_timescales(t[1], lum[3], gb[1])
            if lum[4] <= lum[6]:
                scale, exponent, t_inf = gb[4], gb[5], t[4]
            else:
                scale, exponent, t_inf = gb[3], gb[6], t[5]
            t[2] = t_inf - (1 / ((exponent - 1) * gb[1] * scale)) * (
                (scale / lum[4])**((exponent - 1) / exponent)
            )

        # GB[9] and GB[10] hold the core masses at the end of the HG and at He ignition.
        if m <= m_hef:
            gb[9] = self.lum_to_mc_gb(lum[3])
            gb[10] = self.lum_to_mc_gb(lum[4])
            lum[5] = self.l_zahb(m, gb[10])
        else:
            gb[10] = self.mc_bgb(m, stage='HeI')
            gb[9] = self.mc_bgb(m) if m <= m_fgb else gb[10]
            if m <= m_fgb:
                lum[5] = self.l_he_min_ratio() * lum[4]
        t[3] = self.t_he()

    # ------------------------------------------------------------------------------------------------------------------
    #           Derive characteristic timescales, luminosities, and giant-branch parameters for Helium stars
    #                                        推导氦星的典型时标、特征光度、巨星分支参数
    # ------------------------------------------------------------------------------------------------------------------
    def StellarCal_He_star(self):
        """Build a HeMS and shell-burning track using mass0 and the current envelope."""
        self._h_track_mass = np.nan
        self.t_hook = 0.
        if self.type == 7:
            self._inherited_co_core = 0.
        m, gb, t = self.mass0, self.GB, self.tscls
        self.t_ms = self.t_he_ms()
        t[1] = self.t_ms
        self.lums[1] = self.l_he_zams()
        self.lums[2] = self._l_he_tms(m, self.lums[1])
        gb[8] = 8.e-5
        gb[3], gb[4], gb[5], gb[6], gb[7] = self._he_shell_parameters(m)
        self.lums[6] = gb[4] * gb[7]**gb[5]

        # Normally the shell starts at L_THe. If stripping exposed a smaller
        # CO core, integrate the same shell law from that inherited core.
        mc_start = self.lum_to_mc_gb(self.lums[2])
        if 0. < self._inherited_co_core < mc_start:
            mc_start = self._inherited_co_core
            self.lums[2] = self.mc_to_lum_gb(mc_start, gb)
        t[4] = self.t_ms + (1 / ((gb[5] - 1) * gb[8] * gb[4])) * mc_start**(1 - gb[5])
        t[6] = t[4] - (t[4] - self.t_ms) * (gb[7] / mc_start)**(1 - gb[5])
        t[5] = t[6] + (1 / ((gb[6] - 1) * gb[8] * gb[3])) * gb[7]**(1 - gb[6])

        mc_end = self._he_terminal_core()
        t[14] = max(self.t_ms, self._shell_age(mc_end, gb[8], 4))
        self.tn = t[14]

    def _he_available_core(self):
        """CO mass attainable before He-shell burning ends (eq. 89)."""
        limit = min(self.mass, 1.45 * self.mass - 0.31)
        return limit if limit > 0. else self.mass

    def _he_terminal_core(self):
        """An exposed core can already exceed the fitted limit at envelope loss."""
        limit = min(self._he_available_core(), self._co_core_limit(self.mass0))
        return min(self.mass, max(self._inherited_co_core, limit))

    # ------------------------------------------------------------------------------------------------------------------
    #                          Derive characteristic timescales and properties for compact objects
    #                                       推导致密星的典型时标、特征光度、巨星分支参数
    # ------------------------------------------------------------------------------------------------------------------
    def StellarCal_CO(self):
        self._inherited_co_core = 0.
        self._h_track_mass = np.nan
        self.t_hook = 0.
        self.t_ms = 1e10
        self.tscls[1] = self.t_ms
        self.tn = 1e10


    # ------------------------------------------------------------------------------------------------------------------
    #                  Determine the current evolutionary phase and compute luminosity/radius/mass/core mass
    #                              确定恒星目前处于哪一个演化阶段, 然后计算光度/半径/质量/核质量
    # ------------------------------------------------------------------------------------------------------------------
    def StellarProp(self):
        # For detailed evolution, allow at most one stellar-type transition per step,
        # avoiding sequences such as EAGB -> He star(after CE) -> BH within one step.
        # 为了细致演化, 每个步长内恒星类型只变动一次, 即避免在一个步长内完成类似演化: EAGB → He star(after CE) → BH

        # Compute stellar luminosity/radius/core mass.
        # 计算恒星的光度/半径/核质量
        if self.type <= 6:
            self.StellarProp_H_star()
        elif self.type <= 9:
            self.StellarProp_He_star()
        elif self.type <= 12:
            self.StellarProp_WD()
        elif self.type == 13:
            self.StellarProp_NS()
        elif self.type == 14:
            self.StellarProp_BH()
        elif self.type == 15:
            self.StellarProp_Massless_remnant()
        else:
            raise ValueError("Unsupported stellar type. Expected an integer type in the range 0..15.")

        # Compute core radius;
        # Apply luminosity/radius corrections for non-MS stars with strongly stripped envelopes
        self.StellarProp_core()

        # Estimate the convective-envelope mass, radius, and gyration radius.
        # 估算对流包层的质量、半径, 以及包层的 gyration radius
        self.StellarProp_convective_envelope()

    def StellarProp_H_star(self):
        """Select one hydrogen-rich phase from the effective track age in Myr."""
        t_bgb, t_hei = self.tscls[1], self.tscls[2]
        t_bagb = t_hei + self.tscls[3]
        if self.age < t_bgb:
            self.rg = self.r_gb(self.mass, self.lums[3])
            if self.age < self.t_ms:
                self._properties_ms()
            else:
                self._properties_hg()
        elif self.age < t_hei:
            self._properties_gb()
        elif self.age < t_bagb:
            self._properties_cheb()
        else:
            self._properties_agb()

    def _properties_ms(self):
        """Update a hydrogen main-sequence star (Hurley et al. 2000, eqs. 11–13)."""
        self.M_core = 0.
        tau = self.age / self.t_ms

        # Eqs. 14–15 concentrate the hook correction near the end of core H burning.
        start = (1. - _HOOK_WIDTH) * self.t_hook
        tau1 = min(1., self.age / self.t_hook)
        tau2 = max(0., min(1., (self.age - start) / (_HOOK_WIDTH * self.t_hook)))

        l_zams, l_tms = self.lums[1], self.lums[2]
        alpha_l, beta_l = self.l_alpha(), self.l_beta()
        log_l = (
            alpha_l * tau + beta_l * tau**self.l_eta()
            + (np.log10(l_tms / l_zams) - alpha_l - beta_l) * tau**2
            - self.l_hook() * (tau1**2 - tau2**2)
        )
        self.L = l_zams * 10**log_l

        r_zams, r_tms = self.r_zams(), self.r_tms()
        alpha_r, beta_r, gamma = self.r_alpha(), self.r_beta(), self.r_gamma()
        log_r = (
            alpha_r * tau + beta_r * tau**10 + gamma * tau**40
            + (np.log10(r_tms / r_zams) - alpha_r - beta_r - gamma) * tau**3
            - self.r_hook() * (tau1**3 - tau2**3)
        )
        self.R = r_zams * 10.0**log_r

        # Low-mass MS stars have a minimum radius set by electron degeneracy.
        m_hook, hydrogen = self.zpars[1], self.zpars[11]
        if self.mass0 < m_hook - 0.3:
            self.type = 0
            self.R = max(self.R, 0.0258 * (1 + hydrogen)**(5 / 3) * self.mass0**(-1 / 3))
        else:
            self.type = 1

    def _hg_fraction(self):
        """Fraction of the way from the TMS to the end of the HG (eq. 25)."""
        return (self.age - self.t_ms) / (self.tscls[1] - self.t_ms)

    def _can_ignite_stripped_he(self, exposed_mass):
        """Apply POPKIN's minimum He-star mass at the He-flash boundary."""
        return self.mass0 > self.zpars[2] and exposed_mass > self.zpars[10]

    def _strip_hg_gb_envelope(self):
        """Expose a non-degenerate He core or form a He white dwarf before He ignition."""
        self.age = 0.
        if self._can_ignite_stripped_he(self.mass):
            self.type = 7
            self.mass0 = self.mass
            self.StellarCal()
            self.StellarProp_He_star(initialize=True)
        else:
            self.type = 10
            self.StellarCal()
            self.StellarProp_WD(initialize=True)

    def _properties_hg(self):
        """Cross the Hertzsprung gap, ending at the BGB or directly at He ignition."""
        tau = self._hg_fraction()
        # Eq. 30. Changing tracks during mass loss must not shrink an existing core.
        mc_end = self.GB[9]
        mc_fit = ((1. - tau) * self.mc_tms_ratio() + tau) * mc_end
        self.M_core = max(self.M_core, mc_fit)
        if self.mass - self.M_core <= 1e-10:
            self._strip_hg_gb_envelope()
            return

        self.type = 2
        self.L = self.lums[2] * (self.lums[3] / self.lums[2])**tau
        r_end = self.rg
        if self.mass0 > self.zpars[3]:
            r_end, _ = self._massive_hei_radii(self.rg, self.blue_loop_fraction())
        r_tms = self.r_tms()
        self.R = r_tms * (r_end / r_tms)**tau

    def _properties_gb(self):
        """Evolve the first giant branch from the BGB to He ignition."""
        self.type = 3
        self.L = self.l_gb(self.GB[1])
        self.R = self.r_gb(self.mass, self.L)
        self.rg = self.R

        if self.mass0 <= self.zpars[2]:
            # A degenerate core follows the core mass–luminosity relation.
            self.M_core = self.lum_to_mc_gb(self.L)
        else:
            tau = (self.age - self.tscls[1]) / (self.tscls[2] - self.tscls[1])
            mc_bgb, mc_hei = self.GB[9], self.GB[10]
            self.M_core = mc_bgb + (mc_hei - mc_bgb) * tau

        if self.mass - self.M_core <= 1e-10:
            self._strip_hg_gb_envelope()

    def _massive_hei_radii(self, r_gb, blue_fraction):
        """Shared HG endpoint and minimum radius for stars that skip the first GB."""
        r_agb = self.r_agb(self.mass, self.lums[4])
        if blue_fraction == 0.:
            return r_agb, r_agb
        r_min = min(self.r_min_he(), r_agb)
        if self.mass0 >= 12.:
            return r_min, r_min
        # Eq. 50 joins the GB radius to the minimum when M_FGB < M < 12.
        exponent = np.log(self.mass0 / 12.) / np.log(self.zpars[3] / 12.)
        return r_min * (r_gb / r_min)**exponent, r_min

    def _properties_cheb(self):
        """Grow the He core, then select the exposed core or the H-rich track."""
        if self.type == 3 and self.mass0 <= self.zpars[2]:
            # After the He flash, restart at the ZAHB on the current mass track.
            self.mass0 = self.mass
            self.StellarCal()
            self.age = self.tscls[2]

        # The core follows the full He-burning lifetime, even during a short loop.
        tau = (self.age - self.tscls[2]) / self.tscls[3]
        self.M_core = self.GB[10] + (self.GB[11] - self.GB[10]) * tau
        if self.mass - self.M_core <= 1.e-10:
            # Preserve the burned fraction when exposing the He star (eq. 76).
            self.type = 7
            self.mass0 = self.mass
            self.StellarCal()
            self.age = tau * self.t_ms
            self.StellarProp_He_star(initialize=True)
            return

        self.type = 4
        if self.mass0 > self.zpars[3]:
            self._cheb_massive(tau)
        else:
            self._cheb_low_intermediate(tau)

    def _cheb_low_intermediate(self, tau):
        """Low-mass stars start on the ZAHB. Intermediate masses first contract on the GB."""
        m_hef = self.zpars[2]
        lx, ly = self.lums[5], self.lums[7]
        if self.mass0 <= m_hef:
            rg = self.r_gb(self.mass, lx)
            rx = self.r_zahb(self.mass, self.M_core)
            r_fit = rg * self.zpars[13]**(self.mass0 / m_hef)
            progress = tau
        else:
            # Near M_HeF the contraction can be shorter than the spacing of
            # absolute ages. Use fractional time for the decline (eq. 63).
            blue = self.blue_loop_fraction()
            start = 1. - blue
            t_loop = self.tscls[2] + start * self.tscls[3]
            if tau == 0. or self.age < t_loop:
                self.L = self.lums[4]
                if tau > 0.:
                    remaining = (start - tau) / start
                    self.L = lx * (self.L / lx)**(remaining**3)
                self.R = self.r_gb(self.mass, self.L)
                self.rg = self.R
                return
            # An age exactly at the loop boundary must give L_min,He (eq. 62).
            progress = (self.age - t_loop) / (blue * self.tscls[3])
            rx = rg = self.r_gb(self.mass, lx)
            # In the SSE intermediate-mass fit the radius uses the current mass.
            r_fit = self.r_min_he(self.mass)

        exponent = min(max(0.4, r_fit / rx), 2.5)
        self.L = lx * (ly / lx)**(progress**exponent)
        ry = self.r_agb(self.mass, ly)
        self._blue_loop_radius(progress, rx, ry, r_fit, rg)

    def _cheb_massive(self, tau):
        """Massive stars start blue, then follow the red giant radius on the AGB fit."""
        blue = self.blue_loop_fraction()
        lx = self.lums[4]
        rg = self.r_gb(self.mass, lx)
        rx, r_fit = self._massive_hei_radii(rg, blue)
        exponent = min(max(0.4, r_fit / rx), 2.5)
        # Luminosity spans all of CHeB. Only the radius uses the shorter blue phase.
        ratio = self.lums[7] / lx
        self.L = lx * ratio**(tau**exponent)
        if self.age >= self.tscls[2] + blue * self.tscls[3]:
            self.R = self.r_agb(self.mass, self.L)
            self.rg = self.R
            return
        ly = lx * ratio**(blue**exponent)
        ry = self.r_agb(self.mass, ly)
        self._blue_loop_radius(tau / blue, rx, ry, r_fit, rg)

    def _blue_loop_radius(self, progress, rx, ry, r_fit, rg):
        """Interpolate the radius and the reference giant radius (eqs. 64–65)."""
        # Clip the minimum only after using the fitted radius for the luminosity.
        r_min = min(r_fit, rx, ry)
        left = np.log(rx / r_min)**(1 / 3) if rx > r_min else 0.
        right = np.log(ry / r_min)**(1 / 3) if ry > r_min else 0.
        rho = left * (progress - 1.) + right * progress
        self.R = r_min * np.exp(abs(rho)**3)
        self.rg = rg + progress * (ry - rg)

    def _properties_agb(self):
        """Stop at the first of envelope exhaustion and the terminal core mass."""
        m_he, limit = self.GB[11], self.GB[12]
        # Stop before evaluating a shell fit past its finite-time pole, even
        # for a merger product placed beyond the end of the track.
        if self.age >= self.tscls[14]:
            if self.mass < limit and self.tscls[13] < self.tscls[14]:
                self._agb_white_dwarf(m_he)
            else:
                self._core_supernova(m_he, limit)
            return

        if self.age < self.tscls[13]:
            self._properties_eagb()
            if self.type != 5:
                return
        else:
            self._properties_tpagb()
            if self.mass < limit and self.mass - self.M_co_core <= 1.e-10:
                self._agb_white_dwarf(m_he)
                return

        if limit - self.M_co_core <= 1.e-10:
            self._core_supernova(m_he, limit)
            return
        self.R = self.r_agb(self.mass, self.L)
        self.rg = self.R

    def _properties_eagb(self):
        """The He core is fixed while the CO core grows by helium-shell burning."""
        self.type = 5
        self.M_core = self.GB[11]
        self.M_co_core = self._shell_core(self.age, self.GB[8], 7)
        if self.mass - self.M_core <= 1.e-10:
            self._strip_eagb_envelope()
            return
        self.L = self.mc_to_lum_gb(self.M_co_core, self.GB)

    def _strip_eagb_envelope(self):
        """Expose a helium giant without adding CO when the two fits disagree."""
        self.type = 9
        self.mass = min(self.mass, self.M_core)
        self.mass0 = self.mass
        self._inherited_co_core = min(self.mass, self.M_co_core)
        self.StellarCal()
        self.age = max(self.t_ms, self._shell_age(self._inherited_co_core, self.GB[8], 4))
        self.StellarProp_He_star(initialize=True)

    def _properties_tpagb(self):
        """The luminosity follows the undredged core. Only net growth adds to the core."""
        self.type = 6
        raw_core = self._shell_core(self.age, self.GB[2], 10)
        self.L = self.mc_to_lum_gb(raw_core, self.GB)
        self.M_co_core = raw_core - self._third_dredge_up_efficiency() * (raw_core - self._mc_first_pulse())
        self.M_core = self.M_co_core

    def _agb_white_dwarf(self, m_he):
        """Expose the retained CO or ONe core and start its cooling clock."""
        self.age = 0.
        self.type = 11 if m_he < _M_HE_ONE else 12
        self.M_co_core = self.mass
        self.StellarCal()
        self.StellarProp_WD(initialize=True)

    def _core_supernova(self, m_he, limit):
        """Resolve the event using the helium progenitor and the terminal CO/ONe core."""
        self.M_core = self.M_co_core = limit
        if m_he >= _M_HE_CCSN:
            self.SN_explosion(m_he)
            return

        if m_he < _M_HE_ONE:
            self._type_ia()
        else:
            self._electron_capture_sn('ECSN')

    def _type_ia(self):
        """Preserve the mass needed by the orbital solver before removing the star."""
        self.mass_pre_sn = self.mass
        self.type = 15
        self.event = 'Ia'
        self.StellarCal()
        self.StellarProp_Massless_remnant()

    def _electron_capture_sn(self, event):
        """ONe cores and accreting ONe WDs share a remnant mass but use distinct kicks."""
        self.mass_pre_sn = self.mass
        self.age = 0.
        self.type = 13
        self.mass = 1.3
        self.event = event
        self.StellarCal()
        self.StellarProp_NS(initialize=True)

    # ------------------------------------------------------------------------------------------------------------------
    #                               Compute luminosity/radius/core mass for helium stars
    #                                            计算氦星的光度/半径/核质量
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _l_he_tms(mass, l_zams):
        """Luminosity at the end of the helium main sequence."""
        return l_zams * (1 + 0.45 + max(0., 0.85 - 0.08 * mass))

    @staticmethod
    def _he_shell_parameters(mass):
        """B, D, p, q and the break mass for helium-shell burning."""
        b, d = 4.1e4, 5.5e4 / (1 + 0.4 * mass**4)
        p, q = 5., 3.
        return b, d, p, q, (b / d)**(1 / (p - q))

    def _eagb_interpolation_end(self):
        """SSE reference age for interpolating the embedded core (hrdiag.f)."""
        # The radius used in common-envelope evolution is calibrated with the
        # SSE clock, independently of POPKIN's event thresholds. SSE inverts
        # the uncorrected shell law for envelope loss before the first pulse.
        gb = self.GB
        limit = max(chandrasekhar_mass, 0.773 * gb[11] - 0.35, 1.05 * gb[13])
        t_limit = self._agb_age_at_core_limit(limit)
        return min(t_limit, self._shell_age(self.mass, gb[2], 10))

    def _eagb_core_properties(self):
        """Evaluate the embedded He giant without overwriting the H-rich track."""
        m, mc = self.M_core, self.M_co_core
        b, d, p, q, mc_break = self._he_shell_parameters(m)
        lum = d * mc**p if mc <= mc_break else b * mc**q
        # SSE smoothly joins the terminal HeMS luminosity to the shell fit.
        l_tms = self._l_he_tms(m, self.l_he_zams(m))
        t_bagb = self.tscls[2] + self.tscls[3]
        end = self._eagb_interpolation_end()
        tau = 3. * (self.age - t_bagb) / (end - t_bagb) if end > t_bagb else 0.
        if tau < 1.:
            lum = l_tms * (lum / l_tms)**tau
        radius = min(self.r_he_hg(m, lum, self.r_he_zams(m), l_tms), self.r_he_gb(lum))
        return lum, radius

    def _he_ms_properties(self, mass0, mass, tau):
        """Bare He-star luminosity, radius and reference radius (eqs. 80–81)."""
        rzams = self.r_he_zams(mass)
        lum = self.l_he_zams(mass0) * (1 + 0.45 * tau + max(0., 0.85 - 0.08 * mass0) * tau**2)
        radius = rzams * (1 + max(0., 0.4 - 0.22 * np.log10(mass)) * (tau - tau**6))
        return lum, radius, rzams

    def StellarProp_He_star(self, initialize=False):
        """Evolve one helium phase and resolve at most one type transition per step."""
        if self.age < self.t_ms:
            self.M_co_core = 0.
            if self.mass < self.zpars[10]:
                # SSE retains the mapped age on entering the helium WD track.
                self.type = 10
                self.StellarCal()
                self.StellarProp_WD(initialize=True)
                return
            self.type = 7
            self.M_core = 0.
            self.L, self.R, self.rg = self._he_ms_properties(self.mass0, self.mass, self.age / self.t_ms)
            return

        entering = initialize or (self.type == 7 and self.age == self.t_ms)
        limit = self._he_terminal_core()
        # A large timestep can pass the singularity of the shell fit.
        if not entering and self.age >= self.tn:
            self._finish_he_shell(limit)
            return
        self._properties_he_shell()
        if not entering and limit - self.M_core < 1.e-10:
            self._finish_he_shell(limit)

    def _properties_he_shell(self):
        """Select HeHG or HeGB from the smaller of the two fitted radii (eq. 85)."""
        self.L = self.l_gb(self.GB[8])
        self.M_core = self.M_co_core = self.lum_to_mc_gb(self.L)
        self.rg = self.r_he_gb(self.L)
        r_hg = self.r_he_hg(self.mass, self.L, self.r_he_zams(self.mass), self.lums[2])
        self.type = 8 if r_hg < self.rg else 9
        self.R = min(r_hg, self.rg)

    def _finish_he_shell(self, limit):
        """Distinguish shell exhaustion from a core reaching the explosion threshold."""
        threshold = self._co_core_limit(self.mass0)
        # Winds can lower the fitted burning limit below a core already present.
        # Retain that CO up to the remaining total mass.
        if limit < threshold:
            limit = min(self.mass, max(limit, self.M_co_core))
        self.M_core = self.M_co_core = limit
        self.age = 0.
        if self.mass0 < _M_HE_CCSN:
            if limit >= threshold:
                self._core_supernova(self.mass0, limit)
                return
            wd_type = 11 if self.mass0 < _M_HE_ONE else 12
        elif limit >= threshold or limit >= chandrasekhar_mass:
            # Pair instability and the CCSN prescription use the actual He-star mass.
            self.SN_explosion(self.mass)
            return
        elif limit >= ecsn_core_mass_threshold:
            self._electron_capture_sn('ECSN')
            return
        else:
            # POPKIN uses the exposed core to classify an early-stripped massive donor.
            wd_type = 11 if limit < 1.08 else 12

        # Eq. 89 limits how much helium burns. The unburned layer stays on
        # the WD, so its total mass is the mass remaining after winds and transfer.
        self.type = wd_type
        self.StellarCal()
        self.StellarProp_WD(initialize=True)

    # ------------------------------------------------------------------------------------------------------------------
    #                                Compute luminosity/radius/core mass for white dwarfs
    #                                            计算白矮星的光度/半径/核质量
    # ------------------------------------------------------------------------------------------------------------------
    def StellarProp_WD(self, initialize=False):
        self.M_core = self.mass

        # BinaryStar uses the net gain since WD formation as a proxy for
        # the accumulated helium layer during helium-rich transfer.
        if initialize:
            self.mass0 = self.mass
        elif self.type == 12 and self.mass >= ecsn_core_mass_threshold:
            self._electron_capture_sn('AIC')
            return
        elif self.type != 12 and self.mass >= chandrasekhar_mass:
            self._type_ia()
            return

        self.L = self._wd_luminosity(self.mass, self.age, ahe if self.type == 10 else aco)
        self.R = self.white_dwarf_radius(self.mass)

    def _wd_luminosity(self, mass, age, atomic_mass):
        """White-dwarf cooling in L_sun, also evaluated at zero age for a bare core."""
        if wd_use_modified_mestel_cooling:
            if age < 9000:
                return 300 * mass * self.zpars[14] / (atomic_mass * (age + 0.1))**1.18
            factor = (9000.1 * atomic_mass)**5.3
            return 300 * factor * mass * self.zpars[14] / (atomic_mass * (age + 0.1))**6.48
        return 635 * mass * self.zpars[14] / (atomic_mass * (age + 0.1))**1.4

    # ------------------------------------------------------------------------------------------------------------------
    #                                  Compute luminosity/radius/core mass for neutron stars
    #                                            计算中子星的光度/半径/核质量
    # ------------------------------------------------------------------------------------------------------------------
    def StellarProp_NS(self, initialize=False):
        self.M_core = self.mass

        # AIC black hole.
        # AIC黑洞
        if self.mass > max_ns_mass and not initialize:
            self.mass_pre_sn = self.mass
            self.type = 14
            self.age = 0.0
            self.event = 'AIC'
            self.StellarProp_BH()
        else:
            self.L = 0.02 * self.mass ** (2 / 3) / (max(self.age, 0.1)) ** 2
            self.R = 1.4e-5

    # ------------------------------------------------------------------------------------------------------------------
    #                                  Compute luminosity/radius/core mass for black holes
    #                                            计算黑洞的光度/半径/核质量
    # ------------------------------------------------------------------------------------------------------------------
    def StellarProp_BH(self):
        self.M_core = self.mass
        self.L = 1.0e-10
        self.R = 4.24e-6 * self.mass

    # ------------------------------------------------------------------------------------------------------------------
    #                                  Massless remnant after Ia, PISN, or merger
    #                                            无质量恒星(Ia、合并等情况)
    # ------------------------------------------------------------------------------------------------------------------
    def StellarProp_Massless_remnant(self):
        self.mass = 0.0
        self.M_core = 0.0
        self.M_co_core = 0.0
        self.M_conv_env = 0.0
        self.R_core = 0.0
        self.R_conv_env = 0.0
        self.L = 1e-10
        self.R = 1e-10
        self.R_mt = 1e-10
        self.Teff = 0.
        self.age = 0.0
        self.spin = self.jspin = 0.0
        self._clear_rates()

    # ------------------------------------------------------------------------------------------------------------------
    #      Compute core radius; apply luminosity/radius corrections for non-MS stars with strongly stripped envelopes
    #                                   计算核半径；对包层被显著剥离的非主序星，修正其光度/半径
    # ------------------------------------------------------------------------------------------------------------------
    def StellarProp_core(self):
        # Use lx and rx for the luminosity and radius of the remnant that the star will become.

        # Main-sequence phase.
        if self.type <= 1 or self.type == 7:
            self.R_core = 0.
        elif 2 <= self.type <= 3:
            # The embedded core radius enters spin and common-envelope calculations.
            # Keep its SSE prescription separate from the thin-envelope limit below.
            if self.mass0 > self.zpars[2]:
                self.R_core = self.r_he_zams(self.M_core)
            else:
                self.R_core = 5 * self.white_dwarf_radius(self.M_core)
        # Horizontal branch.
        elif self.type == 4:
            tau = (self.age - self.tscls[2]) / self.tscls[3]
            lx, rx, _ = self._he_ms_properties(self.M_core, self.M_core, tau)
            self.R_core = rx
        elif self.type == 5:
            lx, rx = self._eagb_core_properties()
            self.R_core = rx
        # TPAGB/HeHG/HeGB
        elif self.type == 6 or 8 <= self.type <= 9:
            lx = self._wd_luminosity(self.M_core, 0., aco)
            rx = self.white_dwarf_radius(self.M_core)
            self.R_core = 5 * rx
        # Compact objects.
        # 致密星
        else:
            self.R_core = self.R

        # Luminosity/radius perturbations for stars with strongly reduced envelopes, except MS stars
        if 2 <= self.type <= 9 and self.type != 7:
            if self.type >= 8:
                mcmax = self._he_available_core()
                mu = ((mcmax - self.M_core) / mcmax) * 5.0
            else:
                kap = -0.5
                lum0 = 7e4
                mu = ((self.mass - self.M_core) / self.mass) * min(5.0, max(1.2, (self.L / lum0) ** kap))

            if mu < 1.0:
                if self.type >= 8 and mcmax < self.mass:
                    # The unburned helium layer contributes to the WD mass.
                    # Keep the embedded core radius separate from this surface limit.
                    lx = self._wd_luminosity(self.mass, 0., aco)
                    rx = self.white_dwarf_radius(self.mass)
                if self.type <= 3:
                    # In the small-envelope limit (Hurley et al. 2000, section 6.3)
                    # use POPKIN's stripping rule, including its minimum He-star mass.
                    if self._can_ignite_stripped_he(self.M_core):
                        lx = self.l_he_zams(self.M_core)
                        rx = self.R_core
                    else:
                        lx = self._wd_luminosity(self.M_core, 0., ahe)
                        rx = self.white_dwarf_radius(self.M_core)

                # Luminosity perturbation.
                b = 0.002 * max(1, 2.5 / self.mass)
                s = (1 + b ** 3) * ((mu / b) ** 3) / (1 + (mu / b) ** 3)
                self.L = lx * (self.L / lx) ** s
                # Radius perturbation.
                if self.R <= rx or mu <= 0:
                    rpert = 0.0
                else:
                    c = 0.006 * max(1, 2.5 / self.mass)
                    q = np.log(self.R / rx)
                    fac = 0.1 / q
                    facmax = -14 / np.log10(mu)
                    fac = min(fac, facmax)
                    rpert = ((1 + c ** 3) * ((mu / c) ** 3) * (mu ** fac)) / (1 + (mu / c) ** 3)
                self.R = rx * (self.R / rx) ** rpert
            self.R_core = min(self.R_core, self.R)

    # ------------------------------------------------------------------------------------------------------------------
    #                  Calculate mass and radius of convective envelope, and envelope gyration radius
    # ------------------------------------------------------------------------------------------------------------------
    def StellarProp_convective_envelope(self):
        """SSE mrenv fits for the outer convective layer and envelope k^2.

        The fits were calibrated at Z=0.02. Use mass0 for the reference
        track and the current mass for the available envelope.
        """
        self.M_conv_env = self.R_conv_env = 0.
        if self.type >= 10:
            self.k2 = 0.21
            return
        if self.type == 7:
            # HeMS has a radiative exterior. Its rg is the He ZAMS radius,
            # so R >= rg cannot identify a giant envelope in this phase.
            self.k2 = 0.08 - 0.03 * (self.age / self.t_ms)
            return

        logm = np.log10(self.mass0)
        giant_k2 = self._giant_k2(logm)
        mass_fraction, depth_fraction = self._giant_envelope_fractions()
        self.k2 = giant_k2
        # Very low mass MS stars can exceed the extrapolated BGB radius.
        # They still require the MS interpolation, including at zero age.
        if self.type <= 1 or self.R < self.rg:
            self.k2 = self._compact_envelope_k2(logm)
            threshold = min(0.81, max(0.68, 0.68 + 0.4 * logm))
            if self.type <= 2:
                # Temperatures in solar units. Only their ratio enters the fit.
                teff = np.sqrt(np.sqrt(self.L) / self.R)
                t_bgb = np.sqrt(np.sqrt(self.lums[3]) / self.rg)
                proximity = t_bgb / teff
            else:
                proximity = np.sqrt(self.R / self.rg)
            tau_env = max(0., min(1., (proximity - threshold) / (1. - threshold)))
            if tau_env == 0.:
                return
            mass_fraction *= tau_env ** 5
            depth_fraction *= tau_env ** 1.25
            weight = 1.
            if self.type <= 1:
                mass_fraction, depth_fraction, weight = self._ms_envelope_fractions(
                    logm, threshold, mass_fraction, depth_fraction)
            self.k2 += weight * tau_env ** 3 * (giant_k2 - self.k2)

        self.M_conv_env = min(1., max(0., mass_fraction)) * max(0., self.mass - self.M_core)
        self.R_conv_env = min(1., max(0., depth_fraction)) * max(0., self.R - self.R_core)

    def _giant_k2(self, logm):
        """Squared gyration radius on the giant branch, anchored at the BGB."""
        k2_bgb = min(0.15, 0.147 + 0.03 * logm, 0.162 - 0.04 * logm)
        if 3 <= self.type <= 6:
            log_mass = np.log10(self.mass)
            f = 0.208 + 0.125 * log_mass - 0.035 * log_mass ** 2
            scale = 1.e4 * self.mass ** 1.5 / (1. + 0.1 * self.mass ** 1.5)
            x = ((self.L - self.lums[3]) / scale) ** 2
            y = (f - 0.033 * np.log10(self.lums[3])) / k2_bgb - 1.
            return (f - 0.033 * np.log10(self.L) + 0.4 * x) / (1. + y * (self.lums[3] / self.L) + x)
        if self.type == 9:
            x = max(0., self.L / (3.e4 * self.mass ** 1.5) - 0.5) ** 2
            return (k2_bgb + 0.4 * x) / (1. + 0.4 * x)
        return k2_bgb

    def _compact_envelope_k2(self, logm):
        """Envelope k^2 away from the Hayashi track, before interpolation."""
        if self.type >= 8:
            return 0.08 * self.r_he_zams(self.mass) / self.R
        k2_zams = min(0.21, max(0.09 - 0.27 * logm, 0.037 + 0.033 * logm))
        if logm > 1.3:
            k2_zams -= 0.055 * (logm - 1.3) ** 2
        exponent = max(-2.5, min(-1.5, -2.5 + 5. * logm))
        radius_ratio = self.R / self.r_zams()
        return (k2_zams - 0.025) * radius_ratio ** exponent + 0.025 * radius_ratio ** -0.1

    def _giant_envelope_fractions(self):
        """Fractional convective mass and depth at the Hayashi track."""
        if self.type <= 2:
            return 0.5, 0.65
        if self.type == 3 and self.L < 3. * self.lums[3]:
            end = min(3., self.lums[4] / self.lums[3])
            if end > 1.:
                tau = max(0., min(1., (end - self.L / self.lums[3]) / (end - 1.)))
                return 1. - 0.5 * tau ** 2, 1. - 0.35 * tau ** 2
        return 1., 1.

    def _ms_envelope_fractions(self, logm, threshold, mass_fraction, depth_fraction):
        """Interpolate from ZAMS to the HG and return the k^2 mixing weight."""
        x = max(0., min(1., (0.1 - logm) / 0.55))
        weight = (self.age / self.t_ms) ** (2. + 8. * x)
        t_bgb = np.sqrt(np.sqrt(self.lums[3]) / self.rg)
        t_tms = np.sqrt(np.sqrt(self.lums[2]) / self.r_tms())
        tau_tms = max(0., min(1., (t_bgb / t_tms - threshold) / (1. - threshold)))
        if tau_tms == 0.:
            return 0., 0., weight
        m_zams = 0.18 * x + 0.82 * x ** 5
        r_zams = 0.4 * x ** 0.25 + 0.6 * x ** 10
        m_tms = 0.5 * tau_tms ** 5
        r_tms = 0.65 * tau_tms ** 1.25
        return (m_zams + weight * mass_fraction * (m_tms - m_zams) / m_tms,
                r_zams + weight * depth_fraction * (r_tms - r_zams) / r_tms,
                weight)

    # ------------------------------------------------------------------------------------------------------------------
    #                                   Stellar-parameter fitting formulae.
    #                                                  恒星参数拟合公式
    # ------------------------------------------------------------------------------------------------------------------

    # region ZAMS luminosity and radius — Tout et al. (1996), MNRAS 281, 257
    # The original fits span 0.1–100 M_sun and Z = 0.0001–0.03.
    # Both use the star's metallicity and extrapolate outside the fitted mass range.

    def l_zams(self, mass=None):
        """ZAMS luminosity in L_sun at mass0 or a supplied mass in M_sun."""
        m = self.mass0 if mass is None else float(mass)
        a = self.msp
        sqrt_m = np.sqrt(m)
        return (
            a[1] * m**5 * sqrt_m + a[2] * m**11
        ) / (
            a[3] + m**3 + a[4] * m**5 + a[5] * m**7
            + a[6] * m**8 + a[7] * m**9 * sqrt_m
        )

    def r_zams(self, mass=None):
        """ZAMS radius in R_sun at mass0 or a supplied mass in M_sun."""
        m = self.mass0 if mass is None else float(mass)
        a = self.msp
        sqrt_m = np.sqrt(m)
        return (
            (a[8] * m**2 + a[9] * m**6) * sqrt_m
            + a[10] * m**11 + (a[11] + a[12] * sqrt_m) * m**19
        ) / (
            a[13] + a[14] * m**2 + (a[15] * m**8 + m**18 + a[16] * m**19) * sqrt_m
        )

    # endregion

    # region Main-sequence lifetimes and endpoints — Hurley et al. (2000), section 5.1
    # The indices in a = self.msp follow SSE. zcnst.py evaluates the coefficients at this star's Z.

    def t_bgb(self, mass=None):
        """Age in Myr at the base of the giant branch, or He ignition above M_FGB (eq. 4)."""
        m = self.mass0 if mass is None else float(mass)
        a = self.msp
        return (
            a[17] + a[18] * m**4 + a[19] * m**5.5 + m**7
        ) / (
            a[20] * m**2 + a[21] * m**7
        )

    def dt_bgb_dm(self, mass=None):
        """Mass derivative of t_bgb at fixed Z, in Myr per M_sun."""
        m = self.mass0 if mass is None else float(mass)
        a = self.msp
        sqrt_m = np.sqrt(m)
        f = a[17] + a[18] * m**4 + a[19] * m**5 * sqrt_m + m**7
        g = a[20] * m**2 + a[21] * m**7
        df = 4 * a[18] * m**3 + 5.5 * a[19] * m**4 * sqrt_m + 7 * m**6
        dg = 2 * a[20] * m + 7 * a[21] * m**6
        return (df * g - f * dg) / (g * g)

    def dt_bgb_dz(self, mass=None):
        """Metallicity derivative of t_bgb at fixed mass, in Myr per unit Z."""
        m = self.mass0 if mass is None else float(mass)
        a = self.msp
        m55 = m**5 * np.sqrt(m)
        f = a[17] + a[18] * m**4 + a[19] * m55 + m**7
        g = a[20] * m**2 + a[21] * m**7
        df = a[117] + a[118] * m**4 + a[119] * m55
        dg = a[120] * m**2
        return (df * g - f * dg) / (g * g)

    def t_hook_ratio(self, mass=None):
        """Fraction mu = t_hook / t_BGB (eq. 7). The hook vanishes below M_hook."""
        m = self.mass0 if mass is None else float(mass)
        a = self.msp
        mu = 1 - 0.01 * max(a[22] / m**a[23], a[24] + a[25] / m**a[26])
        return max(0.5, mu)

    def l_tms(self, mass=None):
        """Terminal main-sequence luminosity in L_sun (eq. 8)."""
        m = self.mass0 if mass is None else float(mass)
        a = self.msp
        return (
            a[27] * m**3 + a[28] * m**4 + a[29] * m**(a[32] + 1.8)
        ) / (
            a[30] + a[31] * m**5 + m**a[32]
        )

    def r_tms(self, mass=None):
        """Terminal main-sequence radius in R_sun (eqs. 9 and 9a)."""
        m = self.mass0 if mass is None else float(mass)
        a = self.msp
        m_low = a[62]
        if m <= m_low:
            radius = (a[52] + a[53] * m**a[55]) / (a[54] + m**a[56])
            # SSE applies the low-mass extrapolation floor throughout this branch.
            return max(radius, 1.5 * self.r_zams(m))
        if m >= m_low + 0.1:
            radius = (
                a[57] * m**3 + a[58] * m**a[61] + a[59] * m**(a[61] + 1.5)
            ) / (a[60] + m**5)
            # Very massive, metal-poor merger products can leave the
            # positive domain of the fit. Reject before taking log10(R).
            if not 0. < radius < np.inf:
                raise ValueError('Invalid terminal main-sequence radius outside the positive range of the SSE fit')
            return radius

        # zcnst.py evaluates both endpoints once, using the branches above.
        return a[63] + ((m - m_low) / 0.1) * (a[64] - a[63])

    # endregion

    # region Main-sequence luminosity and radius coefficients — Hurley et al. (2000), section 5.1.1

    def l_hook(self):
        """Hook amplitude delta_L in log luminosity (eq. 16)."""
        m, a = self.mass0, self.msp
        m_hook = self.zpars[1]
        if m <= m_hook:
            return 0.
        if m >= a[51]:
            return np.minimum(a[47] / m**a[48], a[49] / m**a[50])
        amplitude = np.minimum(a[47] / a[51]**a[48], a[49] / a[51]**a[50])
        return amplitude * ((m - m_hook) / (a[51] - m_hook))**0.4

    def r_hook(self):
        """Hook amplitude delta_R in log radius (eq. 17)."""
        m, a = self.mass0, self.msp
        m_hook = self.zpars[1]
        if m <= m_hook:
            return 0.
        if m <= a[94]:
            return a[95] * np.sqrt((m - m_hook) / (a[94] - m_hook))
        if m <= 2.:
            at_two = (a[90] + a[91] * 2.0**3.5) / (a[92] * 2.0**3 + 2.0**a[93]) - 1
            return a[95] + (at_two - a[95]) * ((m - a[94]) / (2. - a[94]))**a[96]
        return (a[90] + a[91] * m**3.5) / (a[92] * m**3 + m**a[93]) - 1

    def l_eta(self):
        """Power of fractional age in the luminosity fit (eq. 18)."""
        m = self.mass0
        if m <= 1.:
            eta = 10.
        elif m >= 1.1:
            eta = 20.
        else:
            eta = 10 + 100 * (m - 1)
        return np.minimum(eta, self.msp[97])

    def l_alpha(self):
        """Luminosity coefficient alpha_L (eqs. 19 and 19a)."""
        m, a = self.mass0, self.msp
        if m < 0.5:
            return a[39]
        if m < 0.7:
            return a[39] + ((0.3 - a[39]) / 0.2) * (m - 0.5)
        if m < a[37]:
            return 0.3 + ((a[40] - 0.3) / (a[37] - 0.7)) * (m - 0.7)
        if m < a[38]:
            return a[40] + ((a[41] - a[40]) / (a[38] - a[37])) * (m - a[37])
        if m < 2.:
            return a[41] + ((a[42] - a[41]) / (2. - a[38])) * (m - a[38])
        return (a[33] + a[34] * m**a[36]) / (m**0.4 + a[35] * m**1.9)

    def l_beta(self):
        """Luminosity coefficient beta_L (eq. 20)."""
        m, a = self.mass0, self.msp
        beta = max(0., a[43] - a[44] * m**a[45])
        if m > a[46] and beta > 0:
            at_break = a[43] - a[44] * a[46]**a[45]
            beta = max(0., at_break - 10 * at_break * (m - a[46]))
        return beta

    def r_alpha(self):
        """Radius coefficient alpha_R (eqs. 21 and 21a)."""
        m, a = self.mass0, self.msp
        if m <= 0.5:
            return a[73]
        if m <= 0.65:
            return a[73] + ((a[74] - a[73]) / 0.15) * (m - 0.5)
        if m <= a[70]:
            return a[74] + ((a[75] - a[74]) / (a[70] - 0.65)) * (m - 0.65)
        if m <= a[71]:
            return a[75] + ((a[76] - a[75]) / (a[71] - a[70])) * (m - a[70])
        if m <= a[72]:
            return (a[65] * m**a[67]) / (a[66] + m**a[68])
        at_break = (a[65] * a[72]**a[67]) / (a[66] + a[72]**a[68])
        return at_break + a[69] * (m - a[72])

    def r_beta(self):
        """Radius coefficient beta_R (eqs. 22 and 22a), including the SSE offset."""
        m, a = self.mass0, self.msp
        if m <= 1.:
            beta_prime = 1.06
        elif m <= a[82]:
            beta_prime = 1.06 + ((a[81] - 1.06) / (a[82] - 1)) * (m - 1)
        elif m <= 2.:
            at_two = (a[77] * 2.0**3.5) / (a[78] + 2.0**a[79])
            beta_prime = a[81] + ((at_two - a[81]) / (2. - a[82])) * (m - a[82])
        elif m <= 16.:
            beta_prime = (a[77] * m**3.5) / (a[78] + m**a[79])
        else:
            at_sixteen = (a[77] * 16.0**3.5) / (a[78] + 16.0**a[79])
            beta_prime = at_sixteen + a[80] * (m - 16.)
        return beta_prime - 1

    def r_gamma(self):
        """Non-negative radius coefficient gamma (eq. 23)."""
        m, a = self.mass0, self.msp
        if m > a[88] + 0.1:
            return 0.
        if m <= 1.:
            gamma = a[83] + a[84] * abs(m - a[85])**a[86]
        else:
            at_one = np.maximum(0., a[83] + a[84] * (1 - a[85])**a[86])
            if m <= a[88]:
                gamma = at_one + (a[89] - at_one) * ((m - 1) / (a[88] - 1))**a[87]
            else:
                at_break = a[89] if a[88] > 1. else at_one
                gamma = at_break - 10 * at_break * (m - a[88])
        return max(gamma, 0.)

    # endregion

    # region Hertzsprung gap and first giant branch — Hurley et al. (2000), sections 5.1.2 and 5.2

    def mc_tms_ratio(self):
        """Core mass at TMS relative to the HG endpoint (eq. 29)."""
        m = self.mass0
        return (1.586 + m**5.25) / (2.434 + 1.02 * m**5.25)

    def l_bgb(self, mass=None):
        """Luminosity in L_sun at the base of the first giant branch (eq. 10)."""
        m = self.mass0 if mass is None else float(mass)
        b = self.gbp
        return (
            b[1] * m**b[5] + b[2] * m**b[8]
        ) / (
            b[3] + b[4] * m**b[7] + m**b[6]
        )

    def dl_bgb_dm(self, mass=None):
        """Mass derivative of l_bgb at fixed metallicity."""
        m = self.mass0 if mass is None else float(mass)
        b = self.gbp
        f = b[1] * m**b[5] + b[2] * m**b[8]
        g = b[3] + b[4] * m**b[7] + m**b[6]
        df = b[5] * b[1] * m**(b[5] - 1) + b[8] * b[2] * m**(b[8] - 1)
        dg = b[7] * b[4] * m**(b[7] - 1) + b[6] * m**(b[6] - 1)
        return (df * g - f * dg) / (g * g)

    def l_gb(self, rate, age=None):
        """Shell luminosity in L_sun at the current or a trial age in Myr."""
        t = self.age if age is None else age
        if t <= self.tscls[6]:
            exponent, scale, t_inf = self.GB[5], self.GB[4], self.tscls[4]
        else:
            exponent, scale, t_inf = self.GB[6], self.GB[3], self.tscls[5]
        return scale * ((exponent - 1) * rate * scale * (t_inf - t))**(exponent / (1 - exponent))

    def r_gb(self, mass, lum):
        """Giant-branch radius in R_sun at the supplied mass and luminosity (eq. 46)."""
        b = self.gbp
        scale = min(b[20] / mass**b[21], b[22] / mass**b[23])
        return scale * (lum**b[18] + b[17] * lum**b[19])

    def dr_gb_dl(self, mass, lum):
        """Luminosity derivative of r_gb at fixed mass."""
        b = self.gbp
        scale = min(b[20] / mass**b[21], b[22] / mass**b[23])
        return scale * (b[18] * lum**(b[18] - 1) + b[17] * b[19] * lum**(b[19] - 1))

    # endregion

    # region Core helium burning — Hurley et al. (2000), section 5.3

    def l_hei(self, mass=None):
        """Luminosity at He ignition in L_sun (eq. 49)."""
        m = self.mass0 if mass is None else float(mass)
        b = self.gbp
        if m < self.zpars[2]:
            return b[38] * m**b[39] / (1 + b[41] * np.exp(m * b[40]))
        return (b[42] + b[43] * m**3.8) / (b[44] + m**2)

    def l_he_min_ratio(self, mass=None):
        """L_min,He / L_HeI for intermediate-mass stars (eq. 51)."""
        m = self.mass0 if mass is None else float(mass)
        b = self.gbp
        return (b[45] + b[46] * m**(b[48] + 0.1)) / (b[47] + m**b[48])

    def l_zahb(self, mass, mc):
        """Zero-age horizontal-branch luminosity in L_sun (eqs. 52–53)."""
        b, m_hef = self.gbp, self.zpars[2]
        l_he = self.l_he_zams(mc)
        alpha = (b[69] + l_he - b[74]) / ((b[74] - l_he) * np.exp(b[71] * m_hef))
        mu = max((mass - mc) / (m_hef - mc), 1.e-12)
        return l_he + (1 + b[72]) * b[69] * mu**b[70] / (
            (1 + b[72] * mu**b[73]) * (1 + alpha * np.exp(mass * b[71]))
        )

    def r_zahb(self, mass, mc):
        """Zero-age horizontal-branch radius in R_sun (eq. 54)."""
        b = self.gbp
        mu = max((mass - mc) / (self.zpars[2] - mc), 1.e-12)
        f = (1 + b[76]) * mu**b[75] / (1 + b[76] * mu**b[77])
        return (1 - f) * self.r_he_zams(mc) + f * self.r_gb(mass, self.l_zahb(mass, mc))

    def r_min_he(self, mass=None):
        """Fitted minimum radius in R_sun above M_HeF, before clipping (eq. 55)."""
        m = self.mass0 if mass is None else float(mass)
        b = self.gbp
        power = m**b[53]
        return (b[49] * m + (b[50] * m)**b[52] * power) / (b[51] + power)

    def l_bagb(self, mass=None):
        """Luminosity at the base of the asymptotic giant branch in L_sun (eq. 56)."""
        m = self.mass0 if mass is None else float(mass)
        b, m_hef = self.gbp, self.zpars[2]
        if m < m_hef:
            alpha = (b[9] * m_hef**b[10] - b[16]) / (np.exp(m_hef * b[11]) * b[16])
            return b[9] * m**b[10] / (1 + alpha * np.exp(m * b[11]))
        return (b[12] + b[13] * m**(b[15] + 1.8)) / (b[14] + m**b[15])

    def _t_he_ratio(self, mass):
        """High-mass branch of t_He / t_BGB, also used to match the fits at M_HeF."""
        b = self.gbp
        return (b[58] * mass**b[61] + b[59] * mass**5) / (b[60] + mass**5)

    def t_he(self):
        """Core He-burning lifetime in Myr using t_BGB and the He ignition core (eq. 57)."""
        m, m_hef = self.mass0, self.zpars[2]
        if m > m_hef:
            return self._t_he_ratio(m) * self.tscls[1]
        b, mc = self.gbp, self.GB[10]
        one_minus_mu = max((m_hef - m) / (m_hef - mc), 1.e-12)
        return (b[54] + (self.t_he_ms(mc) - b[54]) * one_minus_mu**b[55]) * (
            1 + b[57] * np.exp(m * b[56])
        )

    def blue_loop_fraction(self, mass=None):
        """Fraction of the CHeB lifetime spent in the blue phase (SSE form of eq. 58)."""
        m = self.mass0 if mass is None else float(mass)
        m_hef, m_fgb = self.zpars[2], self.zpars[3]
        if m <= m_hef:
            return 1.
        b = self.gbp
        if m <= m_fgb:
            ratio = m / m_fgb
            log_ratio = max(np.log10(ratio) / np.log10(m_hef / m_fgb), 1.e-12)
            fraction = b[64] * ratio**b[63] + b[65] * log_ratio**b[62]
        else:
            r_agb = self.r_agb(m, self.l_hei(m))
            factor = max(1 - self.r_min_he(m) / r_agb, 1.e-12)
            fraction = b[66] * m**b[67] * factor**b[68]
        return 0. if fraction < 1.e-10 else min(1., fraction)

    # endregion

    # Estimate the luminosity of GB, AGB, and naked helium stars from Mc.
    # Verified against Hurley_2000: equation 5.2(37).
    # 通过 Mc 估算 GB, AGB and Naked He stars 的光度
    def mc_to_lum_gb(self, mc, GB):
        if mc <= GB[7]:
            lum = GB[4] * (mc ** GB[5])
        else:
            lum = GB[3] * (mc ** GB[6])
        return lum

    # Estimate Mc for GB, AGB, and naked helium stars from luminosity.
    # Equivalent to Hurley_2000: equation 5.2(37).
    # 通过光度估算 GB, AGB and NHe stars 的 Mc
    def lum_to_mc_gb(self, lum):
        if lum <= self.lums[6]:
            mc = (lum / self.GB[4]) ** (1 / self.GB[5])
        else:
            mc = (lum / self.GB[3]) ** (1 / self.GB[6])
        return mc

    def _agb_radius_coefficients(self, mass):
        """Scale and high-luminosity exponent of the AGB radius (eq. 74)."""
        b, m_hef = self.gbp, self.zpars[2]
        lower = m_hef - 0.2
        if mass <= lower:
            return b[29] + b[30] * mass, b[19]
        if mass >= m_hef:
            return min(b[25] / mass**b[26], b[27] / mass**b[28]), b[19] * b[24]
        scale = b[31] + (b[32] - b[31]) * (mass - lower) / 0.2
        exponent = b[19] * (1 + (b[24] - 1) * (mass - lower) / 0.2)
        return scale, exponent

    def r_agb(self, mass, lum):
        """AGB radius in R_sun at the current mass and luminosity."""
        scale, exponent = self._agb_radius_coefficients(mass)
        return scale * (lum**self.gbp[18] + self.gbp[17] * lum**exponent)

    def dr_agb_dl(self, mass, lum):
        """Luminosity derivative of r_agb at fixed mass."""
        scale, exponent = self._agb_radius_coefficients(mass)
        p = self.gbp[18]
        return scale * (p * lum**(p - 1) + self.gbp[17] * exponent * lum**(exponent - 1))

    # A function to evaluate core mass at BGB or He ignition for IM & HM stars
    # Verified against Hurley_2000: equation 5.2(44).
    def mc_bgb(self, m, stage='bgb'):
        if stage == 'bgb':
            c = self.zpars[9] ** 4 - self.gbp[33] * self.zpars[2] ** self.gbp[34]
        elif stage == 'HeI':
            c = self.zpars[10] ** 4 - self.gbp[33] * self.zpars[2] ** self.gbp[34]
        else:
            raise ValueError("Unsupported evolution stage. Expected one of: 'bgb', 'HeI'.")
        mc_bagb = self.mc_bagb(m)
        mc_bgb = min(0.95 * mc_bagb, (c + self.gbp[33] * m ** self.gbp[34]) ** (1 / 4))
        return mc_bgb

    # A function to evaluate core mass at the BAGB (OP 25/11/97)
    # Verified against Hurley_2000: equation 5.3(66).
    def mc_bagb(self, m):
        mc_bagb = (self.gbp[37] + self.gbp[35] * m ** self.gbp[36]) ** (1 / 4)
        return mc_bagb

    # A function to evaluate the initial mass given the core mass at the BGB or He ignition for IM & HM stars
    # by inverting mc_bgb.
    def mc_bgb_invert(self, mc, stage='bgb'):
        if stage == 'bgb':
            c = self.zpars[9] ** 4 - self.gbp[33] * self.zpars[2] ** self.gbp[34]
        elif stage == 'HeI':
            c = self.zpars[10] ** 4 - self.gbp[33] * self.zpars[2] ** self.gbp[34]
        else:
            raise ValueError("Unsupported evolution stage. Expected one of: 'bgb', 'HeI'.")
        m1 = self.mc_bagb_invert(mc / 0.95)
        m2 = ((mc ** 4 - c) / self.gbp[33]) ** (1 / self.gbp[34])
        m0 = max(m1, m2)
        return m0

    # A function to evaluate the initial mass given the core mass at the BAGB by inverting mc_bagb.
    def mc_bagb_invert(self, mc):
        mc4 = mc ** 4
        if mc4 > self.gbp[37]:
            m0 = ((mc4 - self.gbp[37]) / self.gbp[35]) ** (1 / self.gbp[36])
        else:
            m0 = 0
        return m0

    def _shell_core(self, age, rate, first):
        """Core mass before dredge-up for a shell with times starting at tscls[first]."""
        gb, t = self.GB, self.tscls
        if age <= t[first + 2]:
            p, scale, t_inf = gb[5], gb[4], t[first]
        else:
            p, scale, t_inf = gb[6], gb[3], t[first + 1]
        return ((p - 1) * rate * scale * (t_inf - age))**(1 / (1 - p))

    def _shell_age(self, mc, rate, first):
        """Inverse shell growth law (eqs. 39, 70). The two branches meet at GB[7]."""
        gb, t = self.GB, self.tscls
        if mc <= gb[7]:
            p, scale, t_inf = gb[5], gb[4], t[first]
        else:
            p, scale, t_inf = gb[6], gb[3], t[first + 1]
        return t_inf - (1 / ((p - 1) * rate * scale)) * mc**(1 - p)

    # region Naked helium stars — Hurley et al. (2000), section 6.1

    def l_he_zams(self, mass=None):
        """Helium ZAMS luminosity in L_sun (eq. 77)."""
        m = self.mass0 if mass is None else float(mass)
        return 15262 * m**10.25 / (m**9 + 29.54 * m**7.5 + 31.18 * m**6 + 0.0469)

    def r_he_zams(self, mass=None):
        """Helium ZAMS radius in R_sun (eq. 78)."""
        m = self.mass0 if mass is None else float(mass)
        return 0.2391 * m**4.6 / (m**4 + 0.162 * m**3 + 0.0065)

    def t_he_ms(self, mass=None):
        """Helium main-sequence lifetime in Myr (eq. 79)."""
        m = self.mass0 if mass is None else float(mass)
        return (0.4129 + 18.81 * m**4 + 1.853 * m**6) / m**6.5

    def r_he_hg(self, mass, lum, r_zams, l_tms):
        """Radius on the helium Hertzsprung gap (eqs. 86–87)."""
        scale = 500 * (2 + mass**5) / mass**2.5
        return r_zams * (lum / l_tms)**0.2 + 0.02 * (np.exp(lum / scale) - np.exp(l_tms / scale))

    def r_he_gb(self, lum):
        """Helium giant radius on the Hayashi track (eq. 88)."""
        return 0.08 * lum**0.75

    # endregion


# ------------------------------------------------------------------------------------------------------------------
#                        Solve for the initial mass from the core mass of the post-merger star.
# ------------------------------------------------------------------------------------------------------------------
    # Solve for the initial mass from the core mass at the BGB.
    # 根据BGB时的核质量, 求解初始质量
    def solve_initial_mass_GB(self, mc, max_iterations=100, tolerance=1e-4):
        # If the core mass exceeds the maximum allowed BGB core mass, corresponding to initial mass M_FGB,
        # switch the star to a CHeB star.
        # 当核质量超过最大允许的BGB核质量(初始质量为M_FGB), 改变类型为CHeB恒星
        mc_bgb_m_fgb = self.mc_bgb(self.zpars[3])
        if mc >= mc_bgb_m_fgb:
            self.type = 4
            self.solve_initial_mass_CHeB(mc, 0)
            return

        # Maximum degenerate core mass at the BGB.
        # 在BGB处的最大简并核质量
        mc_bgb_m_hef = self.mc_bgb(self.zpars[2])
        if mc >= mc_bgb_m_hef:
            self.mass0 = self.mc_bgb_invert(mc)
        else:
            self.mass0 = self.zpars[2]
            self.StellarCal()
            lum = self.mc_to_lum_gb(mc, self.GB)
            for _ in range(max_iterations):
                delta_l = self.l_bgb() - lum
                if abs(delta_l / lum) <= tolerance:
                    break
                l_bgb_d = self.dl_bgb_dm()
                self.mass0 = self.mass0 - delta_l / l_bgb_d

    def _cheb_core_at_fraction(self, mass0, age_frac):
        """Core mass along an intermediate- or high-mass CHeB track."""
        return (1. - age_frac) * self.mc_bgb(mass0, stage='HeI') + age_frac * self.mc_bagb(mass0)

    def solve_initial_mass_CHeB(self, mc, age_frac):
        """Recover mass0 for a given He core and fraction of the CHeB lifetime."""
        # The BAGB and He ignition fits bound the solution. Check the lower
        # bound first because the He ignition inverse is undefined for small cores.
        m_min = max(self.zpars[2], self.mc_bagb_invert(mc))
        tol = tiny * max(1., mc)
        f_min = self._cheb_core_at_fraction(m_min, age_frac) - mc
        if f_min >= -tol:
            if f_min > tol:
                self.type = 3
            self.mass0 = m_min
            return

        # A GB merger placed at He ignition has age_frac == 0. The upper
        # endpoint is then the solution, even when its residual rounds to zero.
        m_max = self.mc_bgb_invert(mc, stage='HeI')
        if age_frac == 0.:
            self.mass0 = m_max
            return

        # The core mass increases monotonically with mass0 at fixed age fraction.
        for _ in range(100):
            mid = 0.5 * (m_min + m_max)
            residual = self._cheb_core_at_fraction(mid, age_frac) - mc
            if abs(residual) <= tol or m_max - m_min <= tiny * mid:
                break
            if residual < 0.:
                m_min = mid
            else:
                m_max = mid
        self.mass0 = mid

    # Solve for the initial mass from the helium-core mass at the BAGB.
    # 根据BAGB时的氦核质量, 求解初始质量
    def solve_initial_mass_EAGB(self, mc):
        m0 = self.mc_bagb_invert(mc)
        if m0 <= 0:
            # According to Hurley et al. 2000 equation (66), the minimum helium-core mass at the BAGB is 0.5114 Msun.
            # If the merged helium-core mass is smaller than this value, simply assume an initial mass of 1 Msun.
            # 根据eq.(66) of Hurley et al. 2000, BAGB时的最小氦核质量是0.5114M_sun,
            # 如果合并后的氦核质量比这个值还小, 简单假设初始质量为1 M_sun
            self.mass0 = 1.0
        else:
            self.mass0 = m0

    # Solve for the initial mass from the helium-core mass during the TPAGB.
    # 根据TPAGB时的He核质量, 求解初始质量
    def solve_initial_mass_TPAGB(self, mc):
        mc_du = 0.44 * _M_HE_CCSN + 0.448
        if mc > mc_du:
            mc_He = (mc + 0.35) / 0.773
        elif mc >= 0.8:
            mc_He = (mc - 0.448) / 0.44
        else:
            mc_He = mc

        m0 = self.mc_bagb_invert(mc_He)
        if m0 <= 0:
            # The core mass is too small to solve for directly; simply assume an initial mass of 1 Msun.
            # 核质量太小, 无法求解, 简单假设初始质量为1 M_sun
            self.mass0 = 1
        else:
            self.mass0 = m0

    def _mc_he_tms(self, mass):
        """CO core at the end of HeMS on a trial track, without changing the star."""
        lum = self._l_he_tms(mass, self.l_he_zams(mass))
        b, d, p, q, mc_break = self._he_shell_parameters(mass)
        if lum <= d * mc_break**p:
            return (lum / d)**(1 / p)
        return (lum / b)**(1 / q)

    def solve_initial_mass_HeGB(self, mc):
        """Place a merged helium giant at the HeMS endpoint with its given CO core."""
        if not np.isfinite(mc) or mc <= 0.:
            raise ValueError("A helium giant needs a finite positive CO core mass.")
        self._inherited_co_core = 0.
        lower, upper = 0., max(self.mass, mc)
        while self._mc_he_tms(upper) < mc:
            upper *= 2.
        for _ in range(64):
            mid = (lower + upper) / 2
            residual = self._mc_he_tms(mid) - mc
            if abs(residual) <= tiny * mc:
                break
            if residual < 0.:
                lower = mid
            else:
                upper = mid
        self.mass0 = mid

# ------------------------------------------------------------------------------------------------------------------
#                                        Some convenient utility functions.
# ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def white_dwarf_radius(mass):
        """Return the white-dwarf radius in R_sun for a mass in M_sun."""
        if mass <= chandrasekhar_mass:
            radius = max(1e6 / R_sun, 0.0115 * np.sqrt((chandrasekhar_mass / mass) ** (2 / 3) - (mass / chandrasekhar_mass) ** (2 / 3)))
        else:
            radius = 1e6 / R_sun
        radius = min(0.1, radius)
        if mass < 0.0005:
            radius = 0.09
        if mass < 0.000005:
            radius = 0.009
        return radius

    @staticmethod
    def draw_truncated_normal(mu, sigma, lower=0.0, upper=2000.0, max_iter=100):
        """Sample a finite interval, including a narrow range or a far-off mean."""
        if sigma < 0:
            raise ValueError("sigma must be non-negative.")
        if lower >= upper:
            raise ValueError("lower must be smaller than upper.")
        if sigma == 0:
            if lower <= mu < upper:
                return mu
            raise ValueError("mu must lie within [lower, upper) when sigma == 0.")

        for _ in range(max_iter):
            x = np.random.normal(mu, sigma)
            if lower <= x < upper:
                return x

        # A large CO core can put the mean kick far above 2000 km/s.
        # Switch proposals only after the usual draws fail, preserving the
        # random stream for successful tracks. Normalize at the in-range mode.
        mode = min(upper, max(lower, mu))
        for _ in range(max_iter):
            x = np.random.uniform(lower, upper)
            log_ratio = (mode - x) * (mode + x - 2. * mu) / (2. * sigma**2)
            if x < upper and np.random.random() < np.exp(log_ratio):
                return x
        raise RuntimeError(f"Truncated normal sampling failed for mu={mu}, sigma={sigma}, lower={lower}, upper={upper}")
     
