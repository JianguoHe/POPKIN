import numpy as np
from numba import float64, int64, types, from_dtype
from popkin.runtime.jit import conditional_jitclass, jit_enabled
from popkin.tracks import struct_dtype_binary, struct_dtype_single
from popkin.constants import day_per_year, sep_to_period, period_to_sep
from popkin.stars.single_star import SingleStar
from popkin.stars.mt_stability import stable_ms_transfer
from popkin.stars.sn_binary import post_supernova_orbit
from popkin.config import RunConfig
from popkin.stars._parameters import (
    initial_spin_scheme,
    ce_alpha, ce_allow_hg_survival, max_ns_mass,
    mass_transfer_eddington_factor, mass_accretion_model,
    wind_bhl_factor, wind_velocity_scale, wind_angular_momentum_efficiency,
    wd_nova_retention_fraction, wd_supercritical_accretion_model, max_wd_mass_stable_mt_to_ns_bh,
)


# Maximum change of 1 - e in one secular step, relative to its current value.
_ECCENTRICITY_STEP_FRACTION = 0.02
_EVENT_STEP_YR = 1.e-6
_TRANSFER_MASS_FRACTION = 0.005
_ENVELOPE_LOSS_FRACTION = 0.1
_HG_TRANSFER_FRACTION = 0.005
_ENVELOPE_SEED_MASS = 0.001
_HE_WD_IA_MASS = 0.7
_CO_WD_HE_GAIN = 0.15

# Hurley et al. (2002), Table 2. One symmetric lookup for all systems.
_MERGER_TYPE = np.array([
    [1, 1, 2, 3, 4, 5, 6, 4, 6, 6, 3, 6, 6],
    [1, 1, 2, 3, 4, 5, 6, 4, 6, 6, 3, 6, 6],
    [2, 2, 3, 3, 4, 4, 5, 4, 4, 4, 3, 5, 5],
    [3, 3, 3, 3, 4, 4, 5, 4, 4, 4, 3, 5, 5],
    [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4],
    [5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4],
    [6, 6, 5, 5, 4, 4, 6, 4, 6, 6, 5, 6, 6],
    [4, 4, 4, 4, 4, 4, 4, 7, 8, 9, 7, 9, 9],
    [6, 6, 4, 4, 4, 4, 6, 8, 8, 9, 7, 9, 9],
    [6, 6, 4, 4, 4, 4, 6, 9, 9, 9, 7, 9, 9],
    [3, 3, 3, 3, 4, 4, 5, 7, 7, 7, 15, 9, 9],
    [6, 6, 5, 5, 4, 4, 6, 9, 9, 9, 9, 11, 12],
    [6, 6, 5, 5, 4, 4, 6, 9, 9, 9, 9, 12, 12],
], dtype=np.int64)

# Turning points of the normalized Sciarini torque for x = spin / omega > 1.
# With u = 1/(2x-2), the derivative vanishes at |1-u|/(1+u) = 49^(-3/5).
_TIDE_ROOT_RATIO = 49. ** (-3. / 5.)
_TIDE_MIN_X = 1. + 0.5 * (1. - _TIDE_ROOT_RATIO) / (1. + _TIDE_ROOT_RATIO)
_TIDE_MAX_X = 1. + 0.5 * (1. + _TIDE_ROOT_RATIO) / (1. - _TIDE_ROOT_RATIO)

# Return the single-star class type (or class object) based on jitclass usage.
def get_star_instance_type():
    if jit_enabled:
        return SingleStar.class_type.instance_type
    else:
        return SingleStar


# Binary star class
spec = [
    ('star1', get_star_instance_type()),
    ('star2', get_star_instance_type()),
    ('totalmass', float64),                  # total mass of binary
    ('Z', float64),                          # initial metallicity
    ('ecc', float64),                        # eccentricity
    ('sep', float64),                        # orbital semimajor axis [unit: R_sun] (either sep or period can be provided)
    ('period', float64),                     # orbital period [unit: yr] (when provided as input, unit is day)
    ('omega', float64),                      # orbital angular frequency [unit: 1/yr]
    ('jorb', float64),                       # orbital angular momentum [unit: M_sun R_sun^2 / yr]
    ('dt', float64),                         # evolution timestep
    ('q1', float64),                         # mass ratio: m1/m2
    ('q2', float64),                         # mass ratio: m2/m1
    ('jdot', float64),                       # total rate of change of orbital angular momentum [unit: M_sun R_sun^2 / yr^2]
    ('jdot_wind', float64),                  # rate of change of orbital angular momentum due to stellar wind [unit: M_sun R_sun^2 / yr^2]
    ('jdot_tide', float64),                  # rate of change of orbital angular momentum due to tides [unit: M_sun R_sun^2 / yr^2]
    ('jdot_mt', float64),                    # rate of change of orbital angular momentum due to non-conservative mass transfer [unit: M_sun R_sun^2 / yr^2]
    ('jdot_gr', float64),                    # rate of change of orbital angular momentum due to gravitational-wave radiation [unit: M_sun R_sun^2 / yr^2]
    ('edot', float64),                       # rate of change of orbital eccentricity
    ('edot_wind', float64),                  # rate of change of orbital eccentricity due to stellar wind
    ('edot_gr', float64),                    # rate of change of orbital eccentricity due to gravitational-wave radiation
    ('edot_tide', float64),                  # rate of change of orbital eccentricity due to tides
    ('event', types.string),                 # event that occurs during the evolution of the star, including CE, RLOF begin, RLOF end, merge, disrupt, or None
    ('state', types.string),                 # current state ['detached', 'semidetached', 'contact', 'disrupted']
    ('time', float64),                       # evolutionary time [unit: yr]
    ('_clock_residual', float64),            # unresolved time during compact inspiral [yr]
    ('step', int64),                         # current iteration number
    ('max_evolution_time_myr', float64),
    ('max_evolution_steps', int64),
    ('data', from_dtype(struct_dtype_binary)[:]),  # Array for storing properties at each timestep
    ('v_offset', float64[:]),                # barycenter velocity offset due to SN
    ('v1_offset', float64[:]),               # velocity offset of star 1 after system disruption
    ('v2_offset', float64[:]),               # velocity offset of star 2 after system disruption
    ('index', int64),                        # binary index, used as random seed
]


@conditional_jitclass(spec)
class BinaryStar:
    """Evolve two stars with a shared clock in years and separation in solar radii.

    Period input and saved periods use days. Internally period is in years.
    The Eggleton radii R_rl refer to the semi-major axis. Transfer and first
    contact use the smaller Roche lobes at periastron.
    """
    def __init__(self, star1, star2, ecc=0, sep=0, period=0, index=0,
                 max_evolution_time_myr=RunConfig.max_evolution_time,
                 max_evolution_steps=RunConfig.max_evolution_steps):
        if not np.isfinite(max_evolution_time_myr) or max_evolution_time_myr <= 0:
            raise ValueError('max_evolution_time_myr must be finite and positive')
        if max_evolution_steps < 1:
            raise ValueError('max_evolution_steps must be positive')
        if not 0. <= ecc < 1.:
            raise ValueError('A bound binary requires 0 <= ecc < 1')
        if star1.mass <= 0. or star2.mass <= 0.:
            raise ValueError('A bound binary requires two positive stellar masses')
        self.star1 = star1
        self.star2 = star2
        self.max_evolution_time_myr = max_evolution_time_myr
        self.max_evolution_steps = max_evolution_steps
        # Both components share the binary's limits, including after disruption.
        for star in (self.star1, self.star2):
            star.max_evolution_time_myr = max_evolution_time_myr
            star.max_evolution_steps = max_evolution_steps
            if len(star.data) < max_evolution_steps:
                star.data = np.zeros(max_evolution_steps, dtype=struct_dtype_single)
            elif len(star.data) > max_evolution_steps:
                star.data = star.data[:max_evolution_steps]
        self.totalmass = star1.mass + star2.mass
        self.Z = star1.Z
        self.ecc = ecc
        self._set_orbital_parameter(sep, period)
        self.omega = 2 * np.pi / self.period
        self.jorb = self._set_jorb()
        self.dt = 0.
        self.jdot = 0.
        self.jdot_wind = 0.
        self.jdot_tide = 0.
        self.jdot_mt = 0.
        self.jdot_gr = 0.
        self.edot = 0.
        self.edot_wind = 0.
        self.edot_tide = 0.
        self.edot_gr = 0.
        self.event = 'None'
        self.state = 'detached'
        self.cal_radius_rochelobe()
        self.time = 0.
        self._clock_residual = 0.
        self.step = 0
        self.data = np.zeros(max_evolution_steps, dtype=struct_dtype_binary)
        self.v_offset = np.full(3, np.nan)
        self.v1_offset = np.full(3, np.nan)
        self.v2_offset = np.full(3, np.nan)
        self.index = index
        self._set_spin()
        np.random.seed(index)               # set random seed

    # ------------------------------------------------------------------------------------------------------------------
    #                                             Evolve the binary system.
    # ------------------------------------------------------------------------------------------------------------------
    def evolve(self):
        end_time = self.max_evolution_time_myr * 1e6  # yr
        while self.step < self.max_evolution_steps:
            if self.state == 'disrupted':
                if self.evolve_disrupted_system():
                    break
                continue

            # Stellar evolution supplies the new masses and any natal kicks.
            self.star1.update()
            self.star2.update()
            if self.state == 'semidetached' and self.step > 0:
                self._check_helium_ignition()

            self.update()
            if self.state == 'disrupted':
                continue
            if self.star1.event != 'None' or self.star2.event != 'None':
                if self.state == 'semidetached':
                    self.state = 'detached'
                    self.event = 'RLOF end'
                self._save_bound_event()
                continue

            self.reset()
            self.star1.magnetic_braking()
            self.star2.magnetic_braking()
            self.stellar_wind()
            self.GW_radiation()

            # Only interactions and final rows can be saved before a trial
            # step is known. Detached steps evaluate tides in the limiter.
            if (self.time >= end_time or self._periastron_filling(self.star1) >= 1.
                    or self._periastron_filling(self.star2) >= 1.):
                self.tide_effect()
                self.refresh()
                self.check_overfill()

            # A merger or an explosion during CE can already have saved
            # the disrupted state. Do not process a second explosion here.
            if self.state == 'disrupted':
                continue
            if self.star1.event in ('Ia', 'PISN') or self.star2.event in ('Ia', 'PISN'):
                self.process_massless_SN()
                continue
            if self.event == 'CE':
                self.event = 'None'
                self._save_bound_event()
                continue

            self.star1.timestep()
            self.star2.timestep()
            self._propose_binary_step()
            if self.time >= end_time:
                self.finish()
                break
            self.limit_timestep()
            self._limit_orbital_change()
            self.save()
            self.update_time()
            self.update_step()

    def _save_bound_event(self):
        """Move past a surviving CE or SN without carrying its impulses forward."""
        self.save()
        self.reset()
        self.update_time(use_min_timestep=True)
        self.update_step()

    # ------------------------------------------------------------------------------------------------------------------
    #                                        Update evolution time and stellar ages.
    #                                                  更新演化时间和恒星年龄
    # ------------------------------------------------------------------------------------------------------------------
    def _propose_binary_step(self):
        """Combine stellar steps with contact prediction and transfer limits."""
        stellar_step = min(self.star1.dt, self.star2.dt)
        if self.state == 'semidetached':
            if self.step == 0 or self.data[self.step - 1]['state'] != b'semidetached':
                self.event = 'RLOF begin'
                # A post-SN step may already be at the clock resolution.
                self.dt = max(_EVENT_STEP_YR, self.dt * 0.001) if self.dt > 0. else 1.
            else:
                self.dt *= 2.
            self.dt = min(self.dt, stellar_step)
            self.dt = self._transfer_step(self.star1, self.dt)
            self.dt = self._transfer_step(self.star2, self.dt)
            self._limit_transfer_events()
            return

        self.dt = stellar_step
        if self.step == 0:
            return
        previous = self.data[self.step - 1]
        if previous['state'] == b'semidetached':
            self.event = 'RLOF end'
            return
        elapsed = self.time - previous['time'] * 1.e6
        if previous['state'] == b'detached' and elapsed > 0.:
            # Saved filling factors refer to the semi-major axis. Convert
            # the previous row with its own eccentricity before extrapolating.
            scale = 1. - previous['ecc']
            self._limit_contact(self._periastron_filling(self.star1), previous['R1_div_RL1'] / scale, elapsed)
            self._limit_contact(self._periastron_filling(self.star2), previous['R2_div_RL2'] / scale, elapsed)

    @staticmethod
    def _transfer_step(star, dt):
        """Bound the net change of either component, including the first step."""
        rate = abs(star.mdot_mt + star.mdot_wind)
        if rate * dt > _TRANSFER_MASS_FRACTION * star.mass:
            return _TRANSFER_MASS_FRACTION * star.mass / rate
        return dt

    def _limit_transfer_events(self):
        """Resolve stripping, Eddington-limited WD transfer and impending explosions."""
        donor, accretor = (self.star1, self.star2) if self.star1.mdot_mt < 0. else (self.star2, self.star1)
        gw_fraction = 0.002
        if donor.mdot_mt < 0.:
            loss = -(donor.mdot_mt + donor.mdot_wind)
            if loss > 0. and donor.type in (2, 3, 4, 5, 6, 8, 9):
                envelope = max(0., donor.mass - donor.M_core)
                self.dt = min(self.dt, max(0.1, _ENVELOPE_LOSS_FRACTION * envelope / loss))
                if donor.type == 2:
                    self._limit_hg_stripping(donor, loss)
            if 10 <= donor.type <= 12 and 10 <= accretor.type <= 12:
                # Resolve the change from Eddington-limited to half retention.
                if accretor.mdot_mt < -0.5 * donor.mdot_mt:
                    self.dt = min(self.dt, 0.25 * _TRANSFER_MASS_FRACTION * donor.mass / -donor.mdot_mt)
                    gw_fraction *= 0.25
            # The ordinary WD thresholds, including wind accretion, are
            # already applied by SingleStar.limit_mass_radius_change().
            if 7 <= donor.type <= 10 and accretor.type in (10, 11) and accretor.mdot_mt > 0.:
                rate = accretor.mdot_mt + accretor.mdot_wind
                threshold = self._helium_ignition_mass(accretor)
                if rate > 0. and accretor.mass < threshold:
                    self.dt = min(self.dt, (threshold - accretor.mass) / rate)
        if self.jdot_gr < 0.:
            self.dt = min(self.dt, gw_fraction * self.jorb / -self.jdot_gr)

    def _limit_hg_stripping(self, donor, loss):
        """Land on the last HG track that can contain the existing core."""
        if donor.mass0 != donor.mass or donor.mass <= donor.zpars[2]:
            return
        self.dt = min(self.dt, _HG_TRANSFER_FRACTION * (donor.tscls[1] - donor.t_ms) * 1.e6)
        trial = donor.mass - loss * self.dt
        # The inverse is monotone within each intermediate/high-mass branch.
        # Do not extrapolate it through a change of branch or the He flash.
        massive = donor.mass > donor.zpars[3]
        if trial <= donor.zpars[2] or (trial > donor.zpars[3]) != massive:
            return
        stage = 'HeI' if massive else 'bgb'
        if donor.mc_bgb(trial, stage) < donor.M_core < donor.GB[9]:
            boundary = donor.mc_bgb_invert(donor.M_core, stage)
            gap = donor.mass - boundary
            # Stay on the accepted side of the inverse despite roundoff.
            if gap > 1.e-10 * donor.mass:
                self.dt = min(self.dt, (gap - 1.e-12 * donor.mass) / loss)

    def _limit_orbital_change(self):
        """Limit the exchange after capping each tidal torque at synchronization."""
        # J can stay nearly constant while tides change e rapidly. The
        # factor 1-e sets the periastron distance at fixed semi-major axis.
        self.tide_effect(adjustment=True)
        self.refresh()
        max_delta_e = _ECCENTRICITY_STEP_FRACTION * (1. - self.ecc)
        if abs(self.edot) * self.dt > max_delta_e:
            self.dt = max_delta_e / abs(self.edot)
            self.tide_effect(adjustment=True)
            self.refresh()
        if self.state == 'semidetached':
            # During transfer, limit net loss to 2% in addition to the GW cap.
            while -self.jdot * self.dt > 0.02 * self.jorb:
                self.dt *= 0.5
                self.tide_effect(adjustment=True)
                self.refresh()
        else:
            # A raw synchronization torque can vastly exceed the transferable
            # spin. Recalculate it whenever the orbital limit shortens the step.
            limit = 0.002 * self.jorb
            if abs(self.jdot) * self.dt > limit:
                self.dt = limit / abs(self.jdot)
                self.tide_effect(adjustment=True)
                self.refresh()
                while abs(self.jdot) * self.dt > limit * (1. + 1.e-12):
                    self.dt *= 0.5
                    self.tide_effect(adjustment=True)
                    self.refresh()

    def _limit_contact(self, ratio, previous_ratio, elapsed):
        """Extrapolate R_mt / R_L to unity using the last detached step in years."""
        if 0.9 < ratio < 1. and ratio > previous_ratio:
            time_to_contact = (1. - ratio) * elapsed / (ratio - previous_ratio)
            self.dt = min(self.dt, max(_EVENT_STEP_YR, time_to_contact))

    def limit_timestep(self):
        """Cap the next step at the next integer Gyr or the end of the track."""
        boundary = min(self.max_evolution_time_myr * 1e6, ((self.time // 1e9) + 1) * 1e9)
        self.dt = max(0., min(self.dt, boundary - self.time))
        return boundary

    def advance_clock(self, boundary):
        if self.dt == boundary - self.time:
            self.time = boundary  # Keep exact boundary timestamps after conversion to Myr.
            self._clock_residual = 0.
        elif self.dt > 0.:
            # The final GW-driven steps may be shorter than one ulp of the
            # system age. Accumulate their residual without enlarging the
            # physical dt used for the orbit or the individual stellar ages.
            increment = self.dt + self._clock_residual
            new_time = self.time + increment
            if self._clock_residual != 0. or new_time == self.time:
                self._clock_residual = increment - (new_time - self.time)
            self.time = new_time
        else:
            raise ValueError('A binary timestep must be positive before the endpoint')
        self.star1.time = self.star2.time = self.time

    def update_time(self, use_min_timestep=False):
        # Use the minimum timestep after special events such as CE, merger, collision, or disruption.
        # 对于特殊事件(CE/merge/collision/disrupt)后的演化设置最小步长
        if use_min_timestep:
            # Advance just enough to clear transient event flags. A 1 yr jump can
            # skip most or all of the inspiral of a newly formed compact binary.
            self.dt = _EVENT_STEP_YR

        boundary = self.limit_timestep()
        self.star1.dt = self.star2.dt = self.dt
        self.advance_clock(boundary)
        if self.star1.type != 15:
            self.star1.age += self.dt / 1.e6
        if self.star2.type != 15:
            self.star2.age += self.dt / 1.e6

    # ------------------------------------------------------------------------------------------------------------------
    #                                            Update the iteration counter.
    #                                                      更新迭代次数
    # ------------------------------------------------------------------------------------------------------------------
    def update_step(self):
        self.step = self.step + 1
        self.star1.step = self.step
        self.star2.step = self.step

    # ------------------------------------------------------------------------------------------------------------------
    #                                                 Finish the evolution.
    # ------------------------------------------------------------------------------------------------------------------
    def _endpoint_saved(self):
        """An instantaneous event may have recorded the final state already."""
        return self.step > 0 and self.data[self.step - 1]['time'] >= self.max_evolution_time_myr * 1.e6 / 1.e6

    def finish(self):
        if self._endpoint_saved():
            end_step = self.step
        else:
            self.save()
            end_step = self.step + 1

        self.data = self.data[:end_step]
        self.star1.data = self.star1.data[:end_step]
        self.star2.data = self.star2.data[:end_step]

    # ------------------------------------------------------------------------------------------------------------------
    #                                             Save the current properties.
    #                                                    保存当前属性
    # ------------------------------------------------------------------------------------------------------------------
    def save(self):
        if self.step >= len(self.data):
            raise RuntimeError('max_evolution_steps reached while recording a binary event')
        self.star1.save()
        self.star2.save()
        row = self.data[self.step]
        row['time'] = self.time / 1e6
        row['ecc'] = self.ecc
        row['period'] = self.period * day_per_year
        row['sep'] = self.sep
        row['type1'] = self.star1.type
        row['type2'] = self.star2.type
        row['m1'] = self.star1.mass
        row['m2'] = self.star2.mass
        row['mc1'] = self.star1.M_core
        row['mc2'] = self.star2.M_core
        row['R1_div_RL1'] = self.star1.R_mt / self.star1.R_rl if self.state != 'disrupted' else -1
        row['R2_div_RL2'] = self.star2.R_mt / self.star2.R_rl if self.state != 'disrupted' else -1
        row['event'] = self.event_map()
        row['state'] = self.state_map()
        row['jorb'] = self.jorb
        row['jdot'] = self.jdot
        row['jdot_wind'] = self.jdot_wind
        row['jdot_tide'] = self.jdot_tide
        row['jdot_mt'] = self.jdot_mt
        row['jdot_gr'] = self.jdot_gr
        row['edot'] = self.edot
        row['edot_wind'] = self.edot_wind
        row['edot_tide'] = self.edot_tide
        row['edot_gr'] = self.edot_gr
        row['v_offset_x'] = self.v_offset[0]
        row['v_offset_y'] = self.v_offset[1]
        row['v_offset_z'] = self.v_offset[2]
        row['v1_offset_x'] = self.v1_offset[0]
        row['v1_offset_y'] = self.v1_offset[1]
        row['v1_offset_z'] = self.v1_offset[2]
        row['v2_offset_x'] = self.v2_offset[0]
        row['v2_offset_y'] = self.v2_offset[1]
        row['v2_offset_z'] = self.v2_offset[2]

    # ------------------------------------------------------------------------------------------------------------------
    #                                        Update the current orbital parameters.
    #                                                   更新当前轨道参数
    # ------------------------------------------------------------------------------------------------------------------
    def update(self):
        """Finish the secular step before applying any instantaneous explosion."""
        self.refresh()
        self.jorb += self.jdot * self.dt
        self.ecc += self.edot * self.dt
        self.ecc = 0. if self.ecc < 1.e-10 else self.ecc
        if not (0. < self.jorb < np.inf and 0. <= self.ecc < 1.):
            raise ValueError('Invalid angular momentum or eccentricity for a bound orbit')

        self.totalmass = self.star1.mass + self.star2.mass
        if self.star1.event != 'None' or self.star2.event != 'None':
            # The stellar updates already installed the remnants. Recover
            # the orbit at the instant *before* ejection with the old masses
            # and the angular momentum and eccentricity just advanced.
            self.sep = self._separation_from_j(self._pre_sn_mass(self.star1), self._pre_sn_mass(self.star2))
            self.check_SN()
            return

        self.sep = self._separation_from_j(self.star1.mass, self.star2.mass)
        self._refresh_orbit()

    def _separation_from_j(self, m1, m2):
        return (m1 + m2) * self.jorb ** 2 / (
            (m1 * m2 * 2 * np.pi) ** 2 * period_to_sep ** 3 * (1 - self.ecc ** 2))

    def _refresh_orbit(self):
        """Use the current masses and semi-major axis to refresh the bound orbit."""
        self.period = sep_to_period * (self.sep ** 3 / self.totalmass) ** 0.5
        self.omega = 2 * np.pi / self.period
        self.cal_radius_rochelobe()

    # ------------------------------------------------------------------------------------------------------------------
    #                        Handle the orbital and stellar properties after binary disruption.
    #                                                 双星瓦解后的参数处理
    # ------------------------------------------------------------------------------------------------------------------
    def process_disrupted_system(self):
        self.state = 'disrupted'
        self.ecc = -1
        self.period = self.omega = 0.
        self.sep = 0
        self.jorb = 0
        self.star1.R_rl = -1
        self.star2.R_rl = -1
        self.save()
        self.reset()
        self.state = 'disrupted'  # 由于reset会重置状态, 这里需要二次更新
        self.update_time(use_min_timestep=True)
        self.update_step()

    # ------------------------------------------------------------------------------------------------------------------
    #                                   Handle complete disruption by Ia or PISN
    # ------------------------------------------------------------------------------------------------------------------
    def process_massless_SN(self):
        """An Ia during RLOF can also occur after the secular orbit was updated."""
        self.check_SN()

    # ------------------------------------------------------------------------------------------------------------------
    #                          Continue the evolution after the binary orbit has been disrupted.
    #                                                  双星轨道瓦解后续演化
    # ------------------------------------------------------------------------------------------------------------------
    def evolve_disrupted_system(self):
        """Prepare independent components on the shared clock. Return True at the endpoint."""
        end = self.max_evolution_time_myr * 1.e6
        # A disruption exactly at the endpoint has already recorded its
        # impulses. Otherwise finish the last pending stellar step too.
        if self.time >= end and self._endpoint_saved():
            self.finish()
            return True

        self.dt = end - self.time
        for star in (self.star1, self.star2):
            if star.type != 15:
                star.evolve(loop=False)
                self.dt = min(self.dt, star.dt)
        self.totalmass = self.star1.mass + self.star2.mass
        self.v1_offset[:] = self.star1.v_kick
        self.v2_offset[:] = self.star2.v_kick
        if self.time >= end:
            self.finish()
            return True

        self.save()
        # Keep the rates for the next stellar update, clear one-off impulses.
        self.star1.event = self.star2.event = 'None'
        self.star1.v_kick.fill(np.nan)
        self.star2.v_kick.fill(np.nan)
        self.update_time()
        self.update_step()
        return False

    # ------------------------------------------------------------------------------------------------------------------
    #                                           Refresh the derivative terms.
    #                                                       刷新变量
    # ------------------------------------------------------------------------------------------------------------------
    def refresh(self):
        self.star1.refresh()
        self.star2.refresh()
        self.jdot = self.jdot_wind + self.jdot_tide + self.jdot_mt + self.jdot_gr
        self.edot = self.edot_wind + self.edot_tide + self.edot_gr

    # ------------------------------------------------------------------------------------------------------------------
    #                                   Reset the derivative terms and transient flags.
    #                                                       重置变量
    # ------------------------------------------------------------------------------------------------------------------
    def _clear_orbital_rates(self):
        self.jdot = self.jdot_wind = self.jdot_tide = self.jdot_mt = self.jdot_gr = 0.
        self.edot = self.edot_wind = self.edot_tide = self.edot_gr = 0.

    def reset(self):
        self.star1.reset()
        self.star2.reset()
        self._clear_orbital_rates()
        # Initialize the current binary state and event flag.
        # 初始化当前状态和事件
        self.state = 'detached'
        self.event = 'None'
        self.v_offset.fill(np.nan)
        self.v1_offset.fill(np.nan)
        self.v2_offset.fill(np.nan)

    # ------------------------------------------------------------------------------------------------------------------
    #                               Check whether either component overfills its Roche lobe.
    #                                                    检查充满洛希瓣情况
    # ------------------------------------------------------------------------------------------------------------------
    def _periastron_filling(self, star):
        """Fitted radius divided by the Eggleton radius at closest approach."""
        return star.R_mt / (star.R_rl * (1. - self.ecc))

    def check_overfill(self):
        """Choose the deeper donor, record its first episode and route the interaction."""
        fill1 = self._periastron_filling(self.star1)
        fill2 = self._periastron_filling(self.star2)
        if fill1 < 1. and fill2 < 1.:
            return

        i = 1 if fill2 > fill1 else 0
        donor, companion = (self.star2, self.star1) if i else (self.star1, self.star2)
        if donor.first_mt_case == 0:
            if donor.type <= 1:
                donor.first_mt_case = 1
            elif donor.type <= 4:
                donor.first_mt_case = 2
            elif donor.type <= 6:
                donor.first_mt_case = 3

        contact = fill1 >= 1. and fill2 >= 1.
        if not contact and self._stable_transfer(i, donor, companion, max(fill1, fill2)):
            self.RLOF(i)
            return

        # Stars without extended cores collide directly. Otherwise use CE.
        if not self._has_giant_envelope(donor) and not self._has_giant_envelope(companion):
            self.collision(i)
        else:
            self.CE_evolution(i)

    def _stable_transfer(self, i, donor, accretor, filling):
        """POPKIN stability criteria for a single overflowing component."""
        # Preserve the existing high-eccentricity and deep-overflow exclusions.
        if self.ecc > 0.5 or (filling > 7. and self.period <= 2.7e-4 and accretor.type >= 10):
            return False

        q = self.q2 if i else self.q1
        if accretor.type in (13, 14):
            if donor.type >= 13:
                return False
            if donor.type >= 10:
                return donor.mass <= max_wd_mass_stable_mt_to_ns_bh
            if donor.type >= 7:
                # Tauris (2015), period in years, approximately 0.06 d.
                short = donor.mass > 2.7 and self.period <= 1.644e-4
                return q <= (0.01 if short else 10.)
            # Shao & Li (2021), hydrogen-rich donors with NS/BH accretors.
            if q < 2.:
                return True
            if q > 2.1 + 0.8 * accretor.mass:
                return False
            log_mass = np.log10(donor.mass)
            r_max = 10 ** (-0.5583 * log_mass ** 2 + 2.6937 * log_mass + 0.2573)
            r_min = 6.6 - 26.1 * q + 11.4 * q ** 2
            return r_min <= donor.R <= r_max

        if 10 <= donor.type <= 12 and 10 <= accretor.type <= 12:
            return q <= 0.628
        if (donor.type <= 2 or (donor.type == 4 and donor.mass0 >= 12.)) and accretor.type <= 2:
            # The fitted threshold uses initial masses in donor order and
            # the initial period in days, even if the donor has changed.
            if self.step == 0:
                md, ma, period = donor.mass, accretor.mass, self.period * day_per_year
            else:
                initial = self.data[0]
                md = initial['m2'] if i else initial['m1']
                ma = initial['m1'] if i else initial['m2']
                period = initial['period']
            return stable_ms_transfer(donor.type, md, ma, period, q, mass_accretion_model)
        if donor.type == 2:
            return q <= 4.
        if donor.type in (3, 5, 6):
            # Hjellming & Webbink (1987). The critical ratio diverges as
            # the remaining envelope vanishes.
            envelope_fraction = 1. - donor.M_core / donor.mass
            return envelope_fraction <= 0. or q <= 0.362 + 1. / (3. * envelope_fraction)
        return q <= 3.

    # ------------------------------------------------------------------------------------------------------------------
    #                                      Dynamically stable Roche-lobe overflow
    #                                                  动力学稳定物质转移
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _donor_transfer_rate(donor, filling):
        """Positive transfer rate in M_sun/yr, zero without overfill.

        Hurley et al. (2002), eqs. 58–62, with POPKIN's HG and degenerate
        donor factors. For eccentric orbits the periastron rate is a proxy
        for the secular rate, without instantaneous circularization.
        """
        if filling <= 1.:
            return 0.
        rate = 3.e-6 * np.log(filling) ** 3 * min(donor.mass, 5.) ** 2
        if donor.type == 2:
            rate *= max(1. - donor.M_core / donor.mass, 0.01)
        elif donor.type >= 10:
            rate = rate * 1.e3 * donor.mass / max(donor.R, 1.e-4)

        giant = 2 <= donor.type <= 9 and donor.type != 7
        timescale = donor.tau_kh if giant else donor.tau_dyn
        return min(rate, donor.mass / timescale) if timescale > 0. else rate

    @staticmethod
    def _helium_ignition_mass(wd):
        """Total mass at helium ignition for a He or CO WD (Hurley et al. 2002)."""
        return _HE_WD_IA_MASS if wd.type == 10 else wd.mass0 + _CO_WD_HE_GAIN

    def _check_helium_ignition(self):
        """Use the completed step even when the donor has changed type or detached."""
        donor, wd = (self.star1, self.star2) if self.star2.mdot_mt > 0. else (self.star2, self.star1)
        if wd.type not in (10, 11) or wd.mdot_mt <= 0.:
            return
        previous = self.step - 1
        if (wd.data[previous]['type'] == wd.type and 7 <= donor.data[previous]['type'] <= 10
                and wd.mass >= self._helium_ignition_mass(wd)):
            wd._type_ia()

    @staticmethod
    def _thermal_retention(donor, accretor, supply):
        """Thermal-timescale retention fraction, bounded above by unity."""
        if accretor.tau_kh <= 0. or supply <= 0.:
            return 0.
        return min(1., 10. * (donor.mass / supply) / accretor.tau_kh)

    def _stellar_accretion_rate(self, donor, accretor, supply):
        """Retention before the Eddington cap for a non-degenerate accretor."""
        if accretor.type in (0, 1, 2, 4):
            if mass_accretion_model == 'rotation dependent':
                return (1. - accretor.spin_ratio()) * supply
            if mass_accretion_model == 'half accretion':
                return 0.5 * supply
            if mass_accretion_model == 'thermal equilibrium':
                return self._thermal_retention(donor, accretor, supply) * supply
            raise ValueError('Unsupported mass_accretion_model')
        if accretor.type >= 7 and donor.type >= 7:
            return self._thermal_retention(donor, accretor, supply) * supply
        return supply

    @staticmethod
    def _wd_burning_limits(mass):
        """Stable and critical H-burning rates in M_sun/yr (Wang 2018, eqs. 1–2)."""
        stable = 2.93e-7 * (-mass ** 3 + 4.41 * mass ** 2 - 3.38 * mass + 0.84)
        critical = 0.27e-7 * (mass ** 2 + 25.52 * mass - 9.02)
        return stable, critical

    def _wd_hydrogen_accretion(self, wd, supply):
        """Return retained rate, enhanced wind flag and envelope formation flag."""
        stable, critical = self._wd_burning_limits(wd.mass)
        if supply < stable:
            return wd_nova_retention_fraction * supply, False, False
        if supply <= critical:
            return supply, False, False
        if wd_supercritical_accretion_model == 'CE':
            return supply, False, True
        # At low masses the extrapolated upper limit can be negative or
        # below the lower one. Neither wind model has a valid cap here.
        if critical <= stable:
            return wd_nova_retention_fraction * supply, False, False
        if wd_supercritical_accretion_model == 'CE-wind':
            return critical, True, False
        if wd_supercritical_accretion_model == 'OTW':
            return critical, False, False
        raise ValueError('Unsupported wd_supercritical_accretion_model')

    def _form_accretor_envelope(self, i):
        """Transfer one common mass increment before entering the CE solver."""
        donor, accretor = (self.star1, self.star2) if i == 0 else (self.star2, self.star1)
        # During this short, conservative substep only the stream is active.
        # Give the envelope seed time to accumulate at the supplied rate.
        rate = accretor.mdot_mt
        available = max(0., donor.mass - donor.M_core)
        if rate <= 0. or available <= 0.:
            return False
        target = max(_ENVELOPE_SEED_MASS, 2. * self.dt * rate)
        gain = min(available, _TRANSFER_MASS_FRACTION * min(donor.mass, accretor.mass), target)
        # Keep the ordinary stream if a clock boundary intervenes.
        previous_dt = self.dt
        self.dt = gain / rate
        self.limit_timestep()
        if self.dt < gain / rate:
            self.dt = previous_dt
            return False
        self.reset()
        self.state = 'semidetached'
        donor.mdot_mt, accretor.mdot_mt = -rate, rate
        self.refresh()
        self.save()
        self.update_time()
        self.update_step()
        donor.mass -= gain
        accretor.mass += gain
        self.reset()
        self.state = 'semidetached'
        self.update()

        fraction = 0.
        if accretor.type == 7:
            fraction = min(1., accretor.age / accretor.t_ms)
            accretor.type = 4
            accretor.M_core = accretor.mass - gain
        elif accretor.type == 10:
            accretor.type = 3
        else:
            accretor.type = 6
        self.set_new_star(1 - i, fraction)
        accretor.StellarProp()
        if accretor.type == 15:
            return True
        accretor._refresh_surface()
        self.CE_evolution(i)
        return True

    def _transfer_angular_momentum(self, donor, accretor, enhanced_wind):
        """Subtract the escaped angular momentum and the two stellar spin torques."""
        if enhanced_wind:
            # Cui et al. (2022), eq. 11, for the common-envelope wind.
            specific_j = self.omega * (self.sep + 0.1 * self.sep) ** 2
        else:
            specific_j = (self.omega * self.sep ** 2 * np.sqrt(1. - self.ecc ** 2)
                          * donor.mass ** 2 / self.totalmass ** 2)
        donor.jdot_mt = donor.mdot_mt * donor.spin * donor.R ** 2
        q = accretor.mass / donor.mass
        r_min = 0.0425 * self.sep * (q * (1. + q)) ** 0.25
        # Disk accretion uses the surface. Direct impact uses the radius
        # of the disk that would have formed (Ulrich & Burger).
        radius = accretor.R if r_min > accretor.R else 1.7 * r_min
        accretor.jdot_mt = accretor.mdot_mt * (2 * np.pi * np.sqrt(accretor.mass * radius * period_to_sep ** 3))
        self.jdot_mt = ((donor.mdot_mt + accretor.mdot_mt) * specific_j
                        - donor.jdot_mt - accretor.jdot_mt)

    def RLOF(self, i):
        """Resolve stable transfer and its spin and orbital torques for donor i."""
        donor, accretor = (self.star1, self.star2) if i == 0 else (self.star2, self.star1)
        filling = self._periastron_filling(donor)
        if filling < 1.:
            return
        self.state = 'semidetached'
        supply = self._donor_transfer_rate(donor, filling)
        donor.mdot_mt = -supply
        if supply == 0.:
            return

        enhanced_wind = False
        envelope = False
        if accretor.type <= 9:
            rate = self._stellar_accretion_rate(donor, accretor, supply)
            if accretor.type >= 7 and donor.type <= 6:
                envelope = (rate + accretor.mdot_wind > 0. and rate * self.period > 1.e-4 * accretor.mass)
        elif accretor.type <= 12 and donor.type <= 6:
            rate, enhanced_wind, envelope = self._wd_hydrogen_accretion(accretor, supply)
        else:
            # Degenerate transfer, helium-rich transfer or an NS/BH accretor.
            rate = 0.5 * supply

        if envelope:
            accretor.mdot_mt = rate
            if self._form_accretor_envelope(i):
                return

        # Preserve the existing POPKIN Eddington normalization and composition.
        edd_limit = 2.08e-3 * mass_transfer_eddington_factor * (1 / (1 + accretor.zpars[11])) * accretor.R
        accretor.mdot_mt = max(0., min(supply, rate, edd_limit))
        if (accretor.type in (10, 11) and 7 <= donor.type <= 10 and accretor.mdot_mt > 0.
                and accretor.mass >= self._helium_ignition_mass(accretor)):
            accretor._type_ia()
            return
        self._transfer_angular_momentum(donor, accretor, enhanced_wind)

    # ------------------------------------------------------------------------------------------------------------------
    #                                      Direct collisions and common envelopes
    # ------------------------------------------------------------------------------------------------------------------
    def _begin_interaction(self, event):
        """Save the two progenitors. Their secular rates end at contact."""
        self.event = event
        self.save()
        self.update_step()
        self.update_time(use_min_timestep=True)
        self.reset()

    @staticmethod
    def _burnt_helium(star):
        """Processed core mass for the CHeB merger age (Hurley et al. 2002, eq. 82)."""
        if star.type in (6, 8, 9, 11, 12):
            return star.M_core
        if star.type == 7:
            return star.mass * min(1., max(0., star.age / star.t_ms))
        if star.type in (4, 5):
            # The reference endpoint for this mixing prescription is the
            # first thermal pulse, even for a progenitor still burning core He.
            duration = star.tscls[13] - star.tscls[2]
            if duration <= 0.:
                raise ValueError('Invalid helium-burning interval for a merger')
            progress = (star.age - star.tscls[2]) / duration
            return star.M_core * min(1., max(0., progress))
        return 0.

    def collision(self, i):
        """Direct merger of two stars without giant envelopes. Keep the product in slot i."""
        product, other = (self.star1, self.star2) if i == 0 else (self.star2, self.star1)
        # Use stellar type to assign physical roles, independently of the
        # deeper overflow that selected the output slot.
        first, second = (product, other) if product.type <= other.type else (other, product)
        low, high = first.type, second.type
        total = first.mass + second.mass
        self._begin_interaction('merge')

        if high <= 1 or (low == 7 and high == 7):
            # Eq. 80, with the individual MS or HeMS lifetimes.
            burnt = first.mass * first.age / first.t_ms + second.mass * second.age / second.t_ms
            product.type = 7 if low == 7 else 1
            product.mass0 = product.mass = total
            product.StellarCal()
            product.age = 0.1 * product.t_ms * burnt / total
        elif high >= 13:
            if low <= 1 or low == 7:
                # The NS/BH survives without accreting the main-sequence envelope.
                product.type, product.mass = high, second.mass
                product.age, product.jspin = second.age, second.jspin
            else:
                # Preserve the POPKIN compact-merger prescription. A pre-existing
                # black hole cannot become a neutron star.
                product.type = 14 if high == 14 or total > max_ns_mass else 13
                product.mass, product.age = total, 0.
            product.mass0 = product.mass
            product.StellarCal()
        elif low == 10 and high == 10:
            # Triple-alpha ignition destroys both He WDs.
            product.type = 15
            product.StellarCal()
        elif low >= 11:
            # CO+CO or an ONe WD with a CO/ONe WD. StellarProp checks Ia/AIC.
            product.type = high
            product.mass0 = product.mass = total
            product.age = 0.
            product.StellarCal()
        elif low == 7 and high == 10:
            # Eq. 81. The He WD contributes unburnt helium.
            burnt = self._burnt_helium(first)
            product.type = 7
            product.mass0 = product.mass = total
            product.StellarCal()
            product.age = product.t_ms * burnt / total
        else:
            # The He star or the more evolved WD becomes the core. Read its
            # mass and age before assigning any product fields (possible alias).
            core = second.mass
            fraction = self._burnt_helium(second) / core if high == 7 else 0.
            product.type = _MERGER_TYPE[low, high]
            product.mass, product.M_core = total, core
            self.set_new_star(i, fraction)

        self._finish_merger(i, 'None')

    def _finish_merger(self, i, event):
        """Store the actual product on the first disrupted row, before isolated evolution."""
        product, other = (self.star1, self.star2) if i == 0 else (self.star2, self.star1)
        other.type = 15
        other.StellarProp_Massless_remnant()
        product.R_rl = -1.
        product.StellarProp()
        if product.type != 15:
            product._refresh_surface()
            # Retain the existing spin angular momentum up to break-up.
            # No preceding wind or tidal torque acts during the merger.
            product._update_spin()
        if product.event in ('AIC', 'ECSN', 'CCSN', 'PPISN'):
            product.SN_kick()
            # Only one object remains. Its kick goes directly to its
            # Galactic trajectory, without a second two-body calculation.
            if i == 0:
                self.v1_offset[:] = product.v_kick
            else:
                self.v2_offset[:] = product.v_kick
        self.totalmass = product.mass
        self.event = event
        self.process_disrupted_system()

    @staticmethod
    def _has_giant_envelope(star):
        return 2 <= star.type <= 9 and star.type != 7

    def _ce_component(self, star):
        """Mass, contact radius and positive binding energy in units with G = 1."""
        if not self._has_giant_envelope(star):
            return star.mass, star.R_mt if star.R_mt > 0. else star.R, 0.
        star.cal_lambda()
        if not (0. < star.lambda_bind < np.inf and star.R_mt > 0. and 0. < star.M_core <= star.mass):
            raise ValueError('Invalid giant structure or binding parameter at CE onset')
        energy = star.mass * (star.mass - star.M_core) / (star.lambda_bind * star.R_mt)
        return star.M_core, star.R_core, energy

    @staticmethod
    def _ce_eccentricity(ecc, initial_energy, final_energy):
        """POPKIN residual eccentricity using positive orbital binding energies."""
        # At fixed masses and J, circularization would give a_circ=a*(1-e^2).
        # The inherited prescription retains some eccentricity if the final
        # binding energy falls short of that reference. Mass changes make
        # this an energy prescription, not a conservation law for J.
        circular_energy = initial_energy / (1. - ecc ** 2)
        if final_energy >= circular_energy:
            return 0.
        return min(ecc, np.sqrt(1. - final_energy / circular_energy))

    def CE_evolution(self, i):
        """Compare energy-limited envelope ejection with core contact at periastron."""
        donor, other = (self.star1, self.star2) if i == 0 else (self.star2, self.star1)
        if not self._has_giant_envelope(donor):
            if not self._has_giant_envelope(other):
                # A trial envelope may immediately strip back to a compact
                # star. There is no giant envelope to eject in this case.
                self.state = 'detached'
                return
            i = 1 - i
            donor, other = other, donor

        self._begin_interaction('CE')
        m1, r1, binding1 = self._ce_component(donor)
        m2, r2, binding2 = self._ce_component(other)
        binding = binding1 + binding2
        # POPKIN uses both full initial masses and the initial semi-major
        # axis here. Only the exposed masses enter the final orbit.
        initial = donor.mass * other.mass / (2. * self.sep)
        final = initial + binding / ce_alpha
        separation = m1 * m2 / (2. * final)
        eccentricity = self._ce_eccentricity(self.ecc, initial, final)
        contact = max(r1 / self.rl_ratio(m1 / m2), r2 / self.rl_ratio(m2 / m1))
        if (donor.type == 2 and not ce_allow_hg_survival) or separation * (1. - eccentricity) <= contact:
            # For a residual eccentricity, contact fixes the periastron,
            # whereas the orbital energy uses the corresponding semi-major axis.
            at_contact = m1 * m2 * (1. - eccentricity) / (2. * contact)
            remaining = binding - ce_alpha * (at_contact - initial)
            self.CE_merge(i, binding, remaining)
            return

        donor.mass, other.mass = m1, m2
        self.sep, self.ecc = separation, eccentricity
        self.totalmass = m1 + m2
        self._refresh_orbit()
        self.jorb = self._set_jorb()
        self.event = 'CE'
        for star in (self.star1, self.star2):
            star.StellarCal()
            star.StellarProp()
            if star.type == 15:
                continue
            star._refresh_surface()
            star.spin = min(self.omega, star.critical_spin())
            star.cal_jspin()
            if star.event in ('AIC', 'ECSN', 'CCSN', 'PPISN'):
                star.SN_kick()
        self.check_SN()

    def CE_merge(self, i, binding, remaining):
        """Choose the core, retained envelope and evolutionary age from intact progenitors."""
        donor, other = (self.star1, self.star2) if i == 0 else (self.star2, self.star1)
        if other.type in (13, 14):
            donor.type, donor.mass = other.type, other.mass
            donor.mass0 = donor.mass
            donor.age, donor.jspin = other.age, other.jspin
            donor.StellarCal()
        else:
            total = donor.mass + other.mass
            core = donor.M_core + other.M_core
            if other.type == 7 and donor.type <= 6:
                core += other.mass
            # A hydrogen MS star mixes into the envelope. A HeMS star
            # likewise leaves the CO core of a helium giant intact.
            keep_track = ((donor.type <= 6 and other.type <= 1)
                          or (donor.type in (8, 9) and other.type == 7))
            merged_type = _MERGER_TYPE[donor.type, other.type]
            if merged_type == 4 and not keep_track:
                fraction = (self._burnt_helium(donor) + self._burnt_helium(other)) / core
            else:
                fraction = 0.

            if donor.type in (8, 9) and other.type <= 1:
                # Preserve POPKIN's conservative He giant + hydrogen MS channel.
                donor.mass = total
            else:
                retained = remaining / binding if binding > 0. else 1.
                donor.mass = self.solve_merging_mass(total, core, retained, donor.zpars[7])

            if keep_track:
                # An MS companion adds envelope material only. Keep the HG
                # core on this track when isolated evolution resumes.
                donor._hg_envelope_merger = donor.type == 2
                donor.StellarCal()
            elif merged_type == 7:
                # He giant + He WD (eq. 79).
                progress = donor.M_core / core
                donor.type, donor.mass0 = 7, donor.mass
                donor.StellarCal()
                donor.age = progress * donor.t_ms
            else:
                donor.M_core, donor.type = core, merged_type
                self.set_new_star(i, fraction)
        self._finish_merger(i, 'merge')

    @staticmethod
    def solve_merging_mass(total, core, binding_fraction, exponent):
        """Solve Hurley et al. (2002), eq. 77 for the retained envelope fraction."""
        if not (0. <= core <= total and 0. < total < np.inf and -1. < exponent < np.inf
                and np.isfinite(binding_fraction)):
            raise ValueError('Invalid masses or radius exponent for CE merger')
        if binding_fraction >= 1. or core == total:
            return total
        if binding_fraction <= 0.:
            return core
        # f * (Mc/M + f*Menv/M)^(1+x) = Ebind,f / Ebind,i
        # The left side is increasing and convex on [0, 1]. Newton steps
        # starting at full retention stay above the root in exact arithmetic.
        envelope = total - core
        power = 1. + exponent
        lower, upper = 0., 1.
        f = 1.
        for _ in range(64):
            mass = core + f * envelope
            scale = (mass / total) ** power
            residual = f * scale - binding_fraction
            if abs(residual) <= 1.e-13 * binding_fraction or upper - lower <= 1.e-14:
                return min(total, mass)
            if residual > 0.:
                upper = f
            else:
                lower = f
            slope = scale * (1. + power * f * envelope / mass)
            trial = f - residual / slope
            f = trial if lower < trial < upper else 0.5 * (lower + upper)
        raise ValueError('CE merger mass did not converge')

    def set_new_star(self, i, helium_fraction=0.):
        """Reconstruct the effective track and age before evaluating the new giant."""
        star = self.star1 if i == 0 else self.star2
        if star.type == 3:
            star.solve_initial_mass_GB(star.M_core)
            star.StellarCal()
            if star.type == 4:
                star.age = star.tscls[2]
            else:
                star.age = star.tscls[1] + 1.e-6 * (star.tscls[2] - star.tscls[1])
        elif star.type == 4:
            if not 0. <= helium_fraction <= 1.:
                raise ValueError('Age fraction of CHeB star must be between 0 and 1.')
            star.solve_initial_mass_CHeB(star.M_core, helium_fraction)
            star.StellarCal()
            if star.type == 3:
                star.age = star.tscls[1] + 1.e-6 * (star.tscls[2] - star.tscls[1])
            else:
                star.age = star.tscls[2] + helium_fraction * star.tscls[3]
        elif star.type == 5:
            star.solve_initial_mass_EAGB(star.M_core)
            star.StellarCal()
            star.age = star.tscls[2] + star.tscls[3]
        elif star.type == 6:
            star.solve_initial_mass_TPAGB(star.M_core)
            star.StellarCal()
            star.age = star.tscls[13]
        elif star.type in (8, 9):
            star.solve_initial_mass_HeGB(star.M_core)
            star.StellarCal()
            star.age = star.tscls[1]
        else:
            raise ValueError('Expected a giant of type 3, 4, 5, 6, 8 or 9')

    # ------------------------------------------------------------------------------------------------------------------
    #                                             Check for supernova events
    #                                                 检查是否发生超新星爆炸
    # ------------------------------------------------------------------------------------------------------------------
    def _pre_sn_mass(self, star):
        if star.event == 'None':
            return star.mass
        if 0. < star.mass_pre_sn < np.inf:
            return star.mass_pre_sn
        if self.step > 0 and star.data[self.step - 1]['mass'] > 0.:
            return star.data[self.step - 1]['mass']
        raise ValueError('An explosion requires the pre-supernova mass')

    def check_SN(self):
        """Apply all simultaneous mass changes and kicks at one common orbital phase."""
        if self.star1.event == 'None' and self.star2.event == 'None':
            return
        self.star1._clear_rates()
        self.star2._clear_rates()
        self._clear_orbital_rates()
        self.totalmass = self.star1.mass + self.star2.mass
        if self.totalmass == 0.:
            self.event = 'disrupt'
            self.process_disrupted_system()
            return

        # The local +x axis points from companion to exploder. For two
        # simultaneous explosions star 1 defines +x, including Ia/PISN.
        reverse = self.star1.event == 'None'
        first, second = (self.star2, self.star1) if reverse else (self.star1, self.star2)
        result = post_supernova_orbit(
            a=self.sep, ecc=self.ecc,
            m1_pre=self._pre_sn_mass(first), m2_pre=self._pre_sn_mass(second),
            m1_post=first.mass, m2_post=second.mass, kick=first.v_kick,
            kick2=second.v_kick if second.event != 'None' else None,
        )
        state, axis, eccentricity, _, _, recoil, v1, v2, _ = result
        if state == 'bound':
            self.sep, self.ecc = axis, eccentricity
            self._refresh_orbit()
            # Keep the impulse solution for a and e. Reconstruct J with
            # the same Kepler units used by all subsequent binary steps.
            self.jorb = self._set_jorb()
            self.v_offset = recoil
            return

        self.event = 'disrupt'
        if v1 is not None:
            if reverse:
                self.v2_offset = v1
            else:
                self.v1_offset = v1
        if v2 is not None:
            if reverse:
                self.v1_offset = v2
            else:
                self.v2_offset = v2
        self.process_disrupted_system()

    # ------------------------------------------------------------------------------------------------------------------
    #                                           Initialize orbital parameters
    #                                                  初始化轨道参数
    # ------------------------------------------------------------------------------------------------------------------
    # Set the orbital separation and period. The internal period unit is year.
    # 计算轨道参数 (unit: year)
    def _set_orbital_parameter(self, sep, period):
        if not ((0. < period < np.inf and sep == 0.) or (0. < sep < np.inf and period == 0.)):
            raise ValueError("Supply one finite positive period or separation")
        if period > 0:
            self.period = period / day_per_year
            self.sep = period_to_sep * (self.totalmass * self.period ** 2) ** (1 / 3)
        else:
            self.sep = sep
            self.period = sep_to_period * (self.sep ** 3 / self.totalmass) ** 0.5

    # Calculate the orbital angular momentum.
    # 计算轨道角动量
    def _set_jorb(self):
        reduced_mass = self.star1.mass * self.star2.mass / self.totalmass
        return reduced_mass * self.omega * self.sep ** 2 * np.sqrt(1 - self.ecc ** 2)

    # ------------------------------------------------------------------------------------------------------------------
    #                                   Set initial stellar spins and spin angular momenta
    #                                          为双星设置合适的初始自旋及角动量
    # ------------------------------------------------------------------------------------------------------------------
    def _set_spin(self):
        if initial_spin_scheme == 'fitting':
            pass
        elif initial_spin_scheme == 'spin-orbit-resonance':
            self.star1.spin = self.omega
            self.star2.spin = self.omega
            self.star1.cal_jspin()
            self.star2.cal_jspin()
        else:
            raise ValueError(
                "Unsupported initial_spin_scheme. Expected one of: 'fitting', 'spin-orbit-resonance'."
            )

    # ------------------------------------------------------------------------------------------------------------------
    #                                            Calculate Roche-lobe radii
    #                                                   计算洛希瓣半径
    # ------------------------------------------------------------------------------------------------------------------
    def cal_radius_rochelobe(self):
        self.q1 = self.star1.mass / self.star2.mass
        self.q2 = self.star2.mass / self.star1.mass
        self.star1.R_rl = self.sep * self.rl_ratio(self.q1)
        self.star2.R_rl = self.sep * self.rl_ratio(self.q2)

    # ------------------------------------------------------------------------------------------------------------------
    #                            Effects of stellar winds on spin, orbit, and eccentricity
    #                                       考虑星风的影响(自旋角动量/轨道角动量/偏心率)
    # ------------------------------------------------------------------------------------------------------------------
    def stellar_wind(self):
        # Compute wind mass-loss rates, wind accretion rates, and total mass-change rates.
        # 星风质量损失率、吸积率、总的变化率
        self.mdot_wind()
        # Spin angular-momentum loss/gain caused by stellar winds.
        # 自旋角动量的变化率
        for star1, star2 in ((self.star1, self.star2), (self.star2, self.star1)):
            term1 = star1.mdot_wind_loss * star1.spin * star1.R ** 2
            term2 = star1.mdot_wind_acc * star2.spin * star2.R ** 2 * wind_angular_momentum_efficiency
            star1.jdot_wind = (term1 + term2) * (2 / 3)
        # Orbital angular-momentum loss caused by stellar winds.
        # 轨道角动量的变化率
        ecc4 = np.sqrt(1 - self.ecc ** 2)
        term5 = (self.star1.mdot_wind_loss - self.star1.mdot_wind_acc * self.q1) * self.star2.mass ** 2
        term6 = (self.star2.mdot_wind_loss - self.star2.mdot_wind_acc * self.q2) * self.star1.mass ** 2
        self.jdot_wind = (term5 + term6) * self.sep ** 2 * ecc4 * self.omega / self.totalmass ** 2
        # Eccentricity change caused by wind accretion.
        # 偏心率的变化率
        term7 = self.star1.mdot_wind_acc * (0.5 / self.star1.mass + 1.0 / self.totalmass)
        term8 = self.star2.mdot_wind_acc * (0.5 / self.star2.mass + 1.0 / self.totalmass)
        self.edot_wind = -self.ecc * (term7 + term8)

    # Wind mass loss and wind accretion.
    # 星风质量损失/星风吸积
    def mdot_wind(self):
        for star1, star2 in ((self.star1, self.star2), (self.star2, self.star1)):
            # Compute the wind mass-loss rate of star1 and store it as mdot_wind_loss.
            # 计算 star1 的星风质量损失率，用 mdot_wind_loss 表示
            star1.cal_mdot_wind(self.ecc)
            if star1.mdot_wind_loss == 0.:
                star2.mdot_wind_acc = 0.
                continue

            # Compute the wind-accretion rate of star2 from the wind of star1
            # and store it as mdot_wind_acc (Boffin & Jorissen 1988, A&A, 205, 155).
            # In the expression v = sqrt(GM/R), the simplified code units reduce this to v^2 = M/R.
            # The unit-conversion factors cancel in Eq. 6 of Hurley et al. (2002).
            # 计算 star2 从 star1 星风中质量吸积率, 用 mdot_wind_acc 表示(Boffin & Jorissen, A&A 1988, 205, 155).
            # 在公式v=GM/R中, 可以简化为v=M/R, 单位换算系数在eq.(6) of Hurley et al. 2002中会抵消掉
            vorb2 = (star1.mass + star2.mass) / self.sep
            vwind2 = 2.0 * wind_velocity_scale * star1.mass / star1.R
            term1 = 1.0 / np.sqrt(1.0 - self.ecc ** 2)
            term2 = (star2.mass / vwind2) ** 2
            term3 = 1 / (1.0 + vorb2 / vwind2) ** 1.5
            term4 = wind_bhl_factor * abs(star1.mdot_wind_loss) / (2.0 * self.sep ** 2)
            star2.mdot_wind_acc = term1 * term2 * term3 * term4
            star2.mdot_wind_acc = min(star2.mdot_wind_acc, 0.8 * abs(star1.mdot_wind_loss))

    # ------------------------------------------------------------------------------------------------------------------
    #                             Orbital angular-momentum loss from gravitational radiation
    #                                            密近双星的引力波辐射导致轨道角动量损失
    # ------------------------------------------------------------------------------------------------------------------
    def GW_radiation(self):
        ecc4 = np.sqrt(1 - self.ecc ** 2)
        term1 = self.star1.mass * self.star2.mass * self.totalmass / self.sep ** 4
        term2 = (1 + 0.875 * self.ecc ** 2) / ecc4 ** 5
        term3 = ((19 / 6) + (121 / 96) * self.ecc ** 2) / ecc4 ** 5
        self.jdot_gr = - 8.315e-10 * term1 * term2 * self.jorb
        self.edot_gr = - 8.315e-10 * term1 * term3 * self.ecc

    # ------------------------------------------------------------------------------------------------------------------
    #                                                    Tidal effects
    #                                                       潮汐影响
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _convective_tide_efficiency(delta_omega, turnover):
        """Hurley et al. (2002), eqs. 32–33, including exact synchronization."""
        if abs(delta_omega) * turnover <= np.pi:
            return 1.
        return (np.pi / (abs(delta_omega) * turnover)) ** 2

    def _limit_tidal_spin(self, star, spin_dot, spin_eq):
        """Limit the exchange itself so both sides use the same torque."""
        if self.dt <= 0.:
            return spin_dot
        if spin_dot > 0.:
            target = min(spin_eq, star.critical_spin())
            return min(spin_dot, max(0., target - star.spin) / self.dt)
        return max(spin_dot, min(0., spin_eq - star.spin) / self.dt)

    def tide_effect(self, adjustment=False):
        # Reset the tidal terms first, since they need to be recomputed.
        # 由于需要重新调整, 先重置相关变量
        self.jdot_tide = 0
        self.edot_tide = 0

        # For stars close to Roche-lobe filling, include tidal circularization, orbital shrinkage, and spin evolution.
        # 对于非简并星或充满洛希瓣的简并星, 考虑潮汐带来的圆化、轨道收缩和自旋
        for star1, star2 in ((self.star1, self.star2), (self.star2, self.star1)):

            star1.jdot_tide = 0.
            q = star2.mass / star1.mass
            if (star1.type <= 9 and star1.R >= 0.01 * star1.R_rl) or (star1.type >= 10 and star1.R >= star1.R_rl):
                if (star1.type == 1 and star1.mass >= 1.25) or star1.type == 4 or star1.type == 7:
                    edot, torque, _ = self.apply_radiative_tide_sciarini(star1, star2, adjustment)
                    self.edot_tide += edot
                    star1.jdot_tide = torque
                    self.jdot_tide -= torque
                    continue

                raa2 = (star1.R / self.sep) ** 2
                if star1.type <= 9:
                    # Convective damping, using the same eddy time as magnetic braking.
                    tc = star1.convective_turnover_time()
                    if tc <= 0. or star1.mass <= star1.M_core:
                        continue
                    f = self._convective_tide_efficiency(self.omega - star1.spin, tc)
                    tcqr = 2 * f * q * raa2 ** 3 * star1.M_conv_env / (21 * tc * star1.mass)
                    # Eq. 26 uses the same full inertia as the spin update.
                    rg2 = star1.moment_of_inertia() / (star1.mass * star1.R ** 2)
                else:
                    # Degenerate damping (Campbell, 1984, MNRAS, 207, 433).
                    # 简并阻尼
                    f = 7.33e-9 * (star1.L / star1.mass) ** (5 / 7)
                    tcqr = f * q ** 2 * raa2 ** 2 / (1 + q)
                    rg2 = star1.k3
                _, f2, f3, f4, f5, omecc2, sqome2, sqome3 = self.hut_ecc_terms(self.ecc)
                # Tidal circularization.
                self.edot_tide += -27 * tcqr * (1 + q) * raa2 * (self.ecc / sqome2 ** 13) * (
                        f3 - (11 / 18) * sqome3 * f4 * star1.spin / self.omega)

                # Equilibrium spin in the absence of angular-momentum exchange.
                # 计算没有角动量能被转移时的平衡自旋
                spin_eq = self.omega * f2 / (sqome3 * f5)
                # Tidal spin-up/down rate.
                # 计算潮汐引起的自旋变化率
                star1_spin_dot = (3 * q * tcqr / (rg2 * omecc2 ** 6)) * (f2 * self.omega - sqome3 * f5 * star1.spin)
                if adjustment:
                    star1_spin_dot = self._limit_tidal_spin(star1, star1_spin_dot, spin_eq)
                star1.jdot_tide = star1.moment_of_inertia() * star1_spin_dot
                # Orbital angular-momentum change through spin-orbit exchange.
                # 计算潮汐造成的轨道角动量变化(与恒星自旋角动量相互转化)
                self.jdot_tide -= star1.jdot_tide

    @staticmethod
    def hut_ecc_terms(ecc):
        """Return the Hut (1981) eccentricity polynomials and convenience factors.

        Parameters
        ----------
        ecc : float
            Orbital eccentricity.

        Returns
        -------
        tuple
            ``(f1, f2, f3, f4, f5, omecc2, sqome2, sqome3)``
        """
        ecc2 = ecc ** 2
        omecc2 = 1.0 - ecc2
        sqome2 = np.sqrt(omecc2)
        sqome3 = sqome2 ** 3

        f5 = 1.0 + ecc2 * (3.0 + ecc2 * 0.375)
        f4 = 1.0 + ecc2 * (1.5 + ecc2 * 0.125)
        f3 = 1.0 + ecc2 * (3.75 + ecc2 * (1.875 + ecc2 * 7.8125e-2))
        f2 = 1.0 + ecc2 * (7.5 + ecc2 * (5.625 + ecc2 * 0.3125))
        f1 = 1.0 + ecc2 * (15.5 + ecc2 * (31.875 + ecc2 * (11.5625 + ecc2 * 0.390625)))
        return f1, f2, f3, f4, f5, omecc2, sqome2, sqome3

    @staticmethod
    def _signed_tidal_power(s):
        return abs(s) ** (8. / 3.) * np.sign(s)

    def _radiative_torque_factor(self, x):
        """Spin part of Sciarini et al. (2024), eq. 9, in units of (omega * t_dyn)^(8/3)."""
        s22 = self._signed_tidal_power(2. - 2. * x)
        s12 = self._signed_tidal_power(1. - 2. * x)
        s32 = self._signed_tidal_power(3. - 2. * x)
        return s22 + self.ecc ** 2 * (0.25 * s12 - 5. * s22 + 12.25 * s32)

    def _limit_radiative_spin(self, star, spin_dot):
        """Stop at the first zero of the torque in the direction of motion."""
        if self.ecc == 0.:
            return self._limit_tidal_spin(star, spin_dot, self.omega)
        if spin_dot == 0. or self.dt <= 0.:
            return spin_dot

        start = star.spin / self.omega
        rate = min(spin_dot, max(0., star.critical_spin() - star.spin) / self.dt)
        trial = start + rate * self.dt / self.omega
        # All zeros lie in [1, 2.5]. Usually the step cannot reach one.
        if (trial <= 1. and rate >= 0.) or (trial >= 2.5 and rate <= 0.):
            return rate
        rising = rate > 0.
        end = min(trial, 2.5) if rising else max(trial, 1.)
        # In a narrow eccentricity interval there are three roots. Dividing
        # the torque by (2x-2)^(8/3) preserves its sign above x=1. Test its
        # first extremum so a long step cannot skip an entire sign reversal.
        if rising and start < _TIDE_MIN_X < end and self._radiative_torque_factor(_TIDE_MIN_X) <= 0.:
            end = _TIDE_MIN_X
        if not rising and end < _TIDE_MAX_X < start and self._radiative_torque_factor(_TIDE_MAX_X) >= 0.:
            end = _TIDE_MAX_X
        if self._radiative_torque_factor(end) * rate > 0.:
            return rate
        near = max(start, 1.) if rising else min(start, 2.5)
        for _ in range(36):
            mid = 0.5 * (near + end)
            if self._radiative_torque_factor(mid) * rate > 0.:
                near = mid
            else:
                end = mid
        return (near - start) * self.omega / self.dt

    def apply_radiative_tide_sciarini(self, star1, star2, adjustment=False):
        """Compute radiative dynamical-tide terms for one component.

        The implementation follows the Zahn-consistent formulation of
        Sciarini et al. (2024, A&A, 681, L1). The eccentricity evolution and
        spin torque are evaluated from their Eq. (9), using the signed tidal
        forcing frequencies

        ``s_lm = (l * Omega_orb - m * Omega_spin) * sqrt(R^3 / (G * M))``.

        ``E2`` is currently evaluated with the legacy Hurley-style mass fit
        ``E2 = 1.592e-9 * M**2.84``. The dynamical time is converted to years
        because POPKIN stores radii and masses in solar units and angular
        frequencies in inverse years.

        When ``adjustment`` is enabled, the spin derivative is limited so that
        one timestep does not overshoot the first accessible zero of the
        torque or exceed critical rotation.

        Parameters
        ----------
        star1 : SingleStar
            Star undergoing radiative dynamical-tide damping.
        star2 : SingleStar
            Companion star; its mass sets the mass ratio.
        adjustment : bool, optional
            Whether to apply the post-timestep spin limiter.

        Returns
        -------
        tuple
            ``(edot_tide_i, jdot_tide_i, spin_dot_i)``:
            the eccentricity derivative, spin angular-momentum derivative,
            and spin-frequency derivative for ``star1``.
        """

        if star1.mass <= 0.0 or star1.R <= 0.0 or self.sep <= 0.0:
            return 0.0, 0.0, 0.0

        q = star2.mass / star1.mass

        # sqrt(R^3 / GM) in years for R [Rsun], M [Msun]
        dyn_time = 5.05e-5 * np.sqrt(star1.R ** 3 / star1.mass)

        # Zahn (1977), Eq. (2.6): s_lm = (l Omega_orb - m Omega_spin) * (R^3 / GM)^1/2.
        e2_radiative = 1.592e-9 * star1.mass ** 2.84
        radius_ratio = star1.R / self.sep
        prefactor_j = 1.5 * star1.mass * star1.R ** 2 * e2_radiative / (dyn_time ** 2)
        prefactor_j *= q ** 2 * radius_ratio ** 6
        if self.ecc == 0.:
            edot_tide_i = 0.
            torque = prefactor_j * self._signed_tidal_power(2. * (self.omega - star1.spin) * dyn_time)
        else:
            x = star1.spin / self.omega
            scale = (self.omega * dyn_time) ** (8. / 3.)
            torque = prefactor_j * scale * self._radiative_torque_factor(x)
            prefactor_e = -0.75 * self.ecc / dyn_time
            prefactor_e *= q * np.sqrt(1. + q) * e2_radiative * radius_ratio ** 6.5
            edot_tide_i = prefactor_e * scale * (
                1.5 - 0.25 * self._signed_tidal_power(1. - 2. * x)
                - self._signed_tidal_power(2. - 2. * x)
                + 12.25 * self._signed_tidal_power(3. - 2. * x)
            )

        jspin_inertia = star1.moment_of_inertia()
        if jspin_inertia <= 0.0:
            raise ValueError(
                f'Invalid spin inertia: jspin_inertia = {jspin_inertia}. '
                f'Please check the stellar mass and core mass for the calculation of radiative tide.'
            )

        spin_dot_i = torque / jspin_inertia

        if adjustment and self.dt > 0.0:
            limited = self._limit_radiative_spin(star1, spin_dot_i)
            if limited != spin_dot_i:
                spin_dot_i = limited
                torque = jspin_inertia * spin_dot_i

        return edot_tide_i, torque, spin_dot_i

    # ------------------------------------------------------------------------------------------------------------------
    #                                                     Event mapping
    #                                                        事件映射
    # ------------------------------------------------------------------------------------------------------------------
    def event_map(self):
        if self.event == 'None':
            return b'None'
        if self.event == 'CE':
            return b'CE'
        if self.event == 'RLOF begin':
            return b'RLOF begin'
        if self.event == 'RLOF end':
            return b'RLOF end'
        if self.event == 'merge':
            return b'merge'
        if self.event == 'disrupt':
            return b'disrupt'
        return None

    # ------------------------------------------------------------------------------------------------------------------
    #                                                   State mapping
    #                                                      状态映射
    # ------------------------------------------------------------------------------------------------------------------
    def state_map(self):
        if self.state == 'detached':
            return b'detached'
        if self.state == 'semidetached':
            return b'semidetached'
        if self.state == 'contact':
            return b'contact'
        if self.state == 'disrupted':
            return b'disrupted'
        return None

    @staticmethod
    def rl_ratio(q):
        """Calculate the Roche lobe radius ratio (R_rl / a)

        Args:
            q: Mass of the star whose lobe is sought divided by its companion mass

        Returns:
            Roche lobe radius normalized by orbital separation (R_rl / a)

        Notes:
            Eggleton (1983) approximation formula:
            R_rl / a = 0.49 * q^(2/3) / [0.6 * q^(2/3) + ln(1 + q^(1/3))]
        """
        p = q ** (1 / 3)
        rl_div_a = 0.49 * p * p / (0.6 * p * p + np.log(1 + p))
        return rl_div_a
