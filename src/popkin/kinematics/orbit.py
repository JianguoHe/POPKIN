# src/popkin/kinematics/orbit.py - single/binary orbit evolution with galpy.
# In current tests, galpy's dop853_c integrator is the fastest option, so it is used by default.
# The Galactic Center supermassive black hole is disabled by default and can be enabled by configuration.

import numpy as np
from typing import Literal
from galpy.orbit import Orbit
from galpy.potential import evaluatePotentials
from popkin.config.controls_default import milky_way_spiral_parameters
from popkin.galaxies.MW.potential import RO_KPC, TIME_UNIT_GYR, VO_KMS, galactic_orbit_potentials
from popkin.utils import rotate_velocity_offset_to_galactocentric


class OrbitIntegrator:
    """Orbit integrator."""

    def __init__(
            self,
            data: np.ndarray,
            obj_type: Literal['single', 'binary'],
            info_orbit: dict,
            base_seed: int = 42,
            *,
            enable_smbh: bool = False,
            enable_bar: bool = False,
            enable_spiral: bool = False,
            enable_evolving_background: bool = False,
            bar_parameters: dict | None = None,
            spiral_parameters: dict | None = None,
            evolving_background_parameters: dict | None = None,
            birth_lookback_gyr: float | None = None,
    ):
        self.data = data
        self.obj_type = obj_type
        self.info_orbit = info_orbit
        self.base_columns = sum(self.info_orbit.values(), [])
        self.integration_indices = self._get_integration_indices()
        # Use the axisymmetric orbit reference for velocity diagnostics.
        self.background, self.gp = galactic_orbit_potentials(
            enable_smbh=enable_smbh, enable_bar=enable_bar, enable_spiral=enable_spiral,
            enable_evolving_background=enable_evolving_background,
            bar_parameters=bar_parameters, spiral_parameters=spiral_parameters,
            evolving_background_parameters=evolving_background_parameters,
        )
        self._time_dependent = bool(enable_evolving_background or enable_bar or enable_spiral)
        self._no_spiral = None
        if enable_spiral:
            _, self._no_spiral = galactic_orbit_potentials(
                enable_smbh=enable_smbh, enable_bar=enable_bar,
                enable_evolving_background=enable_evolving_background,
                bar_parameters=bar_parameters, evolving_background_parameters=evolving_background_parameters,
            )
            h = (spiral_parameters or {}).get("vertical_scale_kpc", milky_way_spiral_parameters["vertical_scale_kpc"])
            self._spiral_height = 256. * h / RO_KPC
            self._spiral_binding_limit = evaluatePotentials(self.background, 0., self._spiral_height, use_physical=False)
        if birth_lookback_gyr is not None and (not np.isfinite(birth_lookback_gyr) or birth_lookback_gyr < 0.):
            raise ValueError("birth_lookback_gyr must be nonnegative and finite")
        self.birth_lookback_gyr = birth_lookback_gyr
        self._clock_origin_myr = 0.
        self._set_orbit_data()
        self.base_seed = base_seed

    def _set_orbit_data(self):
        """Initialize orbit output arrays."""
        if self.obj_type == 'single':
            self.cols_orbit = self.base_columns
            cols_pos_vel = ['R', 'z', 'phi', 'vR', 'vT', 'vz']
            cols_v_pec_i = ['v_pec_i']
        elif self.obj_type == 'binary':
            star1_cols = [f'star1_{col}' for col in self.base_columns]
            star2_cols = [f'star2_{col}' for col in self.base_columns]
            self.cols_orbit = self.base_columns + star1_cols + star2_cols
            cols_pos_vel = ['R', 'z', 'phi', 'vR', 'vT', 'vz']
            cols_pos_vel = cols_pos_vel + [f'star1_{col}' for col in cols_pos_vel] + [f'star2_{col}' for col in cols_pos_vel]
            cols_v_pec_i = ['v_pec_i', 'star1_v_pec_i', 'star2_v_pec_i']
        else:
            raise ValueError(f"Unsupported obj_type: '{self.obj_type}'. Expected one of: 'single', 'binary'.")

        self.orbit_data = np.full(
            len(self.data),
            np.nan,
            dtype=[(col, 'f8') for col in self.cols_orbit]
        )
        self.orbit_pos_vel = np.full(
            len(self.data),
            np.nan,
            dtype=[(col, 'f8') for col in cols_pos_vel],
        )
        self.orbit_pos_vel_temp = self.orbit_pos_vel.copy()
        self.orbit_v_pec_i = np.full(
            len(self.data),
            np.nan,
            dtype=[(col, 'f8') for col in cols_v_pec_i]
        )

    @staticmethod
    def _run_segment(orbit, times, potential):
        orbit.integrate(times, pot=potential, method='dop853_c', progressbar=False)
        return orbit.getOrbit()

    def _integrate_galactic_segment(self, orbit, times_myr):
        """Return the orbit at each requested Galactic clock time (Myr)."""
        times = times_myr / (1e3 * TIME_UNIT_GYR)
        if self._no_spiral is None:
            return self._run_segment(orbit, times, self.gp)

        # The native spiral R force uses log(sech(K*z/B)). Its intermediate
        # cosh can overflow on long, kicked escape trajectories even when the
        # physical force is negligible. |K*z/B| is bounded by |z|/H. Use the
        # unmodified C integration for short segments and tightly bound orbits.
        radius, vr, vt, z, vz, phi = orbit.vxvv[0]
        speed = np.linalg.norm((vr, vt, vz))
        limit = self._spiral_height
        energy = .5 * speed**2 + evaluatePotentials(
            self._no_spiral, radius, z, phi=phi, t=times[0], use_physical=False)
        if abs(z) < limit and (energy < self._spiral_binding_limit - .25
                              or abs(z) + 6. * max(1., speed) * (times[-1] - times[0]) < 2. * limit):
            return self._run_segment(orbit, times, self.gp)

        # Recheck both departures and returns for weakly bound or unbound
        # trajectories. Guard steps are shorter than the time to traverse the
        # buffer, also allowing room for the C solver's internal overshoot.
        states = np.empty((len(times), 6))
        states[0] = orbit.vxvv[0]
        left, first = times[0], 1
        while first < len(times):
            phase = orbit.vxvv[0]
            speed = np.linalg.norm(phase[[1, 2, 4]])
            stop = min(times[-1], left + .25 * limit / max(3., 2. * speed))
            if stop <= left:
                raise ValueError('Cannot resolve a guarded Galactic orbit step')
            last = np.searchsorted(times, stop, side='right')
            grid = np.concatenate(([left], times[first:last]))
            if grid[-1] < stop:
                grid = np.append(grid, stop)
            potential = self.gp if abs(phase[3]) < limit else self._no_spiral
            segment = self._run_segment(orbit, grid, potential)
            if not np.isfinite(segment[-1]).all():
                raise ValueError("Nonfinite phase space in Galactic orbit integration")
            states[first:last] = segment[1:1 + last - first]
            orbit = Orbit(segment[-1], ro=RO_KPC, vo=VO_KMS)
            left, first = stop, last
        return states

    def _get_integration_indices(self):
        """Return indices where orbit integration should be evaluated."""
        evol_time = self.data['time']

        # Include every positive 1000 Myr boundary.
        indices = np.where((evol_time % 1000 == 0) & (evol_time > 0))[0].tolist()

        # Always include the first row.
        indices.insert(0, 0)

        # Always include the final row.
        last_idx = len(evol_time) - 1
        if last_idx not in indices:
            indices.append(last_idx)

        return indices

    # @timer
    def integrate(self, *, single_birth: bool = False):
        """Integrate from one birth, or restart at each Gyr for reused tracks."""
        segments = ([(0, len(self.data))] if single_birth and len(self.data) else
                    list(zip(self.integration_indices[:-1], self.integration_indices[1:])))
        if self._time_dependent and not single_birth and self.obj_type == 'binary':
            raise ValueError("Use single_birth=True for a binary in a time-dependent potential")
        if self._time_dependent and single_birth and self.birth_lookback_gyr is None:
            raise ValueError("A time-dependent single birth requires birth_lookback_gyr")
        reuse_single = self.obj_type == 'single' and not single_birth
        if reuse_single:
            # A phase-space draw represents the 1 Gyr segment, but its orbit
            # still starts at stellar age zero and includes every earlier kick.
            segments = [(start, end + (end == len(self.data) - 1)) for start, end in segments]
            if len(self.data) == 1:
                segments = [(0, 1)]
        for start, end in segments:
            valid_rows = np.flatnonzero(self.data['origin'][start:end]) + start
            if not valid_rows.size or (not reuse_single and self.data['origin'][start] == ''):
                continue
            ref = valid_rows[0] if reuse_single else start
            end_age_index = min(end, len(self.data) - 1)
            if self._time_dependent:
                if single_birth:
                    if self.data['time'][-1] - self.data['time'][0] > 1000. * self.birth_lookback_gyr + 1e-8:
                        raise ValueError("Evolution extends beyond the present for this birth_lookback_gyr")
                    self._clock_origin_myr = self.data['time'][0] + 1000. * self.birth_lookback_gyr
                else:
                    self._clock_origin_myr = self.data['time'][end_age_index]
            # Keep the reported origins and coordinates consistent with the
            # birth phase space used for the integrated rows.
            ini_pos_cols = ['ini_x', 'ini_y', 'ini_z', 'ini_rho', 'ini_phi', 'ini_dist']
            ini_vel_cols = ['ini_vR', 'ini_vT', 'ini_vz']
            missing_velocities = set(ini_vel_cols) - set(self.data.dtype.names)
            if missing_velocities:
                raise ValueError(
                    "Orbit integration requires Agama birth velocities; missing columns: "
                    f"{sorted(missing_velocities)}"
                )
            for col in ['origin', *ini_pos_cols, *ini_vel_cols]:
                self.data[col][valid_rows] = self.data[col][ref]
            # Initial Orbit instance.
            ini_R = self.data['ini_rho'][ref] / 8
            ini_z = self.data['ini_z'][ref] / 8
            ini_phi = self.data['ini_phi'][ref]
            ini_vR, ini_vT, ini_vz = (self.data[col][ref] / 220 for col in ini_vel_cols)

            ini_o = Orbit([ini_R, ini_vR, ini_vT, ini_z, ini_vz, ini_phi], ro=8., vo=220.)

            # Orbit integration.
            if self.obj_type == 'binary':
                self.integrate_binary(ini_o, single_birth=single_birth)
                if 'v_pec_i' in self.base_columns:
                    for col in ['v_pec_i', 'star1_v_pec_i', 'star2_v_pec_i']:
                        self.orbit_data[col][start:end] = self.orbit_v_pec_i[col][start:end]
            else:
                self.integrate_segments(ini_o, integration_target='single',
                                        track_end=end_age_index if reuse_single else None)
                if 'v_pec_i' in self.base_columns:
                    self.orbit_data['v_pec_i'][valid_rows] = self.orbit_v_pec_i['v_pec_i'][valid_rows]

            # Store base position/velocity coordinates.
            for col in list(self.orbit_pos_vel.dtype.names):
                self.orbit_pos_vel[col][valid_rows] = self.orbit_pos_vel_temp[col][valid_rows]

        # Compute derived orbit attributes after integration.
        mask = ~np.isnan(self.orbit_pos_vel['R'])
        if np.any(mask):
            o = Orbit([
                self.orbit_pos_vel['R'][mask],
                self.orbit_pos_vel['vR'][mask],
                self.orbit_pos_vel['vT'][mask],
                self.orbit_pos_vel['z'][mask],
                self.orbit_pos_vel['vz'][mask],
                self.orbit_pos_vel['phi'][mask],
            ], ro=8., vo=220.)
            analyzer = OrbitAnalyzer(o, self.info_orbit, self.background)
            for col in self.base_columns:
                if col == 'v_pec_i':
                    continue
                self.orbit_data[col][mask] = getattr(analyzer, col)

        if self.obj_type == 'binary':
            mask1 = ~np.isnan(self.orbit_pos_vel['star1_R'])
            mask2 = ~np.isnan(self.orbit_pos_vel['star2_R'])
            for prefix, mask in zip(['star1_', 'star2_'], [mask1, mask2]):
                if np.any(mask):
                    o = Orbit([
                        self.orbit_pos_vel[f'{prefix}R'][mask],
                        self.orbit_pos_vel[f'{prefix}vR'][mask],
                        self.orbit_pos_vel[f'{prefix}vT'][mask],
                        self.orbit_pos_vel[f'{prefix}z'][mask],
                        self.orbit_pos_vel[f'{prefix}vz'][mask],
                        self.orbit_pos_vel[f'{prefix}phi'][mask],
                    ], ro=8., vo=220.)
                    analyzer = OrbitAnalyzer(o, self.info_orbit, self.background)
                    for col in self.base_columns:
                        if col == 'v_pec_i':
                            continue
                        self.orbit_data[f'{prefix}{col}'][mask] = getattr(analyzer, col)

    # @timer
    def integrate_binary(
            self,
            ini_o: Orbit,
            *, single_birth: bool = False,
    ) -> None:
        """Integrate a binary-system orbit."""

        # Binary remains bound throughout evolution.
        if np.all(self.data['bound']):
            self.integrate_segments(ini_o=ini_o, integration_target='binary')
        # Binary is already unbound or merged at the first timestep.
        elif np.any((self.data['time'] == 0) & (~self.data['bound'])):
            # Handle the disrupted state directly.
            mask = ~self.data['bound']
            # Star 2 is gone; integrate only star 1.
            if np.all(self.data['type2'][mask] == 'massless'):
                self.integrate_segments(ini_o=ini_o, integration_target='star1')
            # Star 1 is gone; integrate only star 2.
            elif np.all(self.data['type1'][mask] == 'massless'):
                self.integrate_segments(ini_o=ini_o, integration_target='star2')
            else:
                raise ValueError(
                    "Invalid disrupted-binary state. If the binary is unbound at the first timestep, "
                    "exactly one component should be massless."
                )
        # Binary starts bound and later becomes disrupted or merged.
        else:
            # Evolve the center of mass up to the disruption time, including
            # any gap between the last bound output and the disruption row.
            mask = ~self.data['bound']
            disruption_time = self.data['time'][mask][0] if single_birth else None
            o = self.integrate_segments(ini_o=ini_o, integration_target='binary', end_at=disruption_time)

            # Then integrate the disrupted components.
            random_seed = self.base_seed * 1_000_000 + np.where(mask)[0][0]
            if self.data['type1'][mask][0] != 'massless':
                offset = np.array([
                    self.data['v1_offset_x'][mask][0],
                    self.data['v1_offset_y'][mask][0],
                    self.data['v1_offset_z'][mask][0]
                ])
                v_off = rotate_velocity_offset_to_galactocentric(v_offset=offset, random_seed=random_seed) / 220
                o1 = Orbit(o.vxvv.flatten() + np.array([0, v_off[0], v_off[1], 0, v_off[2], 0]), ro=8., vo=220.)
                self.integrate_segments(ini_o=o1, integration_target='star1')
            if self.data['type2'][mask][0] != 'massless':
                offset = np.array([
                    self.data['v2_offset_x'][mask][0],
                    self.data['v2_offset_y'][mask][0],
                    self.data['v2_offset_z'][mask][0]
                ])
                v_off = rotate_velocity_offset_to_galactocentric(v_offset=offset, random_seed=random_seed) / 220
                o2 = Orbit(o.vxvv.flatten() + np.array([0, v_off[0], v_off[1], 0, v_off[2], 0]), ro=8., vo=220.)
                self.integrate_segments(ini_o=o2, integration_target='star2')

    # @timer
    def integrate_segments(
            self,
            ini_o: Orbit,
            integration_target: str,
            *, end_at: float | None = None, track_end: int | None = None,
    ) -> Orbit:
        """Integrate one or more orbit segments."""
        # Initial orbit.
        o = ini_o

        # Select velocity-offset columns for the requested integration target.
        if integration_target == 'binary':
            check_columns = ['v_offset_x', 'v_offset_y', 'v_offset_z']  # Bound-binary offset velocity.
            mask = self.data['bound']
            orbit_cols_prefix = ''
        elif integration_target == 'star1':
            check_columns = ['v1_offset_x', 'v1_offset_y', 'v1_offset_z']  # Star-1 offset velocity.
            mask = ~self.data['bound']
            orbit_cols_prefix = 'star1_'
        elif integration_target == 'star2':
            check_columns = ['v2_offset_x', 'v2_offset_y', 'v2_offset_z']  # Star-2 offset velocity.
            mask = ~self.data['bound']
            orbit_cols_prefix = 'star2_'
        elif integration_target == 'single':
            check_columns = ['v_kick_x', 'v_kick_y', 'v_kick_z']  # Single-star kick velocity.
            mask = np.ones(len(self.data), dtype=bool)
            orbit_cols_prefix = ''
        else:
            raise ValueError(
                "Unsupported integration_target. Expected one of: 'binary', 'star1', 'star2', 'single'."
            )

        if track_end is not None:
            mask[track_end + 1:] = False

        # Locate rows with a velocity offset.
        filtered_data = self.data[mask]
        has_offset = ~np.isnan(filtered_data[check_columns[0]])
        non_zero_indices = np.where(has_offset)[0]
        non_zero_indices = non_zero_indices[non_zero_indices != 0]

        # Build integration time segments from velocity-offset rows.
        if len(non_zero_indices) == 0:
            # Single time segment.
            time_segments = [(0, len(filtered_data) - 1)]
        elif len(non_zero_indices) <= 2:
            # Initial segment.
            time_segments = [(0, non_zero_indices[0])]
            # Middle segments.
            for i in range(len(non_zero_indices) - 1):
                time_segments.append((non_zero_indices[i], non_zero_indices[i + 1]))
            # Final segment.
            time_segments.append((non_zero_indices[-1], len(filtered_data) - 1))
        else:
            raise ValueError("Orbit integration supports at most two velocity-offset events per segment.")
        # print('time_segments:', time_segments)
        # print(integration_target, non_zero_indices, time_segments)
        # print(f"integrate_segment_{integration_target} time segments: {time_segments}")

        # Segment integration.
        filtered_indices = np.where(mask)[0]
        for integrate_start, integrate_end in time_segments:
            orig_idx = filtered_indices[integrate_start:integrate_end + 1]
            times = self.data['time'][orig_idx]
            # A kick at the last saved age can leave a one-row segment.
            # Galpy needs at least two distinct times for integration.
            if times[-1] > times[0]:
                unique_times, inverse = np.unique(times, return_inverse=True)
                state = self._integrate_galactic_segment(o, unique_times - self._clock_origin_myr)[inverse]
            else:
                state = np.broadcast_to(o.vxvv[0], (len(orig_idx), 6))
            for column, values in zip(('R', 'vR', 'vT', 'z', 'vz', 'phi'), state.T, strict=True):
                self.orbit_pos_vel_temp[f'{orbit_cols_prefix}{column}'][orig_idx] = values

            last_R, last_vR, last_vT, last_z, last_vz, last_phi = state[-1]

            # Rotate the pre-SN center-of-mass-frame offset into the local (vR, vT, vz) basis.
            random_seed = self.base_seed * 1_000_000 + filtered_indices[integrate_end]
            offset = np.array([filtered_data[col][integrate_end] for col in check_columns])
            v_off = rotate_velocity_offset_to_galactocentric(v_offset=offset, random_seed=random_seed) / 220

            last_vR += v_off[0]
            last_vT += v_off[1]
            last_vz += v_off[2]

            # Update Orbit state.
            o = Orbit([last_R, last_vR, last_vT, last_z, last_vz, last_phi], ro=8., vo=220.)


        # Get the initial characteristic peculiar velocity for each system type.
        if 'v_pec_i' in self.base_columns:
            R = self.orbit_pos_vel_temp[f'{orbit_cols_prefix}R'][filtered_indices]
            vR = self.orbit_pos_vel_temp[f'{orbit_cols_prefix}vR'][filtered_indices]
            vz = self.orbit_pos_vel_temp[f'{orbit_cols_prefix}vz'][filtered_indices]
            vT = self.orbit_pos_vel_temp[f'{orbit_cols_prefix}vT'][filtered_indices]

            v_circ = self.background.vcirc(R=R, use_physical=False)

            v_pec = np.sqrt(vR ** 2 + vz ** 2 + (vT - v_circ) ** 2) * 220

            if integration_target == 'binary':
                stellar_type = np.array(
                    [f"{t1}_{t2}" for t1, t2 in zip(filtered_data['type1'], filtered_data['type2'])])
            elif integration_target == 'star1':
                stellar_type = filtered_data['type1']
            elif integration_target == 'star2':
                stellar_type = filtered_data['type2']
            else:
                stellar_type = filtered_data['type']

            unique_types, first_occurrence_idx = np.unique(stellar_type, return_index=True)
            first_v_pec_values = v_pec[first_occurrence_idx]
            type_to_idx = np.searchsorted(unique_types, stellar_type)
            v_pec_i = first_v_pec_values[type_to_idx]
            self.orbit_v_pec_i[f'{orbit_cols_prefix}v_pec_i'][filtered_indices] = v_pec_i


        if end_at is not None and end_at > filtered_data['time'][-1]:
            times = np.array([filtered_data['time'][-1], end_at]) - self._clock_origin_myr
            state = self._integrate_galactic_segment(o, times)[-1]
            o = Orbit(state, ro=RO_KPC, vo=VO_KMS)

        # Return the final phase-space state.
        return o


class OrbitAnalyzer:
    """
    Orbit analyzer for extracting quantities in several coordinate systems.

    Parameters
    ----------
    orbit : galpy.orbit.Orbit
        galpy Orbit object.
    info_orbit : dict
        Position/velocity attributes to extract.
    gp : Galpy object
        Axisymmetric orbit reference used for velocity diagnostics.
    """

    def __init__(
            self,
            orbit: Orbit,
            info_orbit: dict,
            gp,
    ):
        self.x = orbit.x()
        self.y = orbit.y()
        self.z = orbit.z()
        self.rho = orbit.R()
        self.phi = orbit.phi()
        self.vx = orbit.vx()
        self.vy = orbit.vy()
        self.vz = orbit.vz()
        self.vR = orbit.vR()
        self.vT = orbit.vT()

        self.dist = orbit.dist()
        self.v_radial = orbit.vlos()

        if 'velocity' in info_orbit:
            self.v = np.sqrt(self.vx ** 2 + self.vy ** 2 + self.vz ** 2)
            self.v_esc = gp.vesc(R=self.rho / 8, use_physical=False) * 220
            self.v_circ = gp.vcirc(R=self.rho / 8, use_physical=False) * 220
            self.v_pec = np.sqrt(self.vR ** 2 + self.vz ** 2 + (self.vT - self.v_circ) ** 2)

        if 'Galactic' in info_orbit:
            # Spherical quantities.
            self.l = orbit.ll()
            self.b = orbit.bb()
            self.pm_l = orbit.pmll()
            self.pm_b = orbit.pmbb()

            # Cartesian quantities.
            self.helioX = orbit.helioX()
            self.helioY = orbit.helioY()
            self.helioZ = orbit.helioZ()
            self.U = orbit.U()
            self.V = orbit.V()
            self.W = orbit.W()

        if 'ICRS' in info_orbit:
            self.ra = orbit.ra()
            self.dec = orbit.dec()
            self.pm_ra = orbit.pmra()
            self.pm_dec = orbit.pmdec()
