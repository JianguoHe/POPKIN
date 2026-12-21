"""Agama samplers for fixed-radius Galactic birth phase-space conditionals.

The disk sampler evaluates the calibrated qDF at the requested birth radii.
Agama's ``sampleNdim`` also supplies a single-radius reference sampler.
"""

from dataclasses import dataclass
from functools import cached_property
from threading import RLock

import numpy as np

from .birth_radial import WeightedBirthRadialCDF


__all__ = [
    "ConditionalSample",
    "AgamaFixedRadiusSampler",
]


_AGAMA_SAMPLING_LOCK = RLock()


def _set_agama_seed(agama, rng):
    """Seed Agama's process-global generator when a seed is supplied."""
    if rng is None:
        return
    if isinstance(rng, np.random.Generator):
        seed = int(rng.integers(1, np.iinfo(np.int32).max))
    elif isinstance(rng, (int, np.integer)) and not isinstance(rng, (bool, np.bool_)):
        seed = int(rng)
    else:
        raise ValueError("rng must be None, an integer seed, or numpy Generator")
    agama.setRandomSeed(seed)


@dataclass(frozen=True)
class ConditionalSample:
    """Fixed-R samples ``(z, vR, vT, vz)`` and integration diagnostics."""

    values: np.ndarray
    integral: float
    relative_error: float
    evaluations: int


class AgamaFixedRadiusSampler:
    """Sample ``(z, vR, vT, vz)`` conditional on a supplied cylindrical radius.

    It does not choose Galactic components, assign metallicities, compute
    population weights, or sample R. The Agama potential, action finder, and
    distribution function must share the same unit system and potential. An
    optional ``density_weight`` multiplies the DF at each candidate phase-
    space point, for example by a calibrated function of ``L_z``.
    """

    def __init__(self, potential, distribution_function, action_finder, *,
                 ro=8.0, vo=220.0, density_weight=None):
        self.potential = potential
        self.df = distribution_function
        self.action_finder = action_finder
        self.density_weight = density_weight
        self.ro = float(ro)
        self.vo = float(vo)
        if not np.isfinite(self.ro) or self.ro <= 0 or not np.isfinite(self.vo) or self.vo <= 0:
            raise ValueError("ro and vo must be finite and positive")

    def density(self, phase_space):
        """Evaluate the full weighted DF at Cartesian phase-space points."""
        values = np.array(self.df(self.action_finder(phase_space)), dtype=float, copy=True)
        if self.density_weight is not None:
            multiplier = np.asarray(self.density_weight(phase_space), dtype=float)
            if multiplier.shape != values.shape:
                raise ValueError("density_weight must return one multiplier per phase-space sample")
            values *= np.where(np.isfinite(multiplier) & (multiplier > 0.), multiplier, 0.)
        return np.where(np.isfinite(values) & (values > 0.), values, 0.)

    def sample(self, radius_kpc, n, *, z_max_kpc=10.0, velocity_max_kms=300.0,
               z_bounds_kpc=None, vR_bounds_kms=None, vT_bounds_kms=None,
               vz_bounds_kms=None, method=0, rng=None, _height_scale_kpc=None):
        """Draw a batch at one fixed radius.

        ``sampleNdim`` estimates the conditional integral over ``z,vR,vT,vz``.
        Its returned weights are used to estimate the conditional integral; the
        returned points are already draws from the requested distribution.
        """
        try:
            import agama
        except ImportError as exc:
            raise ImportError(
                "Milky Way birth sampling requires Agama; see Installation in README.md."
            ) from exc

        radius_kpc = float(radius_kpc)
        if not np.isfinite(radius_kpc) or radius_kpc <= 0.0:
            raise ValueError("radius_kpc must be finite and positive")
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("n must be a positive integer")
        if (not np.isfinite(z_max_kpc) or z_max_kpc <= 0.0
                or not np.isfinite(velocity_max_kms) or velocity_max_kms <= 0.0):
            raise ValueError("sampling limits must be finite and positive")
        if method not in {0, 4}:
            raise ValueError("method must be Agama sampleNdim method 0 or 4")

        def bounds(value, default, name):
            pair = np.asarray(default if value is None else value, dtype=float)
            if pair.shape != (2,) or not np.all(np.isfinite(pair)) or pair[0] >= pair[1]:
                raise ValueError(f"{name} must be a finite increasing (min, max) pair")
            return pair

        z_bounds_kpc = bounds(z_bounds_kpc, (-z_max_kpc, z_max_kpc), "z_bounds_kpc")
        vR_bounds_kms = bounds(vR_bounds_kms, (-velocity_max_kms, velocity_max_kms), "vR_bounds_kms")
        vT_bounds_kms = bounds(vT_bounds_kms, (-velocity_max_kms, velocity_max_kms), "vT_bounds_kms")
        vz_bounds_kms = bounds(vz_bounds_kms, (-velocity_max_kms, velocity_max_kms), "vz_bounds_kms")

        def conditional_df(points):
            phase_space = np.column_stack((
                np.full(len(points), radius_kpc / self.ro), np.zeros(len(points)), points,
            ))
            return self.density(phase_space)

        lower = np.array([
            z_bounds_kpc[0] / self.ro,
            vR_bounds_kms[0] / self.vo,
            vT_bounds_kms[0] / self.vo,
            vz_bounds_kms[0] / self.vo,
        ])
        upper = np.array([
            z_bounds_kpc[1] / self.ro,
            vR_bounds_kms[1] / self.vo,
            vT_bounds_kms[1] / self.vo,
            vz_bounds_kms[1] / self.vo,
        ])
        if _height_scale_kpc is not None:
            # Resolve thin disks without shrinking the physical height bounds.
            height_scale = _height_scale_kpc / self.ro
            lower[0], upper[0] = np.arcsinh([lower[0] / height_scale, upper[0] / height_scale])

            def sample_density(points):
                physical = points.copy()
                physical[:, 0] = height_scale * np.sinh(points[:, 0])
                return conditional_df(physical) * height_scale * np.cosh(points[:, 0])
        else:
            sample_density = conditional_df

        # Agama's RNG is global to the process. Serializing this section keeps
        # explicit per-call seeds reproducible if callers use threads.
        with _AGAMA_SAMPLING_LOCK:
            _set_agama_seed(agama, rng)
            points, weights, error, evaluations = agama.sampleNdim(
                sample_density, int(n), lower, upper, method=method,
            )
        points = np.asarray(points, dtype=float)
        weights = np.asarray(weights, dtype=float)
        valid = np.all(np.isfinite(points), axis=1) & np.isfinite(weights) & (weights > 0.0)
        points, weights = points[valid], weights[valid]
        if _height_scale_kpc is not None:
            points[:, 0] = height_scale * np.sinh(points[:, 0])
        if len(points) == 0 or weights.sum() <= 0.0:
            raise RuntimeError("Agama returned no positive-weight conditional samples")
        # Methods 0 and 4 already return samples distributed as the target DF.
        # Their weights are integration weights, not a second resampling proposal;
        # resampling them again only creates unnecessary duplicates.
        values = points * np.array([self.ro, self.vo, self.vo, self.vo])
        integral = float(weights.sum())
        return ConditionalSample(
            values=values,
            integral=integral,
            relative_error=float(error / integral),
            evaluations=int(evaluations),
        )


@dataclass
class _DiskPotential:
    """Share the Agama potential and action finder across disk populations."""

    ro: float
    vo: float
    snapshot: tuple[float, tuple[tuple[str, float], ...]] | None = None

    @cached_property
    def model(self):
        import agama
        from galpy.potential import MWPotential2014

        if self.snapshot is None:
            potential, length, speed = _agama_potential(agama, MWPotential2014, self.ro, self.vo)
        else:
            from .potential import RO_KPC, VO_KMS, _background_at_age

            tau, parameters = self.snapshot
            galpy_potential = _background_at_age(tau, dict(parameters))
            potential, length, speed = _agama_potential(
                agama, galpy_potential, RO_KPC, VO_KMS, units_reference=(self.ro, self.vo),
            )
        return potential, length, speed, agama.ActionFinder(potential)

    def __getstate__(self):
        # Agama's C++ objects cannot be pickled. Rebuild lazily after loading.
        return dict(ro=self.ro, vo=self.vo, snapshot=self.snapshot)


class _DiskPhaseSpaceSampler:
    """Draw (z, vR, vT, vz) at the supplied physical radii using the weighted qDF.

    A small pilot fit sets the scales of a broad proposal. Each system gets
    its own candidates and the DF is evaluated at its actual radius. Importance
    resampling followed by independent Metropolis updates approximates the
    conditional draw. No sampled phase-space points are stored or reused.
    """

    _BATCH_SIZE = 4096
    _INITIAL_CANDIDATES = 16
    _BROAD_FRACTION = .12

    def __init__(self, backend, df, pars, support, height_limit, action_weight, seed):
        potential, length, speed, actions = backend.model
        self.backend = backend
        self.parameters = pars
        self.length = length
        self.speed = speed
        self.support = support
        self.height_limit = height_limit
        self.action_weight = action_weight
        self.reference = AgamaFixedRadiusSampler(
            potential, df, actions, ro=length, vo=speed,
            density_weight=action_weight.for_phase_space,
        )
        # These radii tune proposal parameters only. The finer inner spacing
        # resolves the rapid change in the height and azimuthal velocity scales.
        pilot_radii = [.001, .005, .015, .04, .1, .2, .35, .55, .8, 1.1, 1.5, 2., 2.6,
                       3.2, 4., 5., 6.3, 7.6, 9., 10.5, 12., 14., 16., 18., 20., 22.5, 25.]
        self.pilot_radii = np.unique(np.r_[support, np.clip(pilot_radii, *support)])
        self._fit_proposal(np.random.default_rng(seed))

    @cached_property
    def reference(self):
        import agama

        self._check_units(agama)
        potential, length, speed, actions = self.backend.model
        df = _qdf_distribution_function(agama, potential, length, speed,
                                        self.backend.ro, self.parameters)
        return AgamaFixedRadiusSampler(potential, df, actions, ro=length, vo=speed,
                                       density_weight=self.action_weight.for_phase_space)

    def __getstate__(self):
        return {key: value for key, value in vars(self).items() if key != "reference"}

    def _check_units(self, agama):
        if _agama_length_speed(agama, self.backend.ro, self.backend.vo) != (self.length, self.speed):
            raise RuntimeError("Agama units changed after birth sampler preparation; prepare it again")

    def _local_proposal(self, radii):
        """Return a starting proposal and the numerical bounds of the DF."""
        pars = self.parameters
        r = radii / self.length
        midplane = np.column_stack((r, np.zeros((len(r), 2))))
        potential = self.reference.potential
        circular = np.sqrt(np.maximum(0., -r * potential.force(midplane)[:, 0]))
        escape = np.sqrt(-2. * potential.potential(midplane))
        radial = pars["sr"] * np.exp((self.backend.ro - radii) / pars["hsr"]) / self.speed
        vertical = pars["sz"] * np.exp((self.backend.ro - radii) / pars["hsz"]) / self.speed
        midplane[:, 2] = .02 / self.length
        frequency = np.sqrt(np.maximum(1e-10, -potential.force(midplane)[:, 2] / midplane[:, 2]))
        height_scale = np.minimum(np.clip(vertical / frequency, .005 / self.length, 2. / self.length),
                                  self.height_limit / self.length)
        height = np.full(len(r), self.height_limit / self.length)
        radial_limit = np.minimum(8. * radial, escape)
        vertical_limit = np.minimum(8. * vertical, escape)
        lower = np.column_stack((-height, -radial_limit, np.maximum(-escape, circular - 8. * radial),
                                 -vertical_limit))
        upper = np.column_stack((height, radial_limit, np.minimum(escape, circular + 8. * radial),
                                 vertical_limit))
        lag = np.minimum(.65 * circular, radial**2 / (2. * np.maximum(circular, .12))
                         * (.2 + radii / pars["hr"] + 2. * radii / pars["hsr"]))
        center = np.zeros((len(r), 4))
        center[:, 2] = circular - lag
        scales = np.column_stack((height_scale, radial, .71 * radial, vertical))
        return center, scales, lower, upper

    def _fit_proposal(self, rng):
        radii = self.pilot_radii
        raw_center, raw_scales, lower, upper = self._local_proposal(radii)
        center, scales = raw_center.copy(), raw_scales.copy()
        for broad_factor in (2.4, 1.65):
            broad_scales = np.maximum(scales, raw_scales) * broad_factor
            values, weights = self._candidates(radii, lower, upper, center, scales,
                                               raw_center, broad_scales, 2048, rng)
            for j in range(len(radii)):
                positive = weights[j] > 0.
                if np.count_nonzero(positive) < 10:
                    continue
                for axis in range(4):
                    column = values[j, positive, axis]
                    if axis != 2:
                        column = np.abs(column)
                    order = np.argsort(column)
                    cdf = np.cumsum(weights[j, positive][order])
                    cdf /= cdf[-1]
                    if axis == 2:
                        lo, center[j, axis], hi = np.interp([.16, .5, .84], cdf, column[order])
                        width = (hi - lo) / 2.
                    else:
                        width = np.interp(.68, cdf, column[order])
                    scales[j, axis] = np.clip(width, .1 * raw_scales[j, axis], 4. * raw_scales[j, axis])
        self.azimuthal_center = center[:, 2]
        self.proposal_scales = scales

    @staticmethod
    def _proposal_density(values, center, scales):
        x = (values - center[:, None, :]) / scales[:, None, :]
        # Product of four Student t(5) densities. The common constant cancels.
        return np.prod((1. + x*x / 5.)**-3, axis=-1) / scales.prod(axis=1)[:, None]

    def _candidates(self, radii, lower, upper, center, scales, broad_center, broad_scales, count, rng):
        broad = rng.random((len(radii), count, 1)) < self._BROAD_FRACTION
        values = (np.where(broad, broad_center[:, None, :], center[:, None, :])
                  + rng.standard_t(5, (len(radii), count, 4))
                  * np.where(broad, broad_scales[:, None, :], scales[:, None, :]))
        rows, columns = np.nonzero(np.all((values > lower[:, None, :]) & (values < upper[:, None, :]), axis=-1))
        weights = np.zeros((len(radii), count))
        if len(rows):
            proposal = ((1. - self._BROAD_FRACTION) * self._proposal_density(values, center, scales)
                        + self._BROAD_FRACTION * self._proposal_density(values, broad_center, broad_scales))
            points = np.column_stack((radii[rows] / self.length, np.zeros(len(rows)), values[rows, columns]))
            # Both proposal components contribute to the importance weight.
            # Agama evaluates all four coordinates jointly at each exact R.
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                ratios = self.reference.density(points) / proposal[rows, columns]
            weights[rows, columns] = np.where(np.isfinite(ratios), ratios, 0.)
        return values, weights

    @staticmethod
    def _resample(values, weights, rng):
        peak = weights.max(axis=1)
        scaled = weights / np.where(peak > 0., peak, 1.)[:, None]
        cdf = np.cumsum(scaled, axis=1)
        total = cdf[:, -1]
        threshold = np.minimum(rng.random(len(total)) * total, np.nextafter(total, 0.))
        rows = np.arange(len(total))
        columns = np.minimum(np.sum(cdf <= threshold[:, None], axis=1), values.shape[1] - 1)
        ess = total**2 / np.maximum(np.sum(scaled*scaled, axis=1), 1.)
        return values[rows, columns], weights[rows, columns], ess

    def sample(self, radii, *, rng):
        """Return an independent sampling chain for each radius, in input order."""
        import agama

        self._check_units(agama)
        radii = np.asarray(radii, dtype=float)
        # Allow roundoff at the fitted radial CDF endpoints.
        lo, hi = self.support
        if (radii.ndim != 1 or not np.all(np.isfinite(radii))
                or np.any((radii < lo - 1e-10) | (radii > hi + 1e-10))):
            raise ValueError(f"Expected finite birth radii inside {lo:g}–{hi:g} kpc")
        rng = np.random.default_rng(rng)
        result = np.empty((len(radii), 4))
        for first in range(0, len(radii), self._BATCH_SIZE):
            batch = np.clip(radii[first:first + self._BATCH_SIZE], lo, hi)
            result[first:first + len(batch)] = self._sample_batch(batch, rng)
        return result

    def _sample_batch(self, radii, rng):
        raw_center, raw_scales, lower, upper = self._local_proposal(radii)
        center = np.zeros_like(raw_center)
        center[:, 2] = np.interp(radii, self.pilot_radii, self.azimuthal_center)
        scales = np.column_stack([np.interp(radii, self.pilot_radii, width)
                                  for width in self.proposal_scales.T])
        scales[:, 0] = np.minimum(scales[:, 0], self.height_limit / self.length)
        broad_scales = np.maximum(raw_scales, scales) * 1.65

        def candidates(rows, count):
            return self._candidates(radii[rows], lower[rows], upper[rows], center[rows], scales[rows],
                                    raw_center[rows], broad_scales[rows], count, rng)

        all_rows = slice(None)
        values, weights = candidates(all_rows, self._INITIAL_CANDIDATES + 4)
        point, score, ess = self._resample(values[:, :self._INITIAL_CANDIDATES],
                                            weights[:, :self._INITIAL_CANDIDATES], rng)
        # A few rows can have negligible overlap with the proposal, especially
        # for custom qDFs. Give those radii more candidates before refinement.
        weak = ess < 2.
        if np.any(weak):
            extra, extra_weights = candidates(weak, 48)
            point[weak], score[weak], ess[weak] = self._resample(
                np.concatenate((values[weak, :self._INITIAL_CANDIDATES], extra), axis=1),
                np.concatenate((weights[weak, :self._INITIAL_CANDIDATES], extra_weights), axis=1), rng,
            )

        def refine(rows, proposals, ratios):
            current, current_score = point[rows], score[rows]
            for proposal, ratio in zip(proposals.swapaxes(0, 1), ratios.T, strict=True):
                accept = rng.random(len(current_score)) * current_score < ratio
                current[accept], current_score[accept] = proposal[accept], ratio[accept]
            point[rows] = current

        refine(all_rows, values[:, self._INITIAL_CANDIDATES:], weights[:, self._INITIAL_CANDIDATES:])
        # The very central region has sharper velocity tails than the rest of the disk.
        extra_updates = (radii < .01) | weak
        if np.any(extra_updates):
            refine(extra_updates, *candidates(extra_updates, 8))

        units = np.array([self.length, self.speed, self.speed, self.speed])
        result = point * units
        # A degenerate importance sample is unsafe even if its best DF is positive.
        # Integrate and draw separately at that exact R, without using a neighbor.
        for row in np.flatnonzero(ess < 2.):
            bounds = dict(zip(("z_bounds_kpc", "vR_bounds_kms", "vT_bounds_kms", "vz_bounds_kms"),
                              np.stack((lower[row] * units, upper[row] * units), axis=1), strict=True))
            try:
                draws = self.reference.sample(
                    radii[row], 128, rng=rng, _height_scale_kpc=scales[row, 0] * self.length, **bounds,
                ).values
                result[row] = draws[rng.integers(len(draws))]
            except RuntimeError as exc:
                raise RuntimeError(f"Could not draw from the weighted disk qDF at R={radii[row]:g} kpc") from exc
        return result


# Milky Way disk qDF calibration.

_ACTION_WEIGHT_KNOTS_KPC = np.asarray(
    [0.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 17.0, 25.0, 64.0],
    dtype=float,
)
_ACTION_INITIAL_SAMPLE_COUNTS = {"low_alpha_disk": 50_000, "high_alpha_disk": 100_000}
_ACTION_MAX_SAMPLE_COUNT = 400_000
_ACTION_MASS_TOLERANCE = .01
_ACTION_CALIBRATION_RADIAL_GRID_SIZE = 16_001
_ACTION_RADIAL_CDF_BINS = 2_048


def _agama_length_speed(agama, ro, vo):
    units = agama.getUnits()
    length, speed = units.get("length", ro), units.get("velocity", vo)
    return float(getattr(length, "value", length)), float(getattr(speed, "value", speed))


def _agama_potential(agama, galpy_potential, ro, vo, *, units_reference=None):
    """Convert MWPotential2014 or its frozen growth components to Agama."""
    from galpy.potential import MiyamotoNagaiPotential, NFWPotential, PowerSphericalPotentialwCutoff, evaluateRforces

    length, speed = _agama_length_speed(agama, *(units_reference or (ro, vo)))
    l, v = ro / length, vo / speed
    G = float(getattr(agama.G, "value", agama.G))
    force_scale = v**2 / l
    normalized = []
    if isinstance(galpy_potential, (PowerSphericalPotentialwCutoff, MiyamotoNagaiPotential, NFWPotential)):
        galpy_potential = (galpy_potential,)
    for part in galpy_potential:
        if isinstance(part, PowerSphericalPotentialwCutoff):
            amplitude = "densityNorm"
            spec = dict(type="Spheroid", gamma=part.alpha, beta=part.alpha, scaleRadius=l,
                        outerCutoffRadius=part.rc * l, cutoffStrength=2)
        elif isinstance(part, MiyamotoNagaiPotential):
            amplitude = "mass"
            spec = dict(type="MiyamotoNagai", scaleRadius=part._a * l, scaleHeight=part._b * l)
        elif isinstance(part, NFWPotential):
            amplitude = "mass"
            spec = dict(type="NFW", scaleRadius=part.a * l)
        else:
            raise TypeError(f"Unsupported Milky Way birth potential component: {type(part).__name__}")
        value = v**2 * l / G / (l**3 if amplitude == "densityNorm" else 1.0)
        probe = agama.Potential(**spec, **{amplitude: value})
        force = probe.force(l, 0.0, 0.0)[0]
        target = float(evaluateRforces(part, 1.0, 0.0, use_physical=False)) * force_scale
        normalized.append({**spec, amplitude: value * target / force})
    return agama.Potential(*normalized), length, speed


@dataclass(frozen=True)
class _GuidingRadiusWeight:
    """Map internal angular momentum to the fitted qDF multiplier W(R_g)."""

    circular_momenta: np.ndarray
    circular_radii_kpc: np.ndarray
    knots_kpc: np.ndarray
    values: np.ndarray

    def guiding_radius(self, angular_momentum):
        return np.interp(
            np.asarray(angular_momentum, dtype=float),
            self.circular_momenta,
            self.circular_radii_kpc,
            left=self.circular_radii_kpc[0],
            right=self.circular_radii_kpc[-1],
        )

    def at_angular_momentum(self, angular_momentum):
        rg = self.guiding_radius(angular_momentum)
        return np.interp(rg, self.knots_kpc, self.values)

    def for_phase_space(self, phase_space):
        # The caller evaluates the axisymmetric DF at y=0, so Lz = x*vy.
        angular_momentum = phase_space[:, 0] * phase_space[:, 4]
        return self.at_angular_momentum(angular_momentum)


def _guiding_radius_mapper(potential, length):
    """Build the circular-orbit Lz(R_g) inversion in Agama's internal units."""
    radii_kpc = np.linspace(
        1e-4, _ACTION_WEIGHT_KNOTS_KPC[-1], _ACTION_CALIBRATION_RADIAL_GRID_SIZE,
    )
    radii_internal = radii_kpc / length
    points = np.column_stack((radii_internal, np.zeros((len(radii_internal), 2))))
    force = np.asarray(potential.force(points), dtype=float)
    circular_speed = np.sqrt(np.maximum(0.0, -radii_internal * force[:, 0]))
    circular_momenta = radii_internal * circular_speed
    keep = np.isfinite(circular_momenta) & np.isfinite(radii_kpc)
    circular_momenta = circular_momenta[keep]
    radii_kpc = radii_kpc[keep]
    if (len(circular_momenta) < 2 or np.any(np.diff(circular_momenta) <= 0.0)):
        raise RuntimeError("The adopted potential does not provide an invertible circular Lz(R_g) curve")
    return _GuidingRadiusWeight(
        circular_momenta=circular_momenta,
        circular_radii_kpc=radii_kpc,
        knots_kpc=_ACTION_WEIGHT_KNOTS_KPC.copy(),
        values=np.ones_like(_ACTION_WEIGHT_KNOTS_KPC),
    )


def _qdf_distribution_function(agama, potential, length, speed, ro, pars):
    sigmar0 = pars["sr"] * np.exp(ro / pars["hsr"]) / speed
    sigmaz0 = pars["sz"] * np.exp(ro / pars["hsz"]) / speed
    if not (np.isfinite(sigmar0) and np.isfinite(sigmaz0)):
        raise ValueError("qDF dispersions and scale lengths give nonfinite central dispersions")
    return agama.DistributionFunction(
        type="QuasiIsothermal", potential=potential, mass=1.0,
        Rdisk=pars["hr"] / length,
        sigmar0=sigmar0, sigmaz0=sigmaz0,
        Rsigmar=pars["hsr"] / length, Rsigmaz=pars["hsz"] / length,
    )


def _fit_guiding_radius_weights(agama, potential, distribution_function, length,
                                target_profile, seed, *, sequence):
    """Fit W(R_g) and build the radial CDF from one accepted global qDF draw."""
    from scipy.optimize import lsq_linear

    mapper = _guiding_radius_mapper(potential, length)
    model = agama.GalaxyModel(potential=potential, df=distribution_function)
    total_mass = float(distribution_function.totalMass())
    if not np.isfinite(total_mass) or total_mass <= 0.:
        raise RuntimeError(f"The {sequence} qDF has invalid total mass: {total_mass:g}")

    lower, upper = target_profile.support
    radial_edges = target_profile.edges
    target = target_profile.weights
    # A good total mass alone does not establish coverage of each target ring.
    required = np.where(target >= .01, 50, (target > 0.).astype(int))
    sample_count = _ACTION_INITIAL_SAMPLE_COUNTS[sequence]
    attempts = []
    while True:
        with _AGAMA_SAMPLING_LOCK:
            agama.setRandomSeed(int(seed))
            phase_space, sample_masses = model.sample(sample_count)
        mass_ratio = float(np.sum(sample_masses) / total_mass)
        attempts.append((sample_count, mass_ratio))
        if abs(mass_ratio - 1.) <= _ACTION_MASS_TOLERANCE and np.all(np.isfinite(phase_space)):
            radius_kpc = np.hypot(phase_space[:, 0], phase_space[:, 1]) * length
            in_support = (radius_kpc >= lower) & (radius_kpc < upper)
            radius = radius_kpc[in_support]
            ring = np.searchsorted(radial_edges[1:], radius, side="right")
            counts = np.bincount(ring, minlength=len(target))
            if len(radius) >= 1_000 and np.all(counts >= required):
                x, y, _, vx, vy, _ = phase_space[in_support].T
                guiding_radius = mapper.guiding_radius(x * vy - y * vx)
                break
            issue = (f"radial coverage too low with {len(radius):,} samples inside support; "
                     f"annulus counts {counts.tolist()}, required {required.tolist()}")
        else:
            issue = f"sampled-to-total qDF mass ratio {mass_ratio:.6g} or nonfinite phase space"
        if sample_count == _ACTION_MAX_SAMPLE_COUNT:
            raise RuntimeError(f"Inadequate {sequence} global qDF sample at {sample_count:,} points: {issue}")
        # A deficient Agama draw may miss a region. Discard it and retry using
        # a larger batch so it cannot distort the fitted radial distribution.
        sample_count = min(sample_count * 2, _ACTION_MAX_SAMPLE_COUNT)

    knot_count = len(_ACTION_WEIGHT_KNOTS_KPC)
    identity = np.eye(knot_count)
    basis = np.column_stack([
        np.interp(guiding_radius, _ACTION_WEIGHT_KNOTS_KPC, identity[:, index])
        for index in range(knot_count)
    ])
    design = np.zeros((len(target), knot_count), dtype=float)
    for index in range(len(target)):
        rows = ring == index
        if np.any(rows):
            design[index] = basis[rows].sum(axis=0) / len(radius)

    second_difference = np.diff(identity, n=2, axis=0)
    matrix = np.vstack((design, 1e-3 * second_difference, 1e-4 * identity))
    vector = np.r_[target, np.zeros(len(second_difference)), 1e-4 * np.ones(knot_count)]
    solution = lsq_linear(matrix, vector, bounds=(1e-4, np.inf))
    if not solution.success or np.any(~np.isfinite(solution.x)):
        raise RuntimeError(f"Failed to fit guiding-radius qDF weights: {solution.message}")

    action_weight = _GuidingRadiusWeight(
        circular_momenta=mapper.circular_momenta,
        circular_radii_kpc=mapper.circular_radii_kpc,
        knots_kpc=_ACTION_WEIGHT_KNOTS_KPC.copy(),
        values=np.asarray(solution.x, dtype=float),
    )

    weights = np.interp(guiding_radius, action_weight.knots_kpc, action_weight.values)
    weighted_profile = WeightedBirthRadialCDF(radius, weights, target_profile.support,
                                              bins=_ACTION_RADIAL_CDF_BINS)
    predicted_cumulative = weighted_profile.cdf(radial_edges[1:])
    diagnostics = {
        "max_cdf_error": float(np.max(np.abs(predicted_cumulative - np.cumsum(target)))),
        "effective_sample_size": float(weights.sum()**2 / np.dot(weights, weights)),
        "samples_inside_support": len(radius),
        "sample_attempts": tuple(attempts),
        "weights_at_knots": action_weight.values.copy(),
    }
    return action_weight, weighted_profile, diagnostics


def _derived_seed(seed, offset):
    return int((int(seed) - 1 + int(offset)) % (2**31 - 1)) + 1


def _calibration_settings(sequence):
    return (tuple(_ACTION_WEIGHT_KNOTS_KPC), _ACTION_INITIAL_SAMPLE_COUNTS[sequence],
            _ACTION_MAX_SAMPLE_COUNT, _ACTION_MASS_TOLERANCE,
            _ACTION_CALIBRATION_RADIAL_GRID_SIZE, _ACTION_RADIAL_CDF_BINS)
