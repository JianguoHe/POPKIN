"""Position and velocity sampler for the lowered-isothermal bulge tracer."""

from collections import OrderedDict
from threading import RLock
import warnings

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.special import erf


_CACHE_LOCK = RLock()
_CACHE_SIZE = 16
_SAMPLE_BATCH_SIZE = 50_000


def _inverse_linear_cdf(x, density, area, u):
    target = np.asarray(u) * area[-1]
    cell = np.clip(np.searchsorted(area, target, side="right") - 1, 0, len(x) - 2)
    dx = x[cell + 1] - x[cell]
    y0 = density[cell]
    slope = (density[cell + 1] - y0) / dx
    mass = np.maximum(0.0, target - area[cell])
    root = np.sqrt(np.maximum(0.0, y0 * y0 + 2.0 * slope * mass))
    offset = np.divide(2.0 * mass, y0 + root, out=np.zeros_like(mass), where=y0 + root > 0)
    return x[cell] + np.clip(offset, 0.0, dx)


def _inverse_linear_cdf_rows(x, density, u):
    widths = np.diff(x, axis=1)
    areas = np.concatenate((np.zeros((density.shape[0], 1)),
                            np.cumsum(0.5 * (density[:, :-1] + density[:, 1:]) * widths,
                                      axis=1)), axis=1)
    total = areas[:, -1]
    if np.any(~np.isfinite(total)) or np.any(total <= 0):
        raise ValueError("No probability in one or more bulge conditionals")
    target = np.asarray(u) * total
    cell = np.sum(target[:, None] >= areas[:, 1:], axis=1)
    cell = np.clip(cell, 0, density.shape[1] - 2)
    rows = np.arange(density.shape[0])
    dx = widths[rows, cell]
    y0 = density[rows, cell]
    slope = (density[rows, cell + 1] - y0) / dx
    mass = np.maximum(0.0, target - areas[rows, cell])
    root = np.sqrt(np.maximum(0.0, y0 * y0 + 2.0 * slope * mass))
    offset = np.divide(2.0 * mass, y0 + root, out=np.zeros_like(mass), where=y0 + root > 0)
    return x[rows, cell] + np.clip(offset, 0.0, dx)


class _BulgeSpatialTable:
    def __init__(self, tracer, R_max, z_max, grid, ngl):
        self.tracer = tracer
        self.R = R_max * np.linspace(0.0, 1.0, grid[0]) ** 1.5
        if tracer.cutoff_radius < R_max:
            self.R = np.unique(np.append(self.R, tracer.cutoff_radius))
        self.z = z_max * np.sinh(5.0 * np.linspace(0.0, 1.0, grid[1])) / np.sinh(5.0)
        radius, height = np.meshgrid(self.R, self.z, indexing="ij")
        rho = tracer.density(np.maximum(radius, 1e-3), height, ngl)
        if not np.all(np.isfinite(rho)) or np.any(rho < 0):
            raise ValueError("Bulge density table contains nonfinite or negative values")
        self.rho = rho
        from scipy.optimize import brentq

        self.z_cut = np.empty_like(self.R)
        for i, radius_value in enumerate(self.R):
            at_plane = float(tracer.raw_relative_potential(radius_value, 0.0))
            at_edge = float(tracer.raw_relative_potential(radius_value, z_max))
            if at_plane <= 0:
                self.z_cut[i] = 0.0
            elif at_edge >= 0:
                self.z_cut[i] = z_max
            else:
                self.z_cut[i] = brentq(
                    lambda zz: float(tracer.raw_relative_potential(radius_value, zz)),
                    0.0, z_max,
                )
        self.radial = self.R * np.trapezoid(rho, self.z, axis=1)
        self._radial_area = cumulative_trapezoid(self.radial, self.R, initial=0.0)
        norm = self._radial_area[-1]
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Bulge DF has no probability within the requested birth domain")

    def radial_ppf(self, probability):
        return _inverse_linear_cdf(self.R, self.radial, self._radial_area, probability)

    def radial_cdf(self, radius):
        radius = np.clip(radius, self.R[0], self.R[-1])
        index = np.clip(np.searchsorted(self.R, radius, side="right") - 1, 0, len(self.R) - 2)
        offset = radius - self.R[index]
        slope = np.diff(self.radial)[index] / np.diff(self.R)[index]
        area = self._radial_area[index] + offset * (self.radial[index] + 0.5 * slope * offset)
        return np.clip(area / self._radial_area[-1], 0., 1.)

    def sample(self, n, rng, R=None):
        if n <= _SAMPLE_BATCH_SIZE:
            return self._sample_batch(n, rng, R)
        result = np.empty((n, 6))
        fixed_radius = None if R is None else np.broadcast_to(R, (n,))
        for start in range(0, n, _SAMPLE_BATCH_SIZE):
            stop = min(start + _SAMPLE_BATCH_SIZE, n)
            result[start:stop] = self._sample_batch(
                stop - start, rng, None if fixed_radius is None else fixed_radius[start:stop],
            )
        return result

    def _sample_batch(self, n, rng, R):
        if R is None:
            R = self.radial_ppf(rng.random(n))
        else:
            R = np.broadcast_to(R, (n,)).copy()
        cell = np.clip(np.searchsorted(self.R, R) - 1, 0, len(self.R) - 2)
        fraction = (R - self.R[cell]) / (self.R[cell + 1] - self.R[cell])
        profile = ((1.0 - fraction[:, None]) * self.R[cell, None] * self.rho[cell]
                   + fraction[:, None] * self.R[cell + 1, None] * self.rho[cell + 1])
        z_nodes = np.broadcast_to(self.z, profile.shape)
        upper = np.interp(R, self.R, self.z_cut)
        profile = np.where(self.z[None, :] < upper[:, None], profile, 0.0)
        z_nodes = np.minimum(z_nodes, upper[:, None])
        height = _inverse_linear_cdf_rows(z_nodes, profile, rng.random(n))
        height *= rng.choice((-1.0, 1.0), size=n)
        velocity = self.tracer.sample_velocities(R, height, rng)
        return np.column_stack((R, height, rng.uniform(-np.pi, np.pi, n), velocity))


class _LoweredIsothermalBulge:
    """Isotropic lowered-isothermal f(E) tracer in a static axisymmetric potential."""

    def __init__(self, potential, ro, vo, parameters):
        from galpy.potential import evaluatePotentials

        self.potential, self.ro, self.vo = potential, ro, vo
        self.sigma = parameters["sigma"]
        self.cutoff_radius = parameters["cutoff_radius"]
        self.energy_cut = float(evaluatePotentials(
            potential, self.cutoff_radius / ro, 0.0, use_physical=False,
        ))

    def raw_relative_potential(self, R, z):
        from galpy.potential import evaluatePotentials

        at_origin = np.ndim(R) == 0 and np.ndim(z) == 0 and R == 0 and z == 0
        if at_origin:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="invalid value encountered in scalar divide",
                                        category=RuntimeWarning)
                phi = evaluatePotentials(self.potential, 0.0, 0.0, use_physical=False)
        else:
            phi = evaluatePotentials(self.potential, R / self.ro, z / self.ro,
                                     use_physical=False)
        return (self.energy_cut - phi) * (self.vo / self.sigma)**2

    def relative_potential(self, R, z):
        return np.maximum(0.0, self.raw_relative_potential(R, z))

    def density(self, R, z, ngl):
        del ngl
        W = np.asarray(self.relative_potential(R, z), dtype=float)
        root = np.sqrt(W)
        density = np.exp(W) * erf(root) - 2.0 / np.sqrt(np.pi) * root * (1.0 + 2.0 * W / 3.0)
        small = W < 1e-3
        density[small] = (8.0 / (15.0 * np.sqrt(np.pi)) * W[small]**2.5
                          * (1.0 + 2.0 * W[small] / 7.0 + 4.0 * W[small]**2 / 63.0))
        return np.maximum(0.0, density)

    def sample_velocities(self, R, z, rng):
        W = np.asarray(self.relative_potential(R, z), dtype=float)
        if np.any(W <= 0):
            raise ValueError("Sampled position is outside the bulge's energy cutoff")
        result = np.empty((W.size, 3))
        pending = np.arange(W.size)
        while pending.size:
            local_W = W[pending]
            low = local_W < 1.0
            proposal = np.empty((pending.size, 3))
            if np.any(low):
                direction = rng.normal(size=(int(low.sum()), 3))
                direction /= np.linalg.norm(direction, axis=1)[:, None]
                speed = np.sqrt(2.0 * local_W[low]) * rng.random(int(low.sum())) ** (1.0 / 3.0)
                proposal[low] = direction * speed[:, None]
            if np.any(~low):
                proposal[~low] = rng.normal(size=(int((~low).sum()), 3))
            energy = np.einsum("ij,ij->i", proposal, proposal) / 2.0
            accepted_energy = energy < local_W
            acceptance = np.zeros_like(local_W)
            if np.any(low):
                w, e = local_W[low], energy[low]
                acceptance[low] = np.expm1(w - e) / np.expm1(w)
            if np.any(~low):
                w, e = local_W[~low], energy[~low]
                acceptance[~low] = -np.expm1(-(w - e)) / -np.expm1(-w)
            accepted = accepted_energy & (rng.random(pending.size) < acceptance)
            result[pending[accepted]] = proposal[accepted] * self.sigma
            pending = pending[~accepted]
        return result


def _validate_potential(potential, ro, vo):
    from galpy.potential import flatten

    flattened = flatten(potential)
    if hasattr(flattened, "_potlist"):
        parts = list(flattened._potlist)
    elif isinstance(flattened, list):
        parts = list(flattened)
    else:
        parts = [flattened]
    expanded = []
    while parts:
        part = parts.pop()
        if hasattr(part, "_potlist"):
            parts.extend(part._potlist)
        else:
            expanded.append(part)
    if not expanded:
        raise ValueError("potential cannot be empty")
    for part in expanded:
        if getattr(part, "isNonAxi", False) or getattr(part, "isDissipative", False):
            raise ValueError("Birth DFs require a frozen axisymmetric conservative potential")
        if hasattr(part, "_A") or getattr(part, "_tgrid", None) is not None:
            raise ValueError("Pass a static snapshot through potential_at_tau, not a time-dependent wrapper")
        for field, scale in (("ro", ro), ("vo", vo)):
            if getattr(part, f"_{field}Set", False) and not np.isclose(getattr(part, f"_{field}"), scale):
                raise ValueError(f"potential {field} does not match the sampler's {field}")
    return tuple(id(part) for part in expanded)


def _get_bulge_table(galaxy, potential, options):
    ro, vo, R_max, z_max, grid, ngl, parameters = options
    key = (_validate_potential(potential, ro, vo), tuple(sorted(parameters.items())),
           ro, vo, R_max, z_max, grid, ngl)
    with _CACHE_LOCK:
        cache = getattr(galaxy, "_bulge_tables", None)
        if cache is None:
            cache = galaxy._bulge_tables = OrderedDict()
        if key not in cache:
            tracer = _LoweredIsothermalBulge(potential, ro, vo, parameters)
            cache[key] = _BulgeSpatialTable(tracer, R_max, z_max, grid, ngl)
            if len(cache) > _CACHE_SIZE:
                cache.popitem(last=False)
        cache.move_to_end(key)
        return cache[key]
