"""Birth sampling for the Milky Way's overlapping alpha-sequence model.

The components carry their own star-formation histories. Empirical age-window
ring fractions calibrate action-based qDFs with guiding-radius weights; the
same calibrated qDF supplies the disk radial CDF and the phase-space draws
at each sampled radius. The youngest low-alpha window uses a Gaussian at fixed radius.
Older windows join tabulated [M/H] marginals to radius with a Gaussian copula.
"""

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real

import numpy as np
from scipy.special import ndtri, roots_legendre

from popkin.config import controls_default

from .agama_sampling import (
    _DiskPhaseSpaceSampler, _DiskPotential, _GuidingRadiusWeight, _agama_length_speed,
    _calibration_settings, _derived_seed, _fit_guiding_radius_weights,
    _qdf_distribution_function,
)
from .birth_chemistry import (
    SOLAR_Z, MetallicityMarginal, YoungDiskMetallicity, _copula_for_radial_cdf,
    _normal_interval, metallicity_marginal,
)
from .component import BULGE_DONOR_AGES_GYR, BULGE_DONOR_DISK_EPOCH, BULGE_DONOR_SEQUENCE
from .birth_radial import DiskBirthRadialProfile, WeightedBirthRadialCDF
from .bulge_sampling import _get_bulge_table


_LOW_ALPHA_EPOCHS = tuple(controls_default.milky_way_disk_qdf_parameters["low_alpha_disk"])
_HIGH_ALPHA_EPOCHS = tuple(controls_default.milky_way_disk_qdf_parameters["high_alpha_disk"])
_HIGH_ALPHA_KEY_OFFSET = len(_LOW_ALPHA_EPOCHS)
_QDF_EPOCHS = {
    "low_alpha_disk": _LOW_ALPHA_EPOCHS,
    "high_alpha_disk": _HIGH_ALPHA_EPOCHS,
}
_YOUNG_EPOCH = (0., 1.)
_QDF_KEYS = {"hr", "sr", "sz", "hsr", "hsz"}
BIRTH_COORDINATE_COLUMNS = (
    "ini_x", "ini_y", "ini_z", "ini_rho", "ini_phi", "ini_dist", "ini_vR", "ini_vT", "ini_vz",
)
_DISK_R_MIN = 0.001  # kpc; avoid the cylindrical singularity in action calculations
_SUN_HEIGHT_KPC = 0.0208
_DONOR_KEY = _HIGH_ALPHA_KEY_OFFSET + _HIGH_ALPHA_EPOCHS.index(BULGE_DONOR_DISK_EPOCH)


class _DonorRadialCDF:
    """Use the qDF shape inside each annulus and exact input masses at its edges."""

    def __init__(self, target, calibrated=None):
        self.profile = target if calibrated is None else calibrated
        lo, hi = target.support
        edges = np.r_[lo, target.edges[(target.edges > lo) & (target.edges < hi)], hi]
        self.target_q = target.cdf(edges)
        self.model_q = self.profile.cdf(edges)
        if np.any(np.diff(self.target_q) <= 0.) or np.any(np.diff(self.model_q) <= 0.):
            raise ValueError("The donor qDF and target must populate every donor annulus")

    def cdf(self, radius):
        return np.interp(self.profile.cdf(radius), self.model_q, self.target_q)

    def ppf(self, probability):
        return self.profile.ppf(np.interp(probability, self.target_q, self.model_q))


class _BulgeTransfer:
    """Tag births by physical annulus, conserving the parent mass in each one."""

    def __init__(self, parent, bulge, eta, edges):
        self.edges = np.unique(np.r_[edges, bulge.tracer.cutoff_radius])
        self.parent = parent
        self.parent_q = parent.cdf(self.edges)
        self.bulge_q = bulge.radial_cdf(self.edges)
        parent_mass = np.diff(self.parent_q)
        bulge_mass = np.diff(self.bulge_q)
        has_bulge = bulge_mass > 0.
        capacity = np.divide(parent_mass, bulge_mass, where=has_bulge,
                             out=np.full_like(parent_mass, np.inf))
        limiting = int(np.argmin(capacity))
        if eta > capacity[limiting] + 1e-12:
            lo, hi = self.edges[limiting:limiting + 2]
            raise ValueError(f"bulge_transfer_fraction={eta:g} exceeds the maximum "
                             f"{capacity[limiting]:.6f} allowed by the {lo:g}–{hi:g} kpc annulus")
        self.take = np.minimum(1., np.divide(eta * bulge_mass, parent_mass, where=parent_mass > 0.,
                                            out=np.zeros_like(parent_mass)))
        self.eta = eta

    def ring(self, radius):
        return np.clip(np.searchsorted(self.edges, radius, side="right") - 1, 0, len(self.take) - 1)

    def metallicity_fractions(self, marginal, bounds):
        """Return the selected MDF fractions of the disk and bulge separately."""
        v0, v1 = marginal.cdf(bounds)
        mass = v1 - v0
        if mass <= 0. or mass == 1.:
            return mass, mass
        # Integrate the annular transfer probability conditional on the parent
        # metallicity percentile, after restricting that percentile to the Z cut.
        nodes, weights = roots_legendre(128)
        score = ndtri(np.clip(v0 + mass * (nodes + 1.) / 2., np.finfo(float).tiny,
                              np.nextafter(1., 0.)))
        q = ndtri(self.parent_q)[None, :]
        conditional = (q - marginal.rho * score[:, None]) / np.sqrt(1. - marginal.rho**2)
        _, probabilities = _normal_interval(conditional[:, :-1], conditional[:, 1:])
        # Zero-width annuli at the edge of the support have no probability.
        probabilities[:, np.diff(self.parent_q) <= 0.] = 0.
        bulge_mass = mass * ((weights / 2.) @ (probabilities @ self.take))
        bulge_mass = np.clip(bulge_mass, max(0., mass - (1. - self.eta)), min(mass, self.eta))
        return ((mass - bulge_mass) / (1. - self.eta) if self.eta < 1. else 0.,
                bulge_mass / self.eta)

    def select(self, rings, rng, stratified):
        if not stratified:
            return rng.random(len(rings)) < self.take[rings]
        selected = np.zeros(len(rings), dtype=bool)
        for ring in np.unique(rings):
            candidates = np.flatnonzero(rings == ring)
            count = int(self.take[ring] * len(candidates) + rng.random())
            if count:
                selected[rng.choice(candidates, count, replace=False)] = True
        return selected


def _parameter_block(block):
    if not isinstance(block, Mapping) or set(block) - _QDF_KEYS:
        raise ValueError(f"qDF parameters must contain only {sorted(_QDF_KEYS)}")
    result = dict(block)
    for key, value in result.items():
        if (not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
                or not np.isfinite(value) or value <= 0):
            raise ValueError(f"qDF parameter {key} must be finite and positive")
        result[key] = float(value)
    return result


def _disk_parameters(overrides):
    """Merge user qDF overrides with defaults, without coupling to the SFH."""
    defaults = controls_default.milky_way_disk_qdf_parameters
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, Mapping) or set(overrides) - set(_QDF_EPOCHS):
        raise ValueError("qdf_parameters keys must be low_alpha_disk or high_alpha_disk")

    entries = []
    for sequence, epochs in _QDF_EPOCHS.items():
        sequence_defaults = defaults.get(sequence)
        if not isinstance(sequence_defaults, Mapping) or set(sequence_defaults) != set(epochs):
            raise ValueError(f"Default {sequence} qDF parameters must define {epochs}")
        sequence_overrides = overrides.get(sequence, {})
        if not isinstance(sequence_overrides, Mapping) or set(sequence_overrides) - set(epochs):
            raise ValueError(f"{sequence} overrides must use configured age-window keys")

        for index, epoch in enumerate(epochs):
            override = _parameter_block(sequence_overrides.get(epoch, {}))
            parameters = _parameter_block({**sequence_defaults[epoch], **override})
            # hr is the radial scale of the base qDF. A fitted guiding-radius
            # weight later calibrates its physical-radius annular probabilities.
            if missing := _QDF_KEYS - parameters.keys():
                raise ValueError(f"Missing qDF parameters for {sequence} in {epoch}: {sorted(missing)}")
            key = index if sequence == "low_alpha_disk" else _HIGH_ALPHA_KEY_OFFSET + index
            entries.append((key, sequence, epoch, parameters))
    return entries


@dataclass(frozen=True)
class _PreparedDisk:
    cache_key: tuple
    phase_space: _DiskPhaseSpaceSampler
    radial_profile: WeightedBirthRadialCDF
    action_weight: _GuidingRadiusWeight
    diagnostics: dict


@dataclass(frozen=True)
class _PreparedBirthSampler:
    disks: dict[int, _PreparedDisk]
    bulge: object | None
    ro: float
    donor_profile: _DonorRadialCDF | None = None
    transfer: _BulgeTransfer | None = None
    disk_marginals: dict[int, MetallicityMarginal] = field(default_factory=dict)


def _prepare_birth_sampler(galaxy, *, R_max, z_max, ro, vo,
                           qdf_parameters, bulge_parameters, bulge_spatial_grid, seed,
                           enable_evolving_background=False, evolving_background_parameters=None):
    """Calibrate each disk qDF and prepare its conditional sampler and the bulge table."""
    if not all(np.isfinite(v) and v > 0 for v in (R_max, z_max, ro, vo)):
        raise ValueError("R_max, z_max, ro and vo must be finite and positive")
    if not _DISK_R_MIN < R_max <= controls_default.milky_way_birth_radius_edges_kpc[-1]:
        raise ValueError(f"Agama requires {_DISK_R_MIN} < R_max <= 25 kpc")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or not 0 < seed < 2**31 - 100_000:
        raise ValueError("seed must be a positive integer below 2**31 - 100000")
    bulge_grid = tuple(bulge_spatial_grid)
    if len(bulge_grid) != 2 or any(not isinstance(v, (int, np.integer)) or v < 8 for v in bulge_grid):
        raise ValueError("bulge_spatial_grid must contain two integers >= 8")
    bulge_defaults = controls_default.milky_way_bulge_parameters
    bulge_overrides = {} if bulge_parameters is None else bulge_parameters
    if not isinstance(bulge_overrides, Mapping):
        raise ValueError("bulge_parameters must be a parameter dictionary")
    bulge_pars = {**bulge_defaults, **bulge_overrides}
    if set(bulge_pars) != {"sigma", "cutoff_radius"} or any(
            not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
            or not np.isfinite(value) or value <= 0 for value in bulge_pars.values()):
        raise ValueError("bulge_parameters require positive sigma and cutoff_radius")

    specs = _disk_parameters(qdf_parameters)
    previous = galaxy._birth_sampler
    prepared_by_signature = {} if previous is None else {
        disk.cache_key: disk for disk in previous.disks.values()
    }
    disks = {}
    try:
        import agama
    except ImportError as exc:
        raise ImportError(
            "Milky Way birth sampling requires Agama; see Installation in README.md."
        ) from exc
    history = None
    if enable_evolving_background:
        from .potential import _background_parameters

        history = tuple(sorted(_background_parameters(evolving_background_parameters).items()))
    backends = {}
    units = _agama_length_speed(agama, ro, vo)
    radial_edges = controls_default.milky_way_birth_radius_edges_kpc
    radial_defaults = controls_default.milky_way_birth_radial_fractions

    donor_fractions = radial_defaults[BULGE_DONOR_SEQUENCE][BULGE_DONOR_DISK_EPOCH]
    if galaxy.bulge.formed_mass > 0:
        extent = max(radial_edges[np.flatnonzero(donor_fractions)[-1] + 1], bulge_pars["cutoff_radius"])
        if R_max < extent:
            raise ValueError(f"The bulge transfer requires R_max >= {extent:g} kpc to cover both birth profiles")

    donor_target = None
    for key, sequence, epoch, pars in specs:
        fractions = radial_defaults[sequence].get(epoch)
        if fractions is None:
            raise ValueError(f"Missing birth-radius fractions for {sequence} in {epoch}")
        try:
            target_profile = DiskBirthRadialProfile(
                radial_edges, fractions, pars["hr"], r_max=R_max, r_min=_DISK_R_MIN,
            )
        except ValueError as exc:
            if "No birth-radius probability" in str(exc):
                continue
            raise
        span = target_profile.support
        if key == _DONOR_KEY:
            donor_target = target_profile
        # The metallicity cut conditions the subsequent draws; the qDF is shared.
        snapshot = None if history is None else (sum(epoch) / 2., history)
        signature = (span, ro, vo, z_max, units, seed, snapshot, tuple(sorted(pars.items())),
                     tuple(radial_edges), tuple(fractions), _calibration_settings(sequence))
        if signature in prepared_by_signature:
            disks[key] = prepared_by_signature[signature]
            continue

        if snapshot not in backends:
            backends[snapshot] = _DiskPotential(ro, vo, snapshot)
        backend = backends[snapshot]
        potential, length, speed, _ = backend.model
        df = _qdf_distribution_function(agama, potential, length, speed, ro, pars)
        weight, radial_profile, diagnostics = _fit_guiding_radius_weights(
            agama, potential, df, length, target_profile,
            _derived_seed(seed, 100_000 + key * 10_000), sequence=sequence,
        )
        phase_space = _DiskPhaseSpaceSampler(
            backend, df, pars, span, z_max, weight, _derived_seed(seed, key * 10_000),
        )
        disks[key] = prepared_by_signature[signature] = _PreparedDisk(
            signature, phase_space, radial_profile, weight, diagnostics,
        )

    from galpy.potential import MWPotential2014

    bulge = transfer = None
    donor_profile = (_DonorRadialCDF(donor_target, disks[_DONOR_KEY].radial_profile)
                     if donor_target is not None else None)
    if galaxy.bulge.formed_mass > 0:
        bulge = _get_bulge_table(
            galaxy, MWPotential2014, (ro, vo, R_max, z_max, bulge_grid, 10, bulge_pars),
        )
        transfer = _BulgeTransfer(donor_profile, bulge, galaxy.bulge_transfer_fraction, radial_edges)
    # Refit the copula for the actual radial CDF and MDF in either potential.
    disk_marginals = {}
    for key, sequence, epoch, _ in specs:
        if key not in disks or epoch == _YOUNG_EPOCH:
            continue
        radial = donor_profile if key == _DONOR_KEY else disks[key].radial_profile
        target = galaxy._birth_metallicity_gradients[sequence][epoch]
        marginal, _, realized = _copula_for_radial_cdf(sequence, epoch, radial, target)
        disk_marginals[key] = marginal
        if abs(realized - target) > .001:
            warnings.warn(f"{sequence}, {epoch[0]:g}–{epoch[1]:g} Gyr: the birth copula cannot reach "
                          f"{target:g} dex/kpc (realized {realized:g} dex/kpc)", RuntimeWarning, stacklevel=2)
    galaxy._birth_sampler = _PreparedBirthSampler(disks, bulge, ro, donor_profile, transfer, disk_marginals)
    galaxy.__dict__.pop("_birth_cohorts", None)


def _paired_inputs(tau, Z):
    if tau is None:
        raise ValueError("tau cannot be None")
    time = np.asarray(tau, dtype=float)
    metal = None if Z is None else np.asarray(Z, dtype=float)
    for name, values in (("tau", time), ("Z", metal)):
        if values is not None and (values.ndim > 1 or not np.all(np.isfinite(values))):
            raise ValueError(f"{name} must be a finite scalar or 1D array")
    if metal is not None:
        if np.any((metal <= 0) | (metal >= 1)):
            raise ValueError("Z must be in (0, 1)")
        time, metal = np.broadcast_arrays(time, metal)
        metal = metal.reshape(-1).copy()
    return time.reshape(-1).copy(), metal


def _empty_birth_result(time, metal):
    dtype = [("tau", "f8"), ("Z", "f8"), ("valid", "?"), ("origin", "U20")]
    dtype += [(name, "f8") for name in BIRTH_COORDINATE_COLUMNS + (
        "birth_rate", "metallicity_pdf", "birth_rate_density",
    )]
    result = np.zeros(len(time), dtype=dtype)
    result["tau"] = time
    if metal is not None:
        result["Z"] = metal
    return result


def _set_birth_coordinates(result, indices, samples, ro):
    radius, height, phi, vR, vT, vz = samples.T
    x = radius * np.cos(phi)
    y = radius * np.sin(phi)
    result["ini_rho"][indices] = radius
    result["ini_z"][indices] = height
    result["ini_phi"][indices] = phi
    result["ini_x"][indices] = x
    result["ini_y"][indices] = y
    result["ini_dist"][indices] = np.sqrt(
        (x - ro)**2 + y**2 + (height - _SUN_HEIGHT_KPC)**2
    )
    result["ini_vR"][indices] = vR
    result["ini_vT"][indices] = vT
    result["ini_vz"][indices] = vz


def _sample_track_metallicities(galaxy, size, rng):
    """Draw from the integrated star-formation-weighted Galactic MDF."""
    if not isinstance(size, (int, np.integer)) or isinstance(size, bool) or size < 1:
        raise ValueError("size must be a positive integer")

    log_edges = np.linspace(np.log10(galaxy.Z[0]), np.log10(galaxy.Z[1]), 2049)
    mh_edges = log_edges - np.log10(SOLAR_Z)
    mass_by_bin = np.zeros(len(log_edges) - 1, dtype=float)
    for option in galaxy._birth_cohorts:
        probabilities = option.marginal.probability_between(mh_edges[:-1], mh_edges[1:])
        mass_by_bin += option.window.unrestricted_formed_mass * probabilities
    if not np.all(np.isfinite(mass_by_bin)) or mass_by_bin.sum() <= 0:
        raise ValueError(f"No Galactic births in the requested metallicity interval {galaxy.Z}")

    probability = mass_by_bin / mass_by_bin.sum()
    cdf = np.r_[0.0, np.cumsum(probability)]
    cdf[-1] = 1.0
    generator = np.random.default_rng(rng)
    u = generator.random(size)
    bins = np.searchsorted(cdf, u, side="right") - 1
    bins = np.clip(bins, 0, len(probability) - 1)
    bin_probability = probability[bins]
    log_z = log_edges[bins] + (log_edges[bins + 1] - log_edges[bins]) * (
        (u - cdf[bins]) / bin_probability
    )
    Z = np.power(10.0, log_z)
    q_Z = bin_probability / ((log_edges[bins + 1] - log_edges[bins]) * np.log(10.0) * Z)
    return Z, q_Z


def _sample_window_birth(galaxy, cohort, size, rng, Z=None, *, stratified=False):
    """Draw the parent (Z,R), assign its origin, then sample the corresponding DF."""
    prepared = galaxy._birth_sampler
    mdf = cohort.marginal
    key = _disk_key(cohort.code, cohort.epoch_id)
    disk = prepared.disks[key]
    if isinstance(mdf, YoungDiskMetallicity):
        if Z is None:
            Z, radius = mdf.sample_births(size, rng, *galaxy.Z)
        else:
            radius = mdf.sample_radius(Z, rng)
    else:
        if Z is None:
            Z = mdf.sample_metallicity(size, rng, *galaxy.Z)
        quantiles = mdf.sample_conditional_quantile(np.log10(Z / SOLAR_Z), rng, size)
        radial_profile = prepared.donor_profile if key == _DONOR_KEY else disk.radial_profile
        radius = radial_profile.ppf(quantiles)

    origin_is_bulge = np.zeros(size, dtype=bool)
    samples = np.empty((size, 6))
    if len(cohort.output_windows) == 2:
        transfer = prepared.transfer
        rings = transfer.ring(radius)
        origin_is_bulge = transfer.select(rings, rng, stratified)
        bulge_rings = rings[origin_is_bulge]
        if len(bulge_rings):
            lo, hi = transfer.bulge_q[bulge_rings], transfer.bulge_q[bulge_rings + 1]
            q = np.minimum(rng.uniform(lo, hi), np.nextafter(hi, lo))
            new_radius = prepared.bulge.radial_ppf(q)
            samples[origin_is_bulge] = prepared.bulge.sample(len(bulge_rings), rng, R=new_radius)

    disk_rows = ~origin_is_bulge
    if np.any(disk_rows):
        r = radius[disk_rows]
        phase = disk.phase_space.sample(r, rng=rng)
        samples[disk_rows] = np.column_stack((r, phase[:, 0], rng.uniform(-np.pi, np.pi, len(r)), phase[:, 1:]))
    return Z, samples, origin_is_bulge


def _disk_key(code, epoch_id):
    return int(epoch_id) + (_HIGH_ALPHA_KEY_OFFSET if code == 1 else 0)


def _sample_births(galaxy, tau, Z, *, rng):
    """Draw component, metallicity (if needed), radius, and initial phase space."""
    prepared = galaxy._birth_sampler
    if prepared is None:
        raise ValueError("Call prepare_birth_sampler() before sampling")
    time, metal = _paired_inputs(tau, Z)
    result = _empty_birth_result(time, metal)
    draw_metallicity = metal is None
    if draw_metallicity:
        result["Z"] = np.nan

    maximum_age = controls_default.MILKY_WAY_AGE
    valid = (time >= 0.0) & (time <= maximum_age)
    if metal is not None:
        valid &= (metal >= galaxy.Z[0]) & (metal <= galaxy.Z[1])
    indices = np.flatnonzero(valid)
    if not indices.size:
        return result

    ages = time[indices]
    options = tuple(o for o in galaxy._birth_cohorts if
                    _disk_key(o.code, o.epoch_id) in prepared.disks)
    rates = np.zeros((len(ages), len(options)))
    weights = np.zeros_like(rates)
    for j, option in enumerate(options):
        window = option.window
        rows = np.flatnonzero((ages >= window.tau_min) & ((ages < window.tau_max)
                                                          | ((ages == maximum_age) & (window.tau_max == maximum_age))))
        if not rows.size:
            continue
        rates[rows, j] = window.sfr(ages[rows]) / galaxy.average_system_mass
        factor = window.metallicity_fraction if draw_metallicity else option.marginal.metallicity_pdf(metal[indices[rows]])
        weights[rows, j] = rates[rows, j] * factor
    weight_sum = weights.sum(axis=1)
    keep = weight_sum > 0
    indices, rates, weights, weight_sum = indices[keep], rates[keep], weights[keep], weight_sum[keep]
    if not indices.size:
        return result
    total_rate = rates.sum(axis=1)

    generator = np.random.default_rng(rng)
    draw = np.minimum(generator.random(len(indices)) * weight_sum, np.nextafter(weight_sum, 0.))
    chosen = (draw[:, None] >= np.cumsum(weights, axis=1)).sum(axis=1)
    selected_Z = metal[indices] if metal is not None else np.empty(len(indices))
    samples = np.empty((len(indices), 6))
    origins = np.asarray([o.window.origin for o in options], dtype="U20")[chosen]
    for j, option in enumerate(options):
        rows = np.flatnonzero(chosen == j)
        if rows.size:
            Z_rows = None if draw_metallicity else selected_Z[rows]
            selected_Z[rows], samples[rows], tagged = _sample_window_birth(galaxy, option, len(rows), generator, Z_rows)
            origins[rows[tagged]] = "bulge"
    metallicity_density = weight_sum
    if draw_metallicity:
        metallicity_density = np.zeros(len(indices))
        for j, option in enumerate(options):
            active = rates[:, j] > 0.
            metallicity_density[active] += rates[active, j] * option.marginal.metallicity_pdf(selected_Z[active])
    result["Z"][indices] = selected_Z
    result["valid"][indices] = True
    result["origin"][indices] = origins
    result["birth_rate"][indices] = total_rate
    result["birth_rate_density"][indices] = metallicity_density
    result["metallicity_pdf"][indices] = metallicity_density / total_rate
    _set_birth_coordinates(result, indices, samples, prepared.ro)
    return result


@dataclass(frozen=True)
class PopulationBirthWindow:
    """One component/age window with a fixed metallicity distribution."""

    origin: str
    tau_min: float  # Gyr
    tau_max: float
    metallicity_fraction: float
    sfr_bins: tuple[tuple[float, float, float], ...]  # lower age, upper age, SFR

    formed_mass: float = field(init=False)  # Msun, after the metallicity cut

    def __post_init__(self):
        object.__setattr__(self, "formed_mass", self.metallicity_fraction * self.unrestricted_formed_mass)

    @property
    def unrestricted_formed_mass(self):
        return 1e9 * sum(sfr * (right - left) for left, right, sfr in self.sfr_bins)

    def sfr(self, tau):
        tau = np.asarray(tau)
        rate = np.zeros_like(tau, dtype=float)
        for left, right, sfr in self.sfr_bins:
            inside = (tau >= left) & ((tau < right) | ((tau == right) & (right == controls_default.MILKY_WAY_AGE)))
            rate[inside] = sfr
        return rate

    def formed_mass_between(self, start, end):
        """Integrate restricted SFR over [start, end] intersected with this window."""
        result = np.zeros(np.broadcast_shapes(np.shape(start), np.shape(end)))
        return result + self.metallicity_fraction * 1e9 * sum(
            sfr * np.maximum(np.minimum(end, right) - np.maximum(start, left), 0.0)
            for left, right, sfr in self.sfr_bins
        )


@dataclass(frozen=True)
class _BirthCohort:
    code: int
    epoch_id: int
    marginal: MetallicityMarginal | YoungDiskMetallicity
    window: PopulationBirthWindow
    output_windows: tuple[PopulationBirthWindow, ...]


def _young_disk_mdf(galaxy, epoch_id):
    prepared = galaxy._birth_sampler
    gradient = galaxy._birth_metallicity_gradients["low_alpha_disk"][_YOUNG_EPOCH]
    if prepared is not None and epoch_id in prepared.disks:
        profile = prepared.disks[epoch_id].radial_profile
        return YoungDiskMetallicity(profile.edges, profile.probabilities, gradient)

    # The target annular profile supplies a mass estimate before Agama has
    # calibrated the qDF. Preparing the sampler refreshes the cached windows.
    defaults = controls_default.milky_way_disk_qdf_parameters["low_alpha_disk"][_YOUNG_EPOCH]
    profile = DiskBirthRadialProfile(
        controls_default.milky_way_birth_radius_edges_kpc,
        controls_default.milky_way_birth_radial_fractions["low_alpha_disk"][_YOUNG_EPOCH],
        defaults["hr"], r_min=_DISK_R_MIN,
    )
    edges = np.linspace(*profile.support, 2049)
    return YoungDiskMetallicity(edges, np.diff(profile.cdf(edges)), gradient)


def _birth_transfer(galaxy):
    if not galaxy.bulge.formed_mass:
        return None
    if galaxy._birth_sampler is not None:
        return galaxy._birth_sampler.transfer

    # Permit mass queries before preparing the Agama models. The prepared
    # sampler replaces this estimate with its qDF shape and tracer settings.
    from galpy.potential import MWPotential2014

    edges = controls_default.milky_way_birth_radius_edges_kpc
    pars = controls_default.milky_way_disk_qdf_parameters[BULGE_DONOR_SEQUENCE][BULGE_DONOR_DISK_EPOCH]
    target = DiskBirthRadialProfile(edges, controls_default.milky_way_birth_radial_fractions[
        BULGE_DONOR_SEQUENCE][BULGE_DONOR_DISK_EPOCH], pars["hr"], r_min=_DISK_R_MIN)
    bulge = _get_bulge_table(galaxy, MWPotential2014, (8., 220., 25., 10., (48, 48), 10,
                                                    controls_default.milky_way_bulge_parameters))
    return _BulgeTransfer(target, bulge, galaxy.bulge_transfer_fraction, edges)


def _population_birth_cohorts(galaxy):
    """Build 1 Gyr birth windows while sharing each parent qDF and metallicity model."""
    transfer = _birth_transfer(galaxy)
    mh_bounds = np.log10(np.asarray(galaxy.Z) / SOLAR_Z)
    donor_start, donor_end = BULGE_DONOR_AGES_GYR
    prepared = galaxy._birth_sampler
    marginals = prepared.disk_marginals if prepared is not None else {}
    for code, disk in enumerate((galaxy.low_alpha_disk, galaxy.high_alpha_disk)):
        sequence = disk.sequence
        edges = disk.tau_edges
        for epoch_id, (lo, hi) in enumerate(_QDF_EPOCHS[sequence]):
            hi = min(hi, controls_default.MILKY_WAY_AGE)
            if hi <= lo:
                continue
            if code == 0 and (lo, hi) == _YOUNG_EPOCH:
                marginal = _young_disk_mdf(galaxy, epoch_id)
            else:
                marginal = marginals.get(_disk_key(code, epoch_id))
                if (marginal is None and transfer is not None and sequence == BULGE_DONOR_SEQUENCE
                        and (lo, hi) == BULGE_DONOR_DISK_EPOCH):
                    # Before Agama preparation, estimate the donor selection with
                    # the analytic radial profile and the configured gradient.
                    gradient = galaxy._birth_metallicity_gradients[sequence][(lo, hi)]
                    marginal, _, _ = _copula_for_radial_cdf(sequence, (lo, hi), transfer.parent, gradient)
                elif marginal is None:
                    marginal = metallicity_marginal(sequence, (lo + hi) / 2)
            fraction = float(marginal.probability_between(*mh_bounds))
            splits = np.r_[lo, edges[(edges > lo) & (edges < hi)], hi]
            if lo != int(lo) or np.any(np.diff(splits) != 1.):
                raise ValueError(f"Milky Way birth windows must span 1 Gyr on integer ages: {sequence}, {lo:g}–{hi:g}")
            for start, end in zip(splits[:-1], splits[1:], strict=True):
                donor = transfer is not None and sequence == BULGE_DONOR_SEQUENCE and donor_start <= start < donor_end
                disk_sfr = disk.sfr(start)
                bulge_sfr = galaxy.bulge.sfr(start) if donor else 0.
                rate = disk_sfr + bulge_sfr
                if rate <= 0.:
                    continue

                def window(origin, selection, sfr):
                    return PopulationBirthWindow(origin, start, end, selection, ((start, end, sfr),))

                parent = window(sequence, fraction, rate)
                output = (parent,)
                if donor:
                    disk_fraction, bulge_fraction = transfer.metallicity_fractions(marginal, mh_bounds)
                    output = (window(sequence, disk_fraction, disk_sfr), window("bulge", bulge_fraction, bulge_sfr))
                yield _BirthCohort(code, epoch_id, marginal, parent, output)


def _sample_population_births(galaxy, size, rng):
    """Assign a birth window and draw Z plus phase space once per system."""
    prepared = galaxy._birth_sampler
    options = tuple(o for o in galaxy._birth_cohorts if o.window.formed_mass > 0.)
    if not options:
        raise ValueError("No Milky Way formation mass in the configured Z interval")
    for option in options:
        window = option.window
        if _disk_key(option.code, option.epoch_id) not in prepared.disks:
            raise ValueError(f"Missing radial coverage for {window.origin} at {window.tau_min:g}–{window.tau_max:g} Gyr")

    windows = tuple(window for option in options for window in option.output_windows if window.formed_mass > 0.)
    output_ids = {id(window): j for j, window in enumerate(windows)}
    cumulative_mass = np.cumsum([option.window.formed_mass for option in options])
    generator = np.random.default_rng(rng)
    # A random offset keeps every window's expected sample count proportional
    # to its mass. Shuffling makes this true for every row of an ordered grid,
    # even when the intrinsic binary weights vary strongly across that grid.
    quantiles = (np.arange(size, dtype=float) + generator.random()) / size
    cdf = cumulative_mass / cumulative_mass[-1]
    window_ids = np.searchsorted(cdf, np.minimum(quantiles, np.nextafter(1., 0.)), side="right")
    generator.shuffle(window_ids)
    births = np.empty(size, dtype=[("window", "u2"), ("Z", "f8")] + [
        (column, "f8") for column in BIRTH_COORDINATE_COLUMNS
    ])
    for window_id, option in enumerate(options):
        rows = np.flatnonzero(window_ids == window_id)
        if not rows.size:
            continue
        Z, samples, tagged = _sample_window_birth(galaxy, option, len(rows), generator, stratified=True)
        if np.any(~tagged):
            births["window"][rows[~tagged]] = output_ids[id(option.output_windows[0])]
        if np.any(tagged):
            births["window"][rows[tagged]] = output_ids[id(option.output_windows[1])]
        births["Z"][rows] = Z
        _set_birth_coordinates(births, rows, samples, prepared.ro)
    births.setflags(write=False)
    return births, windows
