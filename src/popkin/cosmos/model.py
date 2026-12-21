"""Cosmic star formation, birth metallicities, and cosmological time."""

import astropy.units as u
import numpy as np
from astropy.cosmology import FLRW, Planck18, z_at_value
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtr


class Cosmos:
    """Cosmic formation history used to interpret an evolved stellar population.

    Parameters
    ----------
    sfr_scheme : str
        "belczynski2020_low" or "belczynski2020_high", corresponding to
        equations (16) and (17) in Belczynski et al. (2020).
    metallicity_scheme : str
        Currently only "belczynski2020" is supported: equation (18) defines
        the Gaussian center in log10(Z / Z_sun), with a constant dispersion.
    Z_sun : float
        Solar metal mass fraction used by the cosmic metallicity relation.
        This scale is independent of the stellar evolution code's solar scale.
    sigma_dex : float
        Dispersion of log10(Z / Z_sun), in dex.
    k_imf : float
        IMF conversion factor in the SFR density. The default 0.66 follows
        the paper's Kroupa convention; it must match the population's mass
        normalization and must not be applied a second time elsewhere.
    cosmology : astropy.cosmology.FLRW or None
        Background cosmology for time conversion. None selects Planck18.
        Create a new Cosmos instance to use a different cosmology.

    Notes
    -----
    SFR densities are returned in M_sun Mpc^-3 yr^-1. Times are numerical
    values in Myr, matching POPKIN evolution output. Z is always an absolute
    metal mass fraction. The metallicity equation is used as the logarithmic
    center, not the logarithm of the linear arithmetic mean. The old model's
    additional 0.5-dex shift is not applied.

    Discrete metallicity grids remain supported through
    ``metallicity_probabilities``. Population synthesis can instead sample
    continuous birth metallicities from the SFR-weighted cosmic history and
    reweight each track by its proposal density in ``event_rate``. In either
    mode, uncovered metallicity tails contribute no events. These empirical
    histories describe Population I/II formation; evaluations beyond their
    calibrated redshift ranges are extrapolations.
    """

    def __init__(
            self,
            sfr_scheme: str = "belczynski2020_low",
            metallicity_scheme: str = "belczynski2020",
            *,
            Z_sun: float = 0.014,
            sigma_dex: float = 0.5,
            k_imf: float = 0.66,
            cosmology: FLRW | None = None,
    ):
        if sfr_scheme not in {"belczynski2020_low", "belczynski2020_high"}:
            raise ValueError(
                "sfr_scheme must be 'belczynski2020_low' or 'belczynski2020_high'"
            )
        if metallicity_scheme != "belczynski2020":
            raise ValueError("metallicity_scheme currently supports only 'belczynski2020'")

        for name, value in (("Z_sun", Z_sun), ("sigma_dex", sigma_dex), ("k_imf", k_imf)):
            value = float(value)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            setattr(self, name, value)

        if cosmology is None:
            cosmology = Planck18
        elif not isinstance(cosmology, FLRW):
            raise TypeError("cosmology must be an Astropy FLRW model")

        self.sfr_scheme = sfr_scheme
        self.metallicity_scheme = metallicity_scheme
        self.cosmology = cosmology
        self._age_to_log1pz = None
        self._metallicity_proposal_cache = {}

    @staticmethod
    def _redshift_array(redshift):
        """Convert scalar or array redshifts to finite, non-negative values."""
        redshift = np.asarray(redshift, dtype=float)
        if np.any(~np.isfinite(redshift)) or np.any(redshift < 0.0):
            raise ValueError("redshift must contain finite, non-negative values")
        return redshift

    def sfr(self, redshift):
        """Return total star-formation rate density [M_sun Mpc^-3 yr^-1]."""
        redshift = self._redshift_array(redshift)
        if self.sfr_scheme == "belczynski2020_low":
            rise, turnover, decline = 2.6, 3.2, 6.2
        else:
            rise, turnover, decline = 2.7, 3.0, 5.35

        one_plus_z = 1.0 + redshift
        density = (
            self.k_imf * 0.015 * one_plus_z ** rise
            / (1.0 + (one_plus_z / turnover) ** decline)
        )
        return float(density) if density.ndim == 0 else density

    def metallicity_log10_center(self, redshift):
        """Return the Gaussian center of log10(Z / Z_sun), in dex."""
        redshift = self._redshift_array(redshift)
        center = 0.153 - 0.074 * redshift ** 1.34
        return float(center) if center.ndim == 0 else center

    def metallicity_pdf(self, metallicity, redshift):
        """Return the birth-metallicity density with respect to dZ.

        metallicity and redshift follow NumPy broadcasting. The factor
        1 / (Z * ln(10)) converts the Gaussian density in log10(Z) to dZ.
        This is a probability density, not an integrated bin probability.
        """
        metallicity = np.asarray(metallicity, dtype=float)
        if np.any(~np.isfinite(metallicity)) or np.any(metallicity <= 0.0):
            raise ValueError("metallicity must contain finite, positive values")
        center = self.metallicity_log10_center(redshift)
        offset = (np.log10(metallicity / self.Z_sun) - center) / self.sigma_dex
        density = (
            np.exp(-0.5 * offset ** 2)
            / (np.sqrt(2.0 * np.pi) * self.sigma_dex * metallicity * np.log(10.0))
        )
        return float(density) if density.ndim == 0 else density

    @staticmethod
    def metallicity_bin_edges(metallicity_grid):
        """Return physical bin edges for a strictly increasing metallicity grid.

        At least two positive grid values are required. Internal boundaries
        are geometric means of adjacent values. The outer boundaries equal
        the minimum and maximum simulated Z, leaving both tails uncovered.
        """
        grid = np.asarray(metallicity_grid, dtype=float)
        if (grid.ndim != 1 or grid.size < 2
                or np.any(~np.isfinite(grid)) or np.any(grid <= 0.0)
                or np.any(np.diff(grid) <= 0.0)):
            raise ValueError(
                "metallicity_grid must be one-dimensional with at least two "
                "finite, positive, strictly increasing values"
            )
        log_grid = np.log10(grid)
        internal_edges = 10.0 ** (0.5 * (log_grid[:-1] + log_grid[1:]))
        return np.r_[grid[0], internal_edges, grid[-1]]

    def metallicity_probabilities(self, redshift, metallicity_grid):
        """Return bin probabilities, uncovered tails, and physical bin edges.

        Returns (probabilities, below_grid, above_grid, bin_edges). The first
        array has shape (n_metallicities, *redshift.shape); scalar redshift
        gives a one-dimensional array. Tails have the same shape as redshift.
        Bin probabilities plus both tails sum to one. No extra bin-width
        factor or renormalization is needed. Probabilities are fractions of
        newly formed stellar mass, to be evaluated at the formation redshift.
        """
        redshift = self._redshift_array(redshift)
        edges = self.metallicity_bin_edges(metallicity_grid)
        log_edges = np.log10(edges / self.Z_sun)
        edge_shape = (len(edges),) + (1,) * redshift.ndim
        center = np.asarray(self.metallicity_log10_center(redshift))
        standardized = (log_edges.reshape(edge_shape) - center) / self.sigma_dex
        lower, upper = standardized[:-1], standardized[1:]

        # Use survival probabilities in the upper tail to avoid 1 - CDF loss.
        probabilities = np.where(
            lower >= 0.0,
            ndtr(-lower) - ndtr(-upper),
            ndtr(upper) - ndtr(lower),
        )
        below_grid = ndtr(standardized[0])
        above_grid = ndtr(-standardized[-1])
        return probabilities, below_grid, above_grid, edges

    def sfr_by_metallicity(self, redshift, metallicity_grid):
        """Return SFR densities in the simulated bins [M_sun Mpc^-3 yr^-1].

        The shape matches metallicity_probabilities()[0]. Their sum is the
        total SFR density multiplied by the covered metallicity probability.
        """
        probabilities, _, _, _ = self.metallicity_probabilities(redshift, metallicity_grid)
        return probabilities * self.sfr(redshift)

    def sample_metallicities(self, size, metallicity_range, *, rng=None):
        """Sample continuous Z from the cosmic SFR-weighted history.

        The proposal is the metallicity distribution marginalized over cosmic
        star formation from z=0 to z=10, truncated to ``metallicity_range``.
        Returns sampled Z and the proposal density per unit Z. The latter is
        needed to reweight events at their individual formation redshifts.
        """
        if (not isinstance(size, (int, np.integer)) or isinstance(size, (bool, np.bool_))
                or size < 0):
            raise ValueError("size must be a non-negative integer")
        if (not isinstance(metallicity_range, tuple) or len(metallicity_range) != 2):
            raise ValueError("metallicity_range must be a (Z_min, Z_max) tuple")
        z_min, z_max = map(float, metallicity_range)
        if not (np.isfinite(z_min) and np.isfinite(z_max) and 0 < z_min < z_max):
            raise ValueError("metallicity_range must be finite, positive, and increasing")
        key = (z_min, z_max)
        if key not in self._metallicity_proposal_cache:
            log_edges = np.linspace(np.log(z_min), np.log(z_max), 2049)
            log_centers = 0.5 * (log_edges[:-1] + log_edges[1:])
            metallicity = np.exp(log_centers)
            redshift = np.linspace(0.0, 10.0, 1025)
            cosmic_age = np.asarray(self.age(redshift))
            order = np.argsort(cosmic_age)
            age = cosmic_age[order]
            redshift = redshift[order]
            integrand = self.sfr(redshift)[:, None] * self.metallicity_pdf(
                metallicity[None, :], redshift[:, None],
            )
            proposal_per_dex = np.trapezoid(integrand, x=age, axis=0) * np.log(10.0) * metallicity
            bin_probability = proposal_per_dex * np.diff(log_edges)
            total_probability = bin_probability.sum()
            if not np.isfinite(total_probability) or total_probability <= 0:
                raise ValueError("Cosmic history has no metallicity probability in the requested range")
            bin_probability /= total_probability
            self._metallicity_proposal_cache[key] = (log_edges, bin_probability)

        log_edges, bin_probability = self._metallicity_proposal_cache[key]
        random = np.random.default_rng(rng).random(size)
        cumulative = np.r_[0.0, np.cumsum(bin_probability)]
        bins = np.minimum(np.searchsorted(cumulative, random, side="right") - 1,
                          len(bin_probability) - 1)
        widths = np.diff(log_edges)
        log_z = log_edges[bins] + widths[bins] * (
            random - cumulative[bins]
        ) / bin_probability[bins]
        metallicity = np.exp(log_z)
        proposal_pdf = bin_probability[bins] / (widths[bins] * metallicity)
        return metallicity, proposal_pdf

    def age(self, redshift):
        """Return cosmic age since the Big Bang, in Myr."""
        redshift = self._redshift_array(redshift)
        age = np.asarray(self.cosmology.age(redshift).to_value(u.Myr))
        return float(age) if age.ndim == 0 else age

    def redshift_at_age(self, cosmic_age):
        """Invert cosmic ages in Myr to redshifts using the background model.

        Ages must be positive and no greater than the present cosmic age.
        A cached monotonic interpolation of log(age) and log(1 + z)
        covers 0 <= z <= 20. Earlier ages use Astropy's numerical inversion
        instead of extrapolation. Scalar and array shapes are retained.
        """
        ages = np.asarray(cosmic_age, dtype=float)
        present_age = self.age(0.0)
        if (np.any(~np.isfinite(ages)) or np.any(ages <= 0.0)
                or np.any(ages > present_age)):
            raise ValueError("cosmic_age must be positive and no greater than the present age")
        redshifts = np.empty_like(ages)
        if ages.size == 0:
            return redshifts

        # Build once per instance and reuse for subsequent event batches.
        if self._age_to_log1pz is None:
            log1pz = np.linspace(0.0, np.log1p(20.0), 4097)
            grid_ages = self.age(np.expm1(log1pz))
            self._age_to_log1pz = PchipInterpolator(
                np.log(grid_ages[::-1]), log1pz[::-1], extrapolate=False,
            )

        log_ages = np.log(ages)
        in_table = log_ages >= self._age_to_log1pz.x[0]
        redshifts[in_table] = np.maximum(
            0.0, np.expm1(self._age_to_log1pz(log_ages[in_table])),
        )
        redshifts[ages == present_age] = 0.0

        # Use Astropy's inverse for ages earlier than the interpolation table.
        if not np.all(in_table):
            earlier_ages = ages[~in_table]
            upper_redshift = 20.0
            while self.age(upper_redshift) > earlier_ages.min():
                upper_redshift = 2.0 * upper_redshift + 1.0
            # Keep the solution away from the upper search boundary.
            redshifts[~in_table] = z_at_value(
                self.cosmology.age,
                earlier_ages * u.Myr,
                zmin=0.0,
                zmax=2.0 * upper_redshift + 1.0,
                ztol=1e-10,
            ).value
        return float(redshifts) if redshifts.ndim == 0 else redshifts

    def formation_redshift(self, redshift, delay_time):
        """Return formation redshift for an event redshift and delay in Myr.

        The relation is age(z_formation) = age(z_event) - delay_time.
        Inputs follow NumPy broadcasting. Delays must be non-negative.
        If the inferred formation age is zero or negative, return NaN: that
        event has no contribution at this redshift and must be excluded.
        """
        redshift = self._redshift_array(redshift)
        delay_time = np.asarray(delay_time, dtype=float)
        if np.any(~np.isfinite(delay_time)) or np.any(delay_time < 0.0):
            raise ValueError("delay_time must contain finite, non-negative values in Myr")
        # Compute cosmic ages before broadcasting across the event delays.
        event_age = self.age(redshift)
        redshift, delay_time = np.broadcast_arrays(redshift, delay_time)
        formation_age = event_age - delay_time
        result = np.full(redshift.shape, np.nan)
        valid = formation_age > 0.0
        delayed = valid & (delay_time > 0.0)
        result[valid & ~delayed] = redshift[valid & ~delayed]
        if np.any(delayed):
            result[delayed] = self.redshift_at_age(formation_age[delayed])
        return float(result) if result.ndim == 0 else result

    def event_rate(
            self, redshift, events, metallicity_grid, population,
            *, include_delay=True, per_event=False,
    ):
        """Return intrinsic event-rate density [Mpc^-3 yr^-1, source time].

        events is a one-dimensional structured array of already selected
        target events, with fields Z, weight, and delay_time (Myr). Each row
        represents one physical event. weight is the dimensionless initial
        system probability, including the binary fraction where applicable.
        It is not divided by the evolution output's dt or normalized again.

        With a metallicity_grid, this uses discrete metallicity bins and each
        event Z must match a grid point. With metallicity_grid=None, events
        must also contain Z_birth and metallicity_pdf: the sampled birth
        metallicity and its per-system proposal density q(Z). The continuous
        estimator uses p(Z | z_form) / q(Z). The same population model must have been
        used for every batch; its average_system_mass() supplies the full
        initial-population mass normalization in solar masses.

        With include_delay=True, SFR and bin probabilities are evaluated at
        each event's formation redshift, using cached age interpolation
        and numerical inversion beyond its range. False uses the short-delay
        approximation at the event redshift. Uncovered metallicity
        tails contribute nothing. Multiply the result by 1e9 for Gpc^-3 yr^-1.

        By default, return the total rate with the same shape as redshift,
        or a float for scalar redshift. With per_event=True, return each
        event's contribution with shape (len(events), *redshift.shape).
        Rows retain the input event order. With delays enabled, events with
        non-positive formation ages contribute zero. Summing over axis=0
        gives the total rate. Present-day system counts also require phase
        lifetimes.
        """
        redshift = self._redshift_array(redshift)
        continuous_Z = metallicity_grid is None
        if continuous_Z:
            grid = None
        else:
            self.metallicity_bin_edges(metallicity_grid)
            grid = np.asarray(metallicity_grid, dtype=float)
        events = np.asarray(events)
        required_fields = {"Z", "weight", "delay_time"}
        if continuous_Z:
            required_fields.update(("Z_birth", "metallicity_pdf"))
        if events.ndim != 1 or not required_fields.issubset(events.dtype.names or ()):
            raise ValueError(
                "events must be a one-dimensional structured array with "
                + ", ".join(sorted(required_fields))
            )
        event_Z = np.asarray(events["Z"], dtype=float)
        if continuous_Z:
            Z_birth = np.asarray(events["Z_birth"], dtype=float)
            if np.any(~np.isfinite(Z_birth)) or np.any(Z_birth <= 0.0):
                raise ValueError("continuous-Z events require finite, positive Z_birth values")
        else:
            Z_birth = event_Z
        weights = np.asarray(events["weight"], dtype=float)
        delays = np.asarray(events["delay_time"], dtype=float)
        if np.any(~np.isfinite(event_Z)) or np.any(event_Z <= 0.0):
            raise ValueError("event Z values must be finite and positive")
        for name, values in (("weight", weights), ("delay_time", delays)):
            if np.any(~np.isfinite(values)) or np.any(values < 0.0):
                raise ValueError(f"event {name} values must be finite and non-negative")
        if continuous_Z:
            proposal_pdf = np.asarray(events["metallicity_pdf"], dtype=float)
            if np.any(~np.isfinite(proposal_pdf)) or np.any(proposal_pdf <= 0.0):
                raise ValueError("continuous-Z events require finite, positive metallicity_pdf values")
            bin_indices = None
        else:
            bin_indices = np.searchsorted(grid, event_Z)
            if np.any(bin_indices >= grid.size) or np.any(grid[bin_indices] != event_Z):
                raise ValueError("every event Z must match a simulated metallicity_grid value")
        mean_mass = float(population.average_system_mass())
        if not np.isfinite(mean_mass) or mean_mass <= 0.0:
            raise ValueError("population average_system_mass() must be finite and positive")

        rate_shape = (events.size,) + redshift.shape if per_event else redshift.shape
        rates = np.zeros(rate_shape, dtype=float)
        if events.size == 0:
            return float(rates) if rates.ndim == 0 else rates
        if not include_delay:
            if continuous_Z:
                target_pdf = self.metallicity_pdf(
                    Z_birth.reshape((-1,) + (1,) * redshift.ndim), redshift,
                )
                proposal_shape = (events.size,) + (1,) * redshift.ndim
                rates = (
                    self.sfr(redshift) * target_pdf
                    * (weights / proposal_pdf).reshape(proposal_shape) / mean_mass
                )
                if not per_event:
                    rates = rates.sum(axis=0)
            else:
                probabilities, _, _, _ = self.metallicity_probabilities(redshift, grid)
                if per_event:
                    weight_shape = (events.size,) + (1,) * redshift.ndim
                    rates = (
                        self.sfr(redshift)
                        * probabilities[bin_indices] * weights.reshape(weight_shape)
                        / mean_mass
                    )
                else:
                    bin_weights = np.bincount(bin_indices, weights=weights, minlength=grid.size)
                    weight_shape = (grid.size,) + (1,) * redshift.ndim
                    rates = (
                        self.sfr(redshift)
                        * np.sum(probabilities * bin_weights.reshape(weight_shape), axis=0)
                        / mean_mass
                    )
        else:
            for index in np.ndindex(redshift.shape):
                formation = self.formation_redshift(float(redshift[index]), delays)
                valid = np.isfinite(formation)
                if not np.any(valid):
                    continue
                formation = formation[valid]
                if continuous_Z:
                    event_density = self.metallicity_pdf(Z_birth[valid], formation)
                    contributions = (
                        weights[valid] * self.sfr(formation) * event_density
                        / (proposal_pdf[valid] * mean_mass)
                    )
                else:
                    probabilities, _, _, _ = self.metallicity_probabilities(formation, grid)
                    event_probabilities = probabilities[bin_indices[valid], np.arange(formation.size)]
                    contributions = (
                        weights[valid] * self.sfr(formation) * event_probabilities
                        / mean_mass
                    )
                if per_event:
                    rates[(valid,) + index] = contributions
                else:
                    rates[index] = contributions.sum()
        return float(rates) if rates.ndim == 0 else rates


__all__ = ["Cosmos"]
