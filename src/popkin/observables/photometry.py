"""Blackbody synthetic photometry for one or more emitting components.

This optional observable calculator reports unextinguished absolute
magnitudes at 10 pc. It does not prescribe how a component is produced.

Example::

    from popkin.observables import BlackbodyPhotometry

    wd = {"name": "WD", "temperature": 100000, "radius": 0.01}
    giant = {"name": "GB", "temperature": 3500, "radius": 100}
    calculator = BlackbodyPhotometry(bands=["GALEX_FUV", "Gaia_G"])
    result = calculator.calculate(wd, giant)
    fuv = result.magnitudes["GALEX_FUV"]["total"]

Accretion, nuclear burning, distance and extinction prescriptions are not
included. An additional emitting region can be supplied using its own
effective blackbody temperature and radius. When deriving that radius from
luminosity, use the component's bolometric thermal luminosity, not its
luminosity in a finite photometric band. Omit inactive components rather
than supplying a zero radius. To pass a list of components, unpack it with
calculator.calculate(*components).

Large populations automatically use a temperature lookup table checked
against direct integration. The table is local to one calculation; nothing
is retained between calls. Small sets of distinct temperatures are
integrated directly to avoid unnecessary table-building work.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pyphot
from astropy import units as u
from astropy.modeling.models import BlackBody


DEFAULT_BANDS = (
    "GALEX_FUV",
    "GALEX_NUV",
    "Gaia_G",
    "Gaia_BP",
    "Gaia_RP",
    "GROUND_JOHNSON_U",
    "GROUND_JOHNSON_B",
    "GROUND_JOHNSON_V",
)
FLUX_UNIT = u.erg / (u.s * u.cm**2 * u.AA)
_REQUIRED_COMPONENT_KEYS = {"name", "temperature", "radius"}
_TOTAL_NAME = "total"
_LOOKUP_MIN_TEMPERATURES = 4096
_LOOKUP_GRID_SIZE = 1024
_LOOKUP_MAX_GRID_SIZE = 16384
_LOOKUP_TOLERANCE_MAG = 0.001


@dataclass
class PhotometryResult:
    """Per-component and combined fluxes and magnitudes.

    Values are measured at 10 pc without extinction. Access them as
    ``magnitudes[band][component_name]`` or
    ``band_fluxes[band][component_name]``. ``total`` is the sum of all
    supplied components in flux space. Magnitudes use the configured
    system for each band; fluxes are band-averaged F_lambda quantities.
    Population inputs return one-dimensional arrays. All-scalar inputs
    return scalar magnitudes and zero-dimensional quantities.
    """

    magnitudes: dict
    band_fluxes: dict
    systems: dict


class BlackbodyPhotometry:
    """Calculate synthetic photometry for named blackbody components.

    Components are dictionaries with ``name``, ``temperature`` and
    ``radius`` keys. Bare values use K and solar radii; Astropy quantities
    are also accepted. Temperatures and radii must be scalars or non-empty
    one-dimensional arrays. Every array containing more than one value,
    across all components and both parameters, must have the same length.
    Scalars and single-element arrays are held constant for that entire
    population. Multidimensional arrays are rejected, not broadcast into
    combinations. Fluxes, not magnitudes, are added.

    ``bands`` accepts a pyphot filter name or a sequence of names. By
    default, Gaia and Johnson bands use Vega magnitudes and other bands use
    AB magnitudes. ``systems`` can override all systems with ``"AB"`` or
    ``"Vega"``, or specify a mapping from filter name to system. A Vega
    zero point alone does not guarantee that a filter response is the
    survey-release-specific passband.

    ``n_wavelength`` controls logarithmically sampled integration points.
    ``chunk_size`` bounds the number of spectra integrated at once.
    Requires the optional ``photometry`` dependencies.
    """

    def __init__(self, bands=None, *, systems=None,
                 n_wavelength=20000, chunk_size=32):
        if bands is None:
            bands = DEFAULT_BANDS
        elif isinstance(bands, str):
            bands = (bands,)
        self.bands = tuple(bands)
        if not self.bands or not all(isinstance(band, str) for band in self.bands):
            raise ValueError("bands must contain at least one pyphot filter name")
        if len(set(self.bands)) != len(self.bands):
            raise ValueError("bands must not contain duplicate filter names")
        for name, value, minimum in (
            ("n_wavelength", n_wavelength, 128),
            ("chunk_size", chunk_size, 1),
        ):
            if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
                    or value < minimum):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        self.chunk_size = int(chunk_size)

        self.library = pyphot.get_library()
        available = set(self.library.get_library_content())
        unknown = set(self.bands) - available
        if unknown:
            raise ValueError(f"Unknown pyphot filters: {sorted(unknown)}")
        self.filters = {name: self.library[name] for name in self.bands}

        if isinstance(systems, str):
            overrides = dict.fromkeys(self.bands, systems)
        elif systems is None:
            overrides = {}
        elif isinstance(systems, Mapping):
            overrides = dict(systems)
            if set(overrides) - set(self.bands):
                raise ValueError("systems contains a filter not selected in bands")
        else:
            raise TypeError("systems must be AB, Vega, or a filter-to-system mapping")

        self.systems = {}
        self.zero_fluxes = {}
        for name, filt in self.filters.items():
            default = "VEGA" if name.startswith(("Gaia", "GROUND_JOHNSON_")) else "AB"
            system = overrides.get(name, default)
            if not isinstance(system, str) or system.upper() not in ("AB", "VEGA"):
                raise ValueError(f"{name}: magnitude system must be AB or Vega")
            system = system.upper()
            self.systems[name] = "Vega" if system == "VEGA" else "AB"
            zero = filt.Vega_zero_flux if system == "VEGA" else filt.AB_zero_flux
            zero = float(zero.to_value(FLUX_UNIT))
            if not np.isfinite(zero) or zero <= 0:
                raise ValueError(f"{name}: no valid {system} zero point")
            self.zero_fluxes[name] = zero

        lower, upper = 900.0, 30000.0
        for name, filt in self.filters.items():
            wave = np.asarray(filt.wavelength.to_value(u.AA))
            positive = wave[np.isfinite(wave) & (wave > 0)]
            if positive.size < 2:
                raise ValueError(f"{name}: filter has no usable wavelength range")
            lower = min(lower, float(positive.min()))
            upper = max(upper, float(positive.max()))
        self.wavelength = np.geomspace(lower, upper, int(n_wavelength)) * u.AA

    @staticmethod
    def _values(value, unit, name):
        try:
            if isinstance(value, u.Quantity):
                value = value.to_value(unit)
            if np.iscomplexobj(value):
                raise ValueError("temperature and radius must be real numbers")
            values = np.asarray(value, dtype=float)
        except (TypeError, ValueError, u.UnitConversionError) as exc:
            raise ValueError(f"component {name!r} has an invalid {unit} value") from exc
        if not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise ValueError(f"component {name!r}: temperature and radius must be finite and positive")
        return values

    def _integrate_surface_band_fluxes(self, temperatures):
        """Integrate pi times the Planck intensity for each filter."""
        unique, inverse = np.unique(temperatures, return_inverse=True)
        values = np.empty((len(self.bands), unique.size), dtype=float)
        for start in range(0, unique.size, self.chunk_size):
            stop = min(start + self.chunk_size, unique.size)
            blackbody = BlackBody(temperature=unique[start:stop, None] * u.K)
            intensity = blackbody(self.wavelength).to(
                FLUX_UNIT / u.sr,
                equivalencies=u.spectral_density(self.wavelength),
            )
            surface_flux = np.pi * u.sr * intensity
            for index, filt in enumerate(self.filters.values()):
                values[index, start:stop] = filt.get_flux(
                    self.wavelength, surface_flux, axis=-1,
                ).to_value(FLUX_UNIT)
        return values[:, inverse]

    def _lookup_surface_band_fluxes(self, temperatures):
        """Build a call-local log-T/log-flux table, or request direct integration.

        All interval midpoints and up to 64 actual input temperatures are
        checked. The validation target is half the 0.001 mag interpolation
        tolerance to leave a margin between check points. This concerns
        interpolation only, not blackbody or wavelength-integration error.
        Zero/invalid fluxes and unsuccessful refinement return None; the
        caller then integrates actual temperatures rather than extrapolating
        or silently accepting an inaccurate table.
        """
        grid_size = _LOOKUP_GRID_SIZE
        while grid_size <= _LOOKUP_MAX_GRID_SIZE and grid_size < temperatures.size:
            grid = np.geomspace(temperatures[0], temperatures[-1], grid_size)
            log_grid = np.log(grid)
            if np.any(np.diff(log_grid) <= 0):
                return None
            fluxes = self._integrate_surface_band_fluxes(grid)
            if np.any(~np.isfinite(fluxes)) or np.any(fluxes <= 0):
                return None
            log_fluxes = np.log(fluxes)

            midpoints = np.exp((log_grid[:-1] + log_grid[1:]) / 2)
            indices = np.linspace(0, temperatures.size - 1, min(64, temperatures.size), dtype=int)
            checks = np.unique(np.concatenate((midpoints, temperatures[indices])))
            actual = self._integrate_surface_band_fluxes(checks)
            if np.any(~np.isfinite(actual)) or np.any(actual <= 0):
                return None
            log_checks = np.log(checks)
            estimated = np.array([
                np.interp(log_checks, log_grid, row) for row in log_fluxes
            ])
            error_mag = np.max(np.abs(estimated - np.log(actual))) * 2.5 / np.log(10)
            if error_mag <= _LOOKUP_TOLERANCE_MAG / 2:
                return np.exp(np.array([
                    np.interp(np.log(temperatures), log_grid, row)
                    for row in log_fluxes
                ]))
            grid_size = 2 * (grid_size - 1) + 1
        return None

    def _surface_band_fluxes(self, temperatures):
        """Choose direct integration or a temporary, validated lookup table."""
        unique, inverse = np.unique(temperatures, return_inverse=True)
        if unique.size >= _LOOKUP_MIN_TEMPERATURES:
            fluxes = self._lookup_surface_band_fluxes(unique)
            if fluxes is not None:
                return fluxes[:, inverse]
        return self._integrate_surface_band_fluxes(unique)[:, inverse]

    def calculate(self, *components):
        """Calculate photometry for one or more named components.

        Each component must be a mapping containing ``name``,
        ``temperature`` and ``radius``. At least one component is required;
        the name ``total`` is reserved for the summed flux.
        """
        if not components:
            raise ValueError("at least one component is required")

        names, temperatures, radii = [], [], []
        population_size = None
        population_source = None
        for index, component in enumerate(components):
            if not isinstance(component, Mapping):
                raise TypeError(f"component {index} must be a mapping")
            missing = _REQUIRED_COMPONENT_KEYS - set(component)
            if missing:
                raise ValueError(f"component {index} is missing keys: {sorted(missing)}")
            name = component["name"]
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"component {index} name must be a non-empty string")
            if name == _TOTAL_NAME:
                raise ValueError(f"component name {_TOTAL_NAME!r} is reserved")
            if name in names:
                raise ValueError(f"component names must be unique: {name!r}")
            names.append(name)
            for field, unit, destination in (
                ("temperature", u.K, temperatures),
                ("radius", u.Rsun, radii),
            ):
                values = self._values(component[field], unit, name)
                label = f"component {name!r} {field}"
                if values.ndim > 1:
                    raise ValueError(
                        f"{label} must be a scalar or a one-dimensional array; "
                        f"got shape {values.shape}"
                    )
                if values.size == 0:
                    raise ValueError(f"{label} must not be an empty array")
                if values.ndim == 1 and values.size > 1:
                    if population_size is None:
                        population_size = values.size
                        population_source = label
                    elif values.size != population_size:
                        raise ValueError(
                            f"{label} has {values.size} values; expected "
                            f"{population_size} to match {population_source}. "
                            "All population arrays must have the same length; "
                            "use a scalar or a single-element array for a fixed value."
                        )
                destination.append(values)

        # Shape validation above permits only aligned one-dimensional
        # populations; broadcasting here expands fixed values, not grids.
        arrays = np.broadcast_arrays(*(temperatures + radii))
        count = len(components)
        temperatures = arrays[:count]
        radii = arrays[count:]
        shape = temperatures[0].shape

        flat_temperatures = np.concatenate([values.reshape(-1) for values in temperatures])
        flat_radii = [values.reshape(-1) for values in radii]
        surface_fluxes = self._surface_band_fluxes(flat_temperatures)
        distance = 10 * u.pc
        component_fluxes = {}
        start = 0
        for name, temperature, radius in zip(names, temperatures, flat_radii):
            stop = start + temperature.size
            scale = ((radius * u.Rsun) / distance).decompose().value**2
            component_fluxes[name] = surface_fluxes[:, start:stop] * scale[None, :]
            start = stop

        total_flux = np.sum(np.stack(list(component_fluxes.values())), axis=0)
        magnitudes, band_fluxes = {}, {}
        for index, band in enumerate(self.bands):
            magnitudes[band], band_fluxes[band] = {}, {}
            for name, flux in (*component_fluxes.items(), (_TOTAL_NAME, total_flux)):
                values = flux[index].reshape(shape)
                if np.any(~np.isfinite(values)) or np.any(values < 0):
                    raise ValueError(f"{band}/{name}: invalid computed flux")
                with np.errstate(divide="ignore"):
                    magnitude = -2.5 * np.log10(values / self.zero_fluxes[band])
                magnitudes[band][name] = float(magnitude) if shape == () else magnitude
                band_fluxes[band][name] = values * FLUX_UNIT

        return PhotometryResult(
            magnitudes=magnitudes,
            band_fluxes=band_fluxes,
            systems=self.systems.copy(),
        )


__all__ = ["BlackbodyPhotometry", "PhotometryResult", "DEFAULT_BANDS"]
