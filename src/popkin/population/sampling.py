"""Probability weights and grid sampling in linear and logarithmic coordinates."""

import numpy as np
from scipy import integrate


def sample_1d_distribution(
        pdf,
        value_range,
        n,
        *,
        sample_space="linear",
        pdf_space="linear",
        normalization_range=None,
        seed=None,
        jitter=False,
):
    """Generate one-dimensional sampling points and probability weights.

    Parameters
    ----------
    pdf : callable
        Probability density function. It may be passed as a lambda.

        If pdf_space="linear", pdf(x) is the density with respect to dx.
        If pdf_space="ln", pdf(ln(x)) is the density with respect to dln(x).
        If pdf_space="log10", pdf(log10(x)) is the density with respect to
        dlog10(x). Coordinate conversions are handled internally.
    value_range : tuple
        Physical range (xmin, xmax) to sample.
    n : int
        Number of points.
    sample_space : {"linear", "ln", "log10"}
        Coordinate used to divide the sampling range into cells.
    pdf_space : {"linear", "ln", "log10"}
        Coordinate with respect to which pdf is defined, independent of
        sample_space. Both ranges must be positive when either space is
        logarithmic.
    normalization_range : tuple or None
        Full physical range used for normalization. If omitted, the sampled
        range is normalized locally and the returned weights sum to one.
        If supplied, the returned weights retain their probability relative
        to the full support range.
    seed : int, numpy.random.Generator, or None
        Random seed or shared generator used only when ``jitter=True``.
        An existing generator continues its sequence across calls.
    jitter : bool
        If True, draw one random point inside each cell. If False, use cell
        boundaries-inclusive grid points.

    Returns
    -------
    numpy.ndarray
        Two-column array containing [sample_point, probability_weight].
    """
    xmin, xmax = map(float, value_range)
    if not np.isfinite(xmin) or not np.isfinite(xmax) or xmin >= xmax:
        raise ValueError("value_range must contain finite bounds with xmin < xmax")
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")

    local_normalization = normalization_range is None
    if normalization_range is None:
        support_min, support_max = xmin, xmax
    else:
        support_min, support_max = map(float, normalization_range)
        if (not np.isfinite(support_min) or not np.isfinite(support_max)
                or support_min >= support_max):
            raise ValueError(
                "normalization_range must contain finite bounds with lower < upper"
            )
        if xmin < support_min or xmax > support_max:
            raise ValueError("value_range must lie inside normalization_range")

    transform = {
        "linear": lambda x: np.asarray(x, dtype=float),
        "ln": np.log,
        "log10": np.log10,
    }
    inverse = {
        "linear": lambda y: np.asarray(y, dtype=float),
        "ln": np.exp,
        "log10": lambda y: 10.0 ** y,
    }

    # Derivatives of the coordinate transforms and their inverses.
    dy_dx = {
        "linear": lambda x: 1.0,
        "ln": lambda x: 1.0 / x,
        "log10": lambda x: 1.0 / (x * np.log(10.0)),
    }
    dx_dy = {
        "linear": lambda y: 1.0,
        "ln": np.exp,
        "log10": lambda y: np.log(10.0) * 10.0 ** y,
    }

    if sample_space not in transform:
        raise ValueError("sample_space must be 'linear', 'ln', or 'log10'")
    if pdf_space not in transform:
        raise ValueError("pdf_space must be 'linear', 'ln', or 'log10'")

    if sample_space != "linear" and support_min <= 0:
        raise ValueError("logarithmic sample_space requires positive range values")
    if pdf_space != "linear" and support_min <= 0:
        raise ValueError("logarithmic pdf_space requires positive range values")

    y_min, y_max = transform[sample_space]([xmin, xmax])
    if jitter:
        y_edges = np.linspace(y_min, y_max, n + 1)
        rng = np.random.default_rng(seed)
        y_points = rng.uniform(y_edges[:-1], y_edges[1:])
    else:
        y_points = np.linspace(y_min, y_max, n)
        if n == 1:
            y_points[0] = 0.5 * (y_min + y_max)
            y_edges = np.array([y_min, y_max])
        else:
            y_edges = np.empty(n + 1)
            y_edges[0] = y_points[0]
            y_edges[-1] = y_points[-1]
            y_edges[1:-1] = 0.5 * (y_points[:-1] + y_points[1:])

    def integrand(y):
        # Recover the physical value x from the sampling coordinate y.
        x = float(inverse[sample_space](y))

        # Evaluate the density in the PDF's own coordinate u.
        pdf_coordinate = float(transform[pdf_space](x))

        raw_density = pdf(pdf_coordinate)
        pdf_density = np.asarray(raw_density)
        if pdf_density.ndim != 0:
            raise ValueError(
                "pdf must return a scalar when called by the integration routine"
            )
        pdf_density = float(pdf_density)

        # Step 1: Convert to density per unit x: p_x = p_u * du/dx.
        physical_density = pdf_density * float(dy_dx[pdf_space](x))

        # Step 2: Convert to density per unit y: p_y = p_x * dx/dy.
        sampling_density = physical_density * float(dx_dy[sample_space](y))

        if not np.isfinite(sampling_density) or sampling_density < 0:
            raise ValueError("pdf must return finite, non-negative values")
        return sampling_density

    weights = np.array([
        integrate.quad(integrand, y_edges[i], y_edges[i + 1])[0]
        for i in range(n)
    ])
    selected_mass = weights.sum()
    if selected_mass <= 0:
        raise ValueError("The integrated pdf is zero over value_range")

    if local_normalization:
        denominator = selected_mass
    else:
        support_y_min, support_y_max = transform[sample_space](
            [support_min, support_max]
        )
        denominator = integrate.quad(
            integrand, support_y_min, support_y_max
        )[0]
        if denominator <= 0:
            raise ValueError(
                "The integrated pdf is zero over normalization_range"
            )

    points = inverse[sample_space](y_points)
    return np.column_stack((points, weights / denominator))
