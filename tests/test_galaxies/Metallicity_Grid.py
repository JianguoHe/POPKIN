"""Plot the model’s star-formation-rate density in lookback time and [M/H].

This diagnostic sums over birth radii and combines both chemical sequences.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from popkin.config import controls_default
from popkin.galaxies import MilkyWay


FIGURE_DIR = Path(__file__).resolve().parent / "figures" / "diagnostics"


def main():
    galaxy = MilkyWay()
    tau_edges = np.linspace(0.0, controls_default.MILKY_WAY_AGE, 261)
    tau = 0.5 * (tau_edges[:-1] + tau_edges[1:])
    mh_edges = np.linspace(-1.0, 0.5, 301)
    rate_density = np.zeros((len(mh_edges) - 1, len(tau)))

    for cohort in galaxy._birth_cohorts:
        window = cohort.window
        inside = (tau >= window.tau_min) & (tau < window.tau_max)
        probability = cohort.marginal.probability_between(mh_edges[:-1], mh_edges[1:])
        density = probability / np.diff(mh_edges)
        rate_density[:, inside] += density[:, None] * window.sfr(tau[inside])

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.labelsize": 12,
                         "xtick.labelsize": 10, "ytick.labelsize": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(10.5, 4.4), layout="constrained")
    positive = rate_density[rate_density > 0]
    image = ax.pcolormesh(
        tau_edges, mh_edges, rate_density, shading="auto", cmap="viridis", rasterized=True,
        norm=LogNorm(vmin=positive.min(), vmax=positive.max()),
    )
    colorbar = fig.colorbar(image, ax=ax, pad=.015)
    colorbar.set_label(r"Formed-mass rate density ($M_\odot\,\mathrm{yr}^{-1}\,\mathrm{dex}^{-1}$)")
    ax.set(xlabel=r"Lookback time, $\tau$ (Gyr)",
           ylabel=r"Metallicity, $[\mathrm{M/H}]$",
           ylim=(mh_edges[0], mh_edges[-1]), xlim=(tau_edges[0], tau_edges[-1]))
    ax.grid(alpha=.15)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / "Metallicity_Grid.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
