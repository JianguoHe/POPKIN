"""Plot cosmic star-formation fractions in discrete metallicity bins.

Use the log10-metallicity distribution described in Belczynski et al. (2020),
Section 2.6 and equation (18). The equation defines the Gaussian center here;
the dispersion is 0.5 dex, and no additional metallicity shift is applied.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.ticker import PercentFormatter

from popkin.config.controls_default import Z_list
from popkin.cosmos import Cosmos


SCRIPT_DIR = Path(__file__).resolve().parent
FIGURE_DIR = SCRIPT_DIR / "figures"

Z_SUN = 0.014
SIGMA_DEX = 0.5
REDSHIFT_RANGE = (0.0, 10.0)
N_REDSHIFT = 1001

# Use the default metallicity grid with one additional low-metallicity point.
# All Z values are absolute metal mass fractions.
METALLICITIES = np.unique(np.r_[0.0001, Z_list])


def main():
    """Save a stacked-area figure using the Galactic grid's viridis palette."""
    redshift = np.linspace(*REDSHIFT_RANGE, N_REDSHIFT)
    cosmos = Cosmos(Z_sun=Z_SUN, sigma_dex=SIGMA_DEX)
    probabilities, below_grid, above_grid, _ = cosmos.metallicity_probabilities(
        redshift, METALLICITIES,
    )

    # Match tests/test_galaxies/Metallicity_Grid.py: viridis with LogNorm.
    color_norm = LogNorm(vmin=METALLICITIES[0], vmax=METALLICITIES[-1])
    colors = plt.get_cmap("viridis")(color_norm(METALLICITIES))
    fractions = np.vstack((below_grid, probabilities, above_grid))
    labels = [rf"$Z < {METALLICITIES[0]:g}$ (outside grid)"]
    labels += [rf"$Z = {metallicity:g}$" for metallicity in METALLICITIES]
    labels += [rf"$Z > {METALLICITIES[-1]:g}$ (outside grid)"]
    fill_colors = ["#d9d9d9", *colors, "#b0b0b0"]

    style = {
        "font.family": "DejaVu Sans",
        "axes.labelsize": 15,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 10,
        "legend.title_fontsize": 11,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    with plt.rc_context(style):
        figure, axis = plt.subplots(figsize=(13.0, 7.8))
        figure.subplots_adjust(left=0.09, right=0.73, bottom=0.16, top=0.88)
        areas = axis.stackplot(
            redshift,
            fractions,
            labels=labels,
            colors=fill_colors,
            edgecolor="white",
            linewidth=0.35,
        )
        areas[0].set_hatch("\\\\")
        areas[0].set_edgecolor("#a0a0a0")
        areas[-1].set_hatch("//")
        areas[-1].set_edgecolor("#888888")

        axis.set_xlim(REDSHIFT_RANGE)
        axis.set_ylim(0.0, 1.0)
        axis.set_xticks(np.arange(0.0, REDSHIFT_RANGE[1] + 1.0, 1.0))
        axis.set_yticks(np.linspace(0.0, 1.0, 6))
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        axis.set_xlabel(r"Redshift, $z$")
        axis.set_ylabel("Fraction of newly formed stellar mass")
        axis.set_axisbelow(False)
        axis.grid(axis="y", color="white", linewidth=0.7, alpha=0.4)
        axis.tick_params(direction="in", top=True, right=True)
        axis.set_title("Cosmic metallicity distribution", fontsize=18, loc="left", pad=27)
        axis.text(
            0.0,
            1.02,
            r"Belczynski et al. (2020): $\mu(z)=0.153-0.074z^{1.34}$, "
            r"$\sigma=0.5$ dex, $Z_\odot=0.014$",
            transform=axis.transAxes,
            fontsize=11,
            color="#444444",
        )
        axis.legend(
            areas[::-1],
            labels[::-1],
            title="Representative metallicity",
            loc="center left",
            bbox_to_anchor=(1.025, 0.5),
            frameon=False,
            labelspacing=0.43,
            handlelength=1.8,
        )
        figure.text(
            0.09,
            0.055,
            "Colored areas integrate the full probability of each logarithmic metallicity bin.\n"
            "Hatched gray areas show probabilities outside the simulated range; bins are not renormalized.",
            fontsize=10,
            color="#555555",
            linespacing=1.6,
        )

        FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        for extension in ("png", "pdf"):
            output = FIGURE_DIR / f"Metallicity_Distribution.{extension}"
            figure.savefig(output, dpi=220, bbox_inches="tight")
            print(f"Saved: {output}")
        plt.close(figure)


if __name__ == "__main__":
    main()
