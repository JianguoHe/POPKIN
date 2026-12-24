"""Plot the continuous cosmic birth-metallicity density versus redshift."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from popkin.cosmos import Cosmos


SCRIPT_DIR = Path(__file__).resolve().parent
FIGURE_DIR = SCRIPT_DIR / "figures"

Z_SUN = 0.014
SIGMA_DEX = 0.5
REDSHIFT_RANGE = (0.0, 10.0)
N_REDSHIFT = 501
METALLICITY_RANGE = (1e-5, 0.3)
N_METALLICITY = 500
EVOLUTION_Z_RANGE = (1e-4, 0.03)


def main():
    """Save a heatmap of the continuous probability density per dex."""
    redshift = np.linspace(*REDSHIFT_RANGE, N_REDSHIFT)
    log_metallicity = np.linspace(
        np.log10(METALLICITY_RANGE[0]), np.log10(METALLICITY_RANGE[1]), N_METALLICITY,
    )
    metallicity = 10.0 ** log_metallicity
    cosmos = Cosmos(Z_sun=Z_SUN, sigma_dex=SIGMA_DEX)
    density_per_dex = (
        cosmos.metallicity_pdf(metallicity[None, :], redshift[:, None])
        * metallicity[None, :] * np.log(10.0)
    )
    center = np.log10(Z_SUN) + cosmos.metallicity_log10_center(redshift)
    one_sigma_lower = center - SIGMA_DEX
    one_sigma_upper = center + SIGMA_DEX

    style = {
        "font.family": "DejaVu Sans",
        "axes.labelsize": 15,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    with plt.rc_context(style):
        figure, axis = plt.subplots(figsize=(11.5, 7.2))
        mesh = axis.pcolormesh(
            redshift, log_metallicity, density_per_dex.T,
            shading="auto", cmap="viridis",
            norm=LogNorm(vmin=max(density_per_dex.max() * 1e-5, 1e-8),
                         vmax=density_per_dex.max()),
        )
        axis.fill_between(
            redshift, one_sigma_lower, one_sigma_upper,
            color="white", alpha=0.16, linewidth=0,
        )
        axis.plot(
            redshift, one_sigma_lower, color="#202020", linestyle=(0, (4, 2)), linewidth=1.1,
        )
        axis.plot(
            redshift, one_sigma_upper, color="#202020", linestyle=(0, (4, 2)), linewidth=1.1,
        )
        axis.plot(redshift, center, color="white", linewidth=1.8,
                  label="Log-metallicity center")
        axis.axhline(
            np.log10(EVOLUTION_Z_RANGE[0]), color="#ffcc66", linestyle="--", linewidth=1.4,
            label=rf"Evolution range: $Z={EVOLUTION_Z_RANGE[0]:g}$--${EVOLUTION_Z_RANGE[1]:g}$",
        )
        axis.axhline(np.log10(EVOLUTION_Z_RANGE[1]), color="#ffcc66", linestyle="--", linewidth=1.4)
        axis.set_xlim(REDSHIFT_RANGE)
        axis.set_ylim(np.log10(METALLICITY_RANGE[0]), np.log10(METALLICITY_RANGE[1]))
        axis.set_xticks(np.arange(0.0, REDSHIFT_RANGE[1] + 1.0, 1.0))
        major_y_ticks = np.arange(-5, 0)
        minor_y_ticks = np.concatenate([
            decade + np.log10(np.arange(2, 10)) for decade in range(-5, -1)
        ])
        axis.set_yticks(major_y_ticks)
        axis.yaxis.set_minor_locator(FixedLocator(minor_y_ticks))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: rf"$10^{{{int(value)}}}$"))
        axis.yaxis.set_minor_formatter(NullFormatter())
        axis.set_xlabel(r"Redshift, $z$")
        axis.set_ylabel(r"Birth metallicity, $Z$")
        axis.tick_params(which="major", direction="in", top=True, right=True, length=7)
        axis.tick_params(which="minor", direction="in", top=True, right=True, length=3)
        handles, labels = axis.get_legend_handles_labels()
        handles.insert(0, Patch(
            facecolor="#e4ece7", edgecolor="#202020", linewidth=1.0,
            label=rf"1$\sigma$ range (68.3% of full model; $\sigma={SIGMA_DEX:g}$ dex)",
        ))
        axis.legend(handles=handles, loc="upper right", frameon=True, framealpha=0.9)
        colorbar = figure.colorbar(mesh, ax=axis, pad=0.025)
        colorbar.set_label(r"Probability density per dex, $p(\log_{10} Z\mid z)$")
        figure.tight_layout()

        FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        output = FIGURE_DIR / "Metallicity_Distribution.png"
        figure.savefig(output, dpi=220, bbox_inches="tight")
        print(f"Saved: {output}")
        plt.close(figure)


if __name__ == "__main__":
    main()
