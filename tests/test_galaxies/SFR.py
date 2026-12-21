"""Plot the adopted overlapping-alpha Milky Way formation histories."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from popkin.galaxies import MilkyWay

SCRIPT_DIR = Path(__file__).resolve().parent


def main():
    galaxy = MilkyWay()
    tau = np.linspace(0, 13, 1301)
    low = galaxy.low_alpha_disk.sfr(tau)
    high = galaxy.high_alpha_disk.sfr(tau)
    bulge = galaxy.bulge.sfr(tau)
    total = low + high + bulge

    plt.rcParams.update({"axes.labelsize": 15, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.step(tau, low, where="post", label="Low-alpha disk", linewidth=2)
    ax.step(tau, high, where="post", label="High-alpha disk", linewidth=2)
    ax.step(tau, bulge, where="post", label="Bulge (high-alpha)", linewidth=2, linestyle="--")
    ax.step(tau, total, where="post", label="Total", linewidth=2, linestyle=":", color="black")
    ax.set(xlabel=r"Lookback time, $\tau$ (Gyr)", ylabel=r"SFR ($M_\odot\,\mathrm{yr}^{-1}$)",
           xlim=(0, 13))
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=.3)
    ax.legend(frameon=False)
    output = SCRIPT_DIR / "figures" / "diagnostics"
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "SFR.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
