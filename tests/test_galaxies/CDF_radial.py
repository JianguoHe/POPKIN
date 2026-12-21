"""Plot the target disk birth CDFs using the analytic within-annulus profile.

This diagnostic is the annular input to the birth model before central-tracer
allocation. It is not the CDF measured from calibrated qDF samples.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from popkin.config import controls_default
from popkin.galaxies.MW.birth_radial import DiskBirthRadialProfile


SCRIPT_DIR = Path(__file__).resolve().parent
RADIUS_EDGES = controls_default.milky_way_birth_radius_edges_kpc
SEQUENCES = (
    ("low_alpha_disk", r"Low $\alpha$", "Blues"),
    ("high_alpha_disk", r"High $\alpha$", "Reds"),
)


def main():
    radius = np.linspace(0, 25, 1000)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout="constrained")
    for ax, (sequence, label, cmap) in zip(axes, SEQUENCES, strict=True):
        epochs = controls_default.milky_way_birth_radial_fractions[sequence]
        colors = plt.get_cmap(cmap)(np.linspace(.38, .9, len(epochs)))
        for (window, fractions), color in zip(epochs.items(), colors, strict=True):
            lo, hi = window
            hr = controls_default.milky_way_disk_qdf_parameters[sequence][window]["hr"]
            profile = DiskBirthRadialProfile(RADIUS_EDGES, fractions, hr)
            ax.plot(radius, profile.cdf(radius), color=color,
                    label=f"{lo:g}–{hi:g} Gyr")
        ax.set(title=label, xlabel="Birth radius (kpc)", xlim=(0, 25), ylim=(0, 1.02))
        ax.grid(alpha=.25)
        ax.legend(loc="lower right", frameon=False, fontsize=9)
    axes[0].set_ylabel("Cumulative birth-radius probability")
    output = SCRIPT_DIR / "figures" / "diagnostics"
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "CDF_radial.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
