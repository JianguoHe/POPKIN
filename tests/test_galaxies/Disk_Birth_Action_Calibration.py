"""Plot qDF weights and annular checks from the production sampler.

Use Plot_Milky_Way_Reference.py --refresh-birth to generate the paper figures.
"""

from pathlib import Path

import numpy as np

from Disk_Birth_Radial import RINGS

FIGURES = Path(__file__).with_name("figures")
KNOTS = np.array([0, 1, 3, 5, 7, 9, 11, 13, 17, 25, 64], dtype=float)


def plot_radial_validation(profiles, output_dir=FIGURES, *, corrected_label="Reweighted qDF"):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    panels = (("low", 0, 1), ("high", 5, 7))
    ymax = max(.55, 1.12 * max(max(series) for key in panels for series in profiles[key]))
    edges = np.arange(len(RINGS))
    labels = [f"{a:g}–{b:g}" for a, b in zip(RINGS[:-1], RINGS[1:])]
    with plt.rc_context({"pdf.fonttype": 42, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), sharey=True,
                                 layout="constrained")
        for index, (ax, key) in enumerate(zip(axes, panels)):
            component, lo, hi = key
            target, raw, corrected = profiles[key]
            ax.bar(edges[:-1] + .5, target, width=.88, color="#e1e7ed",
                   edgecolor="#aab6c3", linewidth=.6, label="Adopted target")
            ax.stairs(raw, edges, color="#ad591e", linewidth=1.6,
                      linestyle=(0, (4, 2)), label="Original qDF")
            ax.stairs(corrected, edges, color="#075a81", linewidth=1.5,
                      label=corrected_label)
            ax.set_title(rf"({chr(97 + index)}) {component.capitalize()} $\alpha$ · {lo}–{hi} Gyr",
                         loc="left", pad=7)
            errors = [100 * np.max(np.abs(np.cumsum(model - target)))
                      for model in (raw, corrected)]
            ax.text(.03, .96, f"Max. cumulative error: {errors[0]:.1f} → {errors[1]:.1f} pp",
                    transform=ax.transAxes, va="top", fontsize=8)
            ax.set(xlim=(0, edges[-1]), ylim=(0, ymax))
            ax.set_xticks(edges[:-1] + .5, labels)
            ax.tick_params(axis="x", length=0)
            ax.yaxis.set_major_locator(MultipleLocator(.1))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(axis="y", color="#d6dce1", linewidth=.55)
            ax.set_axisbelow(True)
        handles, labels = axes[0].get_legend_handles_labels()
        order = (2, 0, 1)  # target, original, reweighted
        fig.legend([handles[i] for i in order], [labels[i] for i in order],
                   loc="outside upper center", ncol=3, frameon=False, fontsize=8,
                   handlelength=2.3)
        axes[0].set_ylabel("Fraction of formed mass per annulus")
        fig.supxlabel("Birth-radius annulus (kpc)")
        output = output_dir / "SFH_Action_Validation"
        fig.savefig(output.with_suffix(".pdf"))
        plt.close(fig)


def plot_guiding_radius_weights(results, output_dir=FIGURES):
    from itertools import cycle

    import matplotlib.pyplot as plt

    colors = ("#0072b2", "#d55e00", "#007e60", "#994884", "#986300", "#4c5264")
    markers = ("o", "s", "^", "D", "v", "P")
    ymax = max(3.65, 1.08 * max(max(row[-len(KNOTS):]) for row in results))
    with plt.rc_context({"pdf.fonttype": 42, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(2, 1, figsize=(7.4, 4.7), sharex=True, sharey=True,
                                 layout="constrained")
        for ax, component in zip(axes, ("low", "high")):
            curves = {}
            for row in results:
                sequence, lo, hi = row[:3]
                if sequence == component:
                    weights = row[-len(KNOTS):]
                    curves.setdefault(weights, []).append(f"{lo}–{hi}")

            ax.axhline(1, color="#90979e", linestyle=":", linewidth=.85, zorder=1)
            for (weights, ages), color, marker in zip(curves.items(), cycle(colors), cycle(markers)):
                ax.plot(KNOTS, weights, color=color, marker=marker, markersize=3,
                        linewidth=1.35, label=" and ".join(ages))
            ax.set_title(rf"{component.capitalize()} $\alpha$", loc="left", pad=5)
            ax.set(xlim=(-.5, 65), ylim=(-.09, ymax))
            ax.grid(axis="y", color="#e1e5e9", linewidth=.5)
            ax.set_axisbelow(True)
            ax.legend(title="Lookback time (Gyr)", loc="upper right", ncols=2,
                      frameon=False, labelspacing=.45, columnspacing=1.3,
                      fontsize=8, title_fontsize=8.5)

        axes[-1].set_xticks([0, 5, 10, 15, 20, 25, 40, 50, 64])
        fig.supxlabel(r"Guiding radius $R_g$ (kpc)")
        fig.supylabel(r"DF weight $W(R_g)$")
        output = output_dir / "SFH_Action_Weights"
        fig.savefig(output.with_suffix(".pdf"))
        plt.close(fig)
