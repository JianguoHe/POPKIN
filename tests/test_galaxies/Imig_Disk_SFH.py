"""Rebin the disk birth masses of Imig et al. (2025) for a 13 Gyr model.

Input: results/mw_density_params.fits in the authors' mw_density_imig2025
repository (data archive DOI: 10.5281/zenodo.16423243). Use the initial mass
column, not AGED_LOG_STELLAR_MASS. Unfitted rows are omitted as in the paper.
Run: python tests/test_galaxies/Imig_Disk_SFH.py /path/to/mw_density_params.fits
Add --figures to write the two-panel plot in the existing figures directory.
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits


POPULATIONS = ("HIGH", "LOW")
T_MAX = 13
OVERFLOW_WINDOW = (11, T_MAX)
# Zasowski et al. (arXiv:2507.17637), Sec. II.3.1: 1.7e9 Msun from
# 0.1 to 1 Gyr. Extend their constant SFR assumption to the present, rounded.
YOUNG_LOW_ALPHA_SFR = 1.9  # Msun/yr


def native_bin_fractions(lo, hi, edges):
    """Fractions of native bins assigned to target intervals, uniform in linear age.

    Spread the part beyond the model boundary uniformly over 11–13 Gyr
    for both sequences. Apply this to each abundance bin before summing masses.
    """
    edges = np.asarray(edges)
    upper = np.minimum(hi, T_MAX)
    overlap = np.maximum(
        0.0, np.minimum(upper[:, None], edges[None, 1:])
        - np.maximum(lo[:, None], edges[None, :-1])
    )
    left, right = OVERFLOW_WINDOW
    overflow = np.maximum(0., hi - np.maximum(lo, T_MAX))
    target = np.maximum(0., np.minimum(right, edges[1:]) - np.maximum(left, edges[:-1]))
    overlap += overflow[:, None] * target / (right - left)
    return overlap / (hi - lo)[:, None]


def load_native_bins(path):
    rows = fits.getdata(path, 1)
    native_bins = np.unique(
        np.column_stack((rows["MIN_AGE"], rows["MAX_AGE"])), axis=0
    )
    masses = np.zeros((len(POPULATIONS), len(native_bins)))
    for i, population in enumerate(POPULATIONS):
        for j, (lo, hi) in enumerate(native_bins):
            select = ((rows["ALPHA_M"] == population) & (rows["MIN_AGE"] == lo)
                      & (rows["MAX_AGE"] == hi) & np.isfinite(rows["LOG_STELLAR_MASS"]))
            masses[i, j] = np.sum(10.0 ** rows["LOG_STELLAR_MASS"][select].astype(float))
    return native_bins.T, masses


def plot_sfh(lo, hi, masses, edges, rates):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, (ax, frac) = plt.subplots(
        2, 1, figsize=(7.1, 5.0), sharex=True, layout="constrained",
        gridspec_kw={"height_ratios": (1.5, 1)}
    )
    colors = ("#A6402D", "#175A95")
    for axis in (ax, frac):
        axis.axvspan(T_MAX, hi[-1], color="#F0F1F3", zorder=-3)
        axis.axvline(T_MAX, color="#7B838F", lw=0.9, zorder=-2)
        axis.grid(axis="y", color="#E5E7E9", linewidth=0.7, zorder=-2)
        axis.set_xlim(0, 16)
        axis.set_xticks(np.arange(0, 17))
    ax.axvspan(0, 1, color="#ECF4FB", zorder=-3)
    ax.axvspan(*OVERFLOW_WINDOW, color="#F8EAE5", zorder=-3,
               label="Redistribution window")
    for i, (label, color) in enumerate(zip((r"High $\alpha$", r"Low $\alpha$"), colors)):
        native = masses[i] / ((hi - lo) * 1.0e9)
        ax.stairs(native, np.r_[lo, hi[-1]], color=color, lw=1.25,
                  linestyle=(0, (3, 2)), alpha=0.55, baseline=None)
        ax.stairs(rates[i], edges, color=color, lw=2.0, label=label, baseline=None)
        weights = rates[i] * np.diff(edges)
        older = np.r_[np.cumsum(weights[::-1])[::-1], 0] / weights.sum()
        frac.plot(edges, older, color=color, lw=2.0)
    ax.plot([], [], color="#67717B", lw=1.25, linestyle=(0, (3, 2)),
            label="Imig et al. original bins")
    ax.legend(loc="upper left", frameon=False, ncols=1)
    ax.text(14.45, 6.85, "Outside model", fontsize=8.5, color="#525A64", ha="center")
    ax.annotate("Recent SFR", xy=(0.72, 1.9), xytext=(0.18, 2.55),
                color="#385A79", fontsize=8.5,
                arrowprops={"arrowstyle": "-", "color": "#6987A2", "lw": 0.8})
    ax.set(ylim=(0, 1.12 * rates.max()), ylabel=r"Star formation rate ($M_\odot\,\mathrm{yr}^{-1}$)")
    frac.set(xlabel=r"Lookback time, $\tau$ (Gyr)", ylim=(0, 1.03),
             ylabel="Fraction of mass\nformed earlier")
    frac.set_yticks(np.linspace(0, 1, 5))
    frac.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    destination = Path(__file__).with_name("figures") / "Imig_Disk_SFH"
    fig.savefig(destination.with_suffix(".pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    (lo, hi), masses = load_native_bins(args.fits)
    edges = np.arange(T_MAX + 1)
    rebinned = masses @ native_bin_fractions(lo, hi, edges)
    reference = masses.sum(axis=1)
    np.testing.assert_allclose(rebinned.sum(axis=1), reference, rtol=1e-12)
    print("Imig full formed mass [Msun], high/low alpha:", reference)
    rebinned[1, 0] += 1.0e9 * YOUNG_LOW_ALPHA_SFR
    rates = rebinned / (np.diff(edges) * 1.0e9)
    print("Adopted formed mass [Msun]:", rebinned.sum(axis=1))
    print("Age bin (Gyr)     High alpha     Low alpha  [Msun/yr]")
    for i, (high, low) in enumerate(rates.T):
        print(f"{i:>2}-{i+1:<2} {high:>20.6f} {low:>13.6f}")
    if args.figures:
        plot_sfh(lo, hi, masses, edges, rates)


if __name__ == "__main__":
    main()
