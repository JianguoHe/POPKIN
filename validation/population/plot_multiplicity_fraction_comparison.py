"""Compare the POPKIN Haaften binary fraction with an Offner-data fit."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter, PercentFormatter
from scipy.integrate import cumulative_trapezoid, quad
from scipy.optimize import least_squares
from scipy.special import expit

from popkin.config import PopulationConfig
from popkin.population.imf import InitialMassFunction
from popkin.population.stellarpop import StellarPopulationModel


# Offner et al. (2023), Table 1 (arXiv:2203.10066), MF column.
# Selected non-overlapping bins from the nearby M-dwarf, solar-type, A/B, and O surveys.
MASS_BINS = np.array([
    [0.075, 0.15],
    [0.15, 0.30],
    [0.30, 0.60],
    [0.75, 1.25],
    [1.60, 2.40],
    [3.00, 5.00],
    [5.00, 8.00],
    [8.00, 17.0],
    [17.0, 50.0],
])
MF = np.array([0.19, 0.23, 0.30, 0.46, 0.68, 0.81, 0.89, 0.93, 0.96])
MF_ERR = np.array([0.03, 0.02, 0.02, 0.03, 0.07, 0.06, 0.05, 0.04, 0.04])
MASS_CENTERS = np.sqrt(MASS_BINS[:, 0] * MASS_BINS[:, 1])


def offner_fit_parameters():
    """Fit a bounded, monotonic sigmoid to the mass-bin MF measurements."""
    log_mass = np.log10(MASS_CENTERS)

    def model(parameters):
        low, high, slope, log_turnover = parameters
        return low + (high - low) * expit(
            slope * (log_mass - log_turnover)
        )

    def residual(parameters):
        return (model(parameters) - MF) / MF_ERR

    result = least_squares(
        residual,
        x0=(0.18, 0.98, 3.0, 0.15),
        bounds=((0.0, 0.70, 0.01, -1.0), (0.50, 1.0, 10.0, 2.0)),
    )
    return result.x


FIT = offner_fit_parameters()


def offner_based_fraction(mass):
    """Return the fitted MF, with mass in solar masses."""
    low, high, slope, log_turnover = FIT
    log_mass = np.log10(np.asarray(mass, dtype=float))
    return low + (high - low) * expit(slope * (log_mass - log_turnover))


def cumulative_birth_mass(imf, masses, binary_fraction):
    """Cumulative stellar birth mass under POPKIN's binary-mass assumption.

    At each primary mass, a single system contributes M1. A binary system
    contributes M1 plus the mean secondary mass for POPKIN's uniform
    distribution on [IMF mass_min, M1].
    """
    m_min = imf.mass_min
    mean_secondary = 0.5 * (masses + m_min)
    system_mass_density = imf(masses) * (
        masses + binary_fraction(masses) * mean_secondary
    )
    cumulative = cumulative_trapezoid(system_mass_density, masses, initial=0)
    return cumulative / cumulative[-1]


def cumulative_system_count(imf, masses):
    """CDF of the primary mass, counting single and binary systems equally."""
    cumulative = cumulative_trapezoid(imf(masses), masses, initial=0)
    return cumulative / cumulative[-1]


def binary_birth_distribution(population):
    """Return dN_binary / (M_formed dM1) using the full population mass budget."""
    imf = population.imf
    breaks = imf.breaks
    imf_integral = quad(imf, imf.mass_min, imf.mass_max, points=breaks)[0]
    mass_norm = imf_integral * population.average_system_mass()

    def density(mass):
        return imf(mass) * population.frac_binary(mass) / mass_norm

    return density


def main():
    output_dir = Path(__file__).parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax_fraction, ax_cumulative, ax_systems) = plt.subplots(
        3, 1, figsize=(8.6, 10.2), sharex=True,
        constrained_layout=True,
    )

    haaften_population = StellarPopulationModel(PopulationConfig(binary_fraction="haaften2013"))
    haaften_fraction = haaften_population.frac_binary
    mass_plot = np.geomspace(0.075, 150.0, 600)
    ax_fraction.errorbar(
        MASS_CENTERS,
        MF,
        xerr=np.vstack((MASS_CENTERS - MASS_BINS[:, 0],
                        MASS_BINS[:, 1] - MASS_CENTERS)),
        yerr=MF_ERR,
        fmt="o",
        color="#222222",
        markersize=5,
        capsize=2.5,
        linewidth=1.1,
        label="Offner et al. (2023) mass-bin MF",
        zorder=3,
    )
    ax_fraction.plot(
        mass_plot,
        offner_based_fraction(mass_plot),
        color="#007C78",
        linewidth=2.3,
        label="Weighted sigmoid fit to Offner MF",
    )
    ax_fraction.plot(
        mass_plot,
        haaften_fraction(mass_plot),
        color="#C44E52",
        linestyle="--",
        linewidth=2.1,
        label="van Haaften et al. (2013)",
    )
    ax_fraction.axvspan(50.0, 150.0, color="0.93", zorder=0)
    ax_fraction.text(86, 0.72, "Offner fit\nextrapolated", color="0.35", fontsize=8,
                     ha="center", va="top")
    ax_fraction.set_ylim(0.1, 1.03)
    ax_fraction.set_ylabel("Multiple-system fraction (MF)")
    ax_fraction.grid(True, which="both", alpha=0.22)
    ax_fraction.legend(loc="lower right", frameon=False, fontsize=9)
    ax_fraction.text(
        0.015, 0.96, "(a)", transform=ax_fraction.transAxes,
        va="top", ha="left", fontweight="bold",
    )
    low, high, slope, log_turnover = FIT
    turnover = 10.0 ** log_turnover
    exponent = slope / np.log(10.0)  # exp(slope * log10(x)) == x**exponent
    equation = (
        rf"$f_{{\rm MF}}(M_1)={low:.3f}+{high-low:.3f}/"
        rf"[1+({turnover:.3f}/M_1)^{{{exponent:.3f}}}]$"
    )
    ax_fraction.text(
        0.025, 0.84, equation + "\n$M_1$ in $M_\\odot$",
        transform=ax_fraction.transAxes, va="top", ha="left",
        fontsize=9, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
    )

    imf_colors = {
        "kroupa1993": "#4C78A8",
        "kroupa2001": "#F28E2B",
        "weisz2015": "#59A14F",
    }
    imf_labels = {
        "kroupa1993": "Kroupa (1993)",
        "kroupa2001": "Kroupa (2001)",
        "weisz2015": "Weisz et al. (2015)",
    }
    imf_models = [InitialMassFunction(name) for name in imf_colors]
    high_mass_threshold = 10.0
    ax_high_mass = ax_systems.inset_axes([0.60, 0.13, 0.36, 0.52])
    line_handles = []
    system_cdf_at_one = {}
    system_cdf_at_ten = {}
    results = {}
    for imf in imf_models:
        masses = np.geomspace(imf.mass_min, imf.mass_max, 16000)
        color = imf_colors[imf.scheme]
        system_cdf = cumulative_system_count(imf, masses)
        ax_systems.plot(masses, system_cdf, color=color, linewidth=1.9)
        ax_high_mass.plot(masses, system_cdf, color=color, linewidth=1.6)
        system_cdf_at_one[imf.scheme] = np.interp(1.0, masses, system_cdf)
        system_cdf_at_ten[imf.scheme] = np.interp(high_mass_threshold, masses, system_cdf)
        results[imf.scheme] = {}
        for name, fraction_model, style in (
            ("Offner fit", offner_based_fraction, "-"),
            ("van Haaften", "haaften2013", "--"),
        ):
            config = PopulationConfig(imf_scheme=imf.scheme, binary_fraction=fraction_model)
            population = StellarPopulationModel(config, imf=imf)
            cdf = cumulative_birth_mass(imf, masses, population.frac_binary)
            density = binary_birth_distribution(population)
            (line,) = ax_cumulative.plot(
                masses, cdf, color=color, linestyle=style, linewidth=1.9,
                label=imf_labels[imf.scheme],
            )
            if style == "-":
                line_handles.append(line)
            results[imf.scheme][name] = (
                np.interp(1.0, masses, cdf),
                quad(density, 8.0, 20.0)[0],
                quad(density, 20.0, 50.0)[0],
            )

    ax_systems.set_xscale("log")
    ax_systems.set_xlim(0.075, 150.0)
    ax_systems.set_ylim(0.0, 1.01)
    ax_systems.set_xlabel(r"Primary mass $M_1$ [$M_\odot$]")
    ax_systems.set_ylabel("Cumulative fraction\nof stellar systems")
    ax_systems.text(0.015, 0.96, "(c)", transform=ax_systems.transAxes,
                    va="top", ha="left", fontweight="bold")
    ax_systems.grid(True, which="both", alpha=0.22)

    ax_high_mass.set_xscale("log")
    ax_high_mass.set_xlim(high_mass_threshold, 150.0)
    ax_high_mass.set_ylim(0.9945, 1.0003)
    ax_high_mass.set_xticks([10, 20, 50, 100, 150], ["10", "20", "50", "100", "150"])
    ax_high_mass.xaxis.set_minor_formatter(NullFormatter())
    ax_high_mass.set_yticks([0.995, 0.9975, 1.0])
    ax_high_mass.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=2))
    ax_high_mass.tick_params(axis="both", which="major", labelsize=8, length=3, pad=3)
    ax_high_mass.tick_params(axis="x", which="minor", length=0)
    ax_high_mass.set_title(r"Zoom: $M_1 \geq 10\,M_\odot$", fontsize=9, pad=5)
    ax_high_mass.grid(True, alpha=0.22)

    ax_cumulative.set_ylim(0.0, 1.01)
    ax_cumulative.set_ylabel("Cumulative fraction\nof stellar birth mass")
    ax_cumulative.grid(True, which="both", alpha=0.22)
    ax_cumulative.text(
        0.015, 0.96, "(b)", transform=ax_cumulative.transAxes,
        va="top", ha="left", fontweight="bold",
    )
    ax_cumulative.legend(
        handles=line_handles, loc="lower right", frameon=False, fontsize=9,
        title="IMF (color)",
    )
    ax_cumulative.text(
        0.025, 0.91,
        "Solid lines show the Offner fit and dashed lines show van Haaften.\n"
        "Birth mass includes both primary and companion stars.",
        transform=ax_cumulative.transAxes, va="top", ha="left", fontsize=8.5,
    )

    fig.suptitle(
        "Stellar multiplicity, birth mass, and system counts",
        fontsize=13,
    )
    fig.savefig(output_dir / "multiplicity_fraction_imf_comparison.pdf")

    print("Offner-based sigmoid fit:")
    print(
        f"  f(M) = {low:.4f} + {high - low:.4f} / "
        f"[1 + ({turnover:.4f}/M)^{exponent:.4f}]"
    )
    print("  M is in solar masses. Fit points use geometric mass-bin centers.")
    print("  M1 [Msun] | Offner-data fit | Haaften 2013")
    for mass in (0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 6.0, 12.0, 30.0, 100.0):
        print(
            f"  {mass:8.2f} | {offner_based_fraction(mass):14.3f} | "
            f"{haaften_fraction(mass):13.3f}"
        )

    print("System count with M1 <= 1 Msun (both multiplicity models):")
    for scheme, fraction in system_cdf_at_one.items():
        print(f"  {scheme}: {fraction:.1%}")

    print("System count with M1 > 10 Msun (both multiplicity models):")
    for scheme, fraction in system_cdf_at_ten.items():
        print(f"  {scheme}: {1 - fraction:.3%}")

    print("Birth mass fraction below 1 Msun and binaries per 10^6 Msun formed")
    for scheme, by_model in results.items():
        print(f"  {scheme}:")
        for name, (mass_fraction, count_8_20, count_20_50) in by_model.items():
            print(
                f"    {name:11s}  M1<=1: {mass_fraction:.1%}  "
                f"M1=8–20: {count_8_20 * 1e6:,.0f}  "
                f"M1=20–50: {count_20_50 * 1e6:,.0f}"
            )


if __name__ == "__main__":
    main()
