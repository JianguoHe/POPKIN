"""Plot phase-coloured single-star HR diagrams, following Riley et al. (2022), Fig. 5.

Run with ``python tests/test_evolve/plot_hrd.py`` from the POPKIN environment.
The output is written beside this script under figures/HRD.pdf.
The tracks span 0.5--150 Msun and use Merritt2026 winds, Maltsev2025 CCSN
remnants, and Marchant pair instability, with a 14 Gyr age limit. LBV winds
use the additive Hurley prescription. The COMPAS
reference plotting script uses 13.7 Gyr. White dwarfs are marked at formation;
their cooling tracks and neutron-star/black-hole tracks are not plotted.
"""

from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import matplotlib.patheffects as path_effects
import numpy as np

from popkin.constants import T_eff_sun
from popkin.stars import single_star as single_star_module
from popkin.stars.single_star import SingleStar


SCRIPT_DIR = Path(__file__).resolve().parent
FIGURE_DIR = SCRIPT_DIR / "figures"
METALLICITIES = (0.02, 0.001)
MASS_GRID = np.array([
    0.5, 0.7, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5, 3.2, 4.0, 5.2,
    6.5, 8.2, 10.3, 13.0, 16.5, 21.0, 26.0, 33.0, 45.0, 65.0, 90.0,
    115.0, 150.0,
])
# Replace the reference 6.5 Msun track to sample each metallicity's ONeWD window.
ONeWD_MASSES = {0.02: 7.3, 0.001: 6.0}
MAX_TIME_MYR = 14000.0
LOG_T_LIMITS = (5.8, 3.2)
LOG_L_LIMITS = (-1.7, 7.1)

# Raw Hurley stellar-type numbers. Types 0 and 1 share the MS colour.
# FGB here is the phase called GB in POPKIN's processed catalogues.
PHASE_STYLES = {
    0: ("MS", "#edb844"),
    1: ("MS", "#edb844"),
    2: ("HG", "#ed781b"),
    3: ("FGB", "#93c3df"),
    4: ("CHeB", "#389dcc"),
    5: ("EAGB", "#3caa61"),
    6: ("TPAGB", "#a4d98f"),
    7: ("HeMS", "#6132a0"),
    8: ("HeHG", "#a125b5"),
    9: ("HeGB", "#d94b86"),
    10: ("HeWD", "#765039"),
    11: ("COWD", "#aa6840"),
    12: ("ONeWD", "#e68b55"),
}


def _evolve_tracks():
    """Return independent raw tracks and restore the caller's physics settings."""
    if hasattr(SingleStar, "class_type"):
        raise RuntimeError(
            "Run this diagnostic with jit_enabled=False; its model settings "
            "are applied temporarily to the Python SingleStar class."
        )

    tracks = {}
    with patch.multiple(
        single_star_module,
        wind_model="merritt2026",
        ccsn_remnant_prescription="maltsev2025",
        ccsn_remnant_maltsev_fallback=0.5,
        ccsn_remnant_maltsev_fallback_model="B",
    ):
        for metallicity in METALLICITIES:
            tracks[metallicity] = []
            mass_grid = np.where(
                MASS_GRID == 6.5, ONeWD_MASSES[metallicity], MASS_GRID,
            )
            for index, mass in enumerate(mass_grid):
                star = SingleStar(type=1, mass=float(mass), Z=metallicity, index=index,
                                  max_evolution_time_myr=MAX_TIME_MYR)
                star.evolve()
                data = star.data.copy()
                if not np.isclose(data["time"][-1], MAX_TIME_MYR, atol=1e-6, rtol=0):
                    raise RuntimeError(
                        f"Incomplete evolution for M={mass:g}, Z={metallicity:g}: "
                        f"last age is {data['time'][-1]:g} Myr"
                    )
                if mass == ONeWD_MASSES[metallicity] and star.type != 12:
                    raise RuntimeError(
                        f"Expected an ONeWD for M={mass:g}, Z={metallicity:g}; "
                        f"got final type={star.type}"
                    )
                tracks[metallicity].append((mass, data))
                print(
                    f"Z={metallicity:g}, M_ZAMS={mass:g} Msun: "
                    f"{len(data)} steps, final type={star.type}", flush=True,
                )
    return tracks


def _lbv_boundary(log_temperature):
    """Translate SingleStar.is_lbv_like's two inequalities into HR coordinates.

    For H-rich types 0--6, L > 6e5 and 1e-5 R sqrt(L) > 1, with solar
    luminosities/radii. Using R = sqrt(L) (T_sun / T_eff)**2 gives
    log10(L) > max(log10(6e5), 5 + 2 log10(T_eff / T_sun)).
    """
    return np.maximum(
        np.log10(6.0e5),
        5.0 + 2.0 * (np.asarray(log_temperature) - np.log10(T_eff_sun)),
    )


def _plot_background(ax):
    """Add constant-radius contours and the implemented H-rich LBV regime."""
    log_temperature = np.linspace(min(LOG_T_LIMITS), max(LOG_T_LIMITS), 600)
    boundary = _lbv_boundary(log_temperature)
    ax.fill_between(
        log_temperature, boundary, LOG_L_LIMITS[1],
        where=boundary < LOG_L_LIMITS[1], interpolate=True,
        color="#dedede", alpha=0.4, zorder=0,
    )
    visible = boundary <= LOG_L_LIMITS[1]
    ax.plot(
        log_temperature[visible], boundary[visible],
        color="#888888", linestyle=":", linewidth=1.1, zorder=1,
    )
    ax.text(3.91, 6.83, "LBV regime", color="#777777", fontsize=11, ha="center")

    # Stefan--Boltzmann law: log L = 2 log R + 4 log(T / T_sun).
    for log_radius in range(-3, 4):
        log_luminosity = 2.0 * log_radius + 4.0 * (
            log_temperature - np.log10(T_eff_sun)
        )
        ax.plot(
            log_temperature, log_luminosity,
            color="#d4d4d4", linewidth=0.65, zorder=0,
        )
        # Keep giant-radius labels in the cool-side margin.
        if log_radius > 0:
            label_x = 3.34
            label_y = 2.0 * log_radius + 4.0 * (label_x - np.log10(T_eff_sun))
        else:
            label_y = -1.36
            label_x = np.log10(T_eff_sun) + (label_y - 2.0 * log_radius) / 4.0
        radius_label = f"{10.0 ** log_radius:g}"
        ax.text(
            label_x, label_y, rf"${radius_label}\,R_\odot$",
            fontsize=8, color="#989898", rotation=np.degrees(np.arctan2(-4.0, -1.0)),
            transform_rotates_text=True, rotation_mode="anchor", ha="center", va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
            zorder=1,
        )


def _plot_track(ax, mass, data):
    """Colour continuous non-remnant segments and mark the first WD row."""
    valid = (
        np.isfinite(data["Teff"]) & (data["Teff"] > 0.0)
        & np.isfinite(data["L"]) & (data["L"] > 0.0)
    )
    points = np.full((len(data), 2), np.nan)
    points[valid, 0] = np.log10(data["Teff"][valid])
    points[valid, 1] = np.log10(data["L"][valid])
    stellar_types = data["type"]
    non_remnant = valid & (stellar_types <= 9)

    # Keep the track continuous across phase transitions; each step inherits
    # the phase label of its starting row.
    segment_mask = non_remnant[:-1] & non_remnant[1:]
    segments = np.stack((points[:-1], points[1:]), axis=1)[segment_mask]
    segment_colours = [PHASE_STYLES[int(t)][1] for t in stellar_types[:-1][segment_mask]]
    ax.add_collection(LineCollection(
        segments, colors=segment_colours, linewidths=1.25, zorder=3,
    ))

    wd_indices = np.flatnonzero(valid & (stellar_types >= 10) & (stellar_types <= 12))
    if wd_indices.size:
        i = wd_indices[0]
        ax.scatter(
            *points[i], s=10, color=PHASE_STYLES[int(stellar_types[i])][1],
            edgecolors="white", linewidths=0.25, zorder=4,
        )

    initial = np.flatnonzero(non_remnant)[0]
    x, y = points[initial]
    label_offset = (-7, 3) if mass == 115.0 else (-7, 0)
    ax.annotate(
        rf"${mass:g}\,M_\odot$", xy=(x, y), xytext=label_offset,
        textcoords="offset points", ha="right", va="center", fontsize=8.5,
        color="#292929", zorder=5,
        path_effects=[path_effects.withStroke(linewidth=2.2, foreground="white")],
    )


def plot_hrd():
    """Generate the two-metallicity diagnostic figure without changing defaults."""
    tracks = _evolve_tracks()
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "axes.linewidth": 0.9,
        "pdf.fonttype": 42,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(14.0, 9.5), sharex=True, sharey=True)
        for ax, metallicity in zip(axes, METALLICITIES):
            _plot_background(ax)
            for mass, data in tracks[metallicity]:
                _plot_track(ax, mass, data)
            ax.set_xlim(*LOG_T_LIMITS)
            ax.set_ylim(*LOG_L_LIMITS)
            ax.set_xlabel(r"$\log_{10}(T_{\rm eff}/{\rm K})$")
            ax.set_ylabel(r"$\log_{10}(L/L_\odot)$")
            ax.text(
                0.025, 0.98, rf"$Z = {metallicity:g}$",
                transform=ax.transAxes, ha="left", va="top", fontsize=13,
            )
            ax.minorticks_on()
            ax.tick_params(which="both", direction="in", top=True, right=True, labelleft=True)

            handles = [
                Line2D(
                    [0], [0], color=colour, linewidth=2.4, label=label,
                    marker="o" if stellar_type >= 10 else None,
                    markersize=3, linestyle="None" if stellar_type >= 10 else "-",
                )
                for stellar_type, (label, colour) in PHASE_STYLES.items()
                if stellar_type != 0
            ]
            ax.legend(
                handles=handles, loc="lower left", frameon=False,
                fontsize=9.5, labelcolor="linecolor", handlelength=1.4,
                labelspacing=0.27, borderaxespad=0.7,
            )

        fig.subplots_adjust(left=0.075, right=0.985, bottom=0.105, top=0.97, wspace=0.19)
        fig.text(
            0.53, 0.025,
            "Merritt (2026) winds + Hurley LBV  |  Maltsev (2025) CCSN + Marchant PPISN/PISN  |  age limit: 14 Gyr",
            ha="center", va="center", fontsize=10, color="#555555",
        )
        FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        output = FIGURE_DIR / f"HRD.pdf"
        fig.savefig(output, dpi=300, facecolor="white")
        print(f"Saved: {output}")
        plt.close(fig)


if __name__ == "__main__":
    plot_hrd()
