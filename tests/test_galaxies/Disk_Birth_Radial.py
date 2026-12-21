"""Extract birth-ring fractions and effective disk lengths for a POPKIN model.

Pass the original Ratcliffe+2026 Fig. 7 image and, if available, Elia+2022's
arXiv PDF to independently re-extract its present-day profile. The fit is a
one-parameter projection onto a truncated exponential surface density; it
is not an Agama qDF fit. No production code is imported or modified.

Ratcliffe: DOI 10.1051/0004-6361/202557057, arXiv:2509.02691v1,
figs05/high_low_alpha_sfhs.jpg (1625x3221).
Elia: arXiv:2211.05573, Fig. 6 lower panel (page 9 in the arXiv PDF).
Usage: python Disk_Birth_Radial.py --plot-from-table  # methods-paper Figure 4
       python Disk_Birth_Radial.py FIG7.jpg [--figures]
       python Disk_Birth_Radial.py FIG7.jpg --elia-pdf ELIA.pdf [--figures]
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import minimize_scalar


SCRIPT_DIR = Path(__file__).resolve().parent
RINGS = np.array([0, 2, 4, 6, 8, 10, 12, 25], dtype=float)
# Vector readout of the published cumulative curve, rebinned to RINGS.
ELIA_RINGS = np.array([0.0440859, 0.1082277, 0.3939392, 0.2618816,
                       0.1381724, 0.0340572, 0.0196361])


def extract_rings(image, threshold=25):
    rgb = np.asarray(Image.open(image).convert("RGB"), dtype=np.int16)
    if rgb.shape != (3221, 1625, 3):
        raise ValueError("Expected the original 1625x3221 arXiv image")
    # Original figure pixel coordinates read from the black ticks/spines.
    pixels = [1576.0, 1374.0, 1172.0, 970.0, 768.0, 566.0, 363.0]
    slope, origin = np.polyfit(np.arange(0, 13, 2), pixels, 1)
    bottom_pixels = [585, 993, 1400, 1808, 2216, 2623, 3031]
    dy = (585 - 223) / 4  # 0-to-4 major tick separation, common to all panels
    lat = np.arange(0, 13.001, 0.01)
    x = np.arange(190, 1575)
    output = np.zeros((2, len(bottom_pixels), len(lat)))
    for k, y0 in enumerate(bottom_pixels):
        patch = rgb[y0-390:y0+2, x, :]
        red, green, blue = patch.transpose(2, 0, 1)
        masks = ((red - green > threshold) & (red - blue > threshold),
                 (blue - red > threshold) & (blue - green > threshold))
        if k == 0:
            # Remove the line samples inside the legend rectangle.
            for mask in masks:
                mask[:365 - (y0 - 390), x >= 1215] = False
        for j, mask in enumerate(masks):
            yg, xg = np.nonzero(mask)
            grouped = np.unique(xg)
            vals = np.array([np.median(yg[xg == index]) for index in grouped])
            age = (x[grouped] - origin) / slope
            # The flat zero curves are drawn just above the shared spine;
            # their colored pixels are about 2.5 px above its center.
            rate = np.maximum((387.5 - vals) / dy, 0.0)
            rate[rate < 0.018] = 0.0  # about 1.6 pixels: reject baseline fringes
            output[j, k] = np.interp(lat, age[::-1], rate[::-1], left=0, right=0)
    return lat, output


def elia_rings(path):
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        page = pdf.pages[8]
        curves = [c for c in page.curves if c["x0"] >= 82.049 and c["top"] > 210
                  and c["x1"] < 270 and len(c["pts"]) > 100]
        x, y = np.array(sorted({p for c in curves for p in c["pts"]})).T
    r = 16 * (x - x[0]) / (x[-1] - x[0])
    f = np.interp(RINGS, r, (y[0] - y) / (y[0] - y[-1]))
    fractions = np.diff(f)
    np.testing.assert_allclose(fractions, ELIA_RINGS, atol=1e-6)
    return fractions


def exponential_rings(length):
    scaled = RINGS / length
    cdf = 1 - (1 + scaled) * np.exp(-scaled)
    return np.diff(cdf / cdf[-1])


def effective_length(fractions):
    best = minimize_scalar(
        lambda rd: -fractions @ np.log(exponential_rings(rd)),
        method="bounded", bounds=(0.4, 8.0)
    )
    fit = exponential_rings(best.x)
    return best.x, np.max(np.abs(np.cumsum(fit - fractions)))


def build_profiles(age, rate, young):
    # Coarser age bins avoid treating smaller-scale features in a digitized
    # SFH (underlying age errors ~1.5 Gyr) as calibrated structure.
    intervals = ((0, 1), (1, 3), (3, 5), (5, 7), (7, 9), (9, 11), (11, 13))
    records = []
    for i, name in enumerate(("high", "low")):
        for lo, hi in intervals:
            cut = (age >= lo) & (age <= hi)
            mass = np.trapezoid(rate[i][:, cut], age[cut], axis=1)
            if i == 0 and hi <= 3:
                continue  # no star formation in adopted Imig SFH
            source = "Ratcliffe Fig. 7"
            if i == 1 and hi == 1:
                source = "Elia Fig. 6"
                fractions = young
            elif i == 0 and hi == 5:
                source = "Ratcliffe 5-7 Gyr (proxy)"
                sel = (age >= 5) & (age <= 7)
                mass = np.trapezoid(rate[i][:, sel], age[sel], axis=1)
                fractions = mass / mass.sum()
            elif i == 1 and lo == 11:
                source = "Ratcliffe 9-11 Gyr (proxy)"
                sel = (age >= 9) & (age <= 11)
                mass = np.trapezoid(rate[i][:, sel], age[sel], axis=1)
                fractions = mass / mass.sum()
            else:
                fractions = mass / mass.sum()
            length, residual = effective_length(fractions)
            records.append((name, lo, hi, source, length, residual, *fractions))
    return records


def read_profiles(path):
    """Read the published ring fractions and exponential fits without re-digitizing."""
    with path.open(newline="") as source:
        return [
            (row["alpha"], int(row["tau_lo_gyr"]), int(row["tau_hi_gyr"]), row["source"],
             float(row["Rd_kpc"]), float(row["max_cdf_error"]),
             *(float(row[f"R_{a:g}_{b:g}"]) for a, b in zip(RINGS[:-1], RINGS[1:], strict=True)))
            for row in csv.DictReader(source)
        ]


def write_figure(records, destination, *, adopted=None):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 4.8), sharex=True, sharey=True,
                             layout="constrained")
    panels = [("low", 0), ("low", 3), ("low", 7),
              ("high", 5), ("high", 7), ("high", 11)]
    annulus_labels = [f"{a:g}–{b:g}" for a, b in zip(RINGS[:-1], RINGS[1:], strict=True)]
    for ax, (name, start) in zip(axes.flat, panels, strict=True):
        _, lo, hi, _, length, _, *p = next(r for r in records if r[:2] == (name, start))
        color = "#295f90" if name == "low" else "#a44035"
        # Display equal-width categories, including the 12–25 kpc annulus.
        x = np.arange(0, 14, 2)
        use = p if adopted is None else adopted[f'{name}_alpha_disk'][lo,hi]
        ax.bar(x, use, align="edge", width=2, alpha=.24, color=color, edgecolor=color,
               linewidth=1.0, label="Adopted rings")
        ax.stairs(exponential_rings(length), np.arange(0, 16, 2), color=color,
                  lw=1.6, label="Best single exponential")
        if name == "high":
            ax.stairs(exponential_rings(2.33), np.arange(0, 16, 2), color="#5d6267",
                      lw=1.0, ls=(0, (3, 2)), label="Bovy et al. (2016)")
        ax.set_title(rf"{name.capitalize()} $\alpha$ · {lo}–{hi} Gyr", loc="left", fontsize=10)
        ax.text(.97, .95, rf"$R_d={length:.2f}$ kpc", transform=ax.transAxes,
                ha="right", va="top", color=color)
        ax.grid(axis="y", lw=.5, color="#d6dce1")
        ax.set_axisbelow(True)
        ax.set_xticks(np.arange(1, 14, 2), annulus_labels, rotation=32)
        ax.tick_params(axis="x", labelbottom=True)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylim(0, .64)
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=7,
                      handlelength=1.8, bbox_to_anchor=(0, .93))
    axes[1, 0].legend(loc="upper right", frameon=False, fontsize=7,
                      handlelength=1.8, bbox_to_anchor=(1, .79),
                      labels=["Bovy et al. (2016)"], handles=[axes[1, 0].patches[-1]])
    fig.supxlabel("Birth-radius annulus (kpc)")
    fig.supylabel("Fraction of formed mass per annulus")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?")
    parser.add_argument("--elia-pdf", type=Path)
    parser.add_argument("--figures", action="store_true")
    parser.add_argument("--plot-from-table", action="store_true",
                        help="reproduce the paper figure from the checked-in CSV")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "figures")
    args = parser.parse_args()
    data_path = SCRIPT_DIR / "data" / "Disk_Birth_Radial.csv"
    figure_path = args.output_dir / "SFH_Birth_Radii.pdf"
    if args.plot_from_table:
        if args.image or args.elia_pdf or args.figures:
            parser.error("--plot-from-table cannot be combined with digitization options")
        from popkin.config.controls_default import milky_way_birth_radial_fractions

        write_figure(read_profiles(data_path), figure_path, adopted=milky_way_birth_radial_fractions)
        return
    if args.image is None:
        parser.error("provide the original image or use --plot-from-table")
    young = elia_rings(args.elia_pdf) if args.elia_pdf else ELIA_RINGS
    records = build_profiles(*extract_rings(args.image), young)
    comparison = build_profiles(*extract_rings(args.image, threshold=40), young)
    print("Max threshold sensitivity in a ring fraction:",
          max(np.max(np.abs(np.array(a[6:]) - b[6:])) for a, b in zip(records, comparison)))
    print("pop age Rd max_CDF_err   fractions by 2 kpc ring (last: 12-25 kpc)")
    for name, lo, hi, source, length, error, *p in records:
        np.testing.assert_allclose(sum(p), 1, atol=1e-6)
        print(f"{name:4} {lo:2}–{hi:2} {length:.2f} {error:7.3f}",
              " ".join(f"{100*x:5.1f}" for x in p), source)
    if args.figures:
        with data_path.open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["alpha", "tau_lo_gyr", "tau_hi_gyr", "source", "Rd_kpc", "max_cdf_error",
                             "R_0_2", "R_2_4", "R_4_6", "R_6_8", "R_8_10", "R_10_12", "R_12_25"])
            for record in records:
                writer.writerow((*record[:4], *(f"{x:.7f}" for x in record[4:])))
        write_figure(records, figure_path)


if __name__ == "__main__":
    main()
