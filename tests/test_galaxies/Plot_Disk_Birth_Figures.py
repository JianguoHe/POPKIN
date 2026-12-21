"""Reproduce methods-paper Figures 3–5 from the adopted birth-model tables."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import AsinhNorm
from matplotlib.ticker import MultipleLocator
from scipy.special import roots_legendre
from scipy.stats import norm

from Disk_Birth_Radial import read_profiles, write_figure as plot_birth_radii

SCRIPT_DIR = Path(__file__).resolve().parent


def read_table(directory, name):
    with (directory / f'Disk_Birth_{name}.csv').open(newline='') as handle:
        return list(csv.DictReader(handle))


def plot_formation_history(source, destination):
    red, blue = '#9d372e', '#21669a'
    rates = read_table(source, 'SFR')
    edges = np.arange(14)
    high = np.array([float(r['high_sfr_Msun_yr']) for r in rates])
    low = np.array([float(r['low_sfr_Msun_yr']) for r in rates])
    raw = np.array([float(r['low_sfr_raw_Msun_yr']) for r in rates])
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 2.43), layout='constrained')
    left.stairs(high, edges, color=red, lw=1.7, label=r'High $\alpha$')
    left.stairs(low, edges, color=blue, lw=1.7, label=r'Low $\alpha$')
    left.stairs(raw, edges, color=blue, lw=1.1, ls=(0, (3, 2)), label=r'Low $\alpha$ (uncorrected)')
    left.stairs(high + low, edges, color='#515a64', lw=1.1, alpha=.8, label='Both disks')
    left.set(ylabel=r'SFR ($M_\odot\,\mathrm{yr}^{-1}$)', ylim=(0, 9.0))
    left.legend(loc='upper left', fontsize=7.5, handlelength=1.6, borderpad=.25)
    for values, color in [(high, red), (low, blue), (raw, blue)]:
        integrated = np.r_[np.cumsum(values[::-1])[::-1], 0]
        right.plot(edges, integrated, color=color, lw=1.7 if values is not raw else 1.1,
                   ls='-' if values is not raw else (0, (3, 2)))
    right.set(ylim=(0, 36), ylabel=r'Mass formed earlier ($10^9\,M_\odot$)')
    for ax in [left, right]:
        ax.axvspan(0, 1, color='#e0ebf2', zorder=0)
        ax.axvspan(11, 13, color='#f7e9e4', zorder=0)
        ax.set(xlabel=r'Lookback time, $\tau$ (Gyr)', xlim=(0, 13), xticks=[0, 2, 4, 6, 8, 10, 13])
        ax.xaxis.set_minor_locator(MultipleLocator(1))
        ax.grid(axis='y', color='#dfe5ea', lw=.65)
        ax.set_axisbelow(True)
    fig.savefig(destination / 'SFH_Formation_History.pdf')
    plt.close(fig)


def plot_metallicity(source, destination, *, prepared=None):
    bins = read_table(source, 'Metallicity_Bins')
    abundance_edges = np.linspace(-1.3, .7, 201)
    windows = [0, 1, 3, 5, 7, 9, 11, 13]
    bounds = [0, 2, 4, 6, 8, 10, 12, 25]
    annuli = list(zip(bounds[:-1], bounds[1:]))

    def key(row):
        return row['alpha'], int(row['tau_lo_gyr']), int(row['tau_hi_gyr'])

    radial = {key(row): row for row in read_table(source, 'Radial')}
    correlations = {key(row): float(row['rho']) for row in read_table(source, 'Chemistry')}

    def metallicity_cdf(window):
        """CDF of the continuous, piecewise-uniform Imig abundance marginal."""
        rows = [row for row in bins if key(row) == window]
        if not rows:
            return np.zeros_like(abundance_edges)
        lower, upper, probability = np.array([
            [float(row[name]) for name in ('MH_lo', 'MH_hi', 'probability')]
            for row in rows
        ]).T
        probability /= probability.sum()
        overlaps = np.clip((abundance_edges[:, None] - lower) / (upper - lower), 0, 1)
        cdf = overlaps @ probability
        cdf[abundance_edges <= lower.min() + 1e-12] = 0
        cdf[abundance_edges >= upper.max() - 1e-12] = 1
        return cdf

    # In each ring use constant area density; extend the outer ring with the
    # observed outer exponential from Elia's Fig. 6 (1.55 kpc).
    x, w = np.polynomial.legendre.leggauss(96)
    young_mass = np.zeros(abundance_edges.size - 1)
    for j, (lo, hi) in enumerate(annuli):
        r = (hi - lo) / 2 * x + (lo + hi) / 2
        rw = w * r * np.exp(-(r - lo) / 1.55) if j == len(annuli) - 1 else w * r
        rw /= rw.sum()
        cdf = norm.cdf((abundance_edges[:, None] + .074 * (r - 8)) / .05) @ rw
        young_mass += float(radial['low', 0, 1][f'R_{lo}_{hi}']) * np.diff(cdf)
    if prepared is not None:
        from popkin.galaxies.MW.birth_chemistry import YoungDiskMetallicity
        cdf = prepared.disks[0].radial_profile
        young_mass = YoungDiskMetallicity(cdf.edges, cdf.probabilities).probability_between(
            abundance_edges[:-1], abundance_edges[1:],
        )
    young_mass /= young_mass.sum()

    def conditional_annuli(window):
        """Compute abundance-bin probabilities conditional on each target annulus."""
        from popkin.config.controls_default import milky_way_birth_radial_fractions

        alpha, lo, hi = window
        fractions = np.array(milky_way_birth_radial_fractions[f'{alpha}_alpha_disk'][lo, hi])
        rho = correlations[window]
        if prepared is not None:
            from popkin.galaxies.MW.birth_sampling import _disk_parameters
            disk_key = next(i for i, seq, epoch, _ in _disk_parameters(None)
                            if seq == f'{alpha}_alpha_disk' and epoch == (lo, hi))
            fractions = np.diff(prepared.disks[disk_key].radial_profile.cdf(bounds))
            rho = prepared.disk_marginals[disk_key].rho
        fractions /= fractions.sum()
        u_edges = np.r_[0., fractions.cumsum()]
        u_edges[-1] = 1.
        target_cdf = metallicity_cdf(window)
        v = norm.ppf(target_cdf)
        sigma = np.sqrt(1 - rho**2)
        nodes, weights = roots_legendre(256)
        result = np.zeros((len(annuli), abundance_edges.size - 1))
        for j, (left, right) in enumerate(zip(u_edges[:-1], u_edges[1:])):
            if fractions[j] == 0:
                continue
            # The radius percentile is uniform between the percentile edges of the annulus.
            u = (left + right) / 2 + (right - left) / 2 * nodes
            cdf = norm.cdf((v[:, None] - rho * norm.ppf(u)) / sigma) @ (weights / 2)
            result[j] = np.maximum(np.diff(cdf), 0)
        np.testing.assert_allclose(result.sum(axis=1), fractions > 0, atol=1e-12)
        np.testing.assert_allclose(fractions @ result, np.diff(target_cdf), atol=1e-7)
        return result

    ages = {'low': (3, 5), 'high': (5, 7)}
    marginal_mass = {
        alpha: np.array([
            young_mass if (alpha, lo) == ('low', 0) else np.diff(metallicity_cdf((alpha, lo, hi)))
            for lo, hi in zip(windows[:-1], windows[1:])
        ]) for alpha in ages
    }
    annular_mass = {alpha: conditional_annuli((alpha, lo, hi)) for alpha, (lo, hi) in ages.items()}
    peak = max(np.max(m / np.diff(abundance_edges)) for m in (*marginal_mass.values(), *annular_mass.values()))
    top = next(level for level in (2, 4, 6, 8, 10, 15, 20, 40, np.ceil(peak)) if level >= peak)
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.93), sharey=True, layout='constrained')
    color_norm = AsinhNorm(linear_width=.7, vmin=0, vmax=top)
    colorbar_levels = [v for v in (0, .5, 1, 2, 4, 8, 15, 30) if v < .9*top] + [top]

    def plot_mdf(ax, x_edges, mass, title, y_label=False):
        density = mass.T / np.diff(abundance_edges)[:, None]
        density = np.ma.masked_where(density < 1e-5, density)
        mesh = ax.pcolormesh(x_edges, abundance_edges, density, cmap='Blues',
                             norm=color_norm, rasterized=True)
        for center, p in zip((np.asarray(x_edges[1:]) + x_edges[:-1]) / 2, mass):
            if p.sum() > 0:
                lo, mid, hi = np.interp([.16, .5, .84], np.r_[0, p.cumsum() / p.sum()],
                                        abundance_edges)
                ax.errorbar(center, mid, yerr=[[mid - lo], [hi - mid]], fmt='o',
                            c='#7f302e', ms=3, capsize=2.2, lw=.85)
        ax.axhline(np.log10(.03 / .0142), c='#34343a', ls=(0, (2, 2)), lw=.85)
        ax.set(title=title, xlim=(x_edges[0], x_edges[-1]), ylim=(-1.08, .62))
        ax.yaxis.set_minor_locator(MultipleLocator(.1))
        if y_label:
            ax.set_ylabel(r'$[\mathrm{M/H}]$ (dex)')
        return mesh

    for col, alpha in enumerate(['low', 'high']):
        ax = axes[0, col]
        plot_mdf(ax, windows, marginal_mass[alpha], rf'{alpha.capitalize()} $\alpha$', col == 0)
        ax.set(xlabel=r'Lookback time, $\tau$ (Gyr)', xticks=[0, 1, 3, 5, 7, 9, 11, 13])

        ax = axes[1, col]
        lo, hi = ages[alpha]
        mesh = plot_mdf(ax, np.arange(len(bounds)), annular_mass[alpha],
                        rf'{alpha.capitalize()} $\alpha$, {lo}–{hi} Gyr', col == 0)
        ax.set(xlabel='Birth-radius annulus (kpc)', xticks=np.arange(len(annuli)) + .5,
               xticklabels=[f'{a}–{b}' for a, b in annuli])
        ax.tick_params(axis='x', labelsize=8)

    cb = fig.colorbar(mesh, ax=axes, aspect=28, pad=.025, fraction=.05, ticks=colorbar_levels, format='%g')
    cb.set_label(r'Formed-mass PDF (dex$^{-1}$)')
    fig.savefig(destination / 'SFH_Metallicity.pdf', dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=SCRIPT_DIR / 'data')
    parser.add_argument('--output-dir', type=Path, default=SCRIPT_DIR / 'figures')
    parser.add_argument('--runtime', action='store_true', help='Prepare the static sampler for the MDF figure.')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'legend.frameon': False})
    plot_formation_history(args.data_dir, args.output_dir)
    prepared = None
    if args.runtime:
        from popkin.galaxies import MilkyWay
        galaxy = MilkyWay()
        galaxy.prepare_birth_sampler(seed=79152701)
        prepared = galaxy._birth_sampler
    plot_metallicity(args.data_dir, args.output_dir, prepared=prepared)
    from popkin.config.controls_default import milky_way_birth_radial_fractions

    plot_birth_radii(read_profiles(args.data_dir / 'Disk_Birth_Radial.csv'),
                     args.output_dir / 'SFH_Birth_Radii.pdf',
                     adopted=milky_way_birth_radial_fractions)


if __name__ == '__main__':
    main()
