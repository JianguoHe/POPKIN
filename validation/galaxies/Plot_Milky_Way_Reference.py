"""Refresh the production birth figures and plot a matched Imig comparison.

The height report comes from Disk_Birth_Potential_Production.py warm_both.
The velocity report comes from Disk_Growth_Radial_Dispersion.py.
The chemistry report comes from Disk_Imig_Chemical_Calibration.py.
The radial and spatial MDF panels come from Disk_Birth_Radius_Calibration.py.
The observation figure can also be reproduced from its compact JSON summary.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from Disk_Birth_Action_Calibration import plot_guiding_radius_weights, plot_radial_validation
from Galactic_Perturbation_Cohorts import plot_background
from Plot_Disk_Birth_Figures import plot_metallicity
from popkin.config.model_defaults import (
    milky_way_birth_radial_fractions, milky_way_birth_radius_edges_kpc,
)
from popkin.galaxies import MilkyWay
from popkin.galaxies.MW.agama_sampling import _qdf_distribution_function
from popkin.galaxies.MW.birth_sampling import _disk_parameters

HERE = Path(__file__).resolve().parent
SEED = 79152701
RADIUS_PRIOR_LABEL = 'Ratcliffe birth radii'
BACKGROUND_ONLY_LABEL = 'Evolving background only'
HEIGHT_AGES = (('LOW', '2.51–5.01'), ('LOW', '5.01–7.94'), ('HIGH', '3.16–7.94'))


def observation_summary(report):
    def comparison(alpha, age):
        match = report[alpha]['comparison']['0.0']
        return match['variants']['warm_both'][age], match['observation'][age]

    height = []
    for alpha, age in HEIGHT_AGES:
        model, fit = comparison(alpha, age)
        height.append(dict(alpha=alpha, age=age, model=model['height'][2],
                           fit=fit['height'][2], effective_n=model['neff'][2]))
    model, fit = comparison('HIGH', '7.94–12.59')
    return dict(n=report['n'], height=height, radial=dict(model=model['radial'], fit=fit['radial'],
                solar_mc95=model['solar_radial_mc95'], effective_n=model['neff']))


def radial_dispersion_summary(report):
    comparison = report['velocity']['0.15']
    observed = comparison['observation']
    control = comparison['models']['moderate36']
    observed_ci = control['intervals']['sigma_vR']['obs_ci95']
    models = []
    for growth, key in (('moderate', 'moderate36'), ('wagg', 'wagg36')):
        amplitudes = report['growth'][growth]
        model = comparison['models'][key]
        models.append(dict(growth=growth, sigma_R=model['sigma_vR'],
                           ci95=model['intervals']['sigma_vR']['model_ci95'],
                           disk_fraction=amplitudes['disk_initial_mass_fraction'],
                           halo_fraction=amplitudes['halo_initial_amplitude_fraction']))
    return dict(log_age_scatter_dex=0.15, observed_n=observed['n'],
                observation=dict(sigma_R=observed['sigma_vR'], ci95=observed_ci), models=models)


def chemistry_summary(report):
    from Disk_Imig_Global_Calibration import CHEM_EDGES

    edges = report['radial_edges']
    annulus = edges.index(7.)
    if edges[annulus + 1] != 9.:
        raise ValueError('The chemistry comparison requires the held-out 7–9 kpc annulus')
    age = '2.51–5.01'
    comparison = report['present']['LOW']['0.0']
    obs = comparison['observation'][age]['mdf'][annulus]
    models = {key: comparison['variants'][key][age] for key in ('same_prior', 'calibrated')}
    # CHEM_EDGES excludes the lower and upper overflow bins. Both have
    # zero probability for this age and metallicity selection.
    def finite_bins(values):
        if len(values) != len(CHEM_EDGES) + 1 or not np.isclose(values[0] + values[-1], 0.):
            raise ValueError('Unexpected chemistry mass outside the finite bins')
        return values[1:-1]

    return dict(age=age, annulus_kpc=[7., 9.], edges=CHEM_EDGES.tolist(), observation=finite_bins(obs),
                models={key: dict(probabilities=finite_bins(row['mdf'][annulus]), tv=row['mdf_tv'][annulus])
                        for key, row in models.items()})


def radius_comparison(report):
    """Keep only the plotted, matched-age comparisons from the orbit replay."""
    edges = np.asarray(report['chemistry_edges'])
    rich = np.r_[False, edges[:-1] >= .2 - 1.e-10, True]
    result = {'radii': report['radii'], 'sequences': {}}
    for alpha in ('low', 'high'):
        obs = report['observation'][alpha]
        ran = report['comparisons'][alpha]
        result['sequences'][alpha] = dict(
            age=obs['age_groups'][0],
            observation=dict(share=obs['share'][0], rich=np.asarray(obs['mdf'][0])[:, rich].sum(axis=1).tolist()),
            models={name: dict(share=variants[0][0]['share'],
                               rich=np.asarray(variants[0][0]['mdf'])[:, rich].sum(axis=1).tolist())
                    for name, variants in ran.items() if name != 'proxy'},
        )
    return result


def apply_joint_calibration(summary, report):
    """Use the same production replay for the low-alpha MDF and radial panels."""
    from Disk_Birth_Radius_Calibration import AGE_GROUPS
    from Disk_Imig_Global_Calibration import CHEM_EDGES, RADII, normalize

    radial = dict(radii=RADII.tolist(), sequences={})
    low = report['comparison']['low']
    adopted = low['adopted'] if 'adopted' in low else low['refit_and_replay']
    for alpha in ('low', 'high'):
        reference = report['audit']['sequence'][alpha]['formed']
        runs = report['comparison'][alpha]
        def curve(row):
            return dict(share=row['radial'], rich=row['rich_in_ring'][1:-1])
        models = {'nominal': curve(adopted if alpha == 'low' else runs['full'])}
        if alpha == 'low' and 'ratcliffe_radii' in runs:
            models['ratcliffe_radii'] = curve(runs['ratcliffe_radii'])
        elif alpha == 'high' and 'axisym' in runs:
            models['axisym'] = curve(runs['axisym'])
        radial['sequences'][alpha] = dict(age=AGE_GROUPS[alpha][0], observation=curve(reference), models=models)
    radial['joint_fit'] = True
    summary['radius_comparison'] = radial
    for height in summary['height']:
        if height['alpha'] == 'LOW' and height['age'] == '2.51–5.01':
            height['model'] = adopted['mean_height'][0]
            height.pop('effective_n', None)
    chemistry = summary['chemistry']
    chemistry['models'].pop('prior', None)
    chemistry['models'].pop('ratcliffe_radii', None)
    curves = [('adopted', adopted)]
    if 'ratcliffe_radii' in low:
        curves.insert(0, ('ratcliffe_radii', low['ratcliffe_radii']))
    for label, row in curves:
        solar = np.array(row['joint_mdf_aperture'][2])
        if not np.isclose(solar[[0,-1]].sum(), 0.):
            raise ValueError('Unexpected abundance mass outside the finite bins')
        probabilities = normalize(solar[1:-1])
        chemistry['models'][label] = dict(probabilities=probabilities.tolist(),
            tv=.5*np.abs(probabilities-chemistry['observation']).sum())
    chemistry['edges'] = CHEM_EDGES.tolist()


def plot_radius_panels(axes, radial, colors):
    blue, black, ochre = colors
    edges = np.asarray(radial['radii'])
    centers = (edges[:-1] + edges[1:])/2.
    tasks = [('low', 'share', r'(a) Low-$\alpha$ radial mass', 'Mass fraction (%)'),
             ('high', 'share', r'(b) High-$\alpha$ radial mass', 'Mass fraction (%)'),
             ('low', 'rich', '(c) Metal-rich fraction', r'Fraction with [M/H] $\geq+0.2$ (%)')]
    for ax, (alpha, quantity, title, ylabel) in zip(axes, tasks, strict=True):
        data = radial['sequences'][alpha]
        ax.set_title(title, loc='left', fontsize=9.2)
        for idx in (() if radial.get('joint_fit') else (2, 4)):
            ax.axvspan(edges[idx], edges[idx+1], color='#edf2f5', lw=0, zorder=0)
        ax.plot(centers, 100*np.asarray(data['observation'][quantity]), c=black, ls='-', lw=1.15,
                marker='D', mfc='white', ms=4.6, label='Imig et al. fits')
        ax.plot(centers, 100*np.asarray(data['models']['nominal'][quantity]), c=blue, ls='-', lw=1.25,
                marker='o', ms=4.5, label='POPKIN v1')
        if 'ratcliffe_radii' in data['models']:
            ax.plot(centers, 100*np.asarray(data['models']['ratcliffe_radii'][quantity]), c=ochre, ls='--', lw=1.2,
                    marker='s', ms=4.2, label=RADIUS_PRIOR_LABEL)
        background_only = data['models'].get('axisym')
        if background_only is not None:
            ax.plot(centers, 100*np.asarray(background_only[quantity]), c=ochre, ls='--', lw=1.2,
                    marker='s', ms=4.2, label=BACKGROUND_ONLY_LABEL)
        if 'selected' in data['models'] and data['models']['selected'][quantity] != data['models']['nominal'][quantity]:
            ax.plot(centers, 100*np.asarray(data['models']['selected'][quantity]), c=ochre, ls='--', lw=1.2,
                    marker='s', ms=4.2, label='Radial trial')
        ax.set(xlabel=r'Present-day $R$ (kpc)', ylabel=ylabel, xticks=centers, xlim=edges[[0,-1]], ylim=(0., None))
        if background_only is not None:
            ax.set_ylim(top=1.10*ax.get_ylim()[1])
        if background_only is not None or quantity == 'rich':
            ax.legend(loc='upper right', fontsize=6.8, frameon=False, handlelength=1.2, labelspacing=.25)
    axes[0].legend(loc='best', fontsize=7., frameon=False, handlelength=1.5, labelspacing=.25)


def plot_observations(summary, out):
    blue, black, ochre = '#15628c', '#353740', '#a75c13'
    radial = summary.get('radius_comparison')
    if radial:
        fig, axes = plt.subplots(2, 3, figsize=(7., 4.3), layout='constrained')
        plot_radius_panels(axes[0], radial, (blue, black, ochre))
        height_ax, velocity_ax, chemistry_ax = axes[1]
    else:
        fig, axes = plt.subplots(3, 1, figsize=(3.5, 5.95), layout='constrained',
                                 gridspec_kw={"height_ratios": [1, 1, 1.2]})
        height_ax, velocity_ax, chemistry_ax = axes
    for ax in axes.flat:
        ax.tick_params(labelsize=7.5)
        ax.title.set_fontsize(8.5)
        ax.xaxis.label.set_fontsize(8.5)
        ax.yaxis.label.set_fontsize(8.5)
    entries = summary['height']
    for i, row in enumerate(entries):
        height_ax.plot([i-.075, i+.075], [row['fit'], row['model']], c='#b3bac1', lw=1.25, zorder=2)
        for key, shift, color, marker in (('fit', -.075, black, 'D'), ('model', .075, blue, 'o')):
            height_ax.plot(i + shift, row[key], color=color, marker=marker, ls='none', ms=5,
                           mfc=color if key == 'model' else 'white', mew=1.05, zorder=3,
                           label=('POPKIN v1' if key == 'model' else 'Imig et al. fits') if not i else None)
    height_ax.set_title('(d) Disk thickness' if radial else '(a) Disk thickness', loc='left', fontsize=9.2)
    height_ax.set(ylabel=r'Mean $|z|$ (kpc)', xticks=range(len(entries)),
                  xticklabels=[rf'{x["alpha"].capitalize()} $\alpha$'+'\n'+x['age'] for x in entries],
                  ylim=(0, .76), xlim=(-.45, len(entries)-.55))
    height_ax.legend(loc='upper left', fontsize=7.0, frameon=False, ncols=1 if radial else 2,
                     handletextpad=.4, columnspacing=1.0)

    dispersion = summary['radial_dispersion']
    labels = ['APOGEE\n+ Gaia' if radial else 'APOGEE–Gaia']
    for i, row in enumerate(dispersion['models']):
        anchors = f'{row["disk_fraction"]:.0%} / {row["halo_fraction"]:.0%}'
        labels.append(('POPKIN' if i == 0 else 'Stronger')+'\n'+anchors)
    for i, (row, color, marker) in enumerate(zip(
            [dispersion['observation'], *dispersion['models']], (black, blue, ochre), ('D', 'o', 's'), strict=True)):
        mean = row['sigma_R']
        lo, hi = row['ci95']
        velocity_ax.errorbar(i, mean, yerr=[[mean - lo], [hi - mean]], fmt=marker, color=color,
                             mfc='white' if i == 0 else color, ms=5, mew=1.05, capsize=3, lw=1.1, zorder=3)
    velocity_ax.set_title(r'(e) High-$\alpha$ kinematics' if radial else r'(b) High-$\alpha$ kinematics', loc='left', fontsize=9.2)
    velocity_ax.set(ylabel=r'$\sigma_R$ (km s$^{-1}$)', xticks=range(len(labels)), xticklabels=labels,
                    xlim=(-.5, len(labels)-.5), ylim=(45, 88), yticks=[50, 60, 70, 80])
    chemistry = summary['chemistry']
    edges = np.array(chemistry['edges'])
    widths = np.diff(edges)
    chemistry_ax.stairs(np.array(chemistry['observation']) / widths, edges, label='Imig et al. fits',
                        color=black, lw=1.45)
    if 'adopted' in chemistry['models']:
        curves = [('adopted', 'POPKIN v1', blue, '-')]
        if 'ratcliffe_radii' in chemistry['models']:
            curves.insert(0, ('ratcliffe_radii', RADIUS_PRIOR_LABEL, ochre, '--'))
    else:
        curves = [('same_prior', 'Combined-disk slope', ochre, '--'), ('calibrated', 'Sequence-specific slope', blue, '-')]
    for key, name, color, style in curves:
        density = np.array(chemistry['models'][key]['probabilities']) / widths
        chemistry_ax.stairs(density, edges, label=name, color=color, lw=1.35, ls=style)
    chemistry_ax.set_title(r'(f) Low-$\alpha$ solar MDF' if radial else r'(c) Low-$\alpha$ solar MDF', loc='left', fontsize=9.2)
    chemistry_ax.set(xlabel='[M/H] (dex)', ylabel=r'MDF (dex$^{-1}$)',
                     xlim=(-.6, .6), ylim=(0, 6.4), yticks=[0, 2, 4, 6])
    chemistry_ax.legend(loc='upper left', fontsize=7.2, frameon=False, handlelength=1.7)
    if radial:
        for ax in (height_ax, velocity_ax):
            ax.tick_params(axis='x', labelsize=6.8)
    for ax in axes.flat:
        ax.grid(axis='y', color='#dce2e8', lw=.55)
        ax.set_axisbelow(True)
    fig.savefig(out/'Galactic_Observation_Calibration.pdf')
    plt.close(fig)


def regenerate_birth_figures(out):
    import agama

    galaxy = MilkyWay()
    galaxy.prepare_birth_sampler(seed=SEED)
    prepared = galaxy._birth_sampler
    rings = milky_way_birth_radius_edges_kpc
    curves, independent, metadata = [], {}, []
    for key, seq, (lo, hi), pars in _disk_parameters(None):
        disk = prepared.disks[key]
        alpha = seq.split('_')[0]
        curves.append((alpha, f'{lo:g}', f'{hi:g}', *disk.action_weight.values))
        metadata.append(dict(alpha=alpha, age_lo=lo, age_hi=hi, sz=pars['sz'],
                             rho=prepared.disk_marginals[key].rho if key else None,
                             max_boundary_error=disk.diagnostics['max_cdf_error']))
        if (alpha, lo, hi) not in (('low', 0, 1), ('high', 5, 7)):
            continue
        phase = disk.phase_space
        potential, length, speed, _ = phase.backend.model
        df = _qdf_distribution_function(agama, potential, length, speed, phase.backend.ro, pars)
        test = agama.GalaxyModel(potential=potential, df=df)
        agama.setRandomSeed(SEED + 3497 + key)
        points, m = test.sample(200_000)
        if not np.all(np.isfinite(points)) or abs(m.sum()/df.totalMass()-1) > .10:
            raise RuntimeError(f'Inadequate independent sample: {seq}, {lo:g}–{hi:g} Gyr')
        x, y, _, vx, vy, _ = points.T
        radius = np.hypot(x, y)*length
        keep = (radius >= phase.support[0]) & (radius < phase.support[1])
        weights = disk.action_weight.at_angular_momentum(x[keep]*vy[keep] - y[keep]*vx[keep])
        # Compare the full base qDF within the displayed annuli with production.
        raw = np.histogram(radius, bins=rings)[0]
        fitted = np.histogram(radius[keep], bins=rings, weights=weights)[0]
        target = np.array(milky_way_birth_radial_fractions[seq][lo, hi])
        independent[alpha, lo, hi] = target/target.sum(), raw/raw.sum(), fitted/fitted.sum()
    plot_guiding_radius_weights(curves, out)
    plot_radial_validation(independent, out, corrected_label="Restricted + reweighted qDF")
    plot_metallicity(HERE/'data', out, prepared=prepared)
    with (out/'Galactic_Birth_Sampler_Reference.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=metadata[0])
        writer.writeheader()
        writer.writerows(metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path, nargs='?', help='Production warm_both JSON; built-in plotted summary if omitted.')
    parser.add_argument('--growth-report', type=Path, help='Refresh the velocity panel from the growth comparison JSON.')
    parser.add_argument('--chemistry-report', type=Path, help='Refresh the MDF panel from the chemical calibration JSON.')
    parser.add_argument('--radius-report', type=Path, help='Refresh radial comparisons from the exact orbit-validation JSON.')
    parser.add_argument('--output-dir', type=Path, default=HERE/'figures')
    parser.add_argument('--joint-report', type=Path, help='Refresh the MDF and radial panels from the joint calibration.')
    parser.add_argument('--refresh-birth', action='store_true')
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False})
    name = 'Galactic_Observation_Calibration.json'
    summary = json.loads((HERE/'data'/name).read_text())
    if args.report:
        summary.update(observation_summary(json.loads(args.report.read_text())))
    if args.growth_report:
        summary['radial_dispersion'] = radial_dispersion_summary(json.loads(args.growth_report.read_text()))
    if args.chemistry_report:
        summary['chemistry'] = chemistry_summary(json.loads(args.chemistry_report.read_text()))
    if args.radius_report:
        summary['radius_comparison'] = radius_comparison(json.loads(args.radius_report.read_text()))
    if args.joint_report:
        apply_joint_calibration(summary, json.loads(args.joint_report.read_text()))
    if args.report or args.growth_report or args.chemistry_report or args.radius_report or args.joint_report:
        (out/name).write_text(json.dumps(summary, indent=2)+'\n')
    plot_observations(summary, out)
    plot_background(out)
    if args.refresh_birth:
        regenerate_birth_figures(out)


if __name__ == '__main__':
    main()
