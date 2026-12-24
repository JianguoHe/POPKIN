"""Compare solar-ring kinematics of the Imig high-alpha sample with POPKIN."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from astropy import units as u
from astropy.coordinates import CartesianDifferential, Galactocentric, SkyCoord
from astropy.io import fits
from galpy.potential import MWPotential2014, vcirc

import Disk_Old_Alpha_Birth_Shift as shift
import Disk_Old_Alpha_Radial_Diagnostics as ref
from Disk_Imig_Global_Calibration import chemical_cell_indices
from Disk_Velocity_Calibration import age_probability

AGE_LABELS = {'younger': (9.8, 9.9), 'target': (9.9, 10.), 'older': (10., 10.1)}
RINGS = [(3., 5.), (5., 7.), (7., 9.), (9., 11.), (11., 13.)]
MIN_MH = -.7
OBS_COLS = ('ra', 'dec', 'snr', 'vhelio_avg', 'verr', 'vscatter', 'gaiaedr3_pmra',
            'gaiaedr3_pmdec', 'gaiaedr3_pmra_error', 'gaiaedr3_pmdec_error')


def support(cells, log_bounds):
    a, b = 10.**(np.array(log_bounds)-9.)
    # These upper/lower edges are stored rounded in the released fit.
    return cells[(cells['MIN_AGE'] >= a-.006) & (cells['MAX_AGE'] <= b+.006)]


def model_selection(rows, cells, ages, dex):
    lo, hi = 10.**(np.array(ages)-9.)
    indexes = chemical_cell_indices(support(cells, ages))
    ok = (rows[:, 3] > MIN_MH) & np.isin(np.searchsorted(ref.CHEM_EDGES, rows[:, 3]), indexes)
    return age_probability(rows[:, 2], lo, hi, dex)*ok


def complete_model(args):
    args.output.mkdir(parents=True, exist_ok=True)
    cells = ref.load_imig(args.imig)
    cells = cells[cells['ALPHA_M']=='HIGH']
    for directory in args.reference:
        with np.load(directory/'nominal.npz') as f:
            rows, seed, info = f['disk'], int(f['seed']), json.loads(str(f['info']))
        with np.load(directory/'full.npz') as f:
            np.testing.assert_array_equal(rows, f['rows'])
            if str(f['force']) != 'full':
                raise ValueError('Expected evolving background, bar, and spiral reference orbits')
            end, solved = f['endpoints'], f['mask']
        # Add all three younger birth years for leakage into apparent old ages.
        # Lower counts here because their probability of entering the old age bin is small.
        extra = args.output/f'young_births_{seed}.npz'
        save = ref.AGE
        try:
            ref.AGE = np.arange(3, 6)
            settings = SimpleNamespace(kind='young', seed=seed, factor=1, file=extra)
            # `ref.draw` needs the prepared bulge CDF for its metadata only.
            ref.draw(settings)
        finally:
            ref.AGE = save
        with np.load(extra) as f:
            young = f['disk']
        q = np.zeros(len(ref.AGE))
        data = [info[str(y)] for y in ref.AGE]
        q[-1] = .5*data[-1]['mass']
        formed_mass = np.r_[rows[:, 4]*(1.-ref.transfer(rows, data, q)), young[:, 4]]
        rows = np.concatenate((rows, young))
        end = np.concatenate((end, np.zeros((len(young), 6))))
        solved = np.r_[solved, np.zeros(len(young), bool)]
        want = np.any([model_selection(rows, cells, ages, .15)>0. for ages in AGE_LABELS.values()], axis=0)
        shift.extend_endpoints(rows, end, solved, want, label=f'Gaia seed {seed}')
        np.savez_compressed(args.output/f'model_{seed}.npz', rows=rows, end=end, solved=solved,
                            weight=formed_mass, seed=seed)


def read_matches(sample_path, catalog_dir):
    """Join the released sample locally by APOGEE ID and check sky position."""
    sample = fits.getdata(sample_path)
    R, z = sample['GALACTIC_R'], sample['GALACTIC_Z']
    valid = ((sample['ALPHA_BIN']=='HIGH') & (sample['M_H']>MIN_MH) & (3.<=R) & (R<13.) &
             (abs(z)<5.) & (sample['AGE_BIN']>=10**.8) & (sample['AGE_BIN']<10**1.1))
    sample = sample[valid]
    by_id = {s.strip(): i for i, s in enumerate(sample['APOGEE_ID'])}
    if len(by_id) != len(sample):
        raise ValueError('Duplicate APOGEE IDs in the selected Imig sample')
    best, hashes, partitions = {}, {}, {}
    paths = sorted(catalog_dir.glob('public_h*.csv'))
    for path in paths:
        _, tag, low, high = path.stem.split('_')
        partitions.setdefault(int(tag[1:]), []).append((int(low), int(high)))
    for bucket, slices in partitions.items():
        slices.sort()
        edges = [0, *(b for _, b in slices)]
        if edges[-1] != 360 or [(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)
                               if a < b] != slices:
            raise ValueError(f'Incomplete or overlapping SkyServer partitions in bucket {bucket}')
    for path in paths:
        bucket = int(path.name.split('_')[1][1:])
        with path.open(newline='') as f:
            if f.readline().strip() != '#Table1':
                raise ValueError(f'Invalid SkyServer response: {path}')
            for row in csv.DictReader(f):
                key = row['apogee_id'].strip()
                if key not in by_id:
                    continue
                i = by_id[key]
                values = tuple(float(row[c] or 'nan') for c in OBS_COLS)
                ra, dec, snr = values[:3]
                separation = (3600*np.hypot((ra-sample['RA'][i])*np.cos(np.deg2rad(dec)),
                                              dec-sample['DEC'][i]))
                if not separation < 1. or int(row['extratarg']) != 0:
                    continue
                source_id = int(row['gaiaedr3_source_id'] or -1)
                if i in hashes and bucket != hashes[i]:
                    raise ValueError('Public hash buckets overlap')
                hashes[i] = bucket
                rank = (separation, -snr)
                if i not in best or rank < best[i][0]:
                    best[i] = rank, values, source_id, bucket
    if not best:
        raise ValueError('No local APOGEE matches with positions within 1 arcsec')
    i = list(best)
    vals = np.array([best[j][1] for j in i])
    source, split = np.array([best[j][2:] for j in i]).T
    ra, dec, snr, rv, rv_err, rv_scatter, pmra, pmdec, pmra_err, pmdec_err = vals.T
    distance = sample['DISTMASS_DIST'][i]
    good = (np.isfinite(vals[:, [0, 1, 2, 3, 4, 6, 7, 8, 9]]).all(axis=1) &
            (source>0) & (abs(rv)<999.) & (abs(pmra)<999.) & (abs(pmdec)<999.) &
            (rv_err>=0.) & (rv_err<=5.) & (pmra_err>0.) & (pmdec_err>0.) &
            (4.74047*distance*np.hypot(pmra_err, pmdec_err)<10.) & (snr>=30.))
    # Reject ambiguous Gaia duplicates rather than counting a source twice.
    _, inverse, counts = np.unique(source[good], return_inverse=True, return_counts=True)
    good[good] &= counts[inverse] == 1
    good_count = int(good.sum())
    print(f'Matched {len(best)} of {len(sample)} APOGEE rows; {good_count} pass velocity quality', flush=True)
    return sample[np.asarray(i)[good]], vals[good], split[good], rv_scatter[good], dict(
        parent=len(sample), matched=len(best), quality=good_count,
        matched_by_bucket={str(v): sum(x == v for x in hashes.values()) for v in sorted(set(hashes.values()))})


def observation(sample, values, *, v_sun=245.6, distance_scale=1.):
    ra, dec, _, rv, _, _, pmra, pmdec, _, _ = values.T
    sky = SkyCoord(ra=ra*u.deg, dec=dec*u.deg, distance=sample['DISTMASS_DIST']*distance_scale*u.kpc,
                   radial_velocity=rv*u.km/u.s, pm_ra_cosdec=pmra*u.mas/u.yr, pm_dec=pmdec*u.mas/u.yr)
    frame = Galactocentric(galcen_distance=8.122*u.kpc, z_sun=20.8*u.pc,
                         galcen_v_sun=CartesianDifferential([12.9, v_sun, 7.78]*u.km/u.s))
    p = sky.transform_to(frame)
    x, y, z = p.cartesian.xyz.to_value(u.kpc)
    vx, vy, vz = p.velocity.d_xyz.to_value(u.km/u.s)
    R = np.hypot(x, y)
    # Astropy x points from the Sun toward the Galactic centre; prograde is
    # negative Cartesian Lz in this frame. Use positive Lz prograde as galpy does.
    vr, vt = (x*vx+y*vy)/R, (y*vx-x*vy)/R
    if distance_scale == 1.:
        np.testing.assert_allclose(R, sample['GALACTIC_R'], atol=.006, rtol=0.)
        np.testing.assert_allclose(z, sample['GALACTIC_Z'], atol=.006, rtol=0.)
    return np.column_stack((R, vr, vt, z, vz, np.arctan2(y, -x)))


def set_stats(end, weights, circular_lz):
    R, vr, vt, z, vz = end[:, :5].T
    Lz = R*vt
    keep = weights > 0.
    w = weights[keep]
    out = dict(n=int(keep.sum()))
    if not len(w):
        return out
    out['neff'] = float(w.sum()**2/(w@w))
    for name, value in {'R':R, 'abs_z':abs(z), 'vR':vr, 'vT':vt, 'vz':vz, 'Lz':Lz,
                         'Rg_under7':Lz < circular_lz[0], 'Rg_7to9':(Lz >= circular_lz[0]) & (Lz < circular_lz[1]),
                         'Rg_over9':Lz >= circular_lz[1]}.items():
        v = value[keep]
        mu = np.average(v, weights=w)
        out[name] = float(mu)
        if name in ('vR', 'vT', 'vz', 'Lz'):
            out[f'sigma_{name}'] = float(np.sqrt(np.average((v-mu)**2, weights=w)))
    return out


def matched_cells(end, mh, ring, mode='main'):
    radius = ((end[:, 0]>=np.mean(ring)).astype(int) if mode == 'main' else np.zeros(len(end), int))
    z, chemistry = abs(end[:, 3])>=.65, mh>=-.4
    return 4*radius+2*z+chemistry


def apply_matching(ow, mw, oc, mc):
    """Align R, |z| and [M/H] mixtures in common cells, retaining their velocities."""
    n = int(max(oc.max(), mc.max()))+1
    co = np.bincount(oc, weights=ow, minlength=n)
    cm = np.bincount(mc, weights=mw, minlength=n)
    cm2 = np.bincount(mc, weights=mw*mw, minlength=n)
    neff = np.divide(cm**2, cm2, out=np.zeros(n), where=cm2>0.)
    keep = (np.bincount(oc, weights=ow>0., minlength=n)>=8) & (neff>=3.)
    factors = np.divide(co, cm, out=np.zeros_like(co), where=keep)
    return ow*keep[oc], mw*factors[mc], np.flatnonzero(keep), co, cm, neff


def bootstrap(end_obs, ow, models, cells_obs, cells_model, support, circ, *, seed=35149, draws=1600):
    """Resample the observed giants and model tracers, preserving model birth strata."""
    rng = np.random.default_rng(seed)
    metrics = ('Rg_under7', 'Rg_7to9', 'vT', 'sigma_vR', 'sigma_vz')
    def cell_moments(end):
        r, vr, vt, _, vz = end[:, :5].T
        lz = r*vt
        return np.column_stack((lz<circ[0], (lz>=circ[0])&(lz<circ[1]), vt, vr, vr*vr, vz, vz*vz))

    def weights_by_model(weights, strata, selection):
        # Reuse rows outside the aperture in the bootstrap denominator of each
        # stratum: a selected row can fluctuate relative to unselected siblings.
        counts = np.zeros((draws, len(selection)))
        destination = np.full(len(weights), -1, int)
        destination[selection] = np.arange(len(selection))
        for group in np.unique(strata, axis=0):
            idx = np.flatnonzero(np.all(strata==group, axis=1))
            j = destination[idx]
            if np.any(j>=0):
                n = len(idx)
                counts[:, j[j>=0]] = rng.multinomial(n, np.full(n, 1./n), size=draws)[:, j>=0]
        return counts*weights[selection]

    def summarize(num, denom):
        means = num/denom[:, None]
        return np.column_stack((means[:, :3], np.sqrt(np.maximum(0., means[:, 4]-means[:, 3]**2)),
                               np.sqrt(np.maximum(0., means[:, 6]-means[:, 5]**2))))

    o = np.flatnonzero(ow>0.)
    obs_draw = rng.multinomial(len(o), np.full(len(o), 1./len(o)), size=draws)*ow[o]
    x = cell_moments(end_obs[o])
    mm_count, mm_cells, mval = [], [], []
    for end, full_w, strata, mc in zip(*models, cells_model, strict=True):
        ix = np.flatnonzero(full_w>0.)
        mm_count.append(weights_by_model(full_w, strata, ix))
        mm_cells.extend(mc[ix])
        mval.append(cell_moments(end[ix]))
    w = np.column_stack(mm_count)
    c, mval = np.asarray(mm_cells), np.concatenate(mval)
    denom = np.zeros(draws)
    mo, mm = np.zeros((draws, x.shape[1])), np.zeros((draws, x.shape[1]))
    for group in support:
        oi, mi = cells_obs[o]==group, c==group
        wo, wm = obs_draw[:, oi], w[:, mi]
        so, sm = wo.sum(axis=1), wm.sum(axis=1)
        both = sm>0.
        scale = np.divide(so, sm, out=np.zeros_like(so), where=both)
        mo += (wo@x[oi])*both[:, None]
        mm += (wm@mval[mi])*scale[:, None]
        denom += so*both
    ok = denom>0.
    o, m = summarize(mo[ok],denom[ok]), summarize(mm[ok],denom[ok])
    return {key: dict(obs_ci95=np.percentile(o[:, k], [2.5, 97.5]).tolist(),
                      model_ci95=np.percentile(m[:, k], [2.5, 97.5]).tolist(),
                      model_minus_obs_ci95=np.percentile(m[:, k]-o[:, k], [2.5, 97.5]).tolist())
            for k, key in enumerate(metrics)}


def observation_selection(stars, cells, ages):
    lo, hi = ages
    return ((stars['AGE_BIN']>=10.**(lo-9.)) & (stars['AGE_BIN']<10.**(hi-9.)) &
            np.isin(np.searchsorted(ref.CHEM_EDGES, stars['M_H']), chemical_cell_indices(support(cells, ages))))


def mass_fit(cells, amplitude, cap, ring):
    """Imig density-integral weights for the eight comparison cells."""
    chem = cells['MIN_M_H']>=-.4-1.e-6
    out = []
    for r0, r1 in zip((ring[0], np.mean(ring)), (np.mean(ring), ring[1]), strict=True):
        thin = shift.spatial_integrals(cells, amplitude, cap, r0, r1, .65, 301)[0]
        all_z = shift.spatial_integrals(cells, amplitude, cap, r0, r1, 5., 301)[0]
        for mass_z in (thin, all_z-thin):
            out.extend((mass_z[~chem].sum(), mass_z[chem].sum()))
    return np.array(out)


def in_ring(end, ring):
    return (ring[0]<=end[:, 0]) & (end[:, 0]<ring[1]) & (abs(end[:, 3])<5.)


def load_models(paths):
    results = []
    for path in paths:
        with np.load(path) as data:
            rows, end = data['rows'], data['end']
            weight, solved = data['weight'], data['solved']
            key = str(int(data['seed']))
        results.append((rows, end, weight, solved, key))
    return results


def compare(args):
    stars, values, buckets, rv_scatter, coverage = read_matches(args.sample, args.catalog)
    cells = ref.load_imig(args.imig)
    cells = cells[(cells['ALPHA_M']=='HIGH') & (cells['MIN_M_H']>=MIN_MH-1.e-6)]
    amp, _ = shift.density_weights(cells)
    cap = shift.inner_disk_mass_factors(cells) != 1.
    obs = observation(stars, values)
    cut_lz = np.array([7., 9.])*vcirc(MWPotential2014, np.array([7., 9.])/ref.RO_KPC,
                                       use_physical=False)*ref.VO_KMS
    models = load_models(args.models)
    keys = [m[-1] for m in models]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate model seeds')
    results = {}
    for age, ages in AGE_LABELS.items():
        observed_age = observation_selection(stars, cells, ages)
        selected = (cells['MIN_AGE']>=10.**(ages[0]-9.)-.006) & (cells['MAX_AGE']<=10.**(ages[1]-9.)+.006)
        if not selected.any():
            raise ValueError(f'No native fit cells in {ages}')
        fit_aperture = mass_fit(cells[selected], amp[selected], cap[selected], (3., 13.)).sum()
        for ring in RINGS:
            label = f'{age}_{ring[0]:g}-{ring[1]:g}'
            results[label] = entries = {}
            fit = mass_fit(cells[selected], amp[selected], cap[selected], ring)
            case_list = [('baseline', obs, 0., 'main', np.ones(len(obs), bool)),
                         ('age_scatter', obs, .15, 'main', np.ones(len(obs), bool))]
            if age == 'target' and ring == (7., 9.):
                case_list += [('age_scatter_0.10', obs, .10, 'main', np.ones(len(obs), bool)),
                              ('coarse', obs, .15, 'coarse', np.ones(len(obs), bool)),
                              ('solar_speed_low', observation(stars, values, v_sun=232.24), .15, 'main', np.ones(len(obs), bool)),
                              ('distance_low', observation(stars, values, distance_scale=.9), .15, 'main', np.ones(len(obs), bool)),
                              ('distance_high', observation(stars, values, distance_scale=1.1), .15, 'main', np.ones(len(obs), bool)),
                              ('quiet_rv', obs, .15, 'main', np.isfinite(rv_scatter) & (rv_scatter>=0.) & (rv_scatter<5.)),
                              ('low_azimuth', obs, .15, 'main', abs(obs[:, 5])<np.deg2rad(25.))]
                for b in np.unique(buckets):
                    case_list.append((f'obs_bucket_{b:g}', obs, .15, 'main', buckets==b))
            for name, o, dex, mode, cut in case_list:
                ow = (observed_age & in_ring(o, ring) & cut).astype(float)
                oc = matched_cells(o, stars['M_H'], ring, mode)
                model_states, model_weights, model_strata, mcells, m_aperture = [], [], [], [], []
                for rows, end, mass, solved, _ in models:
                    p = model_selection(rows, cells, ages, dex)
                    if np.any((p>0.) & ~solved):
                        raise ValueError('Model age selection requires orbits not yet integrated')
                    eligible = in_ring(end, ring)
                    if name == 'low_azimuth':
                        eligible &= abs(np.remainder(end[:, 5]+np.pi, 2.*np.pi)-np.pi)<np.deg2rad(25.)
                    model_states.append(end)
                    weights = mass*p
                    # Two independent estimates of the same Galactic density: average them.
                    model_weights.append(weights*eligible/len(models))
                    model_strata.append(rows[:, :2].astype(int))
                    mcells.append(matched_cells(end, rows[:, 3], ring, mode))
                    m_aperture.append((weights*in_ring(end, (3., 13.))).sum()/len(models))
                m, mw, mc = map(np.concatenate, (model_states, model_weights, mcells))
                if not (ow.sum() and mw.sum()):
                    continue
                os, ms, used, no, nm, neff = apply_matching(ow, mw, oc, mc)
                entry = dict(obs=set_stats(o, ow, cut_lz), model=set_stats(m, mw, cut_lz),
                             observed_fit_radial_share=float(fit.sum()/fit_aperture),
                             model_radial_share=float(mw.sum()/sum(m_aperture)),
                             match_cells=used.tolist(), match_obs_counts=no.tolist(), match_model_neff=neff.tolist(),
                             match_obs_coverage=float(os.sum()/ow.sum()),
                             distance_median=float(np.median(stars['DISTMASS_DIST'][ow>0.])))
                if len(used):
                    entry['matched_obs'] = set_stats(o, os, cut_lz)
                    entry['matched_model'] = set_stats(m, ms, cut_lz)
                    if mode == 'main':
                        # A second comparison weights both catalogues to the fitted population
                        # mixture in R, |z|, [M/H], rather than the RGB survey mixture.
                        target = np.zeros_like(fit)
                        target[used] = fit[used]
                        fobs = np.divide(target, no, out=target*0., where=no>0.)
                        fmod = np.divide(target, nm, out=target*0., where=nm>0.)
                        entry['fit_match_coverage'] = float(target.sum()/fit.sum())
                        entry['fit_weighted_obs'] = set_stats(o, ow*fobs[oc], cut_lz)
                        entry['fit_weighted_model'] = set_stats(m, mw*fmod[mc], cut_lz)
                    # Use the same geometry cells when checking Monte Carlo seed dependence.
                    entry['reference_seeds'] = {}
                    for key, e, w, c in zip(keys, model_states, model_weights, mcells, strict=True):
                        sw = np.bincount(c, weights=w, minlength=len(no))
                        fractions = np.divide(no, sw, out=np.zeros_like(no), where=(sw>0.) & np.isin(np.arange(len(no)),used))
                        entry['reference_seeds'][key] = set_stats(e, w*fractions[c], cut_lz)
                    if age == 'target' and ring == (7., 9.) and name in ('baseline', 'age_scatter'):
                        # The absolute shares of each angular-momentum class depend
                        # on the density fit, not on raw counts in the RGB sample.
                        # Do this only when the fit's whole cell mixture is covered.
                        if entry['fit_match_coverage']>.999999:
                            groups = ('Rg_under7', 'Rg_7to9', 'Rg_over9')
                            entry['aperture_mass_by_guiding_radius'] = dict(
                                Imig_Gaia=[entry['fit_weighted_obs'][k]*entry['observed_fit_radial_share'] for k in groups],
                                POPKIN=[entry['model'][k]*entry['model_radial_share'] for k in groups])
                        z_edges = (0., .5, 1., 2., 5.)
                        cumulative = [0.]+[shift.spatial_integrals(cells[selected], amp[selected], cap[selected],
                                         *ring, zlim, 301)[0].sum()/fit_aperture for zlim in z_edges[1:]]
                        by_z = []
                        for lo, hi in zip(z_edges[:-1], z_edges[1:], strict=True):
                            oz = (abs(o[:, 3])>=lo) & (abs(o[:, 3])<hi)
                            mz = (abs(m[:, 3])>=lo) & (abs(m[:, 3])<hi)
                            by_z.append(dict(obs=set_stats(o, ow*oz, cut_lz), model=set_stats(m, mw*mz, cut_lz),
                                             model_aperture_mass=float(mw[mz].sum()/sum(m_aperture))))
                        for value, mz in zip(np.diff(cumulative), by_z, strict=True):
                            mz['fit_aperture_mass'] = float(value)
                        entry['height_slices'] = dict(edges=z_edges, slices=by_z)
                    if age == 'target' and ring in ((5., 7.), (7., 9.), (9., 11.)) and name in ('baseline', 'age_scatter'):
                        entry['bootstrap'] = bootstrap(o, ow, (model_states, model_weights, model_strata),
                                                       oc, mcells, used, cut_lz)
                entries[name] = entry
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(sample_coverage=coverage, cut_Lz=cut_lz.tolist(),
                                           ages_log_yr=AGE_LABELS, results=results), indent=2, allow_nan=False)+'\n')


def plot(args):
    import matplotlib.pyplot as plt

    data = json.loads(args.report.read_text())['results']['target_7-9']['age_scatter']
    guides = data['aperture_mass_by_guiding_radius']
    heights = data['height_slices']['slices']
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.45), layout='constrained', sharey=True)
    panels = [(r'Present guiding radius $R_g$ (kpc)', ['<7', '7–9', '≥9'],
               guides['Imig_Gaia'], guides['POPKIN']),
              (r'Present height $|z|$ (kpc)', ['0–0.5', '0.5–1', '1–2', '2–5'],
               [r['fit_aperture_mass'] for r in heights], [r['model_aperture_mass'] for r in heights])]
    for ax, (xlabel, ticks, observed, model) in zip(axes, panels, strict=True):
        x = np.arange(len(ticks))
        ax.bar(x-.18, 100*np.asarray(observed), width=.34, color='#255f85', label='Imig fit + Gaia kinematics')
        ax.bar(x+.18, 100*np.asarray(model), width=.34, color='#ce874e', label='POPKIN, 0.15 dex age scatter')
        ax.set(xticks=x, xticklabels=ticks, xlabel=xlabel, ylim=(0, 13.5))
        ax.spines[['top', 'right']].set_visible(False)
        ax.yaxis.grid(alpha=.22)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Fraction of the 3–13 kpc aperture (%)')
    axes[1].legend(loc='upper right', frameon=False, fontsize=8)
    fig.suptitle('High-alpha stars aged 7.94–10 Gyr in today’s 7–9 kpc ring', fontsize=12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    m = sub.add_parser('prepare-model')
    m.add_argument('imig', type=Path)
    m.add_argument('output', type=Path)
    m.add_argument('reference', nargs='+', type=Path)
    c = sub.add_parser('compare')
    for key in ('sample', 'imig', 'catalog', 'output'):
        c.add_argument(key, type=Path)
    c.add_argument('models', nargs='+', type=Path)
    f = sub.add_parser('plot')
    f.add_argument('report', type=Path)
    f.add_argument('output', type=Path)
    args = p.parse_args()
    {'prepare-model':complete_model, 'compare':compare, 'plot':plot}[args.mode](args)


if __name__ == '__main__':
    main()
