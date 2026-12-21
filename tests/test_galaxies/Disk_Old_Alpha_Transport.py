"""Resolve the old high-alpha radial residual and test an illustrative slowing bar."""
import argparse
import json
from pathlib import Path

import numpy as np
from galpy.potential import MWPotential2014, vcirc
from scipy.optimize import brentq

import Disk_Old_Alpha_Radial_Diagnostics as radial
from Disk_Birth_Chemistry import inner_disk_mass_factors
from Disk_Imig_Chemical_Calibration import density_weights, spatial_integrals
from Disk_Imig_Global_Calibration import age_and_chemistry_cells, chemical_cell_indices, mark
from popkin.config import controls_default as cfg
from popkin.galaxies.MW.potential import (
    TIME_UNIT_GYR, _background_at_age, _background_parameters, galactic_orbit_potentials,
)


def corotation(speed, tau):
    potential = _background_at_age(tau, _background_parameters(None))
    return brentq(lambda r: vcirc(potential, r/radial.RO_KPC, use_physical=False)*radial.VO_KMS/r-speed,
                  .2, 25.)


def slowing_bar(step, history):
    """Piecewise speeds with continuous orientation, and a shorter early bar."""
    bar = cfg.milky_way_bar_parameters
    bar_on, bar_grown = bar['growth_gyr']
    changeover = bar['thickening_gyr']
    today = bar['pattern_speed_kms_kpc']
    edges = np.unique(np.r_[0., np.arange(0., bar_on, step), bar_on, bar_grown, changeover])
    _, base = galactic_orbit_potentials(enable_evolving_background=True, enable_spiral=True)
    present_rcr = corotation(today, 0.)
    intervals = []
    pieces = []
    angle_right = np.deg2rad(bar['angle_deg'])
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        midpoint = (lo+hi)/2.
        fraction = min(midpoint/bar_grown, 1.)
        if history == 'mild':
            omega = today+(52.-today)*fraction
        else:
            # Constant d(1/Omega)/dt after bar growth. Inspired by Zhang et al.
            # (2025); retain our present-day speed and the rest of our force model.
            omega = 1./((1.-fraction)/today + fraction/80.)
        rcr = corotation(omega, midpoint)
        # Keep the same corotation-to-length ratio as the reference has today.
        length = bar['half_length_kpc']*rcr/present_rcr
        if lo == 0.:
            # Preserve the calibrated present-day force profile; taper the
            # speed difference to zero in the last interval.
            length, omega = bar['half_length_kpc'], today
        rate = omega*radial.RO_KPC/radial.VO_KMS
        intercept = (angle_right+rate*lo/TIME_UNIT_GYR) % np.pi
        _, full_bar = galactic_orbit_potentials(enable_evolving_background=False, enable_bar=True,
                                                bar_parameters={'half_length_kpc': length,
                                                                'pattern_speed_kms_kpc': omega,
                                                                'angle_deg': np.rad2deg(intercept)})
        reference, _ = galactic_orbit_potentials()
        thin, thick = list(full_bar)[len(reference):]
        force = base
        if lo >= changeover[1]:
            force = force+thin
        if hi <= changeover[0]:
            force = force+thick
        intervals.append(dict(tau=[lo, hi], omega=omega, half_length=length,
                              angle_at_young_edge_rad=angle_right % np.pi))
        pieces.append(force)
        angle_right -= rate*(hi-lo)/TIME_UNIT_GYR
    return tuple(-edges[:0:-1]/TIME_UNIT_GYR), (base, *reversed(pieces)), intervals


def integrate(folder, imig, step, history):
    with np.load(folder/'nominal.npz') as sample:
        born = sample['disk']
    selected = radial.selection(born, radial.prepare_selection(imig))
    edges,pots,intervals = slowing_bar(step, history)
    end = np.zeros((len(born), 6))
    for idx in np.array_split(np.flatnonzero(selected), 5):
        end[idx] = radial.replay(born[idx,5:]/radial.UNITS, born[idx,2], edges, pots)
        print(f'step={step:g}: through index {idx[-1]}', flush=True)
    name = f'slowing_{step:g}' if history == 'mild' else f'slowing_fast_{step:g}'
    np.savez_compressed(folder/f'{name}.npz', rows=born, endpoints=end, mask=selected,
                        intervals=json.dumps(intervals))



def analyze(folder, imig):
    cells = radial.load_imig(imig)
    amplitude, _ = density_weights(cells)
    cap = inner_disk_mass_factors(cells) != 1.
    obs = np.array([spatial_integrals(cells, amplitude, cap, a, b, radial.HEIGHT_LIMIT, 401)[0]
                    for a, b in zip(radial.RADII[:-1], radial.RADII[1:], strict=True)]).T
    i = (cells['ALPHA_M']=='HIGH')
    cells, obs = cells[i], obs[i]
    i = age_and_chemistry_cells(cells, (7.94, 12.59), False)
    cells, obs = cells[i], obs[i]
    split_age = [(7.94, 10.), (10., 12.59)]
    split_mh = [(-2., -.5), (-.5, -.2), (-.2, 1.)]
    groups = {'all': np.ones(len(cells), bool)}
    for a,b in split_age:
        ia = (cells['MIN_AGE'] >= a-1e-6)&(cells['MAX_AGE'] <= b+1e-6)
        groups[f'{a:g}–{b:g} Gyr'] = ia
        for lo,hi in split_mh:
            im = (cells['MIN_M_H'] >= lo-1e-6)&(cells['MAX_M_H'] <= hi+1e-6)
            groups[f'{a:g}–{b:g} Gyr / {lo:g}–{hi:g} dex'] = ia&im
    obs_by_group = {k:obs[i].sum(axis=0)/obs.sum() for k,i in groups.items()}
    np.testing.assert_allclose(obs_by_group['all'][[0,2]], [.4824688786,.1604103554], atol=.00005)
    radii = np.geomspace(.001, 100., 6000)
    vc = vcirc(MWPotential2014, radii/radial.RO_KPC, use_physical=False)*radial.VO_KMS
    curves, intervals_by_model, paired = {}, {}, {}
    reference_bands = {}
    sources = {'reference': ('nominal','full'), 'axis': ('nominal','axis'),
               'wide_birth': ('tail','tail_full'), 'strong_growth': ('growth_birth','growth_consistent'),
               'slow_1': ('nominal','slowing_1'), 'slow_0.5': ('nominal','slowing_0.5'),
               'slow_fast': ('nominal','slowing_fast_0.5'),
               'reference_replicate': ('replicate/nominal','replicate/full')}
    for name,(initial,final) in sources.items():
        if not (folder/f'{final}.npz').is_file():
            continue
        x,y = radial.read(folder/f'{final}.npz')
        with np.load(folder/f'{initial}.npz') as raw:
            parent=np.array_equal(x, raw['disk'])
            info=[json.loads(str(raw['info']))[str(a)] for a in radial.AGE]
        if not parent:
            raise ValueError(f'Mismatched catalogues: {name}')
        if name == 'reference':
            ref_births = x
        elif initial == 'nominal':
            np.testing.assert_array_equal(x, ref_births)
        q=np.zeros(len(info)); q[-1]=.5*info[-1]['mass']
        w=x[:,4]*(1.-radial.transfer(x,info,q))
        cell_membership = mark(x[:,2], np.column_stack((cells['MIN_AGE'],cells['MAX_AGE'])), 0.)
        cell_membership *= np.searchsorted(radial.CHEM_EDGES,x[:,3])[:,None] == chemical_cell_indices(cells)
        annuli=(radial.RADII[:-1] <= y[:,0,None]) & (y[:,0,None] < radial.RADII[1:])
        annuli &= abs(y[:,3,None]) < radial.HEIGHT_LIMIT
        Lz=y[:,0]*y[:,2]
        Rg=np.interp(Lz,radii*vc,radii,left=0.,right=np.nan)
        dLz=Lz-x[:,5]*x[:,7]
        masses = {}
        results = {}
        draws = 2400
        boot = np.ones((draws+1,len(x)))
        rng = np.random.default_rng(384455)
        for y0, rb in np.unique(x[:,:2], axis=0):
            idx = np.flatnonzero((x[:,0]==y0)&(x[:,1]==rb))
            boot[1:,idx] = rng.multinomial(len(idx),np.full(len(idx),1./len(idx)),size=draws)
        norm = boot@(w*cell_membership.sum(axis=1)*annuli.any(axis=1))
        intervals = {}
        changes = {}
        for label,ic in groups.items():
            ww = w*cell_membership[:,ic].sum(axis=1)
            m=ww@annuli
            weight = boot @ (ww*annuli[:,2])
            band = weight/norm
            intervals[label] = np.percentile(band[1:], [2.5,97.5]).tolist()
            if name == 'reference':
                reference_bands[label] = np.array([band, weight])
            elif initial == 'nominal':
                delta = np.array([band, weight])-reference_bands[label]
                changes[label] = dict(delta=delta[:,0].tolist(), ci95=np.percentile(delta[:,1:],[2.5,97.5],axis=1).T.tolist())
            masses[label]=m
            sun=annuli[:,2] & (ww>0.)
            s=ww[sun]
            def moments(a):
                if not len(s):
                    return [None, None]
                v=a[sun]; avg=np.average(v,weights=s)
                return [avg,np.sqrt(np.average((v-avg)**2,weights=s))]
            results[label]=dict(weight=m.tolist(), within_group_share=(m/m.sum()).tolist() if m.sum() else None,
                                neff=float(s.sum()**2/(s@s)) if len(s) else 0.,
                                vR_kms=moments(y[:,1]), vz_kms=moments(y[:,4]), vT_kms=moments(y[:,2]),
                                abs_z_kpc=moments(abs(y[:,3])), Lz_kpc_kms=moments(Lz),
                                dLz_kpc_kms=moments(dLz), from_Rbirth_under_6=moments(x[:,5]<6.)[0],
                                with_Rg_below_7=moments(Rg<7.)[0], with_Rg_7_9=moments((Rg>=7.)&(Rg<9.))[0],
                                dLz_above_440=moments(dLz>440.)[0])
        for label in groups:
            results[label]['fraction_of_aperture']=(masses[label]/masses['all'].sum()).tolist()
            obs_group=obs_by_group[label]
            results[label]['model_minus_observed']=(masses[label]/masses['all'].sum()-obs_group).tolist()
        curves[name]=results
        intervals_by_model[name]=intervals
        if changes:
            paired[name] = changes
    (folder/'transport.json').write_text(json.dumps(dict(observed={k:v.tolist() for k,v in obs_by_group.items()},
                                                          models=curves, solar_aperture_bootstrap95=intervals_by_model,
                                                          paired_solar_share_and_weight=paired),
                                                     indent=2,allow_nan=False)+'\n')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('imig', type=Path)
    parser.add_argument('--step', type=float, choices=(.5, 1.), default=1.)
    parser.add_argument('--history', choices=('mild', 'fast'), default='mild')
    parser.add_argument('--analyze', action='store_true')
    opts = parser.parse_args()
    if opts.analyze:
        analyze(opts.folder, opts.imig)
    else:
        integrate(opts.folder, opts.imig, opts.step, opts.history)


if __name__ == '__main__':
    main()
