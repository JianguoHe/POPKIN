"""Check Figure 9(d–f) on a common age–abundance mass budget.

This diagnostic takes per-year orbit responses (see --orbits). Neither the
common-budget sensitivity nor the fixed-orbit fits change the default model.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, linprog
from scipy.special import ndtri

from Disk_Birth_Radius_Calibration import AGE_GROUPS, reference
from Disk_Birth_Chemistry import inner_disk_mass_factors
from Disk_Imig_Chemical_Calibration import as_marginal, density_weights, spatial_integrals
from Disk_Imig_Global_Calibration import CHEM_EDGES, RADII, encode, normalize, safe_share
from Disk_Imig_MDF_Sensitivity import chemistry_probabilities
from Disk_Velocity_Calibration import HEIGHT_LIMIT, load_imig
from Imig_Disk_SFH import native_bin_fractions
from popkin.config import controls_default as controls
from popkin.galaxies.MW.birth_chemistry import MetallicityMarginal, metallicity_marginal

BIRTH_EDGES = np.array(controls.milky_way_birth_radius_edges_kpc)
EDGES = np.r_[0., RADII, 30.]
RICH = np.r_[False, CHEM_EDGES >= .2]
FIT_EPOCHS = {'low': (1, 3), 'high': (7, 9)}


def density_budget(imig, observed):
    cells = load_imig(imig)
    amplitude, audit = density_weights(cells)
    cap = inner_disk_mass_factors(cells) != 1.
    formed = np.array([spatial_integrals(cells, amplitude, cap, lo, hi, 10., 1801)[0]
                       for lo, hi in zip(EDGES[:-1], EDGES[1:], strict=True)])
    comparison = np.array([spatial_integrals(cells, amplitude, cap, lo, hi, HEIGHT_LIMIT, 1201)[0]
                           for lo, hi in zip(EDGES[:-1], EDGES[1:], strict=True)])
    audit['sequence'] = {}
    rates, native = {}, {}
    for alpha in observed:
        name = alpha + '_alpha_disk'
        select = cells['ALPHA_M'] == alpha.upper()
        f = formed[:, select].sum(axis=0)
        annual = native_bin_fractions(cells['MIN_AGE'][select], cells['MAX_AGE'][select], np.arange(14))
        old = np.array(controls.milky_way_disk_sfr_msun_per_year[name])
        rates[alpha] = old[0]*np.eye(13)[0] + normalize(f @ annual)*old[1:].sum()
        native[alpha] = {}
        for lo, hi in observed[alpha]['age']:
            at_age = select & (cells['MIN_AGE'] == lo) & (cells['MAX_AGE'] == hi)
            native[alpha][lo, hi] = as_marginal(cells[at_age], formed[:, at_age].sum(axis=0))
        lo, hi = AGE_GROUPS[alpha][0]
        selected = select & (cells['MIN_AGE'] >= lo-1.e-6) & (cells['MAX_AGE'] <= hi+1.e-6)
        hist = comparison[:, selected]
        current = hist*cells['AGED_MASS_FRACTION'][selected]
        rich = cells['MIN_M_H'][selected] >= .2-1.e-6
        release = np.power(10., cells['LOG_STELLAR_MASS'])
        audit['sequence'][alpha] = dict(annual_legacy=old, annual_consistent=rates[alpha],
            native_share_release=release[selected].sum()/release[select].sum(),
            native_share_consistent=formed[:,selected].sum()/f.sum(),
            formed=summary_from_mass(hist.sum(1), hist[:,rich].sum(1)),
            current=summary_from_mass(current.sum(1), current[:,rich].sum(1)))
    return audit, rates, native


def summary_from_mass(mass, rich):
    return dict(radial=normalize(mass[1:-1]), wide=normalize(mass),
                rich_in_ring=np.divide(rich, mass, out=np.zeros_like(rich), where=mass>0.),
                rich_joint=safe_share(rich[1:-1], mass[1:-1].sum()), rich_global=safe_share(rich.sum(), mass.sum()))


def load_epochs(directory, alpha, observed, rates, native, end, *, common=False, native_mdf=False,
                overlay=None, fractions=None, rhos=None):
    files = {int(p.stem.split('-')[1]): p for p in directory.glob(f'{alpha}-*.npz')}
    if overlay is not None:
        files.update({int(p.stem.split('-')[1]): p for p in overlay.glob(f'{alpha}-*.npz')})
    epochs = {}
    for year, path in sorted(files.items()):
        epoch = year if year % 2 else year-1
        with np.load(path) as f:
            age, birth, probability, mass, rho = (f[k] for k in ('age','initial','chemistry','mass','rho'))
            phase = f[end]
        local = np.searchsorted(BIRTH_EDGES[1:], birth[:,0], side='right')
        out = np.searchsorted(EDGES[1:], phase[:,0], side='right')
        out = np.eye(len(EDGES))[out, :-1]*(np.abs(phase[:,3,None]) < HEIGHT_LIMIT)
        if common:
            mass = mass/mass.sum()*rates[alpha][year]
        else:
            mass = mass/1.e9
        index = np.searchsorted(observed['age'][:,0], age, side='right')-1
        valid = (index>=0)&(age<observed['age'][index,1])
        support = observed['support'][:,index,:]*valid[None,:,None]
        key = f'{alpha}-{epoch}'
        rescale = fractions is not None and key in fractions
        reset_rho = rhos is not None and key in rhos
        if rescale:
            current = normalize(np.bincount(local, weights=mass, minlength=len(BIRTH_EDGES)-1))
            target = np.asarray(fractions[key])
            if np.any((target > 0.) & (current <= 0.)):
                raise ValueError(f'{key}: Cannot reweight an unsampled annulus')
            mass *= safe_share(target, current)[local]
        if rescale or reset_rho or native_mdf:
            order = np.argsort(birth[:,0]); sorted_mass = normalize(mass[order])
            ranks = np.empty(len(mass)); ranks[order] = ndtri(np.clip(np.cumsum(sorted_mass)-sorted_mass/2.,1.e-15,1.-1.e-15))
            correlation = rhos[key] if reset_rho else float(rho)
            if native_mdf:
                for idx in np.unique(index[valid]):
                    select = valid & (index==idx)
                    cell = native[alpha][tuple(observed['age'][idx])]
                    mdf = MetallicityMarginal(cell.bins, cell.probabilities, correlation)
                    probability[select] = chemistry_probabilities(mdf, ranks[select])
            else:
                cell = metallicity_marginal(alpha+'_alpha_disk', year+.5)
                mdf = MetallicityMarginal(cell.bins, cell.probabilities, correlation)
                probability = chemistry_probabilities(mdf, ranks)
        # The joint fit uses observed age and metallicity support in each ring.
        # Keep the marginal separately to allow an independent feasibility test.
        epochs.setdefault(epoch, []).append((mass, local, out, support, probability, phase))
    return {e: tuple(np.concatenate(a, axis=(1 if i==3 else 0)) for i,a in enumerate(zip(*files,strict=True)))
            for e,files in epochs.items()}


def transport(library):
    return {
        e: np.einsum('nb,gnc,nc,nr,n->bgrc', np.eye(len(BIRTH_EDGES)-1)[local], support, chemical, out, mass, optimize=True)
        for e,(mass,local,out,support,chemical,_) in library.items()}


def combine(response, weights=None):
    return sum(h.sum(axis=0) if weights is None or e not in weights
               else np.einsum('b,bgrc->grc', weights[e],h) for e,h in response.items())


def metrics(cube):
    mass = cube.sum(axis=-1)
    rich = cube[...,RICH].sum(axis=-1)
    s = summary_from_mass(mass[0],rich[0])
    s['neighbor_radial'] = normalize(mass[1:,1:-1])
    s['absolute_aperture_gmsun'] = mass[0,1:-1].sum()
    s['joint_mdf_aperture'] = safe_share(cube[0,1:-1],mass[0,1:-1].sum())
    return s


def kinematics(library):
    accum = 0.
    for mass, _, ring, support, chem, phase in library.values():
        weight = (support*chem[None,:,:]).sum(axis=2)*mass[None,:]*ring[:,3]
        accum += weight @ np.column_stack((np.ones(len(mass)), np.abs(phase[:,3]), phase[:,1], phase[:,1]**2))
    total, z, v, v2 = accum.T
    return dict(mean_height=safe_share(z,total), sigma_R=np.sqrt(np.maximum(0.,safe_share(v2,total)-safe_share(v,total)**2)))


def radial_fit(library, response, observed, alpha):
    """Fit modest per-annulus tilts with fixed conditional chemistry and orbits."""
    epochs = FIT_EPOCHS[alpha]
    first = combine(response)
    target = normalize(observed[0].sum(axis=1))
    neighbors = [1, 2] if alpha=='low' else [1] # 10–12.59 Gyr high alpha includes unsampled tracer years
    neighbor = normalize(first[neighbors,1:-1].sum(axis=2))
    obs_tail = observed[0,:,RICH].sum(axis=0)/observed[0].sum()
    frac = np.array([normalize(np.bincount(library[e][1],weights=library[e][0],minlength=len(BIRTH_EDGES)-1)) for e in epochs])
    def get_weights(par):
        a = np.exp(par.reshape(frac.shape))
        return dict(zip(epochs, a/(frac*a).sum(axis=1,keepdims=True),strict=True))
    def loss(par):
        w = get_weights(par)
        hist = combine(response,w)
        m = hist[:,1:-1].sum(axis=-1)
        d = normalize(m[0])-target
        near = normalize(m[neighbors])-neighbor
        chem = hist[0,1:-1][:,RICH].sum(axis=1)/m[0].sum()-obs_tail
        par = np.array(list(w.values()))
        # Keep radial variations broad, nearby age bins stable, and avoid
        # reducing the absolute mass in the selected aperture to fit ratios.
        return np.r_[d, (chem if alpha=='low' else []), near.ravel()*.55,
                     .02*np.diff(par,n=2,axis=1).ravel(), .15*((par-1)*frac).ravel(),
                     max(0., .95-m[0].sum()/first[0,1:-1].sum())]
    sol = least_squares(loss,np.zeros(frac.size),bounds=(np.log(.5),np.log(2.)),max_nfev=120)
    if not sol.success:
        raise RuntimeError(sol.message)
    weight = get_weights(sol.x)
    return metrics(combine(response,weight)), {f'{alpha}-{e}':f*weight[e] for e,f in zip(epochs,frac,strict=True)}


def flexible_screen(library, observed, alpha):
    """Relax coupling to independent age-window/ring abundances with fixed MDFs.

    Each variable is a fraction of the epoch mass. Ring-average orbits are
    held fixed, and birth annuli can move by bounded factors. This is a
    feasibility screen; the point solution need not be a physically valid DF.
    """
    epochs = FIT_EPOCHS[alpha]
    n_r, n_m = len(BIRTH_EDGES)-1, len(RICH)
    response, aeq, beq, aub, bub = [], [], [], [], []
    base = transport(library)
    shapes = [len(epochs),n_r,n_m]
    n = np.prod(shapes)
    for i, epoch in enumerate(epochs):
        mass,r,out,sp,p,_ = library[epoch]
        frac = normalize(np.bincount(r,weights=mass,minlength=n_r))
        hist = np.einsum('nb,gnc,nr,n->bgrc',np.eye(n_r)[r],sp,out,mass,optimize=True)
        response.append(np.divide(hist,frac[:,None,None,None],where=frac[:,None,None,None]>0.,out=np.zeros_like(hist)))
        for c,value in enumerate(normalize(mass @ p)):
            s = np.zeros(shapes); s[i,:,c] = 1.
            aeq.append(s.ravel()); beq.append(value)
        for j,value in enumerate(frac):
            s = np.zeros(shapes); s[i,j,:] = 1.
            aub.extend((s.ravel(),-s.ravel())); bub.extend((min(2.5*value,value+.18),-max(.30*value,value-.18)))
    response = np.array(response).transpose(2,3,0,1,4)
    common = sum((h.sum(axis=0) for e,h in base.items() if e not in epochs), start=np.zeros(response.shape[:2]+(n_m,)))
    aperture = response[0,1:-1].reshape(5,n); constant = common[0,1:-1].sum(axis=-1)
    target = normalize(observed[0].sum(axis=1))
    target_rich = observed[0][:,RICH].sum(axis=1)/observed[0].sum()
    ap = aperture.sum(axis=0)
    equations = [aperture-target[:,None]*ap]
    goal = [target*constant.sum()-constant]
    if alpha=='low':
        rich_ap = (response[0,1:-1]*RICH).reshape(5,n)
        constant_rich = common[0,1:-1][:,RICH].sum(axis=1)
        equations.append(rich_ap-target_rich[:,None]*ap)
        goal.append(target_rich*constant.sum()-constant_rich)
    design, goal = np.vstack(equations), np.concatenate(goal)
    nominal = combine(base)[0,1:-1].sum()
    aub.extend((-ap,ap)); bub.extend((constant.sum()-.9*nominal,1.15*nominal-constant.sum()))
    slack = len(goal)
    mat = np.array(aub)
    sol = linprog(np.r_[np.zeros(n),np.ones(slack)],
                  A_ub=np.vstack((np.column_stack((mat,np.zeros((len(mat),slack)))),
                                  np.column_stack((design,-np.eye(slack))),
                                  np.column_stack((-design,-np.eye(slack))))),
                  b_ub=np.r_[bub,goal,-goal],
                  A_eq=np.column_stack((aeq,np.zeros((len(aeq),slack)))),b_eq=beq,
                  bounds=(0.,None),method='highs')
    if not sol.success:
        raise RuntimeError(sol.message)
    x = sol.x[:n].reshape(shapes)
    mass = response*x[None,None,:,:,:]
    cube = mass.sum(axis=(2,3))+common
    return dict(metrics=metrics(cube), birth_fractions=x.sum(axis=2),
                rich_by_birth_ring=np.divide(x[...,RICH].sum(axis=-1),x.sum(axis=-1),out=np.zeros_like(x.sum(axis=-1)),where=x.sum(axis=-1)>0.))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--imig', type=Path, required=True)
    ap.add_argument('--orbits', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--axisymmetric', action='store_true', help='Orbit archive includes separated perturbations')
    ap.add_argument('--compare-only', action='store_true')
    ap.add_argument('--overlay', type=Path, help='Fresh orbit files replacing the same simulation years')
    ap.add_argument('--ratcliffe-overlay', type=Path,
                    help='Fresh low-alpha replay with only the 3–5 Gyr radial prior restored')
    ap.add_argument('--frozen', type=Path, help='JSON containing birth fractions by alpha and epoch')
    ap.add_argument('--rho-low-3', type=float, help='Screen a stronger copula in the 3–5 Gyr low-alpha window')
    args = ap.parse_args()
    observed = reference(args.imig)
    audit, rates, native = density_budget(args.imig, observed)
    all_results = {}
    for alpha, data in observed.items():
        result = {}
        for end in (('initial','axisym','bar','spiral','full') if args.axisymmetric else ('full',)):
            library = load_epochs(args.orbits,alpha,data,rates,native,end)
            result[end] = metrics(combine(transport(library)))
        result['full'].update(kinematics(library))
        for label, new_mdf in [('consistent_rates',False),('native_rates_mdf',True)]:
            library = load_epochs(args.orbits,alpha,data,rates,native,'full',common=True,native_mdf=new_mdf)
            result[label] = metrics(combine(transport(library)))
        if args.frozen:
            fractions = json.loads(args.frozen.read_text())
            rhos = {'low-3':args.rho_low_3} if args.rho_low_3 is not None else None
            if alpha == 'low':
                for label, f, r in [('copula_only', None, rhos), ('joint_tilt', fractions, rhos)]:
                    new = load_epochs(args.orbits,alpha,data,rates,native,'full',fractions=f,rhos=r)
                    result[label] = metrics(combine(transport(new))) | kinematics(new)
        if args.overlay:
            new = load_epochs(args.orbits,alpha,data,rates,native,'full',overlay=args.overlay)
            result['refit_and_replay'] = metrics(combine(transport(new))) | kinematics(new)
        if alpha == 'low' and args.ratcliffe_overlay:
            new = load_epochs(args.orbits,alpha,data,rates,native,'full',overlay=args.ratcliffe_overlay)
            result['ratcliffe_radii'] = metrics(combine(transport(new))) | kinematics(new)
        if not args.compare_only:
            library = load_epochs(args.orbits,alpha,data,rates,native,'full')
            response = transport(library)
            m, f = radial_fit(library,response,data['obs'][...,0],alpha)
            result['radial_only'] = m
            result['candidate'] = f
            result['flexible'] = flexible_screen(library,data['obs'][...,0],alpha)
        all_results[alpha] = result
    args.output.write_text(json.dumps(dict(audit=audit,comparison=all_results),default=encode,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
