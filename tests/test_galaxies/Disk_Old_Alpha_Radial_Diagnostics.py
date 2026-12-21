"""Replay the old high-alpha radial calibration with alternate birth and orbit models."""
import argparse
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
from galpy.potential import MWPotential2014
from scipy.special import ndtr, ndtri, betainc
from scipy.optimize import brentq
from Disk_Imig_Global_Calibration import RADII, CHEM_EDGES, age_and_chemistry_cells, chemical_cell_indices, mark
from Disk_Imig_Chemical_Calibration import CHECK_AGES
from Disk_Velocity_Calibration import HEIGHT_LIMIT, RO_KPC, VO_KMS, load_imig
from Disk_Velocity_Potential_Replay import replay
from popkin.config import controls_default as cfg
from popkin.galaxies import MilkyWay
from popkin.galaxies.MW.birth_sampling import _disk_key
from popkin.galaxies.MW.bulge_sampling import _get_bulge_table
from popkin.galaxies.MW.potential import TIME_UNIT_GYR, galactic_orbit_potentials

SEQ = 'high_alpha_disk'
AGE = np.arange(6, 13)
CUTS = [0., 2., 4., 5., 6., 8., 10., 12., 14., 25.]
N = [48, 48, 35, 35, 26, 26, 10, 8, 8]
# Catalog columns: birth year, stratum, age, [M/H], formed-mass weight,
# then R, vR, vT, z, vz and phi, in physical units.
UNITS = np.array([RO_KPC, VO_KMS, VO_KMS, RO_KPC, VO_KMS, 1.])
# Two 3 percentage point additions, leaving the 0–2 kpc donor reservoir intact.
SHIFT = .06
STRONG_GROWTH = {"disk_initial_mass_fraction": .2, "halo_initial_amplitude_fraction": .4}


def setup(mode):
    if mode == 'tail':
        # Replace the table only in this isolated diagnostic process.
        cfg.milky_way_birth_radial_fractions = deepcopy(cfg.milky_way_birth_radial_fractions)
        for ep in ((9., 11.), (11., 13.)):
            f = np.array(cfg.milky_way_birth_radial_fractions[SEQ][ep])
            f[1:3] *= 1. - SHIFT / f[1:3].sum()
            f[3:5] += SHIFT / 2.
            cfg.milky_way_birth_radial_fractions[SEQ][ep] = tuple(f)
    mw=MilkyWay()
    mw.prepare_birth_sampler(
        enable_evolving_background=True, seed=79152701,
        evolving_background_parameters=STRONG_GROWTH if mode=="growth20" else None,
    )
    return mw


def allocations(mass, cap):
    wagg = np.diff(betainc(2., 3., np.clip((np.r_[AGE, 13] - 6.) / 6., 0., 1.)))
    total = .5 * mass[-1]
    default = np.zeros(len(AGE)); default[-1] = total
    maximum = np.zeros(len(AGE)); maximum[-1] = cap[-1]
    limit = np.min(cap[wagg>0]/wagg[wagg>0])
    if cap[wagg>0].sum() < total:
        raise RuntimeError('Extended donor interval cannot support the same tracer mass')
    level = brentq(lambda x: np.minimum(x*wagg,cap).sum()-total,0.,float(mass.sum())*100.)
    broad = np.minimum(level*wagg,cap)
    np.testing.assert_allclose(broad.sum(),total)
    return dict(none=np.zeros(len(AGE)), default=default, oldest_max=maximum, broad=broad), wagg, limit


def draw(args):
    mw=setup(args.kind)
    prepared=mw._birth_sampler
    info={}; rows=[]; central=[]
    for c in mw._birth_cohorts:
        y=int(c.window.tau_min)
        if c.window.origin != SEQ or y not in AGE: continue
        k=_disk_key(c.code,c.epoch_id)
        disk=prepared.disks[k]
        radial=prepared.donor_profile if y>=11 else disk.radial_profile
        q=radial.cdf(CUTS)
        mass=c.window.unrestricted_formed_mass/1.e9
        bq=prepared.bulge.radial_cdf(CUTS)
        bulge_fraction=np.diff(bq)
        frac=np.diff(q)
        cap=np.divide(mass*frac,bulge_fraction,out=np.full_like(frac,np.inf),where=bulge_fraction>0.)
        info[y]=dict(mass=mass,ring=frac.tolist(),cap=float(cap.min()),rho=c.marginal.rho,
                     cdf_error=disk.diagnostics['max_cdf_error'],bulge=bulge_fraction.tolist())
        # Fixed numbers in each physical birth annulus. Independent uniform
        # draws in the corresponding percentile interval yield exact ring weights.
        for j,base_n in enumerate(N):
            if frac[j]<=1.e-12: continue
            n=base_n*args.factor
            rng=np.random.default_rng(np.random.SeedSequence([args.seed,y,j]))
            u=rng.random(n); age=y+rng.random(n); phi=rng.uniform(-np.pi,np.pi,n)
            uR=q[j]+frac[j]*u
            r=radial.ppf(uR)
            m=c.marginal.ppf(ndtr(c.marginal.rho*ndtri(uR)+np.sqrt(1.-c.marginal.rho**2)*rng.standard_normal(n)))
            z,vr,vt,vz=disk.phase_space.sample(r,rng=rng).T
            init=np.column_stack((r,vr,vt,z,vz,phi))
            # Use exact uncut parent masses; apply age/metallicity selection afterwards.
            rows.append(np.column_stack((np.full(n,y),np.full(n,j),age,m,np.full(n,mass*frac[j]/n),init)))
            if args.kind=='nominal' and bulge_fraction[j]>0.:
                # Same ages/chemistry as the same donor annulus. The central DF
                # supplies new phase space within that annulus. Use a subset for cost.
                nb=max(12,n//2)
                rb=prepared.bulge.radial_ppf(bq[j]+bulge_fraction[j]*u[:nb])
                _,zb,_,vrb,vtb,vzb=prepared.bulge.sample(nb,rng,R=rb).T
                central.append(np.column_stack((np.full(nb,y),np.full(nb,j),age[:nb],m[:nb],
                                                np.full(nb,mass*frac[j]/nb),rb,vrb,vtb,zb,vzb,phi[:nb])))
    bmass=np.array([info[y]['mass'] for y in AGE]); cap=np.array([info[y]['cap'] for y in AGE]);
    central_arr=np.concatenate(central) if central else np.empty((0,11))
    rr=np.concatenate(rows)
    for y in AGE:
        np.testing.assert_allclose(rr[rr[:,0]==y,4].sum(),info[y]['mass'])
    np.savez_compressed(args.file, disk=rr, central=central_arr, info=json.dumps(info),seed=args.seed, kind=args.kind)
    print(args.kind,'disk',len(rr),'central',len(central_arr),'mass',bmass,'cap',cap,flush=True)


def model(force):
    if force=='axis':
        return (), (galactic_orbit_potentials(enable_evolving_background=True)[1],)
    bar = {'pattern_speed_kms_kpc':35.5} if force=='slowbar' else {}
    spiral = {'force_ratio':.025} if force=='spiral25' else None
    growth=STRONG_GROWTH if force=='growth20' else None
    params={**cfg.milky_way_bar_parameters,**bar}
    ref, alone=galactic_orbit_potentials(enable_bar=True,bar_parameters=bar)
    thin,thick=list(alone)[len(ref):]
    _,base=galactic_orbit_potentials(enable_evolving_background=True,enable_spiral=True,spiral_parameters=spiral,evolving_background_parameters=growth)
    bounds=tuple(-x/TIME_UNIT_GYR for x in (params['growth_gyr'][0],*params['thickening_gyr']))
    return bounds, (base,base+thin,base+thin+thick,base+thick)


def integrate(args):
    with np.load(args.file) as s:
        rows=s[args.component]
    edges,pots=model(args.force)
    mask=selection(rows,prepare_selection(args.imig)) if args.imig else np.ones(len(rows), bool)
    selected=np.flatnonzero(mask)
    endpoints=np.zeros((len(rows),6))
    print(args.force,args.component,len(selected),'of',len(rows),'start',flush=True)
    start=perf_counter()
    for a in range(0,len(selected),256):
        ix=selected[a:a+256]
        x=rows[ix]
        endpoints[ix]=replay(x[:,5:]/UNITS,x[:,2],edges,pots)
        print(args.force,args.component,a+len(ix),f'{perf_counter()-start:.1f}s',flush=True)
    np.savez_compressed(args.output, rows=rows, endpoints=endpoints,mask=mask,source=str(args.file),force=args.force)


def prepare_selection(imig):
    data=load_imig(imig)
    data=data[data['ALPHA_M']=='HIGH']
    age_bounds=CHECK_AGES['HIGH'][-1]
    data=data[age_and_chemistry_cells(data,age_bounds,False)]
    return np.column_stack((data['MIN_AGE'],data['MAX_AGE'])),chemical_cell_indices(data)


def selection(x, data):
    a,m=data
    return np.sum(mark(x[:,2],a,0.)*(np.searchsorted(CHEM_EDGES,x[:,3])[:,None]==m),axis=1)>0


def read(p):
    with np.load(p) as s:
        x,y=s['rows'],s['endpoints']
    return x,y


def stats(x,y,w, data):
    select=selection(x,data)
    a=(y[:,0,None]>=RADII[:-1])&(y[:,0,None]<RADII[1:])&(np.abs(y[:,3,None])<HEIGHT_LIMIT)
    m=(w*select)@a
    i=a[:,2]&select
    w0=w[i]
    j=(y[:,0]<3.) & (np.abs(y[:,3])<HEIGHT_LIMIT) & select
    ww=w*select
    delta=(y[:,0]*y[:,2]-x[:,5]*x[:,7])/VO_KMS
    def avg(v,wh): return np.average(v,weights=wh) if wh.sum()>0 else None
    def disp(v,wh): return np.sqrt(np.average((v-np.average(v,weights=wh))**2,weights=wh)) if wh.sum()>0 else None
    return dict(mass=m.tolist(),shares=(m/m.sum()).tolist() if m.sum() else None,inner3=float(w[j].sum()),solar_neff=float(w0.sum()**2/np.sum(w0*w0)) if np.any(w0>0.) else 0.,
                mean_abs_z=avg(np.abs(y[i,3]),w0), mean_mh=avg(x[i,3],w0), sigma_R=disp(y[i,1],w0),sigma_z=disp(y[i,4],w0),
                dLz_rms_equiv_kpc=np.sqrt(avg(delta**2,ww)), dLz_out_2kpc=avg(delta>2.,ww), from_inside6=avg(x[i,5]<6.,w0), n=len(x))


def transfer(x, info, alloc):
    y=x[:,0].astype(int); j=x[:,1].astype(int)
    p=np.array([v['ring'] for v in info]); b=np.array([v['bulge'] for v in info]); mass=np.array([v['mass'] for v in info]);
    iy=y-AGE[0]
    q=alloc[iy]/mass[iy]*b[iy,j]/p[iy,j]
    assert np.min(q)>=0. and np.max(q)<=1.+1e-10
    return np.minimum(q,1.)


def report(args):
    data=prepare_selection(args.imig)
    with np.load(args.file) as s: info=[json.loads(str(s['info']))[str(y)] for y in AGE]
    mass=np.array([a['mass'] for a in info]); cap=np.array([a['cap'] for a in info]);
    options,beta,limit=allocations(mass,cap)
    result=dict(ages=AGE.tolist(),info=info,beta=beta.tolist(),beta_unmodified_max=limit,allocated={k:v.tolist() for k,v in options.items()},models={})
    x,y=read(args.disk)
    with np.load(args.file) as initial:
        np.testing.assert_array_equal(x, initial['disk'])
    for k,q in options.items():
        t=transfer(x,info,q)
        result['models'][k]=dict(disk=stats(x,y,x[:,4]*(1.-t),data))
        if args.central and q.sum()>0:
            s,end=read(args.central)
            tr=transfer(s,info,q)
            np.testing.assert_allclose((x[:,4]*t).sum(),q.sum(),atol=1e-8)
            np.testing.assert_allclose((s[:,4]*tr).sum(),q.sum(),atol=1e-8)
            w=np.r_[x[:,4]*(1.-t),s[:,4]*tr];
            np.testing.assert_allclose(w.sum(),x[:,4].sum(),atol=1e-8)
            result['models'][k]['total_alpha']=stats(np.concatenate([x,s]),np.concatenate([y,end]),w,data)
            result['models'][k]['central']=stats(s,end,s[:,4]*tr,data)
        elif k=='none': result['models'][k]['total_alpha']=result['models'][k]['disk']
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


def width(folder, imig, rcut, calc_orbits=True):
    with np.load(folder/'nominal.npz') as raw:
        x=raw['disk']
        info=json.loads(str(raw['info']))['12']
    with np.load(folder/'full.npz') as raw:
        np.testing.assert_array_equal(raw['rows'],x)
        disk_end=raw['endpoints']
    opts=(RO_KPC, VO_KMS, 25., 10., (48, 48), 10)
    table=_get_bulge_table(MilkyWay(),MWPotential2014,(*opts,{'sigma':100.,'cutoff_radius':rcut}))
    edges=np.unique(np.r_[cfg.milky_way_birth_radius_edges_kpc, rcut])
    ring=np.searchsorted(edges,x[:,5],side='right')-1
    age_and_ring=x[:,0]==12
    available=np.bincount(ring[age_and_ring],x[age_and_ring,4],minlength=len(edges)-1)
    bq=table.radial_cdf(edges)
    b=np.diff(bq)
    caps = np.divide(available, b, out=np.full_like(b, np.inf), where=b>0.)
    limiting = int(np.argmin(caps))
    # The 7 kpc capacity can be measured without subdividing the continuous
    # parent CDF there: the binding annulus is still the complete 0–2 kpc bin.
    if limiting != 0 and rcut not in CUTS:
        raise ValueError("Need the exact parent radial CDF at this limiting edge")
    max_total = caps[limiting]
    result=dict(cutoff=rcut,edges=edges.tolist(),shares=b.tolist(),available=available.tolist(),
                max_total=max_total, max_fraction=max_total/info['mass'],
                radii_p50_p90=table.radial_ppf([.5,.9]).tolist())
    if not calc_orbits:
        return result
    total=.5*info['mass']
    if max_total<total-1.e-10:
        raise ValueError('Default allocation exceeds the available mass for this cutoff')
    rate=np.divide(total*b,available,out=np.zeros_like(b),where=available>0.)
    take=np.where(age_and_ring,rate[ring],0.)
    eligible=np.flatnonzero(take>0.)
    s=x[eligible].copy()
    s[:,4]*=take[eligible]
    rng=np.random.default_rng(111222)
    for j in np.unique(ring[eligible]):
        i=np.flatnonzero(ring[eligible]==j)
        r=table.radial_ppf(bq[j]+rng.random(len(i))*b[j])
        _,z,_,vr,vt,vz=table.sample(len(i),rng,R=r).T
        s[i,5:10]=np.column_stack((r,vr,vt,z,vz))
    np.testing.assert_allclose(s[:,4].sum(),total)
    data=prepare_selection(imig)
    yes=selection(s,data)
    edges,pots=model('full')
    end=np.zeros((len(s),6))
    end[yes]=replay(s[yes,5:]/UNITS,s[yes,2],edges,pots)
    disk_w=x[:,4]*(1.-take)
    np.testing.assert_allclose(disk_w.sum()+s[:,4].sum(),x[:,4].sum())
    np.testing.assert_allclose((disk_w*selection(x,data)).sum()+(s[:,4]*yes).sum(),
                               (x[:,4]*selection(x,data)).sum())
    result.update(disk=stats(x,disk_end,disk_w,data),central=stats(s,end,s[:,4],data),
                  total_alpha=stats(np.r_[x,s],np.r_[disk_end,end],np.r_[disk_w,s[:,4]],data))
    np.savez_compressed(folder/f'width{rcut:g}.npz',disk_w=disk_w,rows=s,endpoints=end,indices=eligible)
    return result


def uncertainty(folder, imig, draws=4000):
    data=prepare_selection(imig)
    with np.load(folder/'nominal.npz') as raw:
        info=[json.loads(str(raw['info']))[str(y)] for y in AGE]
    mass=np.array([q['mass'] for q in info]); cap=np.array([q['cap'] for q in info])
    options, _, _ = allocations(mass, cap)
    nx,ny=read(folder/'full.npz')
    cx,cy=read(folder/'central.npz')
    tx,ty=read(folder/'tail_full.npz')
    with np.load(folder/'tail.npz') as raw:
        tinfo=[json.loads(str(raw['info']))[str(y)] for y in AGE]
    rng=np.random.default_rng(95899)

    def groups(x):
        return {(age,j):np.flatnonzero((x[:,0]==age)&(x[:,1]==j))
                for age,j in np.unique(x[:,:2],axis=0)}

    ng,tg,cg=map(groups,(nx,tx,cx))
    for k, indices in cg.items():
        primary = ng[k][:len(indices)]
        np.testing.assert_array_equal(cx[indices, :4], nx[primary, :4])
    keys=sorted(ng.keys()|tg.keys())
    bn,bt,bc=[np.ones((draws+1,len(x))) for x in (nx,tx,cx)]
    empty=np.array([],dtype=int)
    for k in keys:
        ni,ti,ci=(g.get(k,empty) for g in (ng,tg,cg))
        if len(ni) and len(ti) and len(ni)!=len(ti):
            raise RuntimeError('Shared strata need aligned indices')
        m=max(len(ni),len(ti)); c=len(ci)
        for lo,hi in ((0,c),(c,m)):
            if lo==hi:
                continue
            d=rng.multinomial(hi-lo,np.full(hi-lo,1./(hi-lo)),size=draws)
            for a,i in ((bn,ni),(bt,ti),(bc,ci)):
                if len(i)>=hi:
                    a[1:,i[lo:hi]]=d

    def vector(x,y,w):
        keep=selection(x,data)&(np.abs(y[:,3])<HEIGHT_LIMIT)
        ann=(RADII[:-1]<=y[:,0,None])&(y[:,0,None]<RADII[1:])
        return (w*keep)[:,None]*ann

    def metrics(a):
        totals=a.sum(axis=1)
        return np.c_[np.divide(a[:,0]*100.,totals),np.divide(a[:,2]*100.,totals),a[:,2]]

    disk={}
    whole={}
    for name,q in options.items():
        disk[name]=bn@vector(nx,ny,nx[:,4]*(1.-transfer(nx,info,q)))
        whole[name]=disk[name]+bc@vector(cx,cy,cx[:,4]*transfer(cx,info,q))
    other={'axis':('nominal','axis'), 'slowbar':('nominal','slowbar'),
           'spiral25':('nominal','spiral25'),'growth20':('nominal','growth20'),
           'tail':('tail','tail_full'), 'growth_consistent':('growth_birth','growth_consistent')}
    variants={}
    for name,(kind,force) in other.items():
        p=folder/f'{force}.npz'
        if not p.exists():
            continue
        x,y=read(p)
        if kind == 'growth_birth':
            np.testing.assert_array_equal(x[:, :3], nx[:, :3])
            with np.load(folder/'growth_birth.npz') as raw:
                force_info = [json.loads(str(raw['info']))[str(y)] for y in AGE]
        else:
            np.testing.assert_array_equal(x, tx if kind == 'tail' else nx)
            force_info = tinfo if kind == 'tail' else info
        q=transfer(x,force_info,options['default'])
        variants[name]=(bt if kind == 'tail' else bn)@vector(x,y,x[:,4]*(1.-q))

    by_width={}
    for r in (5,6):
        with np.load(folder/f'width{r}.npz') as raw:
            i=raw['indices']
            d=bn@vector(nx,ny,raw['disk_w'])
            c=bn[:,i]@vector(raw['rows'],raw['endpoints'],raw['rows'][:,4])
            by_width[r]=(d,d+c)

    def summary(a):
        return [a[0].tolist(),np.percentile(a[1:],[2.5,97.5],axis=0).T.tolist()]

    def compare(x,y):
        return summary(metrics(x)-metrics(y))

    return dict(metric=['inner_share_percent','solar_share_percent','solar_weight_billions_formed_mass_equivalent'],
                base=summary(metrics(disk['default'])),
                comparisons={**{k:compare(v,disk['default']) for k,v in variants.items()},
                             **{k+'_disk':compare(disk[k],disk['default']) for k in ('none','oldest_max','broad')},
                             **{k+'_allhigh':compare(whole[k],whole['default']) for k in ('none','oldest_max','broad')},
                             'wider_disk':compare(by_width[6][0],by_width[5][0]),
                             'wider_allhigh':compare(by_width[6][1],by_width[5][1])})



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='mode', required=True)
    draw_args = subs.add_parser('draw')
    draw_args.add_argument('file', type=Path)
    draw_args.add_argument('--kind', choices=['nominal', 'tail', 'growth20'], default='nominal')
    draw_args.add_argument('--seed', type=int, default=112945)
    draw_args.add_argument('--factor', type=int, default=1)
    orbit_args = subs.add_parser('integrate')
    orbit_args.add_argument('file', type=Path)
    orbit_args.add_argument('output', type=Path)
    orbit_args.add_argument('--force', choices=['full', 'axis', 'slowbar', 'spiral25', 'growth20'], default='full')
    orbit_args.add_argument('--component', choices=['disk', 'central'], default='disk')
    orbit_args.add_argument('--imig', type=Path, required=True)
    report_args = subs.add_parser('report')
    report_args.add_argument('file', type=Path)
    report_args.add_argument('disk', type=Path)
    report_args.add_argument('output', type=Path)
    report_args.add_argument('--central', type=Path)
    report_args.add_argument('--imig', type=Path, required=True)
    width_args = subs.add_parser('width')
    width_args.add_argument('folder', type=Path)
    width_args.add_argument('imig', type=Path)
    width_args.add_argument('cutoff', type=float, choices=(5., 6., 7.))
    width_args.add_argument('--capacity-only', action='store_true')
    bootstrap_args = subs.add_parser('uncertainty')
    bootstrap_args.add_argument('folder', type=Path)
    bootstrap_args.add_argument('imig', type=Path)
    bootstrap_args.add_argument('--draws', type=int, default=4000)
    args = parser.parse_args()
    if args.mode == 'width':
        result = width(args.folder, args.imig, args.cutoff, not args.capacity_only)
        target = args.folder/f'width{args.cutoff:g}_{"cap" if args.capacity_only else "report"}.json'
    elif args.mode == 'uncertainty':
        result = uncertainty(args.folder, args.imig, args.draws)
        target = args.folder/'uncertainty.json'
    else:
        if args.mode == 'draw' and args.factor < 1:
            parser.error('--factor must be a positive integer')
        {'draw': draw, 'integrate': integrate, 'report': report}[args.mode](args)
        return
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
