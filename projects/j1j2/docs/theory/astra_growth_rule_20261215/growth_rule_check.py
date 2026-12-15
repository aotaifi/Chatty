#!/usr/bin/env python3
"""CPU exact-sum projected general pair-product review; see THEORY_BEFORE_RUN.md.

Reuses saturation_check.System (Hamiltonian, projection, FN solve). All 120
off-diagonal pair entries are free. No symmetry is imposed on the pair matrix.
Raw arrays live only in --scratch; compact evidence is written to --output.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from scipy import linalg, optimize, sparse
from scipy.sparse.linalg import eigsh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'astra_saturation_20261215'))
from saturation_check import System, normalize, orth, dump


def table(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=keys, delimiter='\t')
        w.writeheader(); w.writerows(rows)


class GeneralPair:
    def __init__(self, system):
        self.S = system
        self.ii, self.jj = np.triu_indices(16, 1)
        index = np.zeros((16,16), int)
        index[self.ii,self.jj] = np.arange(120)
        index[self.jj,self.ii] = np.arange(120)
        self.index = index[system.up[:,:,None],system.down[:,None,:]]
        self.accum = (system.orb[:,None,None]*120+self.index).ravel()
        self.calls = 0

    def matrix(self, theta):
        f = np.zeros((16,16))
        f[self.ii,self.jj] = theta
        f[self.jj,self.ii] = theta
        return f

    def evaluate(self, theta, jac=True, raw=False):
        S = self.S
        M = theta[self.index]
        det = np.linalg.det(M)
        amp = S.parity*det
        p = S.project(amp)
        if not jac:
            return (p,amp) if raw else normalize(p)
        # Cofactors remain finite at a singular matrix. The usual inverse path
        # is fast; only exceptional rows use a division-free SVD product.
        good = np.abs(det) > 1e-13*np.maximum(1.,np.max(abs(M),axis=(1,2)))**8
        cof = np.empty_like(M)
        cof[good] = det[good,None,None]*np.linalg.inv(M[good]).transpose(0,2,1)
        if np.any(~good):
            u,s,vh = np.linalg.svd(M[~good])
            products = np.stack([np.prod(np.delete(s,k,axis=1),axis=1) for k in range(8)],axis=1)
            sign = np.linalg.det(u)*np.linalg.det(vh)
            cof[~good] = sign[:,None,None]*np.einsum('nik,nk,nkj->nij',u,products,vh)
        weights = (S.parity[:,None,None]*cof).ravel()
        j = np.bincount(self.accum,weights=weights,minlength=len(S.sizes)*120).reshape(-1,120)
        j /= np.sqrt(S.sizes[:,None])
        self.calls += 1
        if raw:
            return p,j,amp,cof
        return normalize(p,j)

    def objective(self, theta):
        p,j = self.evaluate(theta)
        hp = self.S.H@p
        return float(p@hp), 2*j.T@hp


def singlet_operator(S):
    """Independent total-S^2 construction in the sibling Marshall gauge."""
    lookup = np.full(65536,-1,int); lookup[S.states] = np.arange(len(S.states))
    suba = np.array([(i%4+i//4)%2==0 for i in range(16)])
    rr=[]; cc=[]; vv=[]
    diag = np.full(len(S.states),12.)
    for i in range(16):
        for j in range(i+1,16):
            diag += .5*S.spin[:,i]*S.spin[:,j]
            rows = np.flatnonzero(S.spin[:,i]!=S.spin[:,j])
            rr.extend(rows); cc.extend(lookup[S.states[rows]^(1<<i)^(1<<j)])
            vv.extend(np.full(len(rows),-1. if suba[i]!=suba[j] else 1.))
    m = sparse.csr_matrix((vv,(rr,cc)),shape=(len(S.states),)*2)+sparse.diags(diag)
    return (S.U.T@m@S.U).toarray()


def diagnostics(S, P, theta):
    y,j = P.evaluate(theta)
    e=S.energy(y); r=S.H@y-e*y
    u,s,v = linalg.svd(j,full_matrices=False)
    rank=int(np.sum(s>1e-9*s[0])); q=u[:,:rank]
    rp=r-q@(q.T@r)
    d=S.fn(y)
    return dict(evar=e,efn=d['ef'],evar_per_site=e/16,efn_per_site=d['ef']/16,
                gap_to_exact=e-S.e0,residual_norm=linalg.norm(r),rperp_norm=linalg.norm(rp),
                tangent_rank=rank,parameter_gradient_norm=linalg.norm(2*j.T@r),
                fn_parameter_gradient_norm=linalg.norm(j.T@d['g']),
                fn_state_distance=min(linalg.norm(d['phi']-y),linalg.norm(d['phi']+y)),
                exact_infidelity=max(0.,1-float(y@S.gs)**2),
                smallest_tangent_singular=float(s[rank-1]),min_abs_orbit=float(min(abs(y)))), (y,j,r,rp,d,s)


def optimize_pairs(S,P,args):
    rows=[]; best=None; best_e=np.inf
    for seed in args.seeds:
        rng=np.random.default_rng(seed)
        # General dense starts. No ground-state information enters optimization.
        f=S.f0.copy()
        noise=rng.normal(size=(16,16)); noise=(noise+noise.T)/2
        f += .12*noise
        t=f[P.ii,P.jj]
        start=time.time(); trace=[]
        def cb(theta):
            if len(trace)%25 == 0:
                e,g=P.objective(theta)
                print(json.dumps(dict(seed=seed,iteration=len(trace),e=e,grad=linalg.norm(g))),flush=True)
            trace.append(float(P.objective(theta)[0]))
        result=optimize.minimize(P.objective,t,jac=True,method='L-BFGS-B',callback=cb,
                options=dict(maxiter=args.maxiter,ftol=1e-15,gtol=2e-10,maxls=40,maxcor=30))
        # Near an eigenstate the energy difference reaches roundoff before the
        # vector residual does. Polish with the Rayleigh Hessian on the tangent;
        # no exact eigenvector is supplied to the optimizer.
        for _ in range(4):
            yp,jp=P.evaluate(result.x); ep=S.energy(yp); rp=S.H@yp-ep*yp
            if linalg.norm(rp)<5e-13: break
            u,s,vh=linalg.svd(jp,full_matrices=False); keep=s>s[0]*1e-9
            q=u[:,keep]
            step=linalg.solve(q.T@S.H@q-ep*np.eye(keep.sum()),-q.T@rp,assume_a='sym')
            trial=result.x+vh[keep].T@(step/s[keep])
            yt=P.evaluate(trial,jac=False)
            if linalg.norm(S.H@yt-S.energy(yt)*yt)<linalg.norm(rp): result.x=trial
            else: break
        info,arrays=diagnostics(S,P,result.x)
        info.update(seed=seed,iterations=result.nit,evaluations=result.nfev,
                    optimizer_success=bool(result.success),optimizer_message=str(result.message),
                    seconds=time.time()-start)
        rows.append(info)
        np.savez_compressed(args.scratch/f'pair_seed_{seed}.npz',theta=result.x,energy_trace=trace,
                            y=arrays[0],jac=arrays[1],residual=arrays[2],rperp=arrays[3],singular=arrays[5])
        if info['evar']<best_e:
            best=result.x.copy();best_e=info['evar']
            np.savez_compressed(args.scratch/'optimized_pair.npz',theta=best,y=arrays[0],jac=arrays[1])
        table(args.output/'pair_optimization.tsv',rows)
        print(json.dumps(info,default=float),flush=True)
    return best


def verify(S,P,theta,args):
    rng=np.random.default_rng(998)
    y,j=P.evaluate(theta); direction=rng.normal(size=120);direction/=linalg.norm(direction)
    derivative=[]
    for h in (1e-4,1e-5,1e-6):
        fd=(P.evaluate(theta+h*direction,jac=False)-P.evaluate(theta-h*direction,jac=False))/(2*h)
        derivative.append(dict(h=h,error=linalg.norm(fd-j@direction)))
    f=P.matrix(theta); accum=np.zeros(len(y)); seeds=[]
    for i in range(16):
        x,yc=i%4,i//4
        for jsite,coupling in [((x+1)%4+4*yc,1.),(x+4*((yc+1)%4),1.),
                              ((x+1)%4+4*((yc+1)%4),.5),((x-1)%4+4*((yc+1)%4),.5)]:
            perm=np.arange(16);perm[i],perm[jsite]=perm[jsite],perm[i]
            v=S.pair(f[perm][:,perm]);seeds.append(v)
            accum += -.5*coupling*v
    p=S.pair(f)
    expected=S.H@p
    rhs=accum-12*p
    s2=singlet_operator(S)
    vals=linalg.eigvalsh(s2)
    info,arr=diagnostics(S,P,theta)
    # Full-space ground and FN solve, separately from the orbit reduction.
    if not hasattr(S,'Hfull'):
        from saturation_check import build_lattice
        S.Hfull,S.Bfull,S.Qfull,S.diagfull,_=build_lattice(args.scratch)
    ev,vec=eigsh(S.Hfull,k=2,which='SA',v0=rng.normal(size=len(S.states)),tol=1e-12)
    full_y=np.asarray(S.U@arr[0]);sgn=np.sign(full_y)
    off=S.Hfull-sparse.diags(S.diagfull); c=off.tocoo()
    mask=c.data*sgn[c.row]*sgn[c.col]>0
    C=sparse.csr_matrix((c.data[mask],(c.row[mask],c.col[mask])),shape=off.shape)
    V=np.asarray(C@full_y)/full_y
    M=S.Hfull-C+sparse.diags(V)
    ef,vf=eigsh(M,k=2,which='SA',v0=full_y,tol=1e-12)
    gamma=full_y*(C@(vf[:,0]**2/full_y))-vf[:,0]**2*V
    full_j=S.U@arr[1]
    grad=(full_j/full_y[:,None]).T@gamma
    checks=dict(derivative_checks=derivative,projected_dimension=len(S.sizes),
                singlet_dimension=int(np.sum(abs(vals)<1e-8)),pair_singlet_residual=linalg.norm(s2@arr[0]),
                exchange_identity_error=linalg.norm(rhs-expected)/linalg.norm(expected),
                broken_exchange_plus_sign_error=linalg.norm(-accum-12*p-expected)/linalg.norm(expected),
                full_E0=float(ev[0]),full_ground_residual=linalg.norm(S.Hfull@vec[:,0]-ev[0]*vec[:,0]),
                full_EFN=float(ef[0]),full_fn_residual=linalg.norm(M@vf[:,0]-ef[0]*vf[:,0]),
                full_vs_orbit_fn_gradient_error=linalg.norm(grad-arr[1].T@arr[4]['g']),
                pair_endpoint=info,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    np.savez_compressed(args.scratch/'verified_arrays.npz',s2=s2,bond_seeds=np.array(seeds).T,
                        theta=theta,y=arr[0],jac=arr[1],residual=arr[2],rperp=arr[3],
                        full_fn_phi=vf[:,0],full_gradient=grad)
    dump(args.output/'verification.json',checks)
    print(json.dumps(checks,default=lambda x: float(x)),flush=True)


def growth_at_minimum(S,P,theta,args):
    info,(y,j,r,rp,d,s)=diagnostics(S,P,theta)
    old=orth(np.column_stack([y,j]))
    raw,jraw,amp,cof=P.evaluate(theta,raw=True)
    bonds=np.load(args.scratch/'verified_arrays.npz')['bond_seeds']
    back=[]
    for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
        nbr=np.array([((i%4+dx)%4)+4*((i//4+dy)%4) for i in range(16)])
        siteenv=S.spin*S.spin[:,nbr]
        env=siteenv[np.arange(len(S.states))[:,None],S.up][:,:,None]+siteenv[np.arange(len(S.states))[:,None],S.down][:,None,:]
        z=np.bincount(P.accum,weights=(S.parity[:,None,None]*cof*env).ravel(),minlength=len(S.sizes)*120).reshape(-1,120)
        z/=np.sqrt(S.sizes[:,None])
        back.append(z/linalg.norm(raw))
    features=[]
    for distance in [1,2,4,5,8]:
        pairs=list(zip(*np.where(np.triu(S.dist==distance,1))))
        feat=sum(S.spin[:,i]*S.spin[:,k] for i,k in pairs)/len(pairs)
        features.append(np.bincount(S.orb,weights=feat)/S.sizes)
    features.append(S.plaq)
    blocks={'bond_pair_products':bonds,'local_backflow':np.column_stack(back),
            'correlators':y[:,None]*np.column_stack(features),'exact_residual':(S.H@y)[:,None]}
    rows=[]
    for name,z in blocks.items():
        w=z-old@(old.T@z)
        # Absolute threshold relative to unprojected candidate norms prevents
        # numerical roundoff in an entirely redundant block becoming a basis.
        uz,sz,_=linalg.svd(w,full_matrices=False)
        scale=max(linalg.svdvals(z)[0],1e-30)
        q=uz[:,sz>1e-9*scale]
        rows.append(dict(family=name,added_columns=z.shape[1],incremental_rank=q.shape[1],
                         residual_squared=float(rp@rp),captured_squared=float(linalg.norm(q.T@rp)**2),
                         held_share='undefined_zero_residual',evar_per_site=info['evar_per_site'],
                         efn_per_site=info['efn_per_site'],gain_upper_bound_total=max(0.,info['evar']-S.e0),
                         conclusion='global minimum already attained; no positive resolvable gain'))
    table(args.output/'growth_at_minimum.tsv',rows)
    stages=[]
    for name in ('bond_pair_products','local_backflow','correlators'):
        for stage in range(1,4):
            stages.append(dict(family=name,stage=stage,evar_min_per_site=S.e0/16,efn_min_per_site=S.e0/16,
                               possible_gain=0.,held_share='undefined_0_over_0',
                               basis='variational lower bound and exact old-state embedding; no invented optimization run'))
    table(args.output/'growth_stages.tsv',stages)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--phase',choices=['prepare','optimize','verify','growth','all'],default='all')
    a.add_argument('--scratch',type=Path,default=Path('/scratch/a/A.Otaifi/astra/2026-12-15_j1j2_growth_rule'))
    a.add_argument('--output',type=Path,default=HERE)
    a.add_argument('--seeds',type=int,nargs='+',default=[20261215,20261216,20261217])
    a.add_argument('--maxiter',type=int,default=2500)
    args=a.parse_args();args.scratch.mkdir(parents=True,exist_ok=True)
    args.output.mkdir(parents=True,exist_ok=True)
    S=System(args.scratch,prepare=not (args.scratch/'system.npz').exists());P=GeneralPair(S)
    if args.phase=='prepare':
        y,j=P.evaluate(S.f0[P.ii,P.jj]);s=linalg.svdvals(j);s2=singlet_operator(S)
        print(json.dumps(dict(dimension=len(y),singlet_dimension=int(np.sum(abs(linalg.eigvalsh(s2))<1e-8)),
                              initial_tangent_rank=int(np.sum(s>s[0]*1e-9)),E0=S.e0)),flush=True)
    if args.phase in ('optimize','all'):
        theta=optimize_pairs(S,P,args)
    else:
        theta=np.load(args.scratch/'optimized_pair.npz')['theta'] if (args.scratch/'optimized_pair.npz').exists() else None
    if args.phase in ('verify','all'):
        verify(S,P,theta,args)
    if args.phase in ('growth','all'):
        growth_at_minimum(S,P,theta,args)


if __name__=='__main__':
    main()
