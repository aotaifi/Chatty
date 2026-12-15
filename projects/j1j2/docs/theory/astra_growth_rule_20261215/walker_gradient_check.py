#!/usr/bin/env python3
"""Actual branching GFMC, symmetry-lumped exactly, with descendant estimators.

Extends the algorithm in experiments/forward_walking_efn_gradient_exact4x4.py;
reuses this review's projected guide, full-space validated FN operator and
derivatives. The optimized guide has zero gradient, so cosine/relative error
there are deliberately undefined. A deformed general PP is a labelled control.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys
sys.dont_write_bytecode=True
import argparse
import ctypes
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import eigsh
from growth_rule_check import System, GeneralPair, table, dump, HERE


def evolve(states,labels,cdf,branch,steps,seed):
    """Independent proposed moves followed by unbiased systematic reconfiguration."""
    states=np.ascontiguousarray(states,dtype=np.int64).copy()
    labels=np.ascontiguousarray(labels,dtype=np.int64).copy()
    cdf=np.ascontiguousarray(cdf);branch=np.ascontiguousarray(branch)
    KERNEL(states.ctypes.data,labels.ctypes.data,cdf.ctypes.data,branch.ctypes.data,
           cdf.shape[0],len(states),steps,seed)
    return states,labels


def setup(S,P,theta,tag,args):
    y,j=P.evaluate(theta);d=S.fn(y);a=abs(y)
    phi=d['phi']*np.sign(y)
    if phi.sum()<0:phi=-phi
    assert phi.min()>-1e-12
    phi=abs(phi)
    m=a*phi;m/=m.sum();pure=phi**2
    O=j/y[:,None]
    A=(d['C']@(y[:,None]*O))/y[:,None]-d['V'][:,None]*O
    exact=pure@A;mixed=m@A
    # A has exactly zero mean in guide squared for all guide parameters.
    assert linalg.norm((y*y)@A)<1e-10
    assert linalg.norm(exact-j.T@d['g'])<1e-10
    sign=np.sign(y);M=d['M']*sign[:,None]*sign[None,:]
    # G_yx=a_y/a_x [delta_yx-dt(M_yx-Eref delta_yx)].
    dt=min(.02,.85/np.max(np.diag(M)-d['ef']))
    G=np.eye(len(y))-dt*(M-d['ef']*np.eye(len(y)))
    K=G.T*a[None,:]/a[:,None]
    assert K.min()>-1e-12
    K=np.maximum(K,0.);branch=K.sum(axis=1)
    cdf=np.cumsum(K/branch[:,None],axis=1);cdf[:,-1]=1.
    ev,vec=linalg.eigh(M)
    lamb=1-dt*(ev-d['ef'])
    assert abs(lamb[1])<1.00001
    exact_rows=[]
    for lag in args.lags:
        h=(vec@((lamb**lag)*(vec.T@a)))/a
        prob=m*h;prob/=prob.sum();g=prob@A
        norm=linalg.norm(exact)
        exact_rows.append(dict(guide=tag,forward_steps=lag,forward_time=lag*dt,
                              gradient_norm=norm,finite_length_bias_norm=linalg.norm(g-exact),
                              relative_bias=linalg.norm(g-exact)/norm if norm>1e-10 else 'undefined_zero_gradient',
                              cosine=float(g@exact/(linalg.norm(g)*norm)) if norm>1e-10 and linalg.norm(g)>0 else 'undefined_zero_gradient'))
    # Check every control against an independently solved full-space operator.
    from saturation_check import build_lattice
    H,B,Q,diagonal,_=build_lattice(args.scratch)
    fy=np.asarray(S.U@y);fj=S.U@j
    off=(H-sparse.diags(diagonal)).tocoo()
    bad=off.data*fy[off.row]*fy[off.col]>0
    C=sparse.csr_matrix((off.data[bad],(off.row[bad],off.col[bad])),shape=H.shape)
    V=(C@fy)/fy;MF=H-C+sparse.diags(V)
    ef,vf=eigsh(MF,k=2,which='SA',v0=fy,tol=1e-12)
    gamma=fy*(C@(vf[:,0]**2/fy))-vf[:,0]**2*V
    gf=(fj/fy[:,None]).T@gamma
    full_error=linalg.norm(gf-exact)
    # Directional central difference tests the sign and factor of the force.
    rng=np.random.default_rng(312);v=rng.normal(size=len(theta));v/=linalg.norm(v)
    h=1e-5
    yp=P.evaluate(theta+h*v,jac=False);ym=P.evaluate(theta-h*v,jac=False)
    assert np.all(yp*ym>0)
    fd=(S.fn(yp)['ef']-S.fn(ym)['ef'])/(2*h)
    metric=j.T@j;natural=-linalg.pinvh(metric,rtol=1e-10)@exact
    natural/=max(np.sqrt(natural@metric@natural),1e-30)
    Ad=A@natural;mean=m@Ad;var=m@((Ad-mean)**2)
    info=dict(guide=tag,dt=dt,gap=d['gap'],evar=S.energy(y),efn=d['ef'],
              exact_gradient_norm=linalg.norm(exact),mixed_gradient_norm=linalg.norm(mixed),
              mixed_absolute_bias=linalg.norm(mixed-exact),
              mixed_relative_bias=linalg.norm(mixed-exact)/linalg.norm(exact) if linalg.norm(exact)>1e-10 else None,
              mixed_cosine=mixed@exact/(linalg.norm(mixed)*linalg.norm(exact)) if linalg.norm(exact)>1e-10 else None,
              full_space_gradient_error=full_error,full_space_EFN=ef[0],
              full_space_residual=linalg.norm(MF@vf[:,0]-ef[0]*vf[:,0]),
              finite_difference_error=abs(fd-exact@v),guide_square_mean_A=linalg.norm((y*y)@A),
              observable_pure_total_variance=float(pure@(A*A).sum(axis=1)-exact@exact),
              local_energy_mixed_variance=float(m@((S.H@y/y-d['ef'])**2)),
              min_abs_guide_orbit=min(abs(y)),mixed_pure_TV=.5*sum(abs(m-pure)),
              fn_state_distance=min(linalg.norm(d['phi']-y),linalg.norm(d['phi']+y)),
              natural_exact_signal=exact@natural,natural_mixed2_signal=2*mean,
              natural_mixed_sd=2*np.sqrt(var),natural_per_sample_SNR=abs(mean)/np.sqrt(var),
              natural_mixed2_relative_bias=abs(2*mean-exact@natural)/max(abs(exact@natural),1e-30),
              mixed_bad_bond_weight=m@d['V'])
    np.savez_compressed(args.scratch/f'walker_{tag}_reference.npz',theta=theta,y=y,jac=j,A=A,
                        exact=exact,mixed=mixed,pure=pure,m=m,branch=branch,cdf=cdf,natural=natural,Ad=Ad)
    return (y,A,exact,m,pure,cdf,branch,dt,natural),info,exact_rows


def run_population(data,tag,M,seed,args):
    y,A,exact,m,pure,cdf,branch,dt,natural=data
    rng=np.random.default_rng(seed)
    # Opposite state starts, then genuine stochastic burn-in. No exact mixed
    # samples and no exact pure weights initialize or reweight the walkers.
    start=int(np.argmax(y*y)) if seed%2==0 else int(np.argmin(y*y))
    walkers=np.full(M,start,dtype=np.int64)
    burn=int(np.ceil(args.burn_time/dt));maxlag=max(args.lags)
    walkers,_=evolve(walkers,np.arange(M),cdf,branch,burn,int(rng.integers(2**30)))
    hist=np.zeros((len(args.lags),len(y)));ess=np.zeros(len(args.lags));rows=[]
    packet_hist=[];raw=[]
    for block in range(1,args.blocks+1):
        ancestor=walkers.copy();labels=np.arange(M,dtype=np.int64);last=0
        bh=[]
        for il,lag in enumerate(args.lags):
            if lag>last:
                walkers,labels=evolve(walkers,labels,cdf,branch,lag-last,int(rng.integers(2**30)))
            count=np.bincount(labels,minlength=M)
            h=np.bincount(ancestor,weights=count,minlength=len(y))/M
            hist[il]+=h;ess[il]+=M*M/float(count@count);bh.append(h)
            last=lag
        packet_hist.append(bh)
        raw.append(dict(guide=tag,walkers=M,seed=seed,block=block,
                        mixed_energy=float(bh[0]@(S_GLOBAL.H@y/y)),
                        long_gradient_norm=linalg.norm(bh[-1]@A),
                        long_error_norm=linalg.norm(bh[-1]@A-exact)))
        if block in args.checkpoints or block==args.blocks:
            for il,lag in enumerate(args.lags):
                g=hist[il]@A/block;n=linalg.norm(exact)
                rows.append(dict(guide=tag,walkers=M,seed=seed,blocks=block,forward_steps=lag,
                                 forward_time=lag*dt,walker_generations=M*(burn+block*maxlag),
                                 ancestor_observations=M*block,absolute_error=linalg.norm(g-exact),
                                 relative_error=linalg.norm(g-exact)/n if n>1e-10 else 'undefined_zero_gradient',
                                 cosine=float(g@exact/(linalg.norm(g)*n)) if n>1e-10 and linalg.norm(g)>0 else 'undefined_zero_gradient',
                                 descendant_ESS=ess[il]/block,
                                 mixed_TV=.5*sum(abs(hist[0]/block-m)),
                                 natural_estimate=float((2 if lag==0 else 1)*(g@natural)),
                                 natural_exact=float(exact@natural),
                                 estimator='broken_mixed' if lag==0 else 'forward_walking'))
        if block%16==0:
            print(json.dumps(dict(guide=tag,walkers=M,seed=seed,blocks=block,last=rows[-1])),flush=True)
    np.savez_compressed(args.scratch/f'{args.prefix}_{tag}_M{M}_seed{seed}.npz',packet_hist=np.array(packet_hist))
    return rows,raw


def main():
    global S_GLOBAL, KERNEL
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scratch',type=Path,default=Path('/scratch/a/A.Otaifi/astra/20261215_j1j2_growth_rule'))
    p.add_argument('--output',type=Path,default=HERE)
    p.add_argument('--populations',type=int,nargs='+',default=[1024,4096])
    p.add_argument('--seeds',type=int,nargs='+',default=[771,882,993,1104])
    p.add_argument('--lags',type=int,nargs='+',default=[0,25,100,400,1200])
    p.add_argument('--blocks',type=int,default=64)
    p.add_argument('--checkpoints',type=int,nargs='+',default=[1,4,16,64])
    p.add_argument('--burn-time',type=float,default=20.)
    p.add_argument('--guides',nargs='+',default=['minimum','deformed'])
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--prefix',default='walker')
    args=p.parse_args();S=System(args.scratch);S_GLOBAL=S;P=GeneralPair(S)
    src=HERE/'gfmc_kernel.cpp'
    so=args.scratch/('gfmc_'+hashlib.sha256(src.read_bytes()).hexdigest()[:12]+'.so')
    if not so.exists():
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so));KERNEL=lib.gfmc_evolve
    KERNEL.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*3+[ctypes.c_uint64]
    KERNEL.restype=None
    theta=np.load(args.scratch/'optimized_pair.npz')['theta']
    rng=np.random.default_rng(2026121501);direction=rng.normal(size=120)
    # Fixed, reproducible deformation: 0.08 per pair entry in a seeded direction.
    guides={'minimum':theta,'deformed':theta+.08*direction}
    for scale in [.001,.002,.004,.008,.02,.04,.08,.16,.32]:guides[f'scale_{scale}']=theta+scale*direction
    from restricted_growth_check import Restricted
    restricted=Restricted(S)
    guides['restricted']=np.load(args.scratch/'restricted_var_minimum.npz')['theta']
    allrows=[];allraw=[];refs=[];theory=[]
    for tag in args.guides:
        data,info,tr=setup(S,restricted if tag=='restricted' else P,guides[tag],tag,args);refs.append(info);theory.extend(tr)
        dump(args.output/f'{args.prefix}_reference.json',refs);table(args.output/f'{args.prefix}_projection_bias.tsv',theory)
        print(json.dumps(info,default=float),flush=True)
        if args.prepare_only:continue
        for M in args.populations:
            for seed in args.seeds:
                rows,raw=run_population(data,tag,M,seed,args)
                allrows.extend(rows);allraw.extend(raw)
                table(args.output/f'{args.prefix}_errors.tsv',allrows);table(args.output/f'{args.prefix}_blocks.tsv',allraw)


if __name__=='__main__':main()
