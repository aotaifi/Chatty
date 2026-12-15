#!/usr/bin/env python3
"""Addendum A3', A5, A6: explicitly restricted 4x4 PP, exact configuration sums.

f = NN + 0.2 fixed symmetric normal matrix + four free distance-shell
coefficients (d^2=2,4,5,8). Full space-group/spin-flip projection is retained.
The fixed generic matrix avoids the structural zeros of a displacement-only
matrix. Coefficients are in [-4,4]; bounds and local convergence are reported.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys
sys.dont_write_bytecode=True
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import linalg,optimize
from growth_rule_check import System,GeneralPair,normalize,orth,table,dump,HERE

DEFAULT=Path('/scratch/a/A.Otaifi/astra/20261215_j1j2_growth_rule')


def cofactor(M):
    det=np.linalg.det(M);cof=np.empty_like(M)
    good=abs(det)>1e-12*np.maximum(1.,np.max(abs(M),axis=(1,2)))**8
    cof[good]=det[good,None,None]*np.linalg.inv(M[good]).transpose(0,2,1)
    if np.any(~good):
        u,s,vh=np.linalg.svd(M[~good]);prod=np.stack([np.prod(np.delete(s,k,axis=1),axis=1) for k in range(8)],axis=1)
        cof[~good]=(np.linalg.det(u)*np.linalg.det(vh))[:,None,None]*np.einsum('nik,nk,nkj->nij',u,prod,vh)
    return det,cof


class Restricted:
    def __init__(self,S):
        self.S=S;self.P=GeneralPair(S)
        rng=np.random.default_rng(2026121502);noise=rng.normal(size=(16,16));noise=(noise+noise.T)/2
        self.base=(S.dist==1).astype(float)+.2*noise
        self.base[np.diag_indices(16)]=0
        self.D=np.array([(S.dist==d).astype(float) for d in [2,4,5,8]])
        self.pairmap=self.D[:,self.P.ii,self.P.jj].T
        self.basevec=self.base[self.P.ii,self.P.jj]
        self.subbase=self.basevec[self.P.index]
        self.subD=np.array([v[self.P.index] for v in self.pairmap.T])
        feat=[];env=[]
        nn=np.array([[((i%4+dx)%4)+4*((i//4+dy)%4) for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]] for i in range(16)])
        siteenv=S.spin*np.mean(S.spin[:,nn],axis=2)
        e=siteenv[np.arange(len(S.states))[:,None],S.up][:,:,None]+siteenv[np.arange(len(S.states))[:,None],S.down][:,None,:]
        for d in [1,2,4,5,8]:
            pairs=list(zip(*np.where(np.triu(S.dist==d,1))))
            x=sum(S.spin[:,i]*S.spin[:,j] for i,j in pairs)/len(pairs)
            feat.append(np.bincount(S.orb,weights=x)/S.sizes)
            env.append((S.dist[S.up[:,:,None],S.down[:,None,:]]==d)*e)
        self.features=np.column_stack(feat);self.environments=np.array(env)

    def matrix(self,t):return self.base+np.einsum('k,kij->ij',t,self.D)

    def evaluate(self,t,jac=True):
        z=self.basevec+self.pairmap@t
        if not jac:return self.P.evaluate(z,jac=False)
        p,j=self.P.evaluate(z);return p,j@self.pairmap

    def raw(self,t):
        p,j,amp,cof=self.P.evaluate(self.basevec+self.pairmap@t,raw=True)
        return p,j@self.pairmap,cof

    def energy(self,t):
        y,j=self.evaluate(t);return self.S.energy(y),2*j.T@(self.S.H@y)

    def fn(self,t):
        y,j=self.evaluate(t);d=self.S.fn(y)
        return d['ef'],j.T@d['g']

    def bond_seeds(self,t):
        S=self.S;f=self.matrix(t);seeds=[];names=[]
        for i in range(16):
            x,y=i%4,i//4
            for dest,kind in [((x+1)%4+4*y,'J1x'),(x+4*((y+1)%4),'J1y'),
                              ((x+1)%4+4*((y+1)%4),'J2a'),((x-1)%4+4*((y+1)%4),'J2b')]:
                perm=np.arange(16);perm[i],perm[dest]=perm[dest],perm[i]
                seeds.append(normalize(S.pair(f[perm][:,perm])));names.append(f'{kind}_{i}_{dest}')
        return np.column_stack(seeds),names

    def candidates(self,t):
        S=self.S;y,j=self.evaluate(t);old=orth(np.column_stack([y,j]))
        r=S.H@y-S.energy(y)*y;g=S.fn(y)['g']
        rp=r-old@(old.T@r);gp=g-old@(old.T@g)
        raw,jraw,cof=self.raw(t)
        env=np.column_stack([S.project(S.parity*np.einsum('nij,nij->n',cof,z))/linalg.norm(raw) for z in self.environments])
        seeds,names=self.bond_seeds(t)
        bv=np.tanh((rp/y)/max(linalg.norm(rp),1e-30));bf=np.tanh((gp/y)/max(linalg.norm(gp),1e-30))
        return dict(jastrow=(y[:,None]*self.features,[f'shell_{d}' for d in [1,2,4,5,8]]),
                    bond_pp=(seeds,names),environment=(env,[f'env_shell_{d}' for d in [1,2,4,5,8]]),
                    bounded_variational=(y[:,None]*bv[:,None],['tanh_residual']),
                    bounded_fn=(y[:,None]*bf[:,None],['tanh_fn_slope'])),(y,j,r,g,rp,gp,old,bv,bf)


def capture(z,old,v):
    w=z-old@(old.T@z)
    u,s,_=linalg.svd(w,full_matrices=False)
    scale=max(linalg.svdvals(z)[0],1e-30)
    q=u[:,s>1e-9*scale]
    each=np.array([(w[:,k]@v)**2/(w[:,k]@w[:,k]) if linalg.norm(w[:,k])>1e-9*scale else 0 for k in range(w.shape[1])])
    return float(linalg.norm(q.T@v)**2),q.shape[1],each


def concentration(y,v,sizes,fraction=.1):
    order=np.argsort(y*y/sizes);mass=0.;held=0.
    for k in order:
        take=min(1.,max(0.,fraction-mass)/(y[k]**2))
        held+=take*v[k]**2;mass+=take*y[k]**2
        if mass>=fraction-1e-14:break
    return float(held/(v@v)) if v@v>1e-25 else None


def snapshot(R,t,label,args,initial_error=None):
    blocks,(y,j,r,g,rp,gp,old,bv,bf)=R.candidates(t);S=R.S;d=S.fn(y)
    summary=dict(point=label,evar_per_site=S.energy(y)/16,efn_per_site=d['ef']/16,
                 var_gradient_norm=linalg.norm(2*j.T@r),fn_gradient_norm=linalg.norm(j.T@g),
                 var_variance=r@r,fn_slope_norm_squared=g@g,unresolved_var_squared=rp@rp,unresolved_fn_squared=gp@gp,
                 old_var_share=1-(rp@rp)/(r@r),old_fn_share=1-(gp@gp)/(g@g),
                 var_low_amplitude_decile=concentration(y,rp,S.sizes),fn_low_amplitude_decile=concentration(y,gp,S.sizes),
                 min_abs_guide_orbit=min(abs(y)),fn_phi_distance=min(linalg.norm(y-d['phi']),linalg.norm(y+d['phi'])),
                 recovered_fn_error=(initial_error-(d['ef']-S.e0))/initial_error if initial_error is not None else 0.,
                 bound_hit=bool(np.max(abs(t))>3.9999))
    rows=[]
    for name,(z,names) in blocks.items():
        cv,rank,iv=capture(z,old,r);cf,_,iff=capture(z,old,g)
        rows.append(dict(point=label,family=name,columns=z.shape[1],incremental_rank=rank,
                         var_share_total=cv/(r@r),var_share_unresolved=cv/(rp@rp),
                         fn_share_total=cf/(g@g),fn_share_unresolved=cf/(gp@gp),
                         best_var_parameter=names[int(np.argmax(iv))],best_var_single_share=float(max(iv)/(rp@rp)),
                         best_fn_parameter=names[int(np.argmax(iff))],best_fn_single_share=float(max(iff)/(gp@gp))))
    np.savez_compressed(args.scratch/f'restricted_{label}.npz',theta=t,y=y,jac=j,residual=r,gF=g,rperp=rp,gFperp=gp,
                        phi=d['phi'],gamma=d['gamma'],boundedV=bv,boundedF=bf)
    return summary,rows


def base_and_fn(R,args):
    starts=[np.array([.22,-.13,.07,.03])]
    rng=np.random.default_rng(8412)
    starts.extend(rng.uniform(-.7,.7,(7,4)))
    rows=[];best=None
    for k,start in enumerate(starts):
        sol=optimize.minimize(R.energy,start,jac=True,method='L-BFGS-B',bounds=[(-4,4)]*4,
                              options=dict(maxiter=1200,ftol=1e-14,gtol=1e-9,maxls=40))
        y,j=R.evaluate(sol.x)
        row=dict(start=k,evar_per_site=sol.fun/16,iterations=sol.nit,gradient_norm=linalg.norm(sol.jac),
                 bound_hit=bool(max(abs(sol.x))>3.9999),success=bool(sol.success),theta=json.dumps(sol.x.tolist()))
        rows.append(row);print(json.dumps(row),flush=True)
        if best is None or sol.fun<best.fun:best=sol
    table(args.output/'restricted_multistart.tsv',rows)
    t=best.x;data=[];shares=[];initial=R.S.fn(R.evaluate(t,jac=False))['ef']-R.S.e0
    row,s=snapshot(R,t,'var_minimum',args,initial);data.append(row);shares+=s
    checkpoints={1,3,10,30};counter=0
    def callback(tnew):
        nonlocal counter
        counter+=1
        if counter in checkpoints:
            row,s=snapshot(R,tnew,f'fn_step_{counter}',args,initial);data.append(row);shares.extend(s)
            print(json.dumps(row,default=float),flush=True)
    sol=optimize.minimize(R.fn,t,jac=True,method='L-BFGS-B',bounds=[(-4,4)]*4,callback=callback,
                          options=dict(maxiter=1500,ftol=1e-14,gtol=1e-10,maxls=50))
    row,s=snapshot(R,sol.x,'fn_endpoint',args,initial);data.append(row);shares+=s
    table(args.output/'restricted_fn_descent.tsv',data);table(args.output/'restricted_scores.tsv',shares)
    dump(args.output/'restricted_summary.json',dict(form=__doc__,initial_theta=t,fn_theta=sol.x,
                                                   fn_success=bool(sol.success),fn_message=str(sol.message),
                                                   fn_iterations=sol.nit,initial_fn_error_total=initial,rows=data))
    print(json.dumps(row,default=float),flush=True)


class GrowthModel:
    def __init__(self,R,family):self.R=R;self.family=family;self.items=[]
    def evaluate(self,x):
        R=self.R;S=R.S;t=x[:4];a=x[4:]
        if self.family=='environment':
            M=R.subbase+np.einsum('k,knij->nij',t,R.subD)
            for b,z in zip(a,self.items):M+=b*R.environments[z]
            det,cof=cofactor(M);raw=S.project(S.parity*det)
            deriv=list(R.subD)+[R.environments[z] for z in self.items]
            j=np.column_stack([S.project(S.parity*np.einsum('nij,nij->n',cof,z)) for z in deriv])
            return normalize(raw,j)
        y,j=R.evaluate(t)
        if self.family=='bond_pp':
            if self.items:
                z=np.column_stack(self.items);raw=y+z@a;deriv=np.column_stack([j,z])
                return normalize(raw,deriv)
            return y,j
        if self.items:
            F=np.column_stack(self.items);v=F@a;factor=np.exp(v-np.max(v))
            raw=y*factor;deriv=np.column_stack([j*factor[:,None],raw[:,None]*F])
            return normalize(raw,deriv)
        return y,j

    def objective(self,x):
        y,j=self.evaluate(x);return self.R.S.energy(y),2*j.T@(self.R.S.H@y)


def growth(R,args):
    start=np.load(args.scratch/'restricted_var_minimum.npz')['theta'];rows=[];candidates=[]
    S=R.S
    for family in ['jastrow','bond_pp','environment','bounded_variational']:
        model=GrowthModel(R,family);x=start.copy();old_e=S.energy(R.evaluate(start,jac=False));old_f=S.fn(R.evaluate(start,jac=False))['ef']
        for stage in range(1,4):
            y,j=model.evaluate(x);e=S.energy(y);r=S.H@y-e*y;old=orth(np.column_stack([y,j]));rp=r-old@(old.T@r)
            if family=='jastrow':
                z=y[:,None]*R.features;items=[R.features[:,k] for k in range(5)];names=[f'shell_{k}' for k in [1,2,4,5,8]]
            elif family=='bond_pp':z,names=R.bond_seeds(x[:4]);items=[z[:,k] for k in range(z.shape[1])]
            elif family=='environment':
                M=R.subbase+np.einsum('k,knij->nij',x[:4],R.subD)
                for a,i in zip(x[4:],model.items):M+=a*R.environments[i]
                det,cof=cofactor(M);raw=S.project(S.parity*det)
                z=np.column_stack([S.project(S.parity*np.einsum('nij,nij->n',cof,v))/linalg.norm(raw) for v in R.environments]);items=list(range(5));names=[f'env_shell_{k}' for k in [1,2,4,5,8]]
            else:
                feature=np.tanh((rp/y)/max(linalg.norm(rp),1e-30));z=y[:,None]*feature[:,None];items=[feature];names=['tanh_current_residual']
            cap,rank,each=capture(z,old,r);order=np.argsort(-each);chosen=int(order[0]);item=items[chosen]
            # Compare actual finite gains for all first-stage coordinates (all
            # 64 bond seeds included); this is the promised ranking test.
            trials=range(len(items)) if stage==1 else [chosen]
            selected=None
            for idx in trials:
                trial=GrowthModel(R,family);trial.items=model.items.copy()+[items[idx]]
                warm=np.r_[x,0.]
                sol=optimize.minimize(trial.objective,warm,jac=True,method='L-BFGS-B',
                    bounds=[(-4,4)]*4+[(-8,8)]*len(trial.items),
                    options=dict(maxiter=700,ftol=1e-13,gtol=1e-8,maxls=40))
                yy,jj=trial.evaluate(sol.x)
                candidates.append(dict(family=family,stage=stage,candidate=names[idx],score_share=each[idx]/(rp@rp),
                                       finite_var_gain_per_site=(e-S.energy(yy))/16,finite_fn_gain_per_site=(S.fn(y)['ef']-S.fn(yy)['ef'])/16,
                                       success=bool(sol.success),gradient_norm=linalg.norm(sol.jac),selected_by_score=idx==chosen))
                if idx==chosen:selected=(trial,sol)
            model,sol=selected;x=sol.x;y,j=model.evaluate(x);ef=S.fn(y)['ef']
            rows.append(dict(family=family,stage=stage,selected_parameter=names[chosen],
                             held_share_selected=each[chosen]/(rp@rp),held_share_all=cap/(rp@rp),
                             evar_per_site=S.energy(y)/16,efn_per_site=ef/16,
                             total_var_gain_per_site=(old_e-S.energy(y))/16,total_fn_gain_per_site=(old_f-ef)/16,
                             residual_variance=linalg.norm(S.H@y-S.energy(y)*y)**2,
                             gradient_norm=linalg.norm(sol.jac),bound_hit=bool(np.any(abs(x[4:])>7.9999)),success=bool(sol.success)))
            np.savez_compressed(args.scratch/f'growth_{family}_{stage}.npz',parameters=x,y=y,jac=j)
            table(args.output/'restricted_growth.tsv',rows);table(args.output/'restricted_candidate_fits.tsv',candidates)
            print(json.dumps(rows[-1],default=float),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scratch',type=Path,default=DEFAULT);p.add_argument('--output',type=Path,default=HERE)
    p.add_argument('--phase',choices=['base','growth','all'],default='all');args=p.parse_args()
    S=System(args.scratch);R=Restricted(S)
    if args.phase in ('base','all'):base_and_fn(R,args)
    if args.phase in ('growth','all'):growth(R,args)


if __name__=='__main__':main()
