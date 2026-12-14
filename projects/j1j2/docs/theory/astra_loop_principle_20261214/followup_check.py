#!/usr/bin/env python3
"""Exact-sum HF-gradient surrogate follow-up; imports the original calculation."""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from scipy import sparse, linalg, optimize
from scipy.sparse.linalg import eigsh, ArpackNoConvergence
import exact_check as original
from exact_check import Model, build_lattice, DEFAULT_CACHE, serial

HERE = Path(__file__).resolve().parent
METHODS = ['L'] + [f'J_{ep}_{c:g}' for ep in ('FN','var') for c in (.5,1,1.3,2)] + ['LJ_FN_1','LJ_FN_1.3'] + ['sweep_1','sweep_2','sweep_3','sweep_5','exact','constant']


class SymmetrySolver:
    """Use eigsh in the exact translation/spin-inversion invariant sector.

    All guides in this file have these symmetries. The Perron ground state of
    the connected kept graph is invariant too. Model.data still measures the
    residual in the full 12870-dimensional space after expanding the vector.
    """
    def __init__(self,states):
        representatives=states.copy()
        for dx in range(4):
            for dy in range(4):
                translated=np.zeros_like(states)
                for y in range(4):
                    for x in range(4):
                        translated|=((states>>(x+4*y))&1)<<((x+dx)%4+4*((y+dy)%4))
                representatives=np.minimum(representatives,translated)
                representatives=np.minimum(representatives,translated^65535)
        _,orbit=np.unique(representatives,return_inverse=True)
        size=np.bincount(orbit)
        self.P=sparse.csr_matrix((1/np.sqrt(size[orbit]),(np.arange(len(states)),orbit)),shape=(len(states),len(size)))
        self.raw=eigsh

    def __call__(self,M,**kwargs):
        if kwargs.get('v0') is not None:kwargs['v0']=self.P.T@kwargs['v0']
        reduced=(self.P.T@M@self.P).tocsr()
        # A dense reference also avoids thousands of Krylov iterations on
        # concentrated guides with widely separated diagonal scales.
        if np.max(np.abs(reduced.diagonal()))>2e3:
            val,vec=linalg.eigh(reduced.toarray(),subset_by_index=[0,0])
        else:
            try:val,vec=self.raw(reduced,**kwargs)
            except ArpackNoConvergence:val,vec=linalg.eigh(reduced.toarray(),subset_by_index=[0,0])
        return val,self.P@vec


def features(states):
    spin=2*((states[:,None]>>np.arange(16))&1)-1
    disps=sorted({min((x,y),((-x)%4,(-y)%4)) for x in range(4) for y in range(4) if (x,y)!=(0,0)})
    columns=[]
    for dx,dy in disps:
        bonds=sorted({tuple(sorted((x+4*y,(x+dx)%4+4*((y+dy)%4)))) for x in range(4) for y in range(4)})
        columns.append(sum(spin[:,i]*spin[:,j] for i,j in bonds))
    allF=np.column_stack(columns).astype(float)
    assert np.max(np.ptp(allF.sum(axis=1)))==0
    keep=[j for j,d in enumerate(disps) if d!=(2,2)]
    F=allF[:,keep]
    assert np.linalg.matrix_rank(F-F.mean(0))==8
    P=sum(spin[:,x+4*y]*spin[:,(x+1)%4+4*y]*spin[:,x+4*((y+1)%4)]*spin[:,(x+1)%4+4*((y+1)%4)] for x in range(4) for y in range(4))/16.
    return F,P,[disps[j] for j in keep]


class ExtendedModel(Model):
    def __init__(self,H,B,Q,diagonal,F,P=None):
        super().__init__(H,B,Q,diagonal,F,F.shape[1])
        self.P=P
        self.dim=F.shape[1]+(P is not None)
        self.baseB,self.baseQ=B,Q
        self.off=(H-sparse.diags(diagonal)).tocoo()
        self.graph_sign=None

    def signed_state(self,theta):
        theta=np.asarray(theta)
        z=self.F@theta[:self.F.shape[1]]
        z-=z.max()
        base=np.exp(z)
        if self.P is None:
            a=base/np.linalg.norm(base)
            return a,self.F,a[:,None]*self.F
        alpha=theta[-1]
        f=np.cos(alpha)+np.sin(alpha)*self.P
        df=-np.sin(alpha)+np.cos(alpha)*self.P
        psi=base*f
        n=np.linalg.norm(psi)
        psi/=n
        deriv=np.column_stack([psi[:,None]*self.F,base*df/n])
        O=np.column_stack([self.F,df/f])
        return psi,O,deriv

    def amplitude(self,theta):
        return self.signed_state(theta)[0]

    def var(self,theta):
        psi,O,deriv=self.signed_state(theta)
        Hp=self.H@psi
        e=float(psi@Hp)
        return e,2*deriv.T@(Hp-e*psi)

    def data(self,theta):
        if self.P is None:
            d=super().data(theta)
            d.update(O=self.F, B=self.B,Q=self.Q, sign=np.ones(len(d['a'])),psi=d['a'])
            return d
        psi,O,deriv=self.signed_state(theta)
        a=np.abs(psi)
        if a.min()<1e-180 or not np.isfinite(O).all():
            raise FloatingPointError('Guide node or dynamic range exceeds bound')
        sign=np.sign(psi)
        if self.graph_sign is None or not np.array_equal(sign,self.graph_sign):
            off=self.off
            hh=off.data*sign[off.row]*sign[off.col]
            self.B=sparse.coo_matrix((-np.minimum(hh,0),(off.row,off.col)),shape=self.H.shape).tocsr()
            self.Q=sparse.coo_matrix((np.maximum(hh,0),(off.row,off.col)),shape=self.H.shape).tocsr()
            self.B.eliminate_zeros();self.Q.eliminate_zeros()
            self.graph_sign=sign.copy()
            self.last_b=None
        p=a*a
        el=(self.H@psi)/psi
        e=float(p@el)
        K=(self.B@a)/a
        V=(self.Q@a)/a
        M=sparse.diags(self.diagonal+V)-self.B
        val,vec=eigsh(M,k=1,which='SA',v0=a if self.last_b is None else self.last_b,tol=2e-12,maxiter=10000)
        b=vec[:,0]
        if b.sum()<0:b=-b
        ef=float(val[0]);res=float(np.linalg.norm(M@b-ef*b))
        self.max_residual=max(self.max_residual,res);self.n_fn+=1;self.last_b=b
        gu=a*(self.Q@(b*b/a))-b*b*V
        g=O.T@gu
        Fc=O-p@O
        S=Fc.T@(p[:,None]*Fc)
        return dict(theta=np.asarray(theta),a=a,p=p,el=el,e=e,K=K,V=V,ef=ef,b=b,gu=gu,g=g,Fc=Fc,S=S,residual=res,
                    identity_error=float(np.max(np.abs(M@a-sign*(self.H@psi)))),O=O,B=self.B,Q=self.Q,sign=sign,psi=psi)

    def opt_ratio(self,d,c=0.):
        # Original opt rule, using the physical signed state for D.
        if self.P is None:
            return self.target(d,c,'opt')
        oldH=self.H
        sign=d['sign']
        self.H=sparse.diags(sign)@oldH@sparse.diags(sign)
        try:
            return self.target(d,c,'opt')
        finally:
            self.H=oldH


def estimate(d,rho):
    # Compute the requested local formula, independently of Model.data's gu formula.
    weighted=d['a']*rho
    q=weighted**2
    q/=q.sum()
    if 'local' not in d:
        d['local']=(d['Q']@(d['a'][:,None]*d['O']))/d['a'][:,None]-d['V'][:,None]*d['O']
    local=d['local']
    return q@local


def ratio(m,d,name):
    info={}
    if name=='exact':return d['b']/d['a'],info
    if name=='constant':return np.ones(len(d['a'])),info
    if name=='L':
        t=m.opt_ratio(d,0.)
        return t['w'],dict(tau=t['tau'],negative_mass=t['negative_mass'])
    ep='var' if '_var_' in name else 'FN'
    denom=d['K']+d['el']-(d['e'] if ep=='var' else d['ef'])
    info=dict(denom_min=float(denom.min()),denom_nonpositive=int(np.count_nonzero(denom<=0)),K_min=float(d['K'].min()))
    if denom.min()<=0 or d['K'].min()<=0:
        raise FloatingPointError('nonpositive denominator/K '+json.dumps(info))
    if name.startswith('LJ_'):
        t=m.opt_ratio(d,float(name.split('_')[-1]))
        info.update(tau=t['tau'],negative_mass=t['negative_mass'])
        return t['w'],info
    if name.startswith('J_'):
        return (d['K']/denom)**float(name.split('_')[-1]),info
    if name.startswith('sweep_'):
        rho=np.ones(len(d['a']))
        for _ in range(int(name.split('_')[-1])):
            rho=(d['B']@(d['a']*rho))/(d['a']*denom)
            rho/=np.max(np.abs(rho))
        return rho,info
    raise ValueError(name)


def metric(S):
    val,vec=linalg.eigh(S)
    keep=val>max(1e-12,val[-1]*1e-11)
    inv=(vec[:,keep]/val[keep])@vec[:,keep].T
    return inv,dict(metric_min=float(val[0]),metric_max=float(val[-1]),metric_rank=int(keep.sum()),metric_dim=len(val))


def evaluate(m,theta,name,d=None):
    d=m.data(theta) if d is None else d
    if d['residual']>1e-7:
        raise FloatingPointError('FN eigen-residual exceeds 1e-7: '+str(d['residual']))
    rho,info=ratio(m,d,name)
    g=estimate(d,rho)
    inv,mi=metric(d['S'])
    natural=inv@g
    norm=float(np.sqrt(max(0,g@natural)))
    true_norm=float(np.sqrt(max(0,d['g']@inv@d['g'])))
    cosine=float(g@inv@d['g']/(norm*true_norm)) if norm>1e-11 and true_norm>1e-11 else None
    out=dict(method=name,theta=np.array(theta),Evar=d['e'],EFN=d['ef'],gradient=g,gradient_inf=float(np.max(np.abs(g))),natural_norm=norm,true_norm=true_norm,
             cosine=cosine,norm_ratio=norm/true_norm if true_norm>1e-11 else None,signed_ratio=float(g[0]/d['g'][0]) if m.dim==1 and true_norm>1e-11 else None,
             residual=d['residual'],**info,**mi)
    return natural,out,d


def locate(m,initial,kind,extra=()):
    objective=m.var if kind=='var' else m.fn
    starts=[np.array(initial)]+[np.array(t) for t in extra]
    opts=[]
    for start in starts:
        try:
            if kind=='fn' and m.P is not None:
                # Conservative line search in the current smooth sign chamber.
                # Boundary hits are retained and labelled; they do not certify a minimum.
                alpha=start[-1]
                nodes=sorted({float(np.arctan2(-1.,p)+k*np.pi) for p in np.unique(m.P) for k in range(-4,5)})
                lower=max(x for x in nodes if x<alpha)-0.+1e-5
                upper=min(x for x in nodes if x>alpha)-1e-5
                bounds=[(-2.,1.)]*(m.dim-1)+[(lower,upper)]
                result=optimize.minimize(objective,start,jac=True,method='L-BFGS-B',bounds=bounds,
                                         options={'gtol':3e-9,'ftol':1e-14,'maxiter':500,'maxls':30})
            else:
                result=optimize.minimize(objective,start,jac=True,method='BFGS',options={'gtol':3e-9,'maxiter':600})
            opts.append(dict(theta=result.x,energy=float(result.fun),gradient=result.jac,success=bool(result.success),message=str(result.message)))
            print('LOCATE',kind,m.dim,result.fun,np.linalg.norm(result.jac),result.x,flush=True)
        except (FloatingPointError,linalg.LinAlgError,ValueError) as e:
            opts.append(dict(start=start,failure=str(e)))
    good=[r for r in opts if 'energy' in r]
    if not good:raise RuntimeError('No valid minimization: '+str(opts))
    best=min(good,key=lambda r:r['energy'])
    theta=best['theta']
    root=optimize.root(lambda x:objective(x)[1],theta,tol=1e-10)
    if np.linalg.norm(root.x-theta)<1e-3 and objective(root.x)[0]<best['energy']+1e-10:
        theta=root.x
    hess=optimize._numdiff.approx_derivative(lambda x:objective(x)[1],theta,method='3-point')
    return theta,dict(starts=opts,gradient=objective(theta)[1],hessian_eigenvalues=np.linalg.eigvalsh(np.atleast_2d(hess)))


def descent(m,start,name,max_steps,trace,flow_tol=.12):
    theta=start.copy();eta=.2;history=[];status='max_steps';t=0.
    try:
        v,row,d=evaluate(m,theta,name)
    except FloatingPointError as exc:
        return dict(method=name,status='invalid_initial',reason=str(exc),theta=theta),[]
    for iteration in range(max_steps+1):
        row.update(iteration=iteration,time=t,eta=eta,sign_negative_count=int(np.sum(d['sign']<0)))
        history.append(row.copy())
        trace.write(json.dumps(row,default=serial)+'\n');trace.flush()
        if row['metric_min']<1e-6 or row['metric_rank']<m.dim:
            status='metric_collapse';break
        if row.get('denom_min',1.)<1e-5:
            status='denominator_boundary';break
        if row['natural_norm']<2e-7 and row['gradient_inf']<2e-6:
            status='identity' if name=='constant' else 'fixed';break
        if iteration==max_steps:break
        accepted=False
        for backtrack in range(24):
            # Heun-vs-Euler discrepancy selects damping, but accepted update is pure Euler.
            step=-eta*v
            metric_step=float(np.sqrt(max(0,step@d['S']@step)))
            if metric_step<1e-12 or np.max(np.abs(step))<1e-13:
                last_error='nonzero force but step below numerical resolution';break
            if metric_step>.06:
                eta*=max(.15,.06/metric_step);continue
            try:
                vn,rn,dn=evaluate(m,theta+step,name)
                err=.5*eta*float(np.sqrt(max(0,(vn-v)@d['S']@(vn-v))))
                allowed=1e-12+flow_tol*metric_step
                if err>allowed:
                    eta*=max(.2,.8*np.sqrt(allowed/err));continue
            except (FloatingPointError,linalg.LinAlgError,ValueError) as exc:
                last_error=str(exc);eta*=.4;continue
            accepted=True;break
        if not accepted:
            status='step_failure';row['reason']=locals().get('last_error','adaptive Euler failed');break
        theta+=step;t+=eta
        v,row,d=vn,rn,dn
        if err<allowed*.3:eta=min(eta*1.35,4.)
        if np.max(np.abs(theta))>15 or row['metric_rank']<m.dim:
            status='runaway_or_metric_collapse';break
    final=dict(row,status=status,iterations=iteration,method=name,theta=theta,flow_tol=flow_tol)
    final.update(max_Evar=max(h['Evar'] for h in history),max_fn_residual=max(h['residual'] for h in history),
                 sign_changes=sum(history[j]['sign_negative_count']!=history[j-1]['sign_negative_count'] for j in range(1,len(history))))
    return final,history


def main():
    global eigsh
    parser=argparse.ArgumentParser()
    parser.add_argument('--classes',default='A,B,C,D')
    parser.add_argument('--phase',choices=['optima','points','all'],default='all')
    parser.add_argument('--max-steps',type=int,default=3000)
    parser.add_argument('--output',type=Path,default=HERE/'followup_results.json')
    parser.add_argument('--cache',type=Path,default=DEFAULT_CACHE/'followup')
    parser.add_argument('--methods',default=','.join(METHODS))
    parser.add_argument('--references',type=Path,default=HERE/'followup_results.json')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--continue-unfinished',action='store_true')
    parser.add_argument('--flow-tol',type=float,default=.12)
    parser.add_argument('--full-space',action='store_true')
    args=parser.parse_args();args.cache.mkdir(parents=True,exist_ok=True)
    began=time.time()
    H,B,Q,diag,F=build_lattice(args.cache)
    old=json.loads((HERE/'results.json').read_text())
    states=np.load(args.cache/'lattice.npz')['states']
    solver=SymmetrySolver(states)
    if not args.full_space:
        eigsh=solver
        original.eigsh=solver
    FC,P,disps=features(states)
    result=dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),original_sha256=hashlib.sha256((HERE/'exact_check.py').read_bytes()).hexdigest(),
                E0=old['E0'],dimension=len(states),solver_dimension=len(states) if args.full_space else solver.P.shape[1],C_displacements=disps,methods=args.methods.split(','),classes={},cache=str(args.cache),controls={})
    saved=json.loads(args.references.read_text()) if args.references.exists() else {}
    if args.output.exists():
        present=json.loads(args.output.read_text())
        saved.setdefault('classes',{}).update(present.get('classes',{}))
    def save():args.output.write_text(json.dumps(result,default=serial,indent=2)+'\n')
    for name in args.classes.split(','):
        m=ExtendedModel(H,B,Q,diag,F[:,:1] if name=='A' else F if name=='B' else FC,P if name=='D' else None)
        if name in saved.get('classes',{}):
            cl=saved['classes'][name]
            star=np.array(cl['star']);fnstar=np.array(cl['fnstar'])
        else:
            if name in ('A','B'):
                key='A_NN' if name=='A' else 'B_NN_NNN'
                star=np.array(old['optima'][key]['var_theta']);fnstar=np.array(old['optima'][key]['fn_theta'])
                vi=fi={'reused_from':'results.json'}
            else:
                start=np.zeros(m.dim)
                for j,disp in enumerate(disps):
                    if disp in ((0,1),(1,0)):start[j]=-.24
                    if disp in ((1,1),(1,3)):start[j]=-.08
                rng=np.random.default_rng(20261214)
                if name=='C':
                    starts=[np.zeros(m.dim),start+rng.normal(0,.03,m.dim)]
                else:
                    cstar=np.array(result['classes'].get('C',saved.get('classes',{}).get('C',{})).get('star',start[:-1]))
                    start=np.r_[cstar,0.2]
                    starts=[np.r_[cstar,alpha] for alpha in (-1.25,-.85,-.45,0.,.65,.9,1.3)]
                star,vi=locate(m,start,'var',starts)
                fnstart=star
                if name=='D':
                    cf=np.array(result['classes'].get('C',saved.get('classes',{}).get('C',{})).get('fnstar',star[:-1]))
                    fnstart=np.r_[cf,star[-1]]
                fnstar,fi=locate(m,fnstart,'fn',[] if name=='D' else [star+.015])
            cl=dict(star=star,fnstar=fnstar,var_optimization=vi,fn_optimization=fi,dimension=m.dim,points={},descents={})
        ds=m.data(star);df=m.data(fnstar)
        cl['references']={key:dict(theta=d['theta'],Evar=d['e'],EFN=d['ef'],true_gradient=d['g'],residual=d['residual'],sign_negative_count=int(np.sum(d['sign']<0))) for key,d in [('star',ds),('fnstar',df)]}
        result['classes'][name]=cl;save()
        print('OPTIMA',name,cl['references'],flush=True)
        if args.phase=='optima':continue
        high=star.copy()+np.linspace(.025,-.02,m.dim)
        if name=='D':high[-1]=star[-1]+.025
        for point,theta in [('star',star),('half',(star+fnstar)/2),('high',high)]:
            d=m.data(theta);rows=[]
            for method in args.methods.split(','):
                try:rows.append(evaluate(m,theta,method,d)[1])
                except FloatingPointError as exc:rows.append(dict(method=method,status='invalid',reason=str(exc)))
            cl['points'][point]=dict(theta=theta,Evar=d['e'],EFN=d['ef'],true_gradient=d['g'],rows=rows)
        # Required known and broken cases at the initial guide.
        exact=estimate(ds,ds['b']/ds['a']);constant=estimate(ds,np.ones(len(ds['a'])))
        sweep=estimate(ds,ratio(m,ds,'sweep_1')[0]);j1=estimate(ds,ratio(m,ds,'J_FN_1')[0])
        result['controls'][name]=dict(exact_max_error=float(np.max(np.abs(exact-ds['g']))),constant_max=float(np.max(np.abs(constant))),
                                      constant_fails_as_true=bool(np.linalg.norm(ds['g'])>1e-4),sweep1_j1_error=float(np.max(np.abs(sweep-j1))),identity_error=ds['identity_error'])
        assert result['controls'][name]['exact_max_error']<1e-8
        assert result['controls'][name]['constant_max']<1e-9
        assert result['controls'][name]['sweep1_j1_error']<1e-9
        assert result['controls'][name]['constant_fails_as_true']
        save()
        if args.phase=='points':continue
        for method in args.methods.split(','):
            previous=cl['descents'].get(method)
            continuing=args.continue_unfinished and previous is not None and previous['status']=='max_steps'
            if args.resume and previous is not None and not continuing:
                print('REUSE',name,method,cl['descents'][method]['status'],flush=True)
                continue
            suffix='_continued' if continuing else ''
            path=args.cache/f'trace_{name}_{method}{suffix}.jsonl'
            with path.open('w') as trace:
                final,history=descent(m,np.array(previous['theta']) if continuing else star,method,args.max_steps,trace,args.flow_tol)
            final['trace']=str(path)
            final['source_sha256']=result['source_sha256']
            if continuing:
                final['continued_from']=previous
                final['max_Evar']=max(final['max_Evar'],previous['max_Evar'])
            if 'EFN' in final:
                final['recovery']=(ds['ef']-final['EFN'])/(ds['ef']-df['ef'])
            cl['descents'][method]=final
            save()
            print('DESCENT',name,method,final['status'],final.get('iterations'),final.get('Evar'),final.get('EFN'),final.get('recovery'),final.get('natural_norm'),flush=True)
        cl['fn_solves']=m.n_fn;cl['max_fn_residual']=m.max_residual;save()
    result['elapsed_seconds']=time.time()-began;save()
    print('DONE',result['elapsed_seconds'],flush=True)


if __name__=='__main__':main()
