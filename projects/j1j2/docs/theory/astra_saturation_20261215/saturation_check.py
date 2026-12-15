#!/usr/bin/env python3
"""CPU exact-sum saturation review. All large arrays and traces go to --scratch.

Reuses the independently checked sibling Hamiltonian builder. New calculations
are needed for certifiable overlap fits and nonlinear identity-preserving growth.
Run with --phase prepare, loops, growth, factor, verify, or all.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path
import numpy as np
import scipy
from scipy import linalg, sparse, optimize
from scipy.sparse.linalg import eigsh

HERE = Path(__file__).resolve().parent
SIBLING = HERE.parent/'astra_loop_principle_20261214'
sys.path.insert(0, str(SIBLING))
from exact_check import build_lattice

DEFAULT_SCRATCH = Path('/scratch/a/A.Otaifi/astra/2026-12-15_j1j2_saturation')


def serial(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    raise TypeError(type(x))


def dump(path, x):
    path.write_text(json.dumps(x, default=serial, indent=2)+'\n')


def orth(a, tol=1e-10):
    if a.ndim == 1: a=a[:, None]
    u, s, _ = linalg.svd(a, full_matrices=False)
    return u[:, s > tol*max(1., s[0])] if len(s) else u


def normalize(x, j=None):
    n=linalg.norm(x)
    y=x/n
    if j is None: return y
    return y, (j-y[:,None]*(y@j)[None,:])/n


def symmetry(states):
    """Full square space group and spin inversion, trivial representation."""
    rep=states.copy()
    for swap, sx, sy, dx, dy in itertools.product((0,1),(-1,1),(-1,1),range(4),range(4)):
        z=np.zeros_like(states)
        for y in range(4):
            for x in range(4):
                xx, yy=(y,x) if swap else (x,y)
                dest=(sx*xx+dx)%4+4*((sy*yy+dy)%4)
                z |= ((states>>(x+4*y))&1)<<dest
        rep=np.minimum(rep,z)
        rep=np.minimum(rep,z^65535)
    _, orb=np.unique(rep, return_inverse=True)
    sizes=np.bincount(orb)
    U=sparse.csr_matrix((1/np.sqrt(sizes[orb]),(np.arange(len(states)),orb)),shape=(len(states),len(sizes)))
    return orb,sizes,U


class System:
    def __init__(self, scratch, prepare=False):
        self.scratch=scratch
        if prepare:
            self.Hfull,self.Bfull,self.Qfull,self.diagfull,feats=build_lattice(scratch)
            self.states=np.load(scratch/'lattice.npz')['states']
            self.orb,self.sizes,self.U=symmetry(self.states)
            self.spin=2*((self.states[:,None]>>np.arange(16))&1)-1
            self.H=(self.U.T@self.Hfull@self.U).toarray()
            self.B=(self.U.T@self.Bfull@self.U).toarray()
            self.Q=(self.U.T@self.Qfull@self.U).toarray()
            self.diag=np.bincount(self.orb,weights=self.diagfull)/self.sizes
            self.nnfeat=np.bincount(self.orb,weights=feats[:,0])/self.sizes/32
            self.e0,self.gs=linalg.eigh(self.H,subset_by_index=[0,0])
            self.e0=float(self.e0[0]);self.gs=self.gs[:,0]
            self.up=np.array([np.flatnonzero(s>0) for s in self.spin])
            self.down=np.array([np.flatnonzero(s<0) for s in self.spin])
            suba=np.array([(i%4+i//4)%2==0 for i in range(16)])
            self.parity=(-1.)**(self.up.sum(axis=1)+((self.spin[:,suba]+1)//2).sum(axis=1))
            # Physical pairing determinant ordering parity, then Marshall gauge.
            self.dist=np.zeros((16,16),int)
            for i,j in itertools.product(range(16),repeat=2):
                dx=min(abs(i%4-j%4),4-abs(i%4-j%4))
                dy=min(abs(i//4-j//4),4-abs(i//4-j//4))
                self.dist[i,j]=dx*dx+dy*dy
            rng=np.random.default_rng(20261215)
            noise=rng.normal(size=(16,16));noise=(noise+noise.T)/2
            # Fixed, predeclared dense singlet pairing seeds; no exact-state data.
            self.f0=(self.dist==1).astype(float)+.22*(self.dist==2)-.13*(self.dist==4)+.07*(self.dist==5)+.03*noise
            self.f1=np.zeros((16,16));self.f1[0,1]=self.f1[1,0]=1.
            self.f2=(self.dist==1).astype(float)-.35*(self.dist==2)+.18*(self.dist==4)-.11*(self.dist==5)+.06*noise
            p0=self.pair(self.f0)
            p1=self.pair(self.f0+self.f1)-p0
            self.ppscale=linalg.norm(p0)
            self.p0=p0/self.ppscale;self.p1=p1/self.ppscale
            p2=self.pair(self.f2);p3=self.pair(self.f2+self.f1)-p2
            scale=linalg.norm(p2);self.p2=p2/scale;self.p3=p3/scale
            self.ppbasis=orth(np.column_stack([self.p0,self.p1]))
            a=normalize(self.project(np.exp(-.09*feats[:,0])))
            self.cbasis=orth(np.column_stack([a,a*self.nnfeat]))
            long=sum(self.spin[:,i]*self.spin[:,j] for i in range(16) for j in range(i+1,16) if self.dist[i,j]==4)/16
            plaq=sum(self.spin[:,x+4*y]*self.spin[:,(x+1)%4+4*y]*self.spin[:,x+4*((y+1)%4)]*self.spin[:,(x+1)%4+4*((y+1)%4)] for x in range(4) for y in range(4))/16
            self.long=np.bincount(self.orb,weights=long)/self.sizes
            self.plaq=np.bincount(self.orb,weights=plaq)/self.sizes
            np.savez_compressed(scratch/'system.npz',**{k:v for k,v in vars(self).items() if isinstance(v,np.ndarray)},e0=self.e0)
        else:
            data=np.load(scratch/'system.npz')
            for k in data.files:setattr(self,k,data[k])
            self.e0=float(self.e0)
            self.U=sparse.csr_matrix((1/np.sqrt(self.sizes[self.orb]),(np.arange(len(self.states)),self.orb)),shape=(len(self.states),len(self.sizes)))
            self.ppscale=linalg.norm(self.pair(self.f0))
        self.ef_calls=0

    def project(self, v):
        if v.ndim==1:return np.bincount(self.orb,weights=v,minlength=len(self.sizes))/np.sqrt(self.sizes)
        return np.column_stack([self.project(x) for x in v.T])

    def pair(self,f,derivs=None):
        sub=f[self.up[:,:,None],self.down[:,None,:]] if f.ndim==2 else f[np.arange(len(self.states))[:,None,None],self.up[:,:,None],self.down[:,None,:]]
        det=np.linalg.det(sub)
        p=self.project(self.parity*det)
        if derivs is None:return p
        # Cofactors give a polynomial derivative even when a subdeterminant is zero.
        cof=np.empty_like(sub)
        for i,j in itertools.product(range(8),repeat=2):
            ii=[k for k in range(8) if k!=i];jj=[k for k in range(8) if k!=j]
            cof[:,i,j]=(-1.)**(i+j)*np.linalg.det(sub[:,ii][:,:,jj])
        out=[]
        for d in derivs:
            ds=d[self.up[:,:,None],self.down[:,None,:]] if d.ndim==2 else d[np.arange(len(self.states))[:,None,None],self.up[:,:,None],self.down[:,None,:]]
            out.append(self.project(self.parity*np.einsum('nij,nij->n',cof,ds)))
        return p,np.column_stack(out)

    def fn(self,y,gradient=True):
        if np.min(np.abs(y))<1e-13:raise FloatingPointError('Guide approaches a node')
        same=y[:,None]*y[None,:]>0
        C=np.where(same,self.Q,-self.B)
        V=(C@y)/y
        M=self.H-C+np.diag(V)
        # Shift-invert keeps the low spectrum accurate even near guide nodes,
        # where a positive diagonal entry can be many orders larger than |E0|.
        shift=self.e0-1.
        cf=linalg.cho_factor(M-shift*np.eye(len(y)),lower=True,check_finite=False)
        inv=linalg.cho_solve(cf,np.eye(len(y)),check_finite=False)
        ev,vec=linalg.eigh(inv,subset_by_index=[len(y)-2,len(y)-1],driver='evr')
        phi=vec[:,-1]
        for _ in range(2):phi=normalize(linalg.cho_solve(cf,phi,check_finite=False))
        lam=float(phi@(M@phi));self.ef_calls+=1
        residual=float(linalg.norm(M@phi-lam*phi))
        gamma=y*(C@(phi*phi/y))-phi*phi*V
        return dict(ef=lam,phi=phi,gamma=gamma,g=gamma/y,C=C,V=V,M=M,
                    gap=float(1/ev[0]-1/ev[1]),residual=residual,identity=float(linalg.norm(M@y-self.H@y)))

    def energy(self,y):return float(y@(self.H@y))


def ritz(H,Q):
    vals,vecs=linalg.eigh(Q.T@H@Q)
    return normalize(Q@vecs[:,0]),float(vals[0])


def target(S,y,c=0.):
    e=S.energy(y);r=S.H@y-e*y
    if c:
        d=S.fn(y);K=-((S.H-np.diag(S.diag)-d['C'])@y)/y
        den=S.diag+d['V']-d['ef']
        if min(np.min(K),np.min(den))<=0:raise FloatingPointError('Jacobi denominator not positive')
        f=(K/den)**c
    else:f=np.ones(len(y))
    U=np.column_stack([f*y,-f*r]);G=U.T@U;A=U.T@S.H@U
    es,vs=linalg.eigh(A,G)
    choices=[(float(A[0,0]/G[0,0]),0.),(float(A[1,1]/G[1,1]),np.inf)]
    for v in vs.T:
        if abs(v[0])>1e-14 and v[1]/v[0]>=0:choices.append((float(v@A@v/(v@G@v)),float(v[1]/v[0])))
    et,tau=min(choices)
    t=normalize(U[:,1] if np.isinf(tau) else U[:,0]+tau*U[:,1])
    if y@t<0:t=-t
    return t,tau,et


def fit_projection(Q,t):return normalize(Q@(Q.T@t))


def geodesic_fit(y,z,eta):
    if y@z<0:z=-z
    cosine=np.clip(y@z,-1,1);a=np.arccos(cosine)
    if a<1e-12:return z
    return normalize(np.cos(eta*a)*y+np.sin(eta*a)*(z-cosine*y)/np.sin(a))


def phase_prepare(S):
    checks={}
    for name,Q in [('correlator',S.cbasis),('pair_product',S.ppbasis)]:
        y,e=ritz(S.H,Q);d=S.fn(y)
        checks[name]=dict(evar=e,efn=d['ef'],coeff=Q.T@y,min_abs=float(np.min(abs(y))),negative=int(np.sum(S.sizes[y<0])),fn_residual=d['residual'])
    p=S.pair(S.f0+.371*S.f1)/S.ppscale
    err=float(linalg.norm(p-S.p0-.371*S.p1))
    ev,v=eigsh(S.Hfull,k=1,which='SA',v0=np.random.default_rng(1).normal(size=len(S.states)),tol=1e-12)
    result=dict(N=16,dimension=len(S.states),symmetric_dimension=len(S.sizes),E0=S.e0,full_E0=float(ev[0]),
                full_residual=float(linalg.norm(S.Hfull@v[:,0]-ev[0]*v[:,0])),pair_affine_error=err,models=checks,
                numpy=np.__version__,scipy=scipy.__version__)
    dump(HERE/'prepare.json',result)
    print(json.dumps(result,default=serial),flush=True)


def phase_loops(S):
    rows=[];endpoints={};local=[]
    for name,Q in [('correlator',S.cbasis),('pair_product',S.ppbasis)]:
        star,e=ritz(S.H,Q)
        # Same nonstationary initial direction for both fit efforts, away from Ritz ground.
        start=normalize(Q@np.array([.8,.6]))
        if start@star<0:start=-start
        for eta,label in [(1.,'exact'),(.2,'truncated')]:
            y=start.copy()
            for k in range(2000):
                eold=S.energy(y);r=S.H@y-eold*y
                t,tau,et=target(S,y)
                z=fit_projection(Q,t)
                z=geodesic_fit(y,z,eta)
                D=max(0.,1-(y@t)**2);I=max(0.,1-(z@t)**2)
                variance=float(r@r);f=float(linalg.norm(Q.T@r)**2/variance)
                share=(eold-S.energy(z))/(eold-et) if eold-et>1e-13 else None
                v=z/(y@z)-y
                linear=float(2*r@v/(1+v@v));curvature=float(v@(S.H-eold*np.eye(len(y)))@v/(1+v@v))
                flips=int(np.sum(S.sizes[y*z<0]))
                rows.append(dict(model=name,fit=label,round=k,D=D,I=I,I_over_D=I/D if D>1e-18 else None,
                                 tangent_fraction=f,share=share,evar_before=eold,evar_after=S.energy(z),target_e=et,
                                 tau=tau,linear=linear,curvature=curvature,sign_flips=flips,
                                 best_fit_infidelity=float(1-np.linalg.norm(Q.T@t)**2),
                                 step=float(linalg.norm(z-y))))
                y=z
                if linalg.norm(Q.T@(S.H@y-S.energy(y)*y))<2e-10:break
            endpoints[name+'_'+label]=dict(rounds=k+1,evar=S.energy(y),efn=S.fn(y)['ef'],ritz_error=S.energy(y)-e,
                                           projected_residual=float(linalg.norm(Q.T@(S.H@y-S.energy(y)*y))),
                                           sign_flips=sum(v['sign_flips'] for v in rows if v['model']==name and v['fit']==label))
        for tau in [1e-2,1e-3,1e-4]:
            y=start;r=S.H@y-S.energy(y)*y;t=normalize(y-tau*r)
            f=float(linalg.norm(Q.T@r)**2/(r@r))
            for eta in [1.,.2]:
                z=geodesic_fit(y,fit_projection(Q,t),eta)
                D=1-(y@t)**2;I=1-(z@t)**2
                local.append(dict(model=name,tau=tau,eta=eta,f=f,share=(S.energy(y)-S.energy(z))/(S.energy(y)-S.energy(t)),
                                  predicted_share=eta*f,one_minus_I_D=1-I/D,predicted_one_minus_I_D=eta*(2-eta)*f))
    dump(HERE/'loops.json',dict(endpoints=endpoints,local=local,rows=rows))
    print(json.dumps(endpoints),flush=True)


class Candidate:
    """Finite growth families with every active parameter reoptimized.

    Common base psi(q)=p0+q*p1. RBM has four unrestricted weights on a 2x2
    plaquette, the rest zero, then full symmetry projection: one hidden unit
    before projection. Backflow has one site-dependent coefficient at site 0.
    Determinants with this single backflow row/column are quadratic in beta;
    coefficients are tabulated exactly, not re-evaluated in an optimizer.
    """
    def __init__(self,S,name,qstar):
        self.S,self.name,self.qstar=S,name,qstar
        self.x0=np.array([qstar,0.])
        self.bounds=[(-50,50),(-8,8)]
        if name=='rbm':
            self.sites=[0,1,4,5]
            self.x0=np.array([qstar,0.,0.,0.,0.]);self.bounds=[(-50,50)]+[(-4,4)]*4
            self.basefull=np.column_stack([S.U@S.p0,S.U@S.p1])
            self.sp=S.spin[:,self.sites]
        elif name=='second_pp':
            self.x0=np.array([qstar,0.,0.]);self.bounds=[(-50,50)]*3
        elif name=='backflow':
            self.bounds=[(-50,50),(-np.pi/2,np.pi/2)]
            # A=I+beta*T_sigma, only row zero has occupied-neighbor dressing.
            T=np.zeros((len(S.states),16,16))
            for j in np.flatnonzero(S.dist[0]==1):T[:,0,j]=S.spin[:,0]*S.spin[:,j]/4
            self.poly=[]
            for f in [S.f0,S.f0+S.f1]:
                raw=[]
                for b in [0.,1.,-1.]:
                    A=np.eye(16)[None,:,:]+b*T
                    fb=A@f@np.swapaxes(A,1,2)
                    raw.append(S.pair(fb)/S.ppscale)
                self.poly.append(np.column_stack([raw[0],(raw[1]-raw[2])/2,(raw[1]+raw[2])/2-raw[0]]))
            self.poly[1]-=self.poly[0]
            # f0+q*f1 remains affine because the effective perturbation has rank 2;
            # two occupied A rows could spoil it, so verify off-grid explicitly.
            b=.173;q=.291;A=np.eye(16)[None,:,:]+b*T
            direct=S.pair(A@(S.f0+q*S.f1)@np.swapaxes(A,1,2))/S.ppscale
            poly=(self.poly[0]+q*self.poly[1])@np.array([1,b,b*b])
            self.poly_error=float(linalg.norm(direct-poly))
            if self.poly_error>1e-9:raise AssertionError(('Backflow interpolation',self.poly_error))
            self.quadratic_size=float(max(linalg.norm(a[:,2]) for a in self.poly))
            if self.quadratic_size>1e-9:raise AssertionError('Expected single-row backflow affine in beta')
        elif name=='lanczos':
            self.bounds=[(-50,50),(-np.pi/2,np.pi/2)]
        elif name not in ['jastrow','plaquette','lanczos']:raise ValueError(name)

    def raw(self,x):
        S=self.S;q=x[0];b=S.p0+q*S.p1
        if self.name in ['jastrow','plaquette']:
            feat=S.long if self.name=='jastrow' else S.plaq
            f=np.exp(x[1]*feat);raw=b*f;j=np.column_stack([S.p1*f,raw*feat])
        elif self.name=='lanczos':
            c,s=np.cos(x[1]),np.sin(x[1])
            raw=c*b+s*(S.H@b);j=np.column_stack([c*S.p1+s*(S.H@S.p1),-s*b+c*(S.H@b)])
        elif self.name=='second_pp':
            raw=b+x[1]*S.p2+x[2]*S.p3;j=np.column_stack([S.p1,S.p2,S.p3])
        elif self.name=='rbm':
            a=self.sp@x[1:];f=np.cosh(a);base=self.basefull[:,0]+q*self.basefull[:,1]
            raw=S.project(base*f)
            j=np.column_stack([S.project(self.basefull[:,1]*f),S.project((base*np.sinh(a))[:,None]*self.sp)])
        else:
            beta=x[1];powers=np.array([np.cos(beta),np.sin(beta),0.]);p=self.poly[0]+q*self.poly[1]
            raw=p@powers;j=np.column_stack([self.poly[1]@powers,p@np.array([-np.sin(beta),np.cos(beta),0.])])
        return raw,j

    def state(self,x):
        return normalize(*self.raw(x))

    def objective(self,x,kind):
        y,j=self.state(x)
        if kind=='var':
            e=self.S.energy(y);return e,2*j.T@(self.S.H@y-e*y)
        d=self.S.fn(y);return d['ef'],j.T@d['g']


def scores(S,y,J,Z):
    old=orth(np.column_stack([y,J]));W=orth(Z-old@(old.T@Z))
    r=S.H@y-S.energy(y)*y;g=S.fn(y)['g']
    return dict(rank=W.shape[1],var_score=float(linalg.norm(W.T@(2*r))**2),fn_score=float(linalg.norm(W.T@g)**2))


def best_optimization(C,kind,extra=()):
    rng=np.random.default_rng(1823)
    starts=[C.x0.copy()]+[np.asarray(x).copy() for x in extra]
    scales=[.15,.7,1.5] if C.name!='rbm' else [.15,.7,1.5,2.5]
    for a in scales:
        x=C.x0+rng.normal(size=len(C.x0))*a
        x[0]=C.qstar+rng.normal()*.2
        starts.append(x)
    outcomes=[]
    base=C.objective(C.x0,kind)
    best=(base[0],C.x0.copy(),base[1],True,'incumbent')
    for start in starts:
        try:
            sv,sg=C.objective(start,kind)
            if sv<best[0]:best=(sv,start.copy(),sg,True,'retained start')
            res=optimize.minimize(lambda x:C.objective(x,kind),start,method='L-BFGS-B',jac=True,bounds=C.bounds,
                                  options=dict(maxiter=1200,ftol=2e-14,gtol=2e-9,maxls=40))
            grad=C.objective(res.x,kind)[1]
            outcomes.append(dict(fun=float(res.fun),x=res.x,gradient=grad,success=bool(res.success),message=str(res.message),nit=res.nit))
            if res.fun<best[0]:best=(res.fun,res.x,grad,bool(res.success),str(res.message))
        except (FloatingPointError,linalg.LinAlgError) as exc:
            outcomes.append(dict(failed=str(exc)))
    # Finish an interior well-conditioned minimum without bound-gradient ambiguity.
    if np.max(abs(best[2]))>1e-8 and all(lo+1e-5<xx<hi-1e-5 for xx,(lo,hi) in zip(best[1],C.bounds)):
        try:
            rt=optimize.root(lambda x:C.objective(x,kind)[1],best[1],tol=1e-10)
            if rt.success and linalg.norm(rt.x-best[1])<.02 and np.max(abs(C.objective(rt.x,kind)[1]))<np.max(abs(best[2])) and C.objective(rt.x,kind)[0]<=best[0]+1e-11:
                best=(C.objective(rt.x,kind)[0],rt.x,C.objective(rt.x,kind)[1],bool(rt.success),'gradient root polish')
        except (FloatingPointError,linalg.LinAlgError):pass
    y,_=C.state(best[1]);d=C.S.fn(y)
    return dict(objective=kind,x=best[1],evar=C.S.energy(y),efn=d['ef'],gradient_inf=float(np.max(abs(best[2]))),
                success=best[3],message=best[4],starts=outcomes,fn_residual=d['residual'],min_abs=float(min(abs(y))),
                at_bound=bool(any(abs(xx-lo)<1e-5 or abs(xx-hi)<1e-5 for xx,(lo,hi) in zip(best[1],C.bounds))))


def profile_var(C,incumbent):
    """Eliminate the original PP parameter by exact two-vector Rayleigh-Ritz."""
    def profile(z,full=False):
        x=np.r_[0.,z];a,j=C.raw(x);Q=orth(np.column_stack([a,j[:,0]]))
        y,e=ritz(C.S.H,Q)
        coeff=linalg.lstsq(np.column_stack([a,j[:,0]]),y)[0]
        q=coeff[1]/coeff[0]
        xx=np.r_[q,z]
        val,g=C.objective(xx,'var')
        return (val,xx,g) if full else (val,g[1:])
    points=[np.asarray(incumbent['x'])[1:]]
    record={}
    if len(C.x0)==2:
        lo,hi=C.bounds[1];grid=np.linspace(lo,hi,801)
        vals=[profile([z])[0] for z in grid]
        for i in range(1,len(grid)-1):
            if vals[i]<=vals[i-1] and vals[i]<=vals[i+1]:
                opt=optimize.minimize_scalar(lambda z:profile([z])[0],bounds=(grid[i-1],grid[i+1]),method='bounded',options={'xatol':1e-12})
                points.append([opt.x])
        points.extend([[lo],[hi]])
        record=dict(grid_points=len(grid),local_brackets=len(points)-3)
    elif C.name=='rbm':
        rng=np.random.default_rng(59)
        for scale in [.1,.4,1.,2.,3.]:
            opt=optimize.minimize(profile,rng.normal(size=4)*scale,method='L-BFGS-B',jac=True,bounds=C.bounds[1:],options={'gtol':1e-9,'ftol':1e-14,'maxiter':600})
            points.append(opt.x)
        record=dict(profile_starts=5)
    else:return incumbent,{}
    best=min((profile(z,True) for z in points),key=lambda p:p[0]);y,_=C.state(best[1]);d=C.S.fn(y)
    if best[0]<incumbent['evar']+1e-12:
        incumbent.update(x=best[1],evar=C.S.energy(y),efn=d['ef'],gradient_inf=float(np.max(abs(best[2]))),
                         message='Ritz-profile optimization',success=True,fn_residual=d['residual'],min_abs=float(min(abs(y))),
                         at_bound=bool(any(abs(xx-lo)<1e-5 or abs(xx-hi)<1e-5 for xx,(lo,hi) in zip(best[1],C.bounds))))
    record['q_unrestricted']=True
    return incumbent,record


def refine_fn(C,incumbent,starts):
    """Derivative-free polishing handles cusps at guide sign changes."""
    results=[];best=incumbent
    # Explicit incumbent-preserving natural-gradient backtracking avoids
    # declaring a line-search stop to be a stationary point.
    for seed in [incumbent['x']]+starts:
        x=np.array(seed,dtype=float);history=[]
        for it in range(1200):
            y,J=C.state(x);dd=C.S.fn(y);g=J.T@dd['g'];G=J.T@J
            pg=g.copy()
            for j,(lo,hi) in enumerate(C.bounds):
                if (x[j]<=lo+1e-9 and pg[j]>0) or (x[j]>=hi-1e-9 and pg[j]<0):pg[j]=0.
            if max(abs(pg))<1e-8:break
            direction=-linalg.pinvh(G,atol=1e-13,rtol=1e-10)@pg
            norm=np.sqrt(max(0.,direction@G@direction))
            step=min(1.,.04/max(norm,1e-30));ok=False
            for ls in range(45):
                z=np.clip(x+step*direction,*np.asarray(C.bounds).T)
                slope=g@(z-x)
                if slope>=0:
                    direction=-pg;step=min(step,.01);continue
                try:ez=C.objective(z,'fn')[0]
                except (FloatingPointError,linalg.LinAlgError):ez=np.inf
                if ez<=dd['ef']+1e-4*slope:
                    ok=True;break
                step*=.5
            if not ok:break
            x=z
            if it%100==0:history.append(dict(iteration=it,efn=float(ez),gradient=float(max(abs(pg)))))
        y,_=C.state(x);dd=C.S.fn(y)
        results.append(dict(method='natural_gradient',x=x,efn=dd['ef'],iterations=it,trace=history))
        if dd['ef']<best['efn']:
            best={**best,'x':x,'efn':dd['ef'],'evar':C.S.energy(y),'message':'natural-gradient descent','success':max(abs(pg))<1e-8}
    for start in [incumbent['x']]+starts:
        start=np.asarray(start)
        def loss(x):
            try:return C.objective(x,'fn')[0]
            except (FloatingPointError,linalg.LinAlgError):return 1e4
        initial=loss(start)
        if initial<best['efn']:
            y,_=C.state(start);d=C.S.fn(y)
            best={**best,'x':start,'efn':d['ef'],'evar':C.S.energy(y)}
        opt=optimize.minimize(loss,start,method='Powell',bounds=C.bounds,
                              options={'xtol':1e-10,'ftol':1e-12,'maxiter':300,'maxfev':30000})
        results.append(dict(x=opt.x,efn=float(opt.fun),success=bool(opt.success),nfev=opt.nfev))
        if opt.fun<best['efn']:
            y,_=C.state(opt.x);d=C.S.fn(y)
            best={**best,'x':opt.x,'efn':d['ef'],'evar':C.S.energy(y),'message':'Powell refinement', 'success':bool(opt.success)}
    x=np.asarray(best['x']);y,_=C.state(x);d=C.S.fn(y)
    grad=C.objective(x,'fn')[1]
    best.update(gradient_inf=float(max(abs(grad))),min_abs=float(min(abs(y))),fn_residual=d['residual'],
                at_bound=bool(any(abs(xx-lo)<1e-5 or abs(xx-hi)<1e-5 for xx,(lo,hi) in zip(x,C.bounds))),
                refinement=results)
    return best


def base_q(S):
    y,e=ritz(S.H,S.ppbasis)
    coeff=linalg.lstsq(np.column_stack([S.p0,S.p1]),y)[0]
    q=coeff[1]/coeff[0]
    y=normalize(S.p0+q*S.p1)
    return y,float(q)


def phase_growth(S,only=None):
    y,q=base_q(S);d=S.fn(y)
    output=HERE/'growth.json'
    results=json.loads(output.read_text()) if output.exists() else dict(base=dict(q=q,evar=S.energy(y),efn=d['ef']),candidates={})
    for name in ['jastrow','plaquette','rbm','second_pp','backflow','lanczos']:
        if only and name!=only:continue
        C=Candidate(S,name,q);yc,J=C.state(C.x0)
        sc=scores(S,yc,J[:,:1],J[:,1:]);details={}
        if name=='rbm':
            # The raw score is exactly zero. Explore the quadratic tangent cone
            # over fixed deterministic seeds, refining the best direction.
            def conev(v):
                v=normalize(v);base=S.U@yc
                z=S.project(base*(C.sp@v)**2/2)
                return z
            old=orth(np.column_stack([yc,J[:,:1]]))
            gv=2*(S.H@yc-S.energy(yc)*yc);gf=S.fn(yc)['g']
            def cone_score(v,objective):
                z=conev(v);z-=old@(old.T@z)
                g=gv if objective=='var' else gf
                # Quadratic RBM coefficient is nonnegative, so only -g.z>0
                # supplies a feasible downhill direction at identity.
                return max(0.,-float(g@z))**2/float(z@z) if z@z>1e-20 else 0.
            rng=np.random.default_rng(302)
            seeds=np.vstack([np.eye(4),rng.normal(size=(12,4))])
            cone={}
            for kind in ['var','fn']:
                ranked=sorted([(cone_score(v,kind),v) for v in seeds],key=lambda t:-t[0])
                opt=optimize.minimize(lambda v:-cone_score(v,kind),ranked[0][1],method='BFGS',options={'gtol':1e-7,'maxiter':80})
                cone[kind]=dict(score=cone_score(opt.x,kind),direction=normalize(opt.x))
            details['quadratic_cone']=cone
        if name=='backflow':details['polynomial_check']=C.poly_error
        vopt=best_optimization(C,'var')
        vopt,details['var_profile']=profile_var(C,vopt)
        fopt=best_optimization(C,'fn',[vopt['x']])
        fopt=refine_fn(C,fopt,[vopt['x'],C.x0])
        if name=='second_pp':
            Q=orth(np.column_stack([S.p0,S.p1,S.p2,S.p3]));yr,er=ritz(S.H,Q)
            coeff=linalg.lstsq(np.column_stack([S.p0,S.p1,S.p2,S.p3]),yr)[0]
            details['global_ritz']=dict(evar=er,x=coeff[1:]/coeff[0],optimizer_gap=vopt['evar']-er)
        results['candidates'][name]=dict(score=sc,var_opt=vopt,fn_opt=fopt,details=details,
                                        identity_error=float(linalg.norm(yc-y)))
        dump(output,results)
        print(name, 'score',sc,'var',vopt['evar']/16,vopt['efn']/16,'fn',fopt['evar']/16,fopt['efn']/16,'grads',vopt['gradient_inf'],fopt['gradient_inf'],flush=True)


def linear_fn_opt(S,Q,start):
    # One-dimensional projective circle; scan all sign chambers (nodes known
    # exactly) and minimize separately. Bounds at nodes are numerical limits.
    assert Q.shape[1]==2
    nodes=np.mod(np.arctan2(-Q[:,0],Q[:,1]),np.pi)
    nodes=np.unique(np.round(nodes,13));cuts=np.r_[0.,nodes,np.pi]
    cuts=np.unique(cuts)
    def obj(a):
        y=Q@np.array([np.cos(a),np.sin(a)])
        try:return S.fn(y)['ef']
        except (FloatingPointError,linalg.LinAlgError):return np.inf
    vals=[]
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        if hi-lo<1e-9:continue
        grid=np.linspace(lo+1e-7*(hi-lo),hi-1e-7*(hi-lo),9)
        es=[obj(a) for a in grid]
        for j in range(1,len(grid)-1):
            if es[j]<=es[j-1] and es[j]<=es[j+1]:
                o=optimize.minimize_scalar(obj,bounds=(grid[j-1],grid[j+1]),method='bounded',options={'xatol':2e-13})
                vals.append((float(o.fun),float(o.x),'interior'))
        vals += [(es[0],float(grid[0]),'node_limit'),(es[-1],float(grid[-1]),'node_limit')]
    val,ang,status=min(vals)
    return dict(efn=val,angle=ang,status=status,chambers=len(cuts)-1,candidates=vals)


def fn_flow(S,Q,start,mode):
    y=start.copy();trace=[]
    for k in range(2000):
        d=S.fn(y);g=Q@(Q.T@d['g']);g-=y*(y@g)
        gn=linalg.norm(g)
        if gn<2e-9:break
        step=min(.5,.12/max(gn,1e-30));accepted=False
        for _ in range(50):
            # Exact-copy version is projection of the physical HF target.
            z=normalize(y-step*g) if mode=='direct' else fit_projection(Q,y-step*d['g'])
            try:dz=S.fn(z)
            except (FloatingPointError,linalg.LinAlgError):step*=.5;continue
            if dz['ef']<=d['ef']-1e-4*step*gn*gn:
                accepted=True;break
            step*=.5
        trace.append(dict(k=k,efn=d['ef'],gn=float(gn),step=step,accepted=accepted))
        if not accepted:break
        y=z
    # Solve the scalar stationarity equation near the final iterate, then
    # independently check curvature and energy before accepting polish.
    a=np.arctan2((Q.T@y)[1],(Q.T@y)[0])
    def f(t):
        z=Q@np.array([np.cos(t[0]),np.sin(t[0])]);j=Q@np.array([-np.sin(t[0]),np.cos(t[0])])
        return np.array([j@S.fn(z)['g']])
    try:
        rt=optimize.root(f,[a],tol=1e-10)
        z=Q@np.array([np.cos(rt.x[0]),np.sin(rt.x[0])])
        if abs(rt.x[0]-a)<1e-3 and S.fn(z)['ef']<=S.fn(y)['ef']+1e-12:y=z
    except (FloatingPointError,linalg.LinAlgError):pass
    d=S.fn(y);g=Q.T@d['g']
    return y,dict(evar=S.energy(y),efn=d['ef'],force=float(linalg.norm(g)),iterations=k,
                  min_abs=float(min(abs(y))),trace=trace)


def select_factor(S,y):
    grid=np.linspace(0,2,201)
    values=[target(S,y,float(c))[2] for c in grid]
    choices=[(values[0],0.),(values[-1],2.)]
    for i in range(1,len(grid)-1):
        if values[i]<=values[i-1] and values[i]<=values[i+1]:
            opt=optimize.minimize_scalar(lambda c:target(S,y,c)[2],bounds=(grid[i-1],grid[i+1]),method='bounded',options={'xatol':1e-10})
            choices.append((float(opt.fun),float(opt.x)))
    return min(choices)[1],dict(grid_points=len(grid),local_candidates=choices)


def phase_factor(S):
    result={}
    for name,Q in [('correlator',S.cbasis),('pair_product',S.ppbasis)]:
        y,e=ritz(S.H,Q);d=S.fn(y)
        rows=[]
        for c in [0.,.05,.2,.5,.8,1.,1.3,2.]:
            t,tau,et=target(S,y,c);z=fit_projection(Q,t)
            displacement=t/(y@t)-y;v=Q@(Q.T@displacement)
            v-=y*(y@v)
            rows.append(dict(c=c,tau=tau,target_e=et,evar=S.energy(z),efn=S.fn(z)['ef'],
                             fn_slope=float(d['g']@v),full_fn_slope=float(d['g']@displacement),
                             step=float(linalg.norm(z-y)),sign_flips=int(np.sum(S.sizes[y*z<0]))))
        # Optimize c itself on a stated compact domain, with c=0 incumbent.
        cbest,search=select_factor(S,y)
        t,tau,et=target(S,y,cbest);z=fit_projection(Q,t)
        a,di=fn_flow(S,Q,y,'direct');b,cp=fn_flow(S,Q,y,'copy')
        glob=linear_fn_opt(S,Q,y)
        result[name]=dict(base=dict(evar=e,efn=d['ef']),rounds=rows,
                          optimized_c=dict(c=cbest,target_e=et,evar=S.energy(z),efn=S.fn(z)['ef'],search=search),
                          direct=di,copy=cp,endpoint_distance=float(min(linalg.norm(a-b),linalg.norm(a+b))),
                          chamber_scan=glob)
        dump(HERE/'factor.json',result)
        print(name,'copt',cbest,'base',d['ef']/16,'direct',di['efn']/16,'copy',cp['efn']/16,'force',di['force'],'scan',glob['efn']/16,glob['status'],flush=True)


def phase_verify(S):
    checks={};worst_grad=0.;worst_identity=0.;worst_res=0.
    y,q=base_q(S)
    for name in ['jastrow','plaquette','rbm','second_pp','backflow','lanczos']:
        C=Candidate(S,name,q);x=C.x0.copy();x[1:]=.037
        v,J=C.state(x);numeric=[]
        h=2e-6
        for j in range(len(x)):
            dx=np.eye(len(x))[j]*h
            numeric.append((C.state(x+dx)[0]-C.state(x-dx)[0])/(2*h))
        jacerr=float(linalg.norm(J-np.column_stack(numeric)))
        fg=[]
        for j in range(len(x)):
            dx=np.eye(len(x))[j]*h
            fg.append((-C.objective(x+2*dx,'fn')[0]+8*C.objective(x+dx,'fn')[0]-8*C.objective(x-dx,'fn')[0]+C.objective(x-2*dx,'fn')[0])/(12*h))
        d=S.fn(v);err=float(np.max(abs(np.array(fg)-J.T@d['g'])))
        worst_grad=max(worst_grad,err);worst_identity=max(worst_identity,d['identity']);worst_res=max(worst_res,d['residual'])
        checks[name]=dict(jacobian_error=jacerr,fn_gradient_error=err,gap=d['gap'],bound=S.e0-1e-10<=d['ef']<=S.energy(v)+1e-10)
    # Independent full-configuration FN reconstruction from the sibling H.
    H,B,Q,diag,F=build_lattice(S.scratch)
    rng=np.random.default_rng(55)
    for label,v in [('pp',y),('flipped',normalize(y+.17*rng.normal(size=len(y))))]:
        full=S.U@v;coo=H.tocoo();off=coo.row!=coo.col
        sf=off & (coo.data*full[coo.row]*full[coo.col]>0)
        C=sparse.csr_matrix((coo.data[sf],(coo.row[sf],coo.col[sf])),shape=H.shape)
        M=H-C+sparse.diags((C@full)/full)
        d=S.fn(v);ph=S.U@d['phi']
        checks[label+'_full']=dict(operator_error=float(linalg.norm((S.U.T@M@S.U).toarray()-d['M'])),
                                  residual=float(linalg.norm(M@ph-d['ef']*ph)),identity=float(linalg.norm(M@full-H@full)),
                                  negative_configurations=int(np.sum(S.sizes[v<0])))
    # Deliberately broken: freeze Marshall-only SF graph after sign changes.
    vf=normalize(y+.17*rng.normal(size=len(y)));df=S.fn(vf)
    wrong=S.H-S.Q+np.diag((S.Q@vf)/vf)
    broken=float(linalg.eigvalsh(wrong,subset_by_index=[0,0])[0]-df['ef'])
    checks['broken_frozen_graph_detected']=abs(broken)>1e-4
    checks['broken_frozen_graph_error']=broken
    # Deliberately broken: substitute the guide probability for pure FN phi^2.
    fakegamma=y*(S.fn(y)['C']@(y*y/y))-y*y*(S.fn(y)['C']@y/y)
    checks['broken_guide_density_force']=float(linalg.norm(fakegamma))
    checks['correct_fn_force']=float(linalg.norm(S.ppbasis.T@S.fn(y)['g']))
    checks['broken_density_detected']=checks['correct_fn_force']>1e-5 and linalg.norm(fakegamma)<1e-10
    checks['worst_gradient_error']=worst_grad;checks['worst_identity']=worst_identity;checks['worst_residual']=worst_res
    checks['PASS']=bool(worst_grad<2e-6 and worst_identity<1e-9 and worst_res<1e-8 and checks['broken_frozen_graph_detected'] and checks['broken_density_detected'] and all(checks[n]['jacobian_error']<2e-6 and checks[n]['bound'] for n in ['jastrow','plaquette','rbm','second_pp','backflow','lanczos']))
    dump(HERE/'verification.json',checks);print(json.dumps(checks),flush=True)
    assert checks['PASS']


def phase_diagnostics(S):
    growth=json.loads((HERE/'growth.json').read_text());loops=json.loads((HERE/'loops.json').read_text())
    y,q=base_q(S);rows=[];endpoint=[]
    for name in growth['candidates']:
        C=Candidate(S,name,q);yc,J=C.state(C.x0);old=orth(np.column_stack([yc,J[:,:1]]))
        Z=J[:,1:];W=Z-old@(old.T@Z)
        for kind in ['var','fn']:
            g=2*(S.H@yc-S.energy(yc)*yc) if kind=='var' else S.fn(yc)['g']
            if name=='rbm':
                v=np.asarray(growth['candidates'][name]['details']['quadratic_cone'][kind]['direction'])
                z=S.project((S.U@yc)*(C.sp@v)**2/2);dz=z-old@(old.T@z)
                predicted=float(g@dz/linalg.norm(dz))
                for eps in [1e-5,1e-6]:
                    t=eps/linalg.norm(dz);x=C.x0.copy();x[1:]=np.sqrt(t)*v
                    x[0]-=t*float(J[:,0]@z/(J[:,0]@J[:,0]))
                    actual=(C.objective(x,kind)[0]-C.objective(C.x0,kind)[0])/eps
                    rows.append(dict(candidate=name,objective=kind,eps=eps,predicted=predicted,actual=actual,score=-predicted))
            else:
                coef=-linalg.pinvh(W.T@W,atol=1e-14,rtol=1e-10)@(W.T@g)
                norm=linalg.norm(W@coef)
                if norm<1e-12:continue
                dq=-float(J[:,0]@(Z@coef)/(J[:,0]@J[:,0]))
                direction=np.r_[dq,coef]/norm
                predicted=-float(linalg.norm(orth(W).T@g))
                for eps in [1e-5,1e-6]:
                    actual=(C.objective(C.x0+eps*direction,kind)[0]-C.objective(C.x0,kind)[0])/eps
                    rows.append(dict(candidate=name,objective=kind,eps=eps,predicted=predicted,actual=actual,score=-predicted))
        for kind in ['var','fn']:
            a=growth['candidates'][name][kind+'_opt'];x=np.asarray(a['x']);y,J=C.state(x);d=S.fn(y)
            fun,g=C.objective(x,kind);pg=g.copy()
            for j,(lo,hi) in enumerate(C.bounds):
                if (x[j]<=lo+1e-7 and pg[j]>0) or (x[j]>=hi-1e-7 and pg[j]<0):pg[j]=0.
            endpoint.append(dict(candidate=name,objective=kind,evar=S.energy(y),efn=d['ef'],
                                 projected_gradient=float(max(abs(pg))),min_abs=float(min(abs(y))),fn_residual=d['residual'],
                                 boundary=a['at_bound'],at_guide_node=float(min(abs(y)))<1e-7,
                                 fn_change_from_base=(d['ef']-growth['base']['efn'])/16,
                                 sign_disagreement=int(np.sum(S.sizes[y*base_q(S)[0]<0])),
                                 fn_gap=d['gap'],bound=S.e0<=d['ef']+1e-10 and d['ef']<=S.energy(y)+1e-10))
    emax=max(abs(x['evar_after']-x['evar_before']-x['linear']-x['curvature']) for x in loops['rows'])
    exact=[x for x in loops['rows'] if x['fit']=='exact']
    imax=max(abs(1-x['I_over_D']-x['tangent_fraction']) for x in exact)
    wrong=max(abs(x['share']-(1-x['I_over_D'])) for x in loops['rows'] if x['fit']=='truncated' and x['round']<3)
    # Check factor selection independently without repeating completed flows.
    factor=json.loads((HERE/'factor.json').read_text())
    for name,Q in [('correlator',S.cbasis),('pair_product',S.ppbasis)]:
        y,_=ritz(S.H,Q);c,search=select_factor(S,y);t,tau,et=target(S,y,c);z=fit_projection(Q,t)
        factor[name]['optimized_c']=dict(c=c,target_e=et,evar=S.energy(z),efn=S.fn(z)['ef'],search=search)
    dump(HERE/'factor.json',factor)
    dump(HERE/'diagnostics.json',dict(directions=rows,endpoints=endpoint,finite_energy_identity_error=emax,
                                     exact_I_D_identity_error=imax,broken_retention_identity_error=wrong,
                                     broken_retention_detected=wrong>1e-3))
    print('finite energy error',emax,'exact I/D error',imax,'broken retention error',wrong,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--scratch',type=Path,default=DEFAULT_SCRATCH)
    p.add_argument('--phase',choices=['prepare','loops','growth','factor','verify','diagnostics','all'],default='all')
    p.add_argument('--candidate');args=p.parse_args();args.scratch.mkdir(parents=True,exist_ok=True)
    started=time.time();S=System(args.scratch,prepare=args.phase in ['prepare','all'])
    for phase in ['prepare','loops','growth','factor','verify','diagnostics']:
        if args.phase not in [phase,'all']:continue
        if phase=='growth':phase_growth(S,args.candidate)
        else:globals()['phase_'+phase](S)
    print('elapsed_seconds',time.time()-started,'fn_calls',S.ef_calls,flush=True)


if __name__=='__main__':main()
