import numpy as np
from scipy.optimize import minimize_scalar
rng=np.random.default_rng(3)
def build(n):
    A=rng.normal(size=(n,n)); H=(A+A.T)/2; np.fill_diagonal(H, rng.normal(size=n)+3)
    mask=rng.random((n,n))<0.25; mask=np.triu(mask,1); mask=mask|mask.T
    Hoff=np.where(mask,H,0.0); np.fill_diagonal(Hoff,0.0)
    S=np.where(rng.random(n)<0.5,1.0,-1.0)
    Ht=S[:,None]*Hoff*S[None,:]            # sign-free gauge, off-diagonal
    Kb=np.where(Ht<0,-Ht,0.0)              # kept bonds |H|
    Vb=np.where(Ht>0, Ht,0.0)              # violating bonds |H|
    return np.diag(H).copy(),Kb,Vb,Ht
def parts(a,D,Kb,Vb):
    v=(Vb@a)/a; Ka=(Kb@a)/a
    e=D+v-Ka                               # local energy of the guide
    return v,Ka,e
def FN(a,D,Kb,Vb):
    v=(Vb@a)/a
    Hf=np.diag(D+v)-Kb
    w,U=np.linalg.eigh(Hf); phi=np.abs(U[:,0])
    return w[0],phi
def grad(a,D,Kb,Vb):                       # dF/d ln a_x
    F,phi=FN(a,D,Kb,Vb); rho2=(phi/a)**2
    return (Vb*np.outer(a,a)*(rho2[None,:]-rho2[:,None])).sum(1)
def lanc(a,alpha,E,D,Kb,Vb):
    v,Ka,e=parts(a,D,Kb,Vb); u=1+alpha*(e-E)
    return a*np.abs(u),u,e
def best_alpha(a,E,D,Kb,Vb):
    f=lambda al: FN(lanc(a,al,E,D,Kb,Vb)[0],D,Kb,Vb)[0]
    r=minimize_scalar(f,bounds=(-0.6,0.0),method='bounded',options={'xatol':1e-12})
    return r.x,r.fun
print("id_err   = max|e^{f_J} - (1-(e-E')/W)|   (Jacobi factor = Lanczos factor with local step -1/W)")
for trial in range(5):
    n=60; D,Kb,Vb,Ht=build(n)
    # a guide near (not at) the FN fixed point so everything stays positive
    a=np.ones(n)
    for _ in range(2): a=0.5*a/np.linalg.norm(a)+0.5*FN(a,D,Kb,Vb)[1]
    a=a*np.exp(0.05*rng.normal(size=n))
    assert a.min()>1e-3 and ((Kb@a)>0).all()
    v,Ka,e=parts(a,D,Kb,Vb); E=(a*a*e).sum()/(a*a).sum(); Ep=FN(a,D,Kb,Vb)[0]-0.5
    W=D+v-Ep
    fJ=np.log(Ka/W); id_err=np.abs(np.exp(fJ)-(1-(e-Ep)/W)).max()
    dJ=fJ
    al0,F_L0=best_alpha(a,E,D,Kb,Vb)
    aL,u,_=lanc(a,al0,E,D,Kb,Vb)
    gL=grad(aL,D,Kb,Vb); g0=grad(a,D,Kb,Vb)
    M=Ht*(a[None,:]/a[:,None]); Md=M@dJ-M.sum(1)*dJ
    pred_surv=gL@(dJ+al0*Md/u); pred_bare=g0@dJ
    c=1e-4
    num_bare=(FN(a*np.exp(c*dJ),D,Kb,Vb)[0]-FN(a*np.exp(-c*dJ),D,Kb,Vb)[0])/(2*c)
    num_surv=(best_alpha(a*np.exp(c*dJ),E,D,Kb,Vb)[1]-best_alpha(a*np.exp(-c*dJ),E,D,Kb,Vb)[1])/(2*c)
    broken=gL@dJ
    print(f"trial {trial}: id_err {id_err:.1e} | alpha0 {al0:+.4f} | bare slope num {num_bare:+.5e} pred {pred_bare:+.5e} | surviving slope num {num_surv:+.5e} pred {pred_surv:+.5e} broken(no M term) {broken:+.5e} | share num {num_surv/num_bare:+.3f} pred {pred_surv/pred_bare:+.3f} | gL.dL~ {gL@((e-E)/u):+.1e} | min u {u.min():+.2f}")
