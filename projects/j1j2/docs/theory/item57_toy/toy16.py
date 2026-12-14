# Item 61 identity check: floor of E_FN over amplitudes at fixed signs = sign-constrained variational optimum E*(s).
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, scipy.optimize as so, time
src=open('toy15.py').read().split("rng=np.random.default_rng(2)")[0]; exec(src)
w0,v0=sla.eigsh(H,k=1,which='SA',tol=1e-12); psi0=v0[:,0]
Ho,dg=ham(0.40); psi=sla.eigsh(Ho+sp.diags(dg),k=1,which='SA',tol=1e-12)[1][:,0]
rng=np.random.default_rng(2); psi=psi+1e-7*np.sqrt(1/M)*rng.choice([-1,1],M); psi/=np.linalg.norm(psi)
if psi@psi0<0: psi0=-psi0
s=np.sign(psi); Wm=(s!=np.sign(psi0)); eps=(psi0[Wm]**2).sum()
pw=np.where(Wm,psi0,0.0); hW=pw@(H@pw)/eps
tr=np.where(Wm,0.0,psi0); Etr=tr@(H@tr)/(tr@tr)
print(f"E0 {E0:.8f}  Evar-E0 {psi@(H@psi)-E0:.4e}  eps {eps:.4e}  hW-E0 {hW-E0:.3f}  bound {eps*(hW-E0)/(1-eps):.4e}  trial {Etr-E0:.4e}")
# (b) constrained minimisation of b^T Ms b / b^T b, b>=0
Ms=sp.diags(s)@H@sp.diags(s)
def f(b):
    n=b@b; Mb=Ms@b; e=(b@Mb)/n; return e,2*(Mb-e*b)/n
for start,name in ((np.abs(psi),'|psi|'),(np.abs(psi0),'|psi0|'),(np.ones(M)/np.sqrt(M),'flat')):
    r=so.minimize(f,start,jac=True,method='L-BFGS-B',bounds=[(0,None)]*M,options=dict(maxiter=20000,ftol=1e-15,gtol=1e-10))
    print(f" constrained min from {name:6s}: E*-E0 {r.fun-E0:.6e}  zeros {(r.x<1e-10).sum()}  nit {r.nit}")
# (a) self-healing iteration
p=psi.copy(); prev=None
for k in range(40):
    e,phi,_=fn(p); ev=phi@(H@phi)
    if k<4 or k%10==0: print(f" it {k:3d} E_FN-E0 {e-E0:.6e}  Evar[phi]-E0 {ev-E0:.6e}  monotone {'' if prev is None else ev<=e+1e-12}")
    if prev is not None and abs(prev-e)<1e-11: break
    prev=e; a=np.maximum(np.abs(phi),1e-14); p=s*a/np.linalg.norm(a)
Eit=e; print(f" iteration floor E_FN-E0 {Eit-E0:.6e} after {k} its; zeros (b<1e-8) {(np.abs(phi)<1e-8).sum()} of {M}; of which in W {((np.abs(phi)<1e-8)&Wm).sum()} / |W| {Wm.sum()}")
print(f"time {time.time()-t0:.1f}s")
