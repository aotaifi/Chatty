import numpy as np
rng=np.random.default_rng(5)
n=14; A=rng.normal(size=(n,n)); H=(A+A.T)/2
psi=rng.normal(size=n); a=np.abs(psi); s=np.sign(psi)
def E(th):
    v=psi*np.exp(1j*th); return (v.conj()@H@v).real/(v.conj()@v).real
# numerical Hessian in theta at 0
h=1e-4; Hs=np.zeros((n,n))
for i in range(n):
    for j in range(n):
        ei=np.zeros(n); ej=np.zeros(n); ei[i]=h; ej[j]=h
        Hs[i,j]=(E(ei+ej)-E(ei-ej)-E(-ei+ej)+E(-ei-ej))/(4*h*h)
Ht=s[:,None]*H*s[None,:]                    # sign-free gauge
e=(Ht@a)/a                                   # local energy
pred=-2*(np.diag(a)@(Ht-np.diag(e))@np.diag(a))/(a@a)
print("max |Hessian - prediction|:", f"{np.abs(Hs-pred).max():.1e}", "| scale", f"{np.abs(Hs).max():.2f}")
off=Ht-np.diag(np.diag(Ht)); K=np.where(off<0,-off,0)@a/a; V=np.where(off>0,off,0)@a/a
print("single-site curvature = 2 a_x^2 (K_x - V_x)/norm:", f"{np.abs(np.diag(Hs)-2*a*a*(K-V)/(a@a)).max():.1e}", "| sites with V>K:", int((V>K).sum()), "| negative diagonal curvature:", int((np.diag(Hs)<0).sum()))
w=np.linalg.eigvalsh(Hs); print("lowest Hessian eigenvalues:", np.round(w[:3],4), "(one zero mode = global phase)")
