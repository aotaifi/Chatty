"""Toy check of the copy-loss law (FN-lead 2026-12-07). 4x4 periodic J1-J2, J2 = 0.5, Sz = 0, exact; numpy/scipy only.
E(g) = energy of psi*exp(g). Second order: E(g) = E0 + 2<g,r> + Q[g], r = E_L - E0, <a,b> = Born-weighted mean.
Step g* = alpha r (alpha minimising the quadratic), gain G = Q[g*]. Copy f = P g* (Born-weighted least squares on a
feature set), e = g* - f.  Law: L = E(f) - E(g*) = 2 eps^2 G - 2 B(f, e) - Q[e],  eps^2 = <e,e>/<g*,g*>.
Adding fit noise n to the copy adds 2<n,r> + 2B(f,n) + Q[n]. Checks: law vs exact L; broken law (drop the cross term)."""
import itertools, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
L=4; N=16; J1,J2=1.0,0.5
def site(x,y): return (x%L)*L+(y%L)
bonds=[]
for x in range(L):
    for y in range(L):
        i=site(x,y); bonds+=[(i,site(x+1,y),J1),(i,site(x,y+1),J1),(i,site(x+1,y+1),J2),(i,site(x+1,y-1),J2)]
states=[sum(1<<i for i in c) for c in itertools.combinations(range(N),N//2)]; index={s:k for k,s in enumerate(states)}; D=len(states)
rows,cols,vals=[],[],[]; diag=np.zeros(D)
for k,s in enumerate(states):
    for i,j,J in bonds:
        if ((s>>i)&1)==((s>>j)&1): diag[k]+=0.25*J
        else:
            diag[k]-=0.25*J; rows.append(k); cols.append(index[s^(1<<i)^(1<<j)]); vals.append(0.5*J)
H=sp.csr_matrix((vals,(rows,cols)),shape=(D,D))+sp.diags(diag)
Es,Vs=eigsh(H,k=8,which='SA'); o=np.argsort(Es); Es,Vs=Es[o],Vs[:,o]
rng=np.random.default_rng(3)
def run(name, psi, feats, noise=0.0):
    psi=psi/np.linalg.norm(psi); w=psi**2
    def E(g):
        v=psi*np.exp(g); return float(v@(H@v)/(v@v))
    ip=lambda a,b: float(np.sum(w*a*b))
    E0=E(0*psi); r=(H@psi)/psi-E0
    s=1e-2
    Q=lambda g: (E(s*g)+E(-s*g)-2*E0)/(2*s*s)          # numerical second-order form
    B=lambda a,b: 0.25*(Q(a+b)-Q(a-b))
    alpha=-ip(r,r)/Q(r); gs=alpha*r; G=Q(gs); print(f"   rms g* {np.sqrt(ip(gs,gs)):.3f} max|g*| {np.max(np.abs(gs)):.3f}")
    X=np.stack(feats,1); A=X.T@(w[:,None]*X); f=X@np.linalg.solve(A,X.T@(w*gs)); e=gs-f
    eps2=ip(e,e)/ip(gs,gs); eta2=Q(e)/G; beta=B(f,e)/G
    L_exact=E(f)-E(gs); L_law=2*eps2*G-2*B(f,e)-Q(e); L_broken=2*eps2*G-Q(e)
    print(f"{name}: G_exact {E0-E(gs):.3e} G_2nd {G:.3e} | eps2 {eps2:.3f} eta2 {eta2:.3f} beta {beta:+.3f} | L/G exact {L_exact/G:.3f} law {L_law/G:.3f} broken(no cross) {L_broken/G:.3f} generic(eps2) {eps2:.3f}")
    if noise>0:
        n=noise*np.sqrt(ip(gs,gs))*rng.standard_normal(D); n-=np.sum(w*n)
        Ln=E(f+n)-E(f); Ln_law=2*ip(n,r)+2*B(f,n)+Q(n)
        print(f"      noise rms {noise:.2f} of the step: extra loss/G exact {Ln/G:.3f} law {Ln_law/G:.3f}; Q[n]/G {Q(n)/G:.3f} against <n,n>/<g*,g*> {ip(n,n)/ip(gs,gs):.3f}")
phi0=Vs[:,0]
# trial = exact state times a smooth positive factor: no new near-zero amplitudes, so E_L stays bounded
# (the first version mixed in excited states, made near-nodes, and left the second-order regime: G_2nd != G_exact)
for amp in (0.002,0.01,0.03):
    psi=phi0*np.exp(amp*rng.standard_normal(D))
    one=np.ones(D); d=diag-diag.mean(); EL=(H@psi)/psi; r=EL-float(psi@(H@psi)/(psi@psi))
    half=(rng.random(D)<0.5).astype(float); xi=rng.standard_normal(D)*np.std(r)
    run(f"amp {amp}, features 1,d,d^2        ", psi, [one,d,d*d])
    run(f"amp {amp}, + r on half the rows    ", psi, [one,d,d*d,r*half])
    run(f"amp {amp}, + r + 0.3 noise         ", psi, [one,d,d*d,r+0.3*xi])
    run(f"amp {amp}, + r + 0.3 noise, + fit noise", psi, [one,d,d*d,r+0.3*xi], noise=0.1)
