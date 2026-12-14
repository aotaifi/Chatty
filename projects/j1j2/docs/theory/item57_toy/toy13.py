# Item 57 identity check (4x4 J1-J2, J2=0.5, exact): gradient of the lattice fixed-node energy w.r.t. guide amplitudes
#   g(z) = sum_{y in sf(z)} H_zy psi_y (rho_y^2 - rho_z^2),  rho = phi/psi, phi = FN ground state (normalised)
# and its short-projection surrogate D(z) = sum_{y in sf(z)} H_zy psi_y (E_L(z) - E_L(y)).
import numpy as np, itertools, scipy.sparse as sp, scipy.sparse.linalg as sla, time
t0=time.time(); L=4; N=16; J2=0.5
def site(x,y): return (x%L)+L*(y%L)
bonds=[]
for x in range(L):
    for y in range(L):
        i=site(x,y)
        bonds += [(i,site(x+1,y),1.0),(i,site(x,y+1),1.0),(i,site(x+1,y+1),J2),(i,site(x+1,y-1),J2)]
states=[sum(1<<i for i in c) for c in itertools.combinations(range(N),N//2)]
idx={s:k for k,s in enumerate(states)}; M=len(states)
rows=[];cols=[];vals=[];diag=np.zeros(M)
for k,s in enumerate(states):
    for i,j,J in bonds:
        bi=(s>>i)&1; bj=(s>>j)&1
        if bi==bj: diag[k]+=J/4
        else:
            diag[k]-=J/4; rows.append(k); cols.append(idx[s^(1<<i)^(1<<j)]); vals.append(J/2)
Hoff=sp.csr_matrix((vals,(rows,cols)),shape=(M,M)); Hoff.sum_duplicates()
H=Hoff+sp.diags(diag)
E0,v=sla.eigsh(H,k=1,which='SA'); E0=E0[0]; gs=v[:,0]
rng=np.random.default_rng(1)
def fn(psi, v0=None):
    C=Hoff.tocoo(); s=psi[C.row]*C.data*psi[C.col]; sf=s>0
    Vsf=np.bincount(C.row[sf],weights=C.data[sf]*psi[C.col[sf]]/psi[C.row[sf]],minlength=M)
    Hfn=sp.csr_matrix((C.data[~sf],(C.row[~sf],C.col[~sf])),shape=(M,M))+sp.diags(diag+Vsf)
    w,u=sla.eigsh(Hfn,k=1,which='SA',v0=(np.abs(psi) if v0 is None else v0),tol=1e-12,maxiter=20000)
    phi=u[:,0]; phi*=np.sign(phi@np.abs(psi))
    return w[0],phi,(C.row[sf],C.col[sf],C.data[sf])
def elocal(psi): return (H@psi)/psi
for amp in (0.05,0.2):
    psi=gs*np.exp(amp*rng.standard_normal(M))+1e-4*np.abs(gs).mean()*rng.standard_normal(M)
    psi/=np.linalg.norm(psi)
    Efn,phi,(r,c,d)=fn(psi)
    Evar=psi@(H@psi); rho=phi/psi
    g=np.bincount(r,weights=d*psi[c]*(rho[c]**2-rho[r]**2),minlength=M)
    EL=elocal(psi); D=np.bincount(r,weights=d*psi[c]*(EL[r]-EL[c]),minlength=M)
    # finite differences on 3 components with the largest |g|
    zs=np.argsort(-np.abs(g))[[0,5,50]]; fd=[]
    for z in zs:
        e=1e-5*abs(psi[z]); p=psi.copy(); p[z]+=e; m=psi.copy(); m[z]-=e
        fd.append((fn(p,phi)[0]-fn(m,phi)[0])/(2*e))
    print(f"amp {amp}: E0 {E0:.6f} Evar-E0 {Evar-E0:.3e} Efn-E0 {Efn-E0:.3e} | sf bonds/config {len(r)/M:.1f} of {Hoff.nnz/M:.1f}")
    print("  g formula vs finite diff:", [f"{g[z]:.5e}/{f:.5e}" for z,f in zip(zs,fd)], "| g.psi", f"{g@psi:.1e}")
    cos=(g@D)/np.linalg.norm(g)/np.linalg.norm(D); print(f"  cosine(g, D) {cos:.4f}")
    # descent: E_FN along -g, -D (unit norm directions), and for comparison the Lanczos p=1 state
    for name,dvec in (("-g",-g/np.linalg.norm(g)),("-D",-D/np.linalg.norm(D))):
        out=[]
        for eta in (0.01,0.03,0.1):
            p=psi+eta*dvec
            if np.any(np.sign(p)!=np.sign(psi)): out.append("sign-change"); continue
            out.append(f"{fn(p,phi)[0]-Efn:+.3e}")
        print(f"  E_FN change along {name} for eta 0.01,0.03,0.1:", out)
    Hp=H@psi; h2=Hp@Hp; a=np.array([[Evar,h2],[h2,Hp@(H@Hp)]]); b=np.array([[1,Evar],[Evar,h2]])
    import scipy.linalg as la; w,U=la.eigh(a,b); pl=U[0,0]*psi+U[1,0]*Hp; pl/=np.linalg.norm(pl)
    El,phil,(rl,cl,dl)=fn(pl)
    print(f"  Lanczos p=1: Evar-E0 {w[0]-E0:.3e} Efn-E0 {El-E0:.3e}; signs changed weight {np.sum(gs[np.sign(pl)!=np.sign(psi)]**2):.2e}")
    # the same FN-gradient step applied after the Lanczos step
    rhol=phil/pl; gl=np.bincount(rl,weights=dl*pl[cl]*(rhol[cl]**2-rhol[rl]**2),minlength=M)
    ELl=elocal(pl); Dl=np.bincount(rl,weights=dl*pl[cl]*(ELl[rl]-ELl[cl]),minlength=M)
    best=min((fn(pl-eta*Dl/np.linalg.norm(Dl),phil)[0],eta) for eta in (0.003,0.01,0.03,0.1) if not np.any(np.sign(pl-eta*Dl/np.linalg.norm(Dl))!=np.sign(pl)))
    print(f"  after Lanczos p=1, best step along -D: Efn-E0 {best[0]-E0:.3e} at eta {best[1]} ; cosine(g,D) there {(gl@Dl)/np.linalg.norm(gl)/np.linalg.norm(Dl):.4f}")
print("time",round(time.time()-t0,1))
