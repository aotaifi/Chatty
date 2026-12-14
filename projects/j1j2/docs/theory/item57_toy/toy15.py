# Item 57, second toy: physical guides (ground state of a neighbouring J2), sign-preserving (multiplicative) steps.
import numpy as np, itertools, scipy.sparse as sp, scipy.sparse.linalg as sla, scipy.linalg as la, time
t0=time.time(); L=4; N=16
def site(x,y): return (x%L)+L*(y%L)
b1=[];b2=[]
for x in range(L):
    for y in range(L):
        i=site(x,y); b1+=[(i,site(x+1,y)),(i,site(x,y+1))]; b2+=[(i,site(x+1,y+1)),(i,site(x+1,y-1))]
states=[sum(1<<i for i in c) for c in itertools.combinations(range(N),N//2)]
idx={s:k for k,s in enumerate(states)}; M=len(states)
def build(bl):
    rows=[];cols=[];diag=np.zeros(M)
    for k,s in enumerate(states):
        for i,j in bl:
            if ((s>>i)&1)==((s>>j)&1): diag[k]+=0.25
            else: diag[k]-=0.25; rows.append(k); cols.append(idx[s^(1<<i)^(1<<j)])
    A=sp.csr_matrix((0.5*np.ones(len(rows)),(rows,cols)),shape=(M,M)); A.sum_duplicates(); return A,diag
O1,d1=build(b1); O2,d2=build(b2)
def ham(J2): return O1+J2*O2, d1+J2*d2
Hoff,diag=ham(0.5); H=Hoff+sp.diags(diag); C=Hoff.tocoo()
E0=sla.eigsh(H,k=1,which='SA')[0][0]
def fn(psi,v0=None):
    s=psi[C.row]*C.data*psi[C.col]; sf=s>0
    Vsf=np.bincount(C.row[sf],weights=C.data[sf]*psi[C.col[sf]]/psi[C.row[sf]],minlength=M)
    Hfn=sp.csr_matrix((C.data[~sf],(C.row[~sf],C.col[~sf])),shape=(M,M))+sp.diags(diag+Vsf)
    w,u=sla.eigsh(Hfn,k=1,which='SA',v0=(np.abs(psi) if v0 is None else v0),tol=1e-11,maxiter=20000)
    phi=u[:,0]; phi*=np.sign(phi@np.abs(psi)); return w[0],phi,(C.row[sf],C.col[sf],C.data[sf])
def grads(psi):
    Efn,phi,(r,c,d)=fn(psi); rho=phi/psi
    g=np.bincount(r,weights=d*psi[c]*(rho[c]**2-rho[r]**2),minlength=M)
    EL=(H@psi)/psi; D=np.bincount(r,weights=d*psi[c]*(EL[r]-EL[c]),minlength=M)
    return Efn,phi,g,D
def cosw(a,b): return (a@b)/np.sqrt((a@a)*(b@b))
def line(psi,t,phi,Efn):   # psi -> psi*exp(-eta t), t normalised to unit Born rms; returns best gain
    t=np.where(psi**2>1e-9/M,t,0.0); t=t-(psi**2@t); t=t/np.sqrt(psi**2@t**2); t=np.clip(t,-8,8); best=(0.0,0.0)
    for eta in (0.03,0.1,0.3):
        p=psi*np.exp(-eta*t); p/=np.linalg.norm(p); e=fn(p,phi)[0]-Efn
        if e<best[0]: best=(e,eta)
    return best
rng=np.random.default_rng(2)
for Jg in (0.40,):
    Ho,dg=ham(Jg); psi=sla.eigsh(Ho+sp.diags(dg),k=1,which='SA')[1][:,0]
    psi=psi+1e-7*np.sqrt(1/M)*rng.choice([-1,1],M); psi/=np.linalg.norm(psi)
    Evar=psi@(H@psi); Efn,phi,g,D=grads(psi)
    G=g*psi; Dl=D*psi     # gradients in log-amplitude coordinates
    print(f"guide = GS(J2={Jg}): Evar-E0 {Evar-E0:.3e}  Efn-E0 {Efn-E0:.3e}  <phi|H|phi>-E0 {phi@(H@phi)-E0:.3e}")
    print(f"  cosine true gradient vs short-projection surrogate: amplitude coords {cosw(g,D):.3f}, log coords {cosw(G,Dl):.3f}")
    bg=line(psi,g/psi,phi,Efn); bD=line(psi,D/psi,phi,Efn); bGl=(0,0)
    print(f"  best sign-preserving line step: natural-gradient {bg[0]:+.3e} (eta {bg[1]}), surrogate {bD[0]:+.3e} (eta {bD[1]}), log-gradient {bGl[0]:+.3e} (eta {bGl[1]})")
    # replacing psi's amplitudes by the FN state's (same signs)
    p=np.sign(psi)*np.abs(phi)+1e-12; print(f"  guide = FN state itself (same signs): Efn-E0 {fn(p/np.linalg.norm(p),phi)[0]-E0:.3e}")
    # Krylov directions: Lanczos p=1 and p=2 (variational optimum), their FN energies
    K=[psi]; 
    for _ in range(2): K.append(H@K[-1])
    for p_ in (1,2):
        B=np.array(K[:p_+1]); S=B@B.T; A=B@(H@B.T); w,U=la.eigh(A,S); pl=U[:,0]@B; pl/=np.linalg.norm(pl); pl*=np.sign(pl@psi)
        El,phil,gl,Dl2=grads(pl); ch=np.sign(pl)!=np.sign(psi)
        bl=line(pl,gl/pl,phil,El)
        print(f"  Lanczos p={p_}: Evar-E0 {w[0]-E0:.3e} Efn-E0 {El-E0:.3e} | signs changed: {phi[ch]@phi[ch]:.2e} of FN weight | then natural-gradient line step {bl[0]:+.3e}")
print("time",round(time.time()-t0,1))
