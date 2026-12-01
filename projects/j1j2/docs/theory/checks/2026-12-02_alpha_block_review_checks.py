"""Toy for the derivation 'which shift does the signed Lanczos step want under fixed node' (FN-lead 2026-12-02).
4x4 periodic J1-J2 Heisenberg, J2 = 0.5, Sz = 0 sector (12870 states), exact. numpy/scipy only, no project code.

Family of signed steps on a trial psi (energy E = <psi|H|psi>):
  constant shift (Lanczos):  g = (Lambda - H) psi,           Lambda = E + tau,   tau = 1/|alpha|
  row shift (Jacobi / R1):   g_x = psi_x (1 - (E_L(x) - E) / (c (H_xx - E)))     (c = 1 is the neighbour-sum rule R1)
For each: variational energy of g, exact fixed-node energy with guide g, Born weight of rows whose sign differs from
the exact ground state.  Checks of the identities: (i) sign of the c = 1 row-shift step equals sign(K_x - V_x);
(ii) E_FN >= E_0 and E_FN <= E_var for every guide; (iii) broken version: alpha -> 0 must return the trial's own E_FN.
"""
import itertools, sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

L = 4; N = L * L; J1, J2 = 1.0, 0.5
def site(x, y): return (x % L) * L + (y % L)
bonds = []
for x in range(L):
    for y in range(L):
        i = site(x, y)
        bonds += [(i, site(x + 1, y), J1), (i, site(x, y + 1), J1), (i, site(x + 1, y + 1), J2), (i, site(x + 1, y - 1), J2)]

states = [sum(1 << i for i in c) for c in itertools.combinations(range(N), N // 2)]
index = {s: k for k, s in enumerate(states)}
D = len(states)
rows, cols, vals = [], [], []
diag = np.zeros(D)
for k, s in enumerate(states):
    for i, j, J in bonds:
        bi, bj = (s >> i) & 1, (s >> j) & 1
        if bi == bj:
            diag[k] += 0.25 * J
        else:
            diag[k] -= 0.25 * J
            rows.append(k); cols.append(index[s ^ (1 << i) ^ (1 << j)]); vals.append(0.5 * J)
Hoff = sp.csr_matrix((vals, (rows, cols)), shape=(D, D))
H = Hoff + sp.diags(diag)
E0, v0 = eigsh(H, k=1, which='SA'); E0 = E0[0]; phi0 = v0[:, 0]
if phi0[np.argmax(np.abs(phi0))] < 0: phi0 = -phi0
print(f"4x4 J2=0.5: E0 = {E0:.8f} ({E0/N:.8f}/site), D = {D}")

def evar(g): return float(g @ (H @ g) / (g @ g))

def efn(g):
    """exact fixed-node energy with guide g (ten Haaf): kept bonds g_x H_xy g_y < 0, others to the diagonal."""
    C = Hoff.tocoo()
    s = g[C.row] * C.data * g[C.col]
    kept = s < 0
    Hk = sp.csr_matrix((C.data[kept], (C.row[kept], C.col[kept])), shape=(D, D))
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(g[C.row] != 0, g[C.col] / g[C.row], 0.0)
    vsf = np.zeros(D); np.add.at(vsf, C.row[~kept], (C.data * ratio)[~kept])
    Hfn = Hk + sp.diags(diag + vsf)
    mask = np.abs(g) > 0
    Hfn = Hfn[mask][:, mask]
    return float(eigsh(Hfn, k=1, which='SA', tol=1e-10)[0][0])

def wrong_weight(g):
    return float(np.sum(phi0[np.sign(g) != np.sign(phi0)] ** 2))


# Trial A: Marshall sign, exact amplitude (bad sign, good amplitude)
rng = np.random.default_rng(1)
sub = np.array([(i // L + i % L) % 2 for i in range(N)])
marsh = np.array([(-1) ** int(sum(((s >> i) & 1) * sub[i] for i in range(N))) for s in states], dtype=float)
A = marsh * np.abs(phi0)
if A @ phi0 < 0: A = -A

pass #("A: Marshall sign x |phi0|", A)
# Trial B: exact sign and amplitude times smooth multiplicative noise (good sign, noisy amplitude), few flips
B = phi0 * np.exp(0.3 * rng.standard_normal(D))
pass #("B: phi0 x exp(0.3 noise)", B)
# Trial C: phi0 mixed with low excited states (controlled spectrum)
Es, Vs = eigsh(H, k=8, which='SA')
o = np.argsort(Es); Es, Vs = Es[o], Vs[:, o]
Cst = Vs[:, 0] + 0.15 * Vs[:, 1:] @ rng.standard_normal(7)
if Cst @ phi0 < 0: Cst = -Cst
print("\nlow spectrum E_n - E0:", np.round(Es - Es[0], 3))
pass #("C: phi0 + 0.15 x seven lowest excited", Cst)


import time
def efn_broken(g):  # sign-flip potential dropped
    C = Hoff.tocoo(); s = g[C.row]*C.data*g[C.col]; kept = s<0
    Hk = sp.csr_matrix((C.data[kept],(C.row[kept],C.col[kept])),shape=(D,D))
    Hfn = Hk + sp.diags(diag); mask=np.abs(g)>0; Hfn=Hfn[mask][:,mask]
    return float(eigsh(Hfn,k=1,which='SA',tol=1e-10)[0][0])
for name,psi in [("A",A),("B",B),("C",Cst)]:
    psi=psi/np.linalg.norm(psi); E=evar(psi); Hp=H@psi; EL=Hp/psi; r=Hp-E*psi
    m2=float(r@r); m3=float(r@(H@r))-E*m2
    tau_exact=(m3+np.sqrt(m3**2+4*m2**3))/(2*m2)
    # brute-force min of E_var(alpha)
    al=-np.logspace(-4,2,4001); ev=(2*al*m2+al**2*m3)/(1+al**2*m2)
    print(f"{name}: m2={m2:.4g} m3={m3:.4g} m2^3/m3^2={m2**3/m3**2:.3g} tau_exact={tau_exact:.5f} tau_grid={-1/al[np.argmin(ev)]:.5f} m3/m2={m3/m2:.5f} m3/m2+m2^2/m3={m3/m2+m2**2/m3:.5f} sqrt(m2)={np.sqrt(m2):.4f}")
    print(f"   min_x H_xx - E = {diag.min()-E:.3f}")
    t=time.time(); e_ok=efn(psi); e_br=efn_broken(psi)
    print(f"   E_FN correct {(e_ok-E0)/N:.3e}, broken(no V_sf) {(e_br-E0)/N:.3e}, E_var {(E-E0)/N:.3e} per site above E0 ({time.time()-t:.0f}s)")
# discontinuity at u = 0 : trial C, choose row x where bonds mixed / one-sided
psi=Cst/np.linalg.norm(Cst); C=Hoff.tocoo()
s=psi[C.row]*C.data*psi[C.col]
viol=np.zeros(D); nb=np.zeros(D); np.add.at(viol,C.row,(s>0).astype(float)); np.add.at(nb,C.row,1.0)
cands=np.where((viol==0)&(nb>0))[0]
x=cands[np.argmax(psi[cands]**2)]
print(f"row x={x}: neighbours {nb[x]:.0f}, violating {viol[x]:.0f}, psi_x^2={psi[x]**2:.3e}")
for eps in [1e-1,1e-3,1e-6]:
    out=[]
    for sg in [+1,-1]:
        g=psi.copy(); g[x]=sg*np.sign(psi[x])*eps*abs(psi[x]); out.append((efn(g)-E0)/N)
    print(f"   eps={eps:g}: same-sign side E_FN-E0={out[0]:.6e}, flipped side {out[1]:.6e}")
g=psi.copy(); g[x]=0.0; print(f"   g_x=0 exactly (code convention): {(efn(g)-E0)/N:.6e}")
