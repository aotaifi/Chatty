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

def report(name, psi):
    psi = psi / np.linalg.norm(psi)
    E = evar(psi); Hpsi = H @ psi
    EL = Hpsi / psi
    m2 = float(psi @ ((H @ psi - E * psi) * 0 + (Hpsi - E * psi) ** 2 / 1.0)) if False else float(np.sum((Hpsi - E * psi) ** 2))
    r = Hpsi - E * psi; m3 = float(r @ (H @ r) - E * (r @ r))
    # exact optimal alpha of one Lanczos step from the 2x2 problem in span{psi, r}
    a11, a12, a22 = E, m2, float(r @ (H @ r)); n22 = m2
    w, V = np.linalg.eig(np.linalg.solve(np.array([[1, 0], [0, n22]]), np.array([[a11, a12], [a12, a22]])))
    k = np.argmin(w.real); alpha_var = float((V[1, k] / V[0, k]).real)
    print(f"\n== {name}: E_var = {(E-E0)/N:.3e}/site above E0, E_FN = {(efn(psi)-E0)/N:.3e}, wrong-sign weight {wrong_weight(psi):.3e}, "
          f"alpha_var = {alpha_var:.4f} (tau = {1/abs(alpha_var):.3f}; m3/m2 = {m3/m2:.3f}); H_xx - E range {np.min(diag)-E:.2f}..{np.max(diag)-E:.2f}")
    # identity (i)
    C = Hoff.tocoo(); sgn = psi[C.row] * C.data * psi[C.col]
    Kx = np.zeros(D); Vx = np.zeros(D)
    np.add.at(Kx, C.row[sgn < 0], np.abs(C.data * psi[C.col] / psi[C.row])[sgn < 0])
    np.add.at(Vx, C.row[sgn >= 0], np.abs(C.data * psi[C.col] / psi[C.row])[sgn >= 0])
    uJ = 1 - (EL - E) / (diag - E)
    print(f"   identity u_Jacobi = (K-V)/(H_xx-E): max dev {np.max(np.abs(uJ - (Kx - Vx)/(diag - E))):.1e}; "
          f"R1 flips {np.mean(uJ<0):.4f} of rows, Born weight {np.sum(psi[uJ<0]**2):.3e}")
    print("   constant shift:  mult  E_var-E0   E_FN-E0   wrong-w   flipped-rows  flipped-weight(psi^2)   [per site]")
    for mlt in [1e-6, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0]:
        a = alpha_var * mlt; u = 1 + a * (EL - E); g = u * psi
        print(f"                   {mlt:5.2f}  {(evar(g)-E0)/N:.3e}  {(efn(g)-E0)/N:.3e}  {wrong_weight(g):.3e}  {np.mean(u<0):.4f}  {np.sum(psi[u<0]**2):.3e}")
    print("   row shift c:     c     E_var-E0   E_FN-E0   wrong-w   flipped-rows")
    for c in [0.25, 0.5, 1.0, 2.0, 4.0]:
        u = 1 - (EL - E) / (c * (diag - E)); g = u * psi
        print(f"                   {c:5.2f}  {(evar(g)-E0)/N:.3e}  {(efn(g)-E0)/N:.3e}  {wrong_weight(g):.3e}  {np.mean(u<0):.4f}")
    # sign of constant-shift step, amplitude of psi (pure flip, no kink), and psi-sign with |u| (kink)
    u = 1 + alpha_var * (EL - E)
    print(f"   at alpha_var: s_new|psi| E_FN-E0 {(efn(np.sign(u)*psi)-E0)/N:.3e};  s_old|u psi| (kink) {(efn(np.abs(u)*psi)-E0)/N:.3e};  s_new|u psi| {(efn(u*psi)-E0)/N:.3e}")

rng = np.random.default_rng(1)
# Trial A: Marshall sign, exact amplitude (bad sign, good amplitude)
sub = np.array([(i // L + i % L) % 2 for i in range(N)])
marsh = np.array([(-1) ** int(sum(((s >> i) & 1) * sub[i] for i in range(N))) for s in states], dtype=float)
A = marsh * np.abs(phi0)
if A @ phi0 < 0: A = -A
PART1 = "--part2" not in sys.argv
if PART1: report("A: Marshall sign x |phi0|", A)
# Trial B: exact sign and amplitude times smooth multiplicative noise (good sign, noisy amplitude), few flips
B = phi0 * np.exp(0.3 * rng.standard_normal(D))
if PART1: report("B: phi0 x exp(0.3 noise)", B)
# Trial C: phi0 mixed with low excited states (controlled spectrum)
Es, Vs = eigsh(H, k=8, which='SA')
o = np.argsort(Es); Es, Vs = Es[o], Vs[:, o]
Cst = Vs[:, 0] + 0.15 * Vs[:, 1:] @ rng.standard_normal(7)
if Cst @ phi0 < 0: Cst = -Cst
print("\nlow spectrum E_n - E0:", np.round(Es - Es[0], 3))
if PART1: report("C: phi0 + 0.15 x seven lowest excited", Cst)

# --- second part: sign-only scan (amplitude of psi kept, sign of the alpha step), and 'two shifts' (sign from alpha_s, amplitude |u| at alpha_var, floored)
def part2(name, psi):
    psi = psi / np.linalg.norm(psi); E = evar(psi); Hpsi = H @ psi; EL = Hpsi / psi
    r = Hpsi - E * psi; m2 = float(r @ r)
    w, V = np.linalg.eig(np.linalg.solve(np.array([[1, 0], [0, m2]]), np.array([[E, m2], [m2, float(r @ (H @ r))]])))
    k = np.argmin(w.real); av = float((V[1, k] / V[0, k]).real)
    uv = 1 + av * (EL - E)
    print(f"\n== part 2, {name}:  mult   E_FN[s_alpha |psi|]   E_FN[s_alpha |u_var psi|]   E_FN[s_alpha max(|u_var|,0.3) psi]   (minus E0, per site)")
    for mlt in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]:
        s = np.sign(1 + av * mlt * (EL - E)) * np.sign(psi)   # new sign = old sign times sign of u (first version dropped the old sign: bug)
        print(f"                     {mlt:4.2f}   {(efn(s*np.abs(psi))-E0)/N:.3e}            {(efn(s*np.abs(uv*psi))-E0)/N:.3e}                 {(efn(s*np.maximum(np.abs(uv),0.3)*np.abs(psi))-E0)/N:.3e}")
    print(f"   s_old max(|u_var|,0.3)|psi| (kink filled, old sign): {(efn(np.sign(psi)*np.maximum(np.abs(uv),0.3)*np.abs(psi))-E0)/N:.3e}")
part2("A", A); part2("B", B); part2("C", Cst)
