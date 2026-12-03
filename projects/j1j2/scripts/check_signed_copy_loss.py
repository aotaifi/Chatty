#!/usr/bin/env python3
"""Exact checks of four claims about fixed-node Hamiltonians and signed copies c = m*phi.

Toys: (A) 4x4 periodic J1-J2 Heisenberg, J2=0.5, Sz=0 sector (12870 states, sparse);
      (B) random sparse real symmetric 80x80 with mixed-sign off-diagonals.
Guides: 'rand' = sign pattern x random magnitudes (ratio condition of claim 3 fails);
        'fix'  = same signs, magnitudes iterated t <- sign(t)|phi[t]| to a fixed point
                 (ratio condition holds to machine precision).
Conventions tested: D[m] = (1/2) sum over ORDERED pairs (x,y) = sum over unordered bonds,
weight w_xy = |H_xy||phi_x phi_y|; also the broken variants (signed phi_x phi_y, and
(1/2) x unordered) to show the check can fail.
"""
import itertools, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
rng = np.random.default_rng(12345)

def j1j2_4x4(J1=1.0, J2=0.5, L=4):
    N = L * L
    sites = [(i, j) for i in range(L) for j in range(L)]
    idx = lambda i, j: (i % L) * L + (j % L)
    b1, b2 = set(), set()
    for i, j in sites:
        a = idx(i, j)
        for d in [(1, 0), (0, 1)]:
            b1.add(tuple(sorted((a, idx(i + d[0], j + d[1])))))
        for d in [(1, 1), (1, -1)]:
            b2.add(tuple(sorted((a, idx(i + d[0], j + d[1])))))
    bonds = [(a, b, J1) for a, b in b1] + [(a, b, J2) for a, b in b2]
    states = [sum(1 << k for k in c) for c in itertools.combinations(range(N), N // 2)]
    lookup = {s: n for n, s in enumerate(states)}
    rows, cols, vals = [], [], []
    diag = np.zeros(len(states))
    for n, s in enumerate(states):
        for a, b, J in bonds:
            sa, sb = (s >> a) & 1, (s >> b) & 1
            diag[n] += J * (0.25 if sa == sb else -0.25)
            if sa != sb:
                rows.append(n); cols.append(lookup[s ^ (1 << a) ^ (1 << b)]); vals.append(0.5 * J)
    H = sp.csr_matrix((vals, (rows, cols)), shape=(len(states),) * 2) + sp.diags(diag)
    # Marshall sign: (-1)^(number of up spins on sublattice A)
    subA = sum(1 << idx(i, j) for i, j in sites if (i + j) % 2 == 0)
    marshall = np.array([(-1) ** bin(s & subA).count("1") for s in states], float)
    return H.tocsr(), marshall

def rand_sparse(n=80, p=0.12):
    A = sp.random(n, n, density=p, random_state=7, data_rvs=lambda k: rng.uniform(-1, 1, k))
    A = sp.triu(A, 1); A = A + A.T
    # make sure graph is connected: add a ring with mixed signs
    ring = sp.diags(rng.uniform(-1, 1, n - 1), 1, shape=(n, n)); A = A + ring + ring.T
    return (A + sp.diags(rng.uniform(-1, 1, n))).tocsr()

def offdiag_coo(H):
    C = sp.triu(H, 1).tocoo()
    return C.row, C.col, C.data

def fixed_node(H, t):
    """H_FN[t]: kept where t_x H t_y < 0, dropped where > 0, sign-flip potential on diagonal."""
    r, c, v = offdiag_coo(H)
    prod = t[r] * v * t[c]
    kept, viol = prod < 0, prod > 0
    diag = H.diagonal().copy()
    np.add.at(diag, r[viol], v[viol] * t[c[viol]] / t[r[viol]])
    np.add.at(diag, c[viol], v[viol] * t[r[viol]] / t[c[viol]])
    n = H.shape[0]
    O = sp.coo_matrix((v[kept], (r[kept], c[kept])), shape=(n, n))
    return (O + O.T + sp.diags(diag)).tocsr(), (r, c, v, kept, viol)

def ground(Hm, v0=None):
    n = Hm.shape[0]
    if n <= 400:
        w, U = np.linalg.eigh(Hm.toarray()); return w[0], U[:, 0], w[1] - w[0]
    w, U = sla.eigsh(Hm, k=2, which="SA", tol=1e-12, maxiter=20000)
    o = np.argsort(w); return w[o[0]], U[:, o[0]], w[o[1]] - w[o[0]]

def fn_ground(H, t, v0=None):
    HF, bonds = fixed_node(H, t)
    E, phi, gap = ground(HF, v0)
    phi = phi * np.sign(np.sum(phi * np.sign(t)))  # global sign
    phi /= np.linalg.norm(phi)
    assert np.all(np.sign(phi) == np.sign(t)), "phi not in t's gauge (kept graph disconnected?)"
    return HF, bonds, E, phi, gap

def fix_point(H, t, it=300, tol=1e-12):
    s = np.sign(t); v0 = None
    for k in range(it):
        try:
            _, _, E, phi, _ = fn_ground(H, t, v0)
        except AssertionError:
            print(f"    fixpoint it {k}: COLLAPSE, phi lost t's signs (amplitudes underflow), "
                  f"min|t|/max|t|={np.abs(t).min()/np.abs(t).max():.2e}", flush=True)
            return None
        tn = s * np.abs(phi)  # no ARPACK warm start: v0 = eigenvector stalled ARPACK
        dif = np.max(np.abs(tn / np.linalg.norm(tn) - t / np.linalg.norm(t)))
        if k % 200 == 0 or it < 20: print(f"    fixpoint it {k}: E_FN={E:.12f} max dt={dif:.2e}", flush=True)
        if dif < tol: break
        t = tn
    print(f"    fixpoint stop it {k}: max dt={dif:.2e}, min|t|/max|t|={np.abs(tn).min()/np.abs(tn).max():.2e}", flush=True)
    return tn

def D(phi, m, r, c, v, mask, signed=False, half_unordered=False):
    w = np.abs(v[mask]) * ((phi[r[mask]] * phi[c[mask]]) if signed else np.abs(phi[r[mask]] * phi[c[mask]]))
    d = np.sum(w * (m[r[mask]] - m[c[mask]]) ** 2)
    return 0.5 * d if half_unordered else d

def KV(phi, r, c, v, mask, n):
    out = np.zeros(n)
    np.add.at(out, r[mask], np.abs(v[mask]) * np.abs(phi[c[mask]] / phi[r[mask]]))
    np.add.at(out, c[mask], np.abs(v[mask]) * np.abs(phi[r[mask]] / phi[c[mask]]))
    return out

def Vt(t, r, c, v, mask, n):
    return KV(t, r, c, v, mask, n)

def rq(A, x): return x @ (A @ x) / (x @ x)

def run(name, H, t):
    n = H.shape[0]
    HF, (r, c, v, kept, viol), E, phi, gap = fn_ground(H, t)
    K, V, VT = KV(phi, r, c, v, kept, n), KV(phi, r, c, v, viol, n), Vt(t, r, c, v, viol, n)
    ratio_err = np.max(np.abs(np.abs(t[c[viol]] / t[r[viol]]) - np.abs(phi[c[viol]] / phi[r[viol]])))
    print(f"\n=== {name}: n={n}, kept={kept.sum()}, viol={viol.sum()}, E_FN={E:.12f}, FN gap={gap:.3e}, "
          f"max|ratio_t - ratio_phi| on viol = {ratio_err:.2e}")
    print(f"  eigen-eq check max|d_x - K_x - E_FN| = {np.max(np.abs(HF.diagonal() - K - E)):.2e}")
    # m choices: random signed, and a few single flips
    ms = {"m random N(0.3,1)": rng.normal(0.3, 1.0, n)}
    sq = phi ** 2
    for lab, x in [("flip argmax phi^2", int(np.argmax(sq))), ("flip argmax V-K", int(np.argmax(V - K)))]:
        m = np.ones(n); m[x] = -1; ms[f"{lab} (x={x}, K={K[x]:.4f}, V={V[x]:.4f})"] = m
    Evar_phi = rq(H, phi)
    print(f"  E_var[phi]-E_FN = {Evar_phi - E:+.3e} ; sum phi^2 (V - V^t) = {np.sum(sq * (V - VT)):+.3e}")
    for lab, m in ms.items():
        cc = m * phi; nc = cc @ cc
        Dk, Dv = D(phi, m, r, c, v, kept), D(phi, m, r, c, v, viol)
        lhs1 = cc @ (HF @ cc) - E * nc
        # claim 2: guide's own FN Hamiltonian (only for m with no zeros)
        HFc, _ = fixed_node(H, cc)
        c2 = cc @ (HFc @ cc) - cc @ (H @ cc)
        lhs3 = rq(H, cc) - E
        extra = np.sum(m ** 2 * sq * (V - VT))
        print(f"  [{lab}]  <c|c>={nc:.4f}")
        print(f"    C1: <c|H_FN-E|c>={lhs1:+.10e}  D_kept={Dk:+.10e}  diff={lhs1 - Dk:+.1e}"
              f" | broken: signed phi_x phi_y -> {D(phi, m, r, c, v, kept, signed=True):+.4e},"
              f" (1/2)unordered -> {D(phi, m, r, c, v, kept, half_unordered=True):+.4e}")
        print(f"    C2: <c|H_FN[c]|c>-<c|H|c> = {c2:+.1e}   (scale <c|H|c>={cc @ (H @ cc):+.3e})")
        print(f"    C3: E_var-E_FN={lhs3:+.10e}  (Dk-Dv)/<c|c>={(Dk - Dv) / nc:+.10e}  diff={lhs3 - (Dk - Dv) / nc:+.2e}"
              f" ; with extra sum m^2 phi^2 (V-V^t): diff={lhs3 - (Dk - Dv + extra) / nc:+.1e}")
        if lab.startswith("flip"):
            x = int(lab.split("x=")[1].split(",")[0])
            pred = 4 * sq[x] * (K[x] - V[x])
            print(f"    C4: Dk={Dk:.6e} vs 4phi^2K={4 * sq[x] * K[x]:.6e};  E_var[c]-E_FN={lhs3:+.6e}  "
                  f"4phi^2(K-V)={pred:+.6e}  E_var[c]-E_var[phi]={rq(H, cc) - Evar_phi:+.6e}"
                  f"  H_xx-E_FN={H[x, x] - E:+.4e} K-V={K[x] - V[x]:+.4e}")
    return dict(E=E, K=K, V=V, phi=phi)

def tune_diag(H, t, E=0.0):
    """Inverse design: replace H's diagonal so that t itself is the ground state of H_FN[t]
    (H_xx = E + K^t_x - V^t_x; Perron-Frobenius in t's gauge). Then t_y/t_x = phi_y/phi_x everywhere."""
    n = H.shape[0]; r, c, v = offdiag_coo(H)
    prod = t[r] * v * t[c]; kept, viol = prod < 0, prod > 0
    newd = E + KV(t, r, c, v, kept, n) - KV(t, r, c, v, viol, n)
    return (H - sp.diags(H.diagonal()) + sp.diags(newd)).tocsr()

if __name__ == "__main__":
    H, ms = j1j2_4x4()
    n = H.shape[0]
    print("4x4 J1-J2 J2=0.5 Sz=0, exact E0 =", sla.eigsh(H, k=1, which="SA", tol=1e-13)[0][0])
    t_rand = ms * rng.uniform(0.5, 1.5, n)
    run("4x4 J2=0.5, Marshall signs, random |t| (condition fails)", H, t_rand)
    print("\n4x4: plain fixed-point iteration t <- sign(t)|phi[t]| (does it reach the condition?)")
    fix_point(H, t_rand, it=6, tol=1e-12)
    w0, U0 = sla.eigsh(H, k=1, which="SA", tol=1e-14); psi0 = U0[:, 0]
    print(f"\n4x4: exact ground state psi0 as guide; min|psi0|/max|psi0| = {np.abs(psi0).min()/np.abs(psi0).max():.3e}"
          f"; fraction of signs equal to Marshall = {np.mean(np.sign(psi0)==np.sign(psi0[0])*ms):.4f}")
    if np.abs(psi0).min() > 1e-10:
        run("4x4 J2=0.5 unmodified H, guide t = exact psi0 (H_FN[t] t = H t, condition holds)", H, psi0)
    Ht = tune_diag(H, t_rand, E=-8.0)
    run("4x4 J2=0.5 OFF-DIAGONALS, diagonal tuned so t is FN ground state (condition holds exactly)", Ht, t_rand)
    B = rand_sparse()
    tB = rng.choice([-1, 1], B.shape[0]) * rng.uniform(0.3, 2.0, B.shape[0])
    print("\nrandom sparse 80x80, exact E0 =", np.linalg.eigvalsh(B.toarray())[0])
    run("random 80x80, random signs, random |t| (condition fails)", B, tB)
    print("\n80x80: plain fixed-point iteration")
    tBf = fix_point(B, tB, it=3000, tol=1e-12)
    if tBf is not None: run("random 80x80, random signs, fixed-point |t| of the plain iteration", B, tBf)
    run("random 80x80, diagonal tuned so t is FN ground state (condition holds exactly)", tune_diag(B, tB, E=-1.0), tB)
