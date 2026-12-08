"""Adversarial review (2026-12-08) of the 'blurred fit' proposal (claims A-D): target g_x = Delta_x / sqrt(psi_x^2 + S_x^2),
rows drawn from r(x) = (1-q) psi_x^2 + q S_x^2, S_x^2 = mean_{y ~ x} psi_y^2 (the proposal), versus arXiv:2603.18148 Eqs. (6)-(13):
r_paper(x) = (1-q) p(x) + q sum_{y ~ x} p(y) / N_c(y)  (kernel K_off(x|y) = 1/N_c(y) of the SOURCE y; sampled by drawing y ~ p and moving
to a uniform H-neighbour with probability q).  Exact 4x4 J1-J2 (J2 = 0.5, PBC, S^z = 0, 12870 rows).
Delta = -alpha (H - E) psi, alpha > 0 (production: alpha = -alpha_code, alpha_code < 0 in s3_lib.step_k).
Run: python3 advrev_blurfit_4x4.py   (CPU, < 1 min)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
rng = np.random.default_rng(11)
L, J2 = 4, 0.5; N = L * L
b1, b2 = [], []
for r in range(L):
    for c in range(L):
        i = r * L + c
        b1 += [(i, r * L + (c + 1) % L), (i, ((r + 1) % L) * L + c)]
        b2 += [(i, ((r + 1) % L) * L + (c + 1) % L), (i, ((r + 1) % L) * L + (c - 1) % L)]
bonds = [(i, j, 1.0) for i, j in b1] + [(i, j, J2) for i, j in b2]
states = np.array([s for s in range(1 << N) if bin(s).count('1') == N // 2]); idx = {s: k for k, s in enumerate(states)}; D = len(states)
spin = ((states[:, None] >> np.arange(N)) & 1) * 2 - 1
diag = 0.25 * sum(J * spin[:, i] * spin[:, j] for i, j, J in bonds)
R, C, V = [], [], []
for k, s in enumerate(states):
    for i, j, J in bonds:
        if ((s >> i) & 1) != ((s >> j) & 1):
            R.append(k); C.append(idx[s ^ (1 << i) ^ (1 << j)]); V.append(0.5 * J)
Hoff = sp.csr_matrix((V, (R, C)), shape=(D, D)); Hoff.sum_duplicates(); H = (Hoff + sp.diags(diag)).tocsr()
A = (Hoff != 0).astype(np.float64).tocsr()
Nc = np.asarray(A.sum(1)).ravel(); H2 = np.asarray(Hoff.multiply(Hoff).sum(1)).ravel()
w0, U0 = sla.eigsh(H, k=1, which='SA', tol=1e-12); E0 = w0[0]; psi0 = U0[:, 0]
print(f'ED 4x4: D={D} E0={E0:.6f}  H_xx in [{diag.min()},{diag.max()}]  N_c in [{Nc.min():.0f},{Nc.max():.0f}]  sum_y H_xy^2 in [{H2.min()},{H2.max()}]')
# Marshall sign (sublattice A = (r+c) even)
subA = [r * L + c for r in range(L) for c in range(L) if (r + c) % 2 == 0]
marsh = np.where(((spin[:, subA] == 1).sum(1)) % 2 == 0, 1.0, -1.0); marsh *= np.sign(marsh @ psi0)
def nrm(v): return v / np.linalg.norm(v)
states_psi = {}
states_psi['exact'] = psi0.copy()
a_n = np.abs(psi0) * np.exp(0.3 * rng.standard_normal(D))
bad = (spin[:, 0] == spin[:, 1]) & (spin[:, 4] == spin[:, 5]) & (spin[:, 0] != spin[:, 4])      # a plaquette pattern: 'bad sign region'
states_psi['noisy+badsign'] = nrm(np.sign(psi0) * a_n * np.where(bad, -1.0, 1.0))
states_psi['marshall|psi0|'] = nrm(marsh * np.abs(psi0))
print(f"bad-sign region: {bad.mean():.3f} of rows, Born mass {np.sum(psi0[bad]**2):.3f};  Marshall sign errors: Born mass {np.sum(psi0[marsh*psi0<0]**2):.3f}")

def ess(w, p):            # ESS fraction of weights w under sampling measure p (normalised)
    p = p / p.sum(); return (p @ w) ** 2 / (p @ w ** 2)
def wq(v, p, qs=(0.5, 0.99, 1.0)):   # weighted quantiles of v under p
    o = np.argsort(v); cp = np.cumsum(p[o]) / p.sum(); return [v[o][min(np.searchsorted(cp, qq), len(v) - 1)] for qq in qs]

for name, psi in states_psi.items():
    E = float(psi @ (H @ psi)); Hpsi = H @ psi; R_ = Hpsi - E * psi                     # (H - E) psi
    # Lanczos-optimal alpha: minimise E(psi - a R)
    Hr = H @ R_; m = np.array([[psi @ Hpsi, psi @ Hr], [psi @ Hr, R_ @ Hr]]); s = np.array([[1, psi @ R_], [psi @ R_, R_ @ R_]])
    from scipy.linalg import eigh
    ev, vec = eigh(m, s); v = vec[:, 0]; a_opt = -v[1] / v[0]
    print(f'\n=== psi_(k-1) = {name}: E = {E:.5f} (E0 {E0:.5f}); min H_xx - E = {diag.min() - E:.3f} (>0 needed for claim as written); Lanczos alpha_opt = {a_opt:.4f}')
    for alpha in (1.0, a_opt):
        Dl = -alpha * R_
        p = psi ** 2
        S2 = (A @ p) / Nc                          # proposal: mean over the N_c(x) neighbours of x
        Sp = A @ (p / Nc)                          # paper: sum_y p(y)/N_c(y)
        bound = alpha * ((diag - E) + np.sqrt(Nc * H2))
        g = Dl / np.sqrt(p + S2); gp = Dl / np.sqrt(p + Sp)
        d = np.where(p > 0, Dl / np.where(p > 0, psi, 1), np.inf)
        g_abs1 = Dl / np.sqrt(p + ((A @ np.abs(psi)) / Nc) ** 2)                # broken: mean |psi_y| instead of psi_y^2
        q = 0.5
        r_prop = (1 - q) * p + q * S2; r_pap = (1 - q) * p + q * Sp
        print(f' alpha={alpha:.4f}: bound max {bound.max():.3f} min {bound.min():.3f};  viol(g>bound) {int((np.abs(g) > bound + 1e-12).sum())}, '
              f'viol paper-S {int((np.abs(gp) > bound + 1e-12).sum())}, viol BROKEN mean|psi| {int((np.abs(g_abs1) > bound + 1e-12).sum())} (max ratio {np.max(np.abs(g_abs1) / bound):.3f})')
        print(f'   max|g| {np.abs(g).max():.3f} = {np.abs(g).max() / bound.max():.3f} of max bound;  |g| q50/q99/max on Born {np.round(wq(np.abs(g), p), 3)}  on r(q=.5) {np.round(wq(np.abs(g), r_prop), 3)}')
        print(f'   BROKEN q=0 target d = Delta/psi: max|d| {np.abs(d).max():.3e}; |d| q50/q99/max on Born {np.round(wq(np.abs(d), p), 3)};  rows |d|>bound.max: {int((np.abs(d) > bound.max()).sum())}, Born mass {p[np.abs(d) > bound.max()].sum():.2e}')
        if alpha != 1.0: continue
        print(f'   norms: sum_x S2_prop = {S2.sum():.4f} (paper: sum Sp = {Sp.sum():.6f}); S2_prop/Sp in [{(S2 / Sp).min():.3f},{(S2 / Sp).max():.3f}]; r_prop sum {r_prop.sum():.4f}')
        for q in (0.1, 0.25, 0.5, 0.75):
            for lab, S in (('prop', S2), ('paper', Sp)):
                r = (1 - q) * p + q * S; r = r / r.sum()
                wB = p / r                         # Born / r
                m_ = p + S2; m_ = m_ / m_.sum()    # value-loss measure for g residuals: e_x^2 = (psi^2+S2)(f-g)^2
                wV = m_ / r
                print(f'   q={q:.2f} r_{lab:5s}: Born/r max {wB.max():.3f} (1/(1-q)={1 / (1 - q):.3f}) ESS {ess(wB, r):.3f};  value/r in [{wV.min():.3f},{wV.max():.3f}] ESS {ess(wV, r):.4f};  mass of r on sign-changing rows {r[(psi * (psi + Dl)) < 0].sum():.4f} (Born {p[(psi * (psi + Dl)) < 0].sum():.4f})')
        # claim C: diagonal energy-cost model vs exact quadratic form; row dependence of the weights
        rr = r_prop / r_prop.sum()
        print(f'   weight spread (H_xx-E): Born q01..q99 {np.round(wq(diag - E, p, (0.01, 0.99)), 2)}, max/min over rows {(diag - E).max() / (diag - E).min():.2f};  sum_y H_xy^2 Born q01..q99 {np.round(wq(H2, p, (0.01, 0.99)), 3)} on r {np.round(wq(H2, rr, (0.01, 0.99)), 3)}')
        Hm = H - E * sp.identity(D)
        for elab, e in (('iid', rng.standard_normal(D)), ('relative psi*n', psi * rng.standard_normal(D)),
                        ('smooth relative psi*(sum s_i s_i+1)', psi * (spin[:, :-1] * spin[:, 1:]).sum(1)), ('e=psi', psi.copy())):
            ex = e @ (Hm @ e); dg = np.sum((diag - E) * e ** 2)
            print(f'   copy error {elab:38s}: e^T(H-E)e / sum (H_xx-E) e_x^2 = {ex / dg:+.3f}')

# ---- broken version 'mean |psi_y|' on a constructed state: psi = delta on one config y0 (+ tiny background); rows x ~ y0 have psi_x ~ 0
y0 = int(np.argmax(np.abs(psi0)))
psi = np.full(D, 1e-9); psi[y0] = 1.0; psi = nrm(psi); E = float(psi @ (H @ psi)); Dl = -(H @ psi - E * psi)   # alpha = 1
p = psi ** 2; bound = (diag - E) + np.sqrt(Nc * H2)
g = Dl / np.sqrt(p + (A @ p) / Nc); gb = Dl / np.sqrt(p + ((A @ np.abs(psi)) / Nc) ** 2)
nb = A[y0].indices
print(f'\n[delta state at y0, alpha=1] E={E:.3f}: proper S: max |g|/bound over neighbours of y0 = {np.max(np.abs(g[nb]) / bound[nb]):.3f} (viol {int((np.abs(g) > bound + 1e-9).sum())});'
      f'  BROKEN mean|psi|: max |g|/bound = {np.max(np.abs(gb[nb]) / bound[nb]):.3f} (viol {int((np.abs(gb) > bound + 1e-9).sum())});  BROKEN q=0: max|d| = {np.max(np.abs(Dl / psi)):.2e}')
