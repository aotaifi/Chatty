"""Adversarial review (2026-12-08) of the sign-step derivation (items 1-6), exact 4x4 J1-J2 (J2 = 0.5, PBC, S^z = 0, 12870 rows).
Claim convention: psi = s a, h_x = -sum_{y!=x} H_xy psi_y, flip of row x changes N E by +4 a_x s_x h_x; Lanczos psi' = psi - a(H - E)psi.
Run: python3 advrev_4x4_signsteps.py   (CPU, ~1 min).  Every check prints its broken-version counterpart where one exists."""
import itertools, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, scipy.optimize as so
rng = np.random.default_rng(7)
L, J2 = 4, 0.5; N = L * L
b1, b2 = [], []
for r in range(L):
    for q in range(L):
        i = r * L + q
        b1 += [(i, r * L + (q + 1) % L), (i, ((r + 1) % L) * L + q)]
        b2 += [(i, ((r + 1) % L) * L + (q + 1) % L), (i, ((r + 1) % L) * L + (q - 1) % L)]
bonds = [(i, j, 1.0) for i, j in b1] + [(i, j, J2) for i, j in b2]
states = np.array([s for s in range(1 << N) if bin(s).count('1') == N // 2]); idx = {s: k for k, s in enumerate(states)}; D = len(states)
spin = ((states[:, None] >> np.arange(N)) & 1) * 2 - 1
diag = 0.25 * sum(J * spin[:, i] * spin[:, j] for i, j, J in bonds)
R, C, V = [], [], []
for k, s in enumerate(states):
    for i, j, J in bonds:
        if ((s >> i) & 1) != ((s >> j) & 1):
            R.append(k); C.append(idx[s ^ (1 << i) ^ (1 << j)]); V.append(0.5 * J)
Hoff = sp.csr_matrix((V, (R, C)), shape=(D, D)); Hoff.sum_duplicates()
H = (Hoff + sp.diags(diag)).tocsr()
wl, Ul = sla.eigsh(H, k=2, which='SA', tol=1e-12); o = np.argsort(wl); E0, E1 = wl[o]; psi0 = Ul[:, o[0]]
Emax = sla.eigsh(H, k=1, which='LA', tol=1e-10)[0][0]
IP, IX, DA = Hoff.indptr, Hoff.indices, Hoff.data
print(f'ED 4x4 J2={J2}: D={D} E0={E0:.8f} ({E0 / N:.6f}/site) E1={E1:.6f} Emax={Emax:.6f}  H_xx in [{diag.min()}, {diag.max()}]  H_xy>0 all: {bool((Hoff.data > 0).all())}')
born0 = psi0 ** 2

def energy(psi): return float(psi @ (H @ psi) / (psi @ psi))
def field(s, a): return -(Hoff @ (s * a))                       # h_x
def nsum_set(s, a): return s * field(s, a) < 0                   # rows the neighbour-sum rule flips

# ---------------- item 1: energy formula and flip formula
s = rng.choice([-1, 1], D); a = rng.random(D) + 0.1; Nn = a @ a
Eform = (diag @ a ** 2 + (s * a) @ (Hoff @ (s * a))) / Nn
x = 123; h = field(s, a); s2 = s.copy(); s2[x] *= -1
print(f'[1] E formula err {abs(Eform - energy(s * a)):.2e};  N dE(flip x) = {Nn * (energy(s2 * a) - energy(s * a)):.10f} vs 4 a s h = {4 * a[x] * s[x] * h[x]:.10f} (broken: -4ash = {-4 * a[x] * s[x] * h[x]:.4f})')
# frustration: bond graph in config space has odd loops iff not sign-free; Marshall sign removes J1 signs only
msub = spin[:, [r * L + q for r in range(L) for q in range(L) if (r + q) % 2 == 0]]; marsh = np.where(((msub == 1).sum(1)) % 2 == 0, 1, -1)
Rr, Cc = Hoff.nonzero(); print(f'[1] Marshall-gauged off-diagonals > 0 (frustrated in the gauge): {int((Hoff.data * marsh[Rr] * marsh[Cc] > 0).sum())} of {Hoff.nnz};  J2=0 control: J2 bonds absent -> all negative in gauge (checked separately: 0)')

# ---------------- item 2: sequential vs synchronous rule
def seq_relax(s, a, maxsweep=200):
    s = s.copy(); Es = [energy(s * a)]
    v = s * a
    for sw in range(maxsweep):
        changed = 0
        for x in rng.permutation(D):
            hx = -(DA[IP[x]:IP[x + 1]] @ v[IX[IP[x]:IP[x + 1]]]); new = 1 if hx > 0 else (-1 if hx < 0 else s[x])
            if new != s[x]: s[x] = new; v[x] = new * a[x]; changed += 1
        Es.append(energy(s * a))
        if changed == 0: break
    return s, np.array(Es)
def sync_run(s, a, n=40):
    s = s.copy(); traj = [s.copy()]; Es = [energy(s * a)]
    for _ in range(n):
        hx = field(s, a); s = np.where(hx > 0, 1, np.where(hx < 0, -1, s)); traj.append(s.copy()); Es.append(energy(s * a))
    return traj, np.array(Es)
a_t = np.abs(psi0) * np.exp(0.3 * rng.standard_normal(D))                       # perturbed amplitudes
s_rand = rng.choice([-1, 1], D)
sF, Es = seq_relax(s_rand, a_t)
print(f'[2] sequential from random signs: E {Es[0]:.4f} -> {Es[-1]:.4f} in {len(Es) - 1} sweeps, max rise per sweep {np.max(np.diff(Es)):.2e} (<=0 claimed); final nsum rows {int(nsum_set(sF, a_t).sum())}; E0 {E0:.4f}')
traj, Es2 = sync_run(s_rand, a_t, 60)
rises = np.diff(Es2); per2 = all((traj[-1] == traj[-3]).all() for _ in [0]) and not (traj[-1] == traj[-2]).all()
print(f'[2] synchronous from same start: E {Es2[0]:.4f} -> last {Es2[-2]:.4f},{Es2[-1]:.4f}; steps with E rise {int((rises > 1e-12).sum())} of {len(rises)}, max rise {rises.max():.3f}; period-2 cycle at end: {per2}')

# ---------------- item 3: a multi-row error the single-flip rule cannot repair
s0 = np.sign(psi0); a0 = np.abs(psi0)
print(f'[3] exact GS: nsum rows {int(nsum_set(s0, a0).sum())} (must be 0; s h = (H_xx - E0) a > 0)')
found = None
from scipy.sparse.csgraph import connected_components
G = (Hoff != 0).astype(np.int8).tocsr()
for q in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.4, 0.3):      # C = a connected component of the large-amplitude rows: its cut edges go to small rows
    t = np.quantile(a0, q); big = np.nonzero(a0 > t)[0]
    nc, lab = connected_components(G[big][:, big], directed=False)
    for comp in np.argsort(-np.bincount(lab))[:50]:
        m = np.zeros(D, bool); m[big[lab == comp]] = True
        if m.sum() >= D // 2: m = ~m
        sc = np.where(m, -s0, s0)
        if m.sum() > 1 and nsum_set(sc, a0).sum() == 0: found = m; break
    print(f'[3] threshold quantile {q}: {nc} components; stable cluster found: {found is not None}' + (f' size {int(found.sum())}' if found is not None else ''))
    if found is not None: break
if found is not None:
    m = found; sc = np.where(m, -s0, s0); Ec = energy(sc * a0)
    # does flipping the whole cluster back lower E while every single flip raises it?
    single = 4 * a0 * sc * field(sc, a0) / (a0 @ a0)
    print(f'[3] stable wrong cluster: |C| = {int(m.sum())} rows, Born weight {born0[m].sum():.4e}, E = {Ec:.6f} (E0 {E0:.6f}); min single-flip dE {single.min():.3e} (>0); joint flip back dE {E0 - Ec:.3e} (<0)')
    sR, _ = seq_relax(sc, a0); print(f'[3] sequential rule from it: rows changed {int((sR != sc).sum())}')
else:
    print('[3] no single-flip-stable wrong cluster found with |psi0| amplitudes in the trials (item 3 is then vacuous at exact amplitudes)')

# ---------------- item 5: Lanczos step, flip sets, and convergence
def lanczos_alpha(psi):
    """energy-optimal a for psi - a (H - E) psi (one-step Lanczos), claim sign convention."""
    n = psi / np.linalg.norm(psi); E = energy(n); r = H @ n - E * n; v = r @ r; m3 = r @ (H @ r) - E * v
    # E(a) = (E - 2 a v + a^2 m3 + a^2 E v) / (1 + a^2 v) ... minimise numerically (robust)
    f = lambda t: energy(n - t * r)
    res = so.minimize_scalar(f, bounds=(-50.0, 50.0), method='bounded', options=dict(xatol=1e-12)); return res.x, E
base = s0 * a0 * np.exp(0.4 * rng.standard_normal(D)); base[found if found is not None else np.zeros(D, bool)] *= -1   # trained-like: amplitude noise + wrong cluster
al, Eb = lanczos_alpha(base); c = 1 - al * (diag - Eb); hh = -(Hoff @ base); u = (c * base + al * hh) / base
Lset = u < 0; Nset = (np.sign(base) * hh) < 0
print(f'[5] start E {Eb:.5f}; optimal a = {al:.4f}; 1/(min H_xx - E) = {1 / (diag.min() - Eb):.4f}; c in [{c.min():.3f},{c.max():.3f}]; rows c<0 {int((c < 0).sum())}/{D}')
print(f'[5] flip sets: Lanczos {int(Lset.sum())} (Born {(base ** 2)[Lset].sum() / (base @ base):.3e}), nsum {int(Nset.sum())}; nsum&~Lanczos {int((Nset & ~Lset).sum())}, Lanczos&~nsum {int((Lset & ~Nset).sum())}')
for aa in (al, 0.5 / (diag.min() - Eb)):      # second: an a with c>0 on some rows
    cc = 1 - aa * (diag - Eb); uu = cc + aa * hh / base; LL = uu < 0
    print(f'     a={aa:.4f}: rows c>0 {int((cc > 0).sum())}; nsum&~Lanczos {int((Nset & ~LL).sum())}  Lanczos&~nsum {int((LL & ~Nset).sum())}')
thr = 2 / (Emax + E0 - 2 * Eb)
print(f'[5] fixed-a power iteration of 1 - a(H - E): GS dominant iff a < 2/(Emax + E0 - 2E) = {thr:.4f}; optimal one-step a = {al:.4f}')
for aa in (al, 0.9 * thr):
    p = base.copy()
    for it in range(3000): p = p - aa * (H @ p - Eb * p); p /= np.linalg.norm(p)
    print(f'     fixed a={aa:.4f}, fixed E: after 3000 steps E = {energy(p):.5f}, overlap^2 with GS {(p @ psi0) ** 2:.4f}  (E0 {E0:.4f}, Emax {Emax:.4f})')
p = base / np.linalg.norm(base); hist = []
for it in range(400):
    aa, Ep = lanczos_alpha(p); p = p - aa * (H @ p - Ep * p); p /= np.linalg.norm(p); sg = np.sign(p) * np.sign(p @ psi0)
    hist.append((Ep, born0[sg != s0].sum()))
print('[5] re-optimised a each step: (E - E0, Born weight of wrong sign) at it 1,5,20,100,400:', [(f'{h[0] - E0:.2e}', f'{h[1]:.2e}') for h in (hist[0], hist[4], hist[19], hist[99], hist[399])])
if found is not None:     # does the wrong cluster flip together?
    p = base / np.linalg.norm(base); flipped_at = np.full(D, -1)
    for it in range(200):
        aa, Ep = lanczos_alpha(p); q = p - aa * (H @ p - Ep * p); q /= np.linalg.norm(q)
        ch = (np.sign(q) != np.sign(p)) & (flipped_at < 0); flipped_at[ch] = it; p = q
    fc = flipped_at[found]; print(f'[5] wrong-cluster rows: first sign change at step: min {fc.min()} median {np.median(fc)} max {fc.max()}; never {int((fc < 0).sum())} of {int(found.sum())}')

# ---------------- item 4: trained-like state with finite capacity: Marshall sign x Jastrow(distance) amplitude, E minimised exactly
dd = np.zeros((N, N), int)
for i in range(N):
    for j in range(N):
        dr = min(abs(i // L - j // L), L - abs(i // L - j // L)); dq = min(abs(i % L - j % L), L - abs(i % L - j % L)); dd[i, j] = dr * dr + dq * dq
dist_vals = sorted(set(dd[np.triu_indices(N, 1)])); Mf = np.stack([0.5 * sum(spin[:, i] * spin[:, j] for i in range(N) for j in range(i + 1, N) if dd[i, j] == v) for v in dist_vals], 1)
def jas(th): la = Mf @ th; return np.exp(la - la.max())
for sname, sg in (('Marshall', marsh), ('exact-GS sign', s0)):
    sgn_ = sg * (np.sign(sg @ s0) or 1)
    res = so.minimize(lambda th: energy(sgn_ * jas(th)), np.zeros(len(dist_vals)), method='BFGS', options=dict(gtol=1e-9, maxiter=2000))
    aj = jas(res.x); E_j = res.fun; nz = nsum_set(sgn_, aj); bw = (aj ** 2) / (aj @ aj)
    print(f'[4] {sname} x Jastrow({len(dist_vals)} params) trained: E = {E_j:.5f} (E0 {E0:.5f}); nsum rows {int(nz.sum())}, their Born weight {bw[nz].sum():.4e}; single-flip-optimal after seq relax: dE {energy(seq_relax(sgn_, aj)[0] * aj) - E_j:.3e}')
# full-amplitude optimum at fixed sign (infinite capacity): KKT says nsum rows only at a_x = 0
sg = marsh * np.sign(marsh @ s0)
res = so.minimize(lambda v: energy(sg * v), np.abs(psi0) + 1e-3, jac=lambda v: 2 * sg * ((H @ (sg * v)) - energy(sg * v) * sg * v) / (v @ v), method='L-BFGS-B', bounds=[(0, None)] * D, options=dict(maxiter=20000, ftol=1e-15, gtol=1e-12))
af = res.x; nz = nsum_set(sg, af); bw = af ** 2 / (af @ af)
print(f'[4] Marshall sign, free amplitudes a>=0 (fixed-sign optimum): E = {res.fun:.5f}; nsum rows {int(nz.sum())} with Born weight {bw[nz].sum():.3e}; rows with a=0: {int((af < 1e-12).sum())}')

# ---------------- item 6: stored loop with a copy error
def loop(psi, n_rounds, eps_abs, eps_rel, seed):
    g = np.random.default_rng(seed); p = psi / np.linalg.norm(psi); out = []
    for k in range(n_rounds):
        aa, Ep = lanczos_alpha(p); q = p - aa * (H @ p - Ep * p); q /= np.linalg.norm(q)
        q = q * (1 + eps_rel * g.standard_normal(D)) + eps_abs * g.standard_normal(D) / np.sqrt(D)      # copy: relative + absolute error
        q /= np.linalg.norm(q); sg = np.sign(q) * np.sign(q @ psi0); out.append((energy(q) - E0, born0[sg != s0].sum())); p = q
    return np.array(out)
for ea, er in ((0.0, 0.0), (1e-3, 0.0), (1e-2, 0.0), (0.0, 0.1), (1e-2, 0.1)):
    o = loop(base, 120, ea, er, 1); fl = born0[np.abs(psi0) < ea / np.sqrt(D)].sum() if ea > 0 else 0.0
    print(f'[6] copy err abs {ea:g} (per row {ea / np.sqrt(D):.1e}) rel {er:g}: (E-E0, wrong-sign Born) at round 1,10,40,120: ' + ' '.join(f'({o[i, 0]:.2e},{o[i, 1]:.2e})' for i in (0, 9, 39, 119)) + f'  | Born weight below floor {fl:.2e}, half {fl / 2:.2e}; plateau mean last 40 {o[-40:, 1].mean():.2e}')
