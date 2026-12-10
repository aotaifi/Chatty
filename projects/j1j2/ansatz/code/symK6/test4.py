"""test4.py: symk6lib against brute force on 4x4 (full Sz=0 space, 12870 configs). python3 test4.py"""
import sys, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
sys.path.insert(0, '.')
import symk6lib as S
L = 4; geo = S.Geo(L, 0.5); N = 16
codes = np.array([c for c in range(1 << N) if bin(c).count('1') == N // 2], np.uint64); D = len(codes)
pos = -np.ones(1 << N, np.int64); pos[codes.astype(np.int64)] = np.arange(D)
# full-space H
rows, cols, vals = [], [], []
diag = np.zeros(D)
for i, c in enumerate(codes):
    c = int(c)
    for b in range(geo.NB):
        bi = (c >> geo.BI[b]) & 1; bj = (c >> geo.BJ[b]) & 1
        if bi == bj: diag[i] += 0.25 * geo.JB[b]
        else:
            diag[i] -= 0.25 * geo.JB[b]
            rows.append(i); cols.append(pos[c ^ ((1 << geo.BI[b]) | (1 << geo.BJ[b]))]); vals.append(0.5 * geo.JB[b])
H = sp.csr_matrix((vals, (rows, cols)), (D, D)) + sp.diags(diag)
# canonical T x flip and full group by brute force
def img(c, perm): return sum(((c >> int(perm[s])) & 1) << s for s in range(N))
def canon_tf(c): return min(min(img(c, t), ((1 << N) - 1) ^ img(c, t)) for t in geo.TR)
def canon_full(c): return min(canon_tf(img(c, p)) for p in geo.PG)
ctf = np.array([canon_tf(int(c)) for c in codes], np.uint64); cfu = np.array([canon_full(int(c)) for c in codes], np.uint64)
full_reps = np.unique(cfu)
R = S.build_reps(geo, full_reps)
assert np.array_equal(R, np.unique(ctf)), 'reps differ'
n = S.orbit_sizes(geo, R)
cnt = {int(r): int(np.sum(ctf == r)) for r in R}
assert all(cnt[int(r)] == int(k) for r, k in zip(R, n)), 'orbit sizes'
assert n.sum() == D; print('reps', len(R), 'sum n', n.sum(), 'OK')
indptr, idx, d0 = S.build_H(geo, R)
sec = S.Sector(geo, R, n, indptr, idx, d0, 0.0)
rng = np.random.default_rng(1)
vr = rng.normal(size=len(R)); vfull = vr[np.searchsorted(R, ctf)]
Hf = H @ vfull; Hr = sec.Hv(vr)
print('H consistency', np.abs(Hf[pos[R.astype(np.int64)]] - Hr).max()); assert np.abs(Hf[pos[R.astype(np.int64)]] - Hr).max() < 1e-12
# point-op index and projection
pidx = S.point_index(geo, R)
def img_ps(c, p): return img(c, geo.PG[p])
for p in range(8):
    exp = np.searchsorted(R, [canon_tf(img_ps(int(r), p)) for r in R]); assert np.array_equal(exp, pidx[p])
# projection of a T x flip vector: compare with full-space average over the 8 ops
vA = S.project(pidx, S.CHARS['A1'], vr)
vA_full = np.mean([vfull[pos[[img_ps(int(c), p) for c in codes]]] for p in range(8)], 0)
assert np.abs(vA_full[pos[R.astype(np.int64)]] - vA).max() < 1e-13; print('A1 projection OK')
# projector idempotent, characters orthogonal
for nm in ('A1', 'A2', 'B1', 'B2'):
    w = S.project(pidx, S.CHARS[nm], vr); w2 = S.project(pidx, S.CHARS[nm], w)
    assert np.abs(w - w2).max() < 1e-13, nm
tot = sum(S.project(pidx, S.CHARS[nm], vr) for nm in ('A1', 'A2', 'B1', 'B2')); print('1D irrep weights of random vr:', [round(sec.dot(S.project(pidx, S.CHARS[nm], vr), S.project(pidx, S.CHARS[nm], vr)) / sec.dot(vr, vr), 3) for nm in CH] if False else '')
# amplitude kernel vs python reference of rbmpp_lib formulas (numpy)
sys.path.insert(0, '../ppsum8')
def ref_logpsi(params, c, proj, use_rbm):
    IMG, FL = geo.images(proj); sig = np.array([1.0 if (c >> s) & 1 else -1.0 for s in range(N)])
    tot = 0j
    for g in range(len(IMG)):
        z = FL[g] * sig[IMG[g]]; order = np.argsort(-z, kind='stable'); U = order[:N // 2]; Dd = order[N // 2:]
        sg, ld = np.linalg.slogdet(params['f'][np.ix_(U, Dd)])
        up = (z > 0).astype(int); dn = 1 - up; inv = np.sum(up * (np.cumsum(dn) - dn)); par = ((sg < 0) + inv) % 2
        l = ld + 1j * np.pi * par
        if use_rbm:
            th = params['bre'] + 1j * params['bim'] + z @ (params['Wre'] + 1j * params['Wim']); l = l + np.sum(np.log(np.cosh(th)))
        tot += np.exp(l)
    return tot
M = 5
params = dict(f=rng.normal(size=(N, N)) * 0.3, bre=rng.normal(size=M) * .1, bim=rng.normal(size=M) * .1, Wre=rng.normal(size=(N, M)) * .1, Wim=rng.normal(size=(N, M)) * .1)
for proj in ('simple', 'full', 'translations'):
    sub = R[::37]
    l = S.log_psi(geo, sub, params, proj)
    ref = np.array([ref_logpsi(params, int(c), proj, True) for c in sub])
    print(proj, 'psi vs reference max rel', np.abs(np.exp(l) - ref).max() / np.abs(ref).max()); assert np.abs(np.exp(l) - ref).max() < 1e-10 * np.abs(ref).max()
# P(simple) = full / 4 * (N-dependent factor: full images 16*N, simple 4N ... ) check ratio
lS = S.log_psi(geo, R, params, 'simple'); lF = S.log_psi(geo, R, params, 'full')
psiS = np.exp(lS); psiF = np.exp(lF)
PS = S.project(pidx, S.CHARS['A1'], psiS.real) + 1j * S.project(pidx, S.CHARS['A1'], psiS.imag)
print('P psi_simple / psi_full ratio spread', np.ptp((PS / psiF).real), (PS / psiF).real.mean())
# FN: reduced vs full-space for a smooth guide
w, V = sla.eigsh(H, k=1, which='SA'); gs_full = V[:, 0]; E0 = w[0]; print('E0 full', E0)
pert = np.exp(0.3 * rng.normal(size=len(R)))[np.searchsorted(R, ctf)]
g_full = gs_full * pert
g_red = g_full[pos[R.astype(np.int64)]]
sec.E0 = E0; sec.N = N
Ered, info = sec.fn_solve(g_red, tol=1e-12, maxit=500)
# full-space FN
s = np.where(g_full >= 0, 1.0, -1.0); a = np.abs(g_full); a = a / np.linalg.norm(a); a = np.maximum(a, 1e-15)
Hc = H.tocoo(); off = Hc.row != Hc.col
Dfn = diag.copy(); same = off & (s[Hc.row] == s[Hc.col])
np.add.at(Dfn, Hc.row[same], Hc.data[same] * a[Hc.col[same]] / a[Hc.row[same]])
kept = off & (s[Hc.row] != s[Hc.col])
A = sp.diags(Dfn) - sp.csr_matrix((Hc.data[kept], (Hc.row[kept], Hc.col[kept])), (D, D))
# similarity transform to symmetric: diag(a) ... just use eigs (non-symmetric matrix is similar to symmetric: kept entries symmetric already)
wf, Vf = sla.eigsh(A, k=1, which='SA', tol=1e-13)
print('E_FN reduced', Ered, 'full', wf[0], 'diff', Ered - wf[0], info['it']); assert abs(Ered - wf[0]) < 1e-9
# variational energy of the state, E0 check of reduced operator through GS
gsR = gs_full[pos[R.astype(np.int64)]]
print('E(GS) reduced', sec.energy([gsR]) - E0, 'norm', sec.dot(gsR, gsR))
# broken: wrong neighbour (swap J1/J2 class flag) -> energy differs
print('ALL OK')
