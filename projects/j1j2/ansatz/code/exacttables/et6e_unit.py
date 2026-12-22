"""et6e_unit.py: 4x4 known case + broken for et6e_lib.  (1) per-class vectors against brute force in the full Sz=0 space; (2) sum of all classes + diagonal = H Hb psi (sector operator products); (3) wrong-sign version fails (2)."""
import sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'symK6')); sys.path.insert(0, HERE)
import symk6lib as S, et6e_lib as E
L = 4; N = 16; geo = S.Geo(L, 0.5)
codes = np.array([c for c in range(1 << N) if bin(c).count('1') == N // 2], np.uint64); D = len(codes); pos = -np.ones(1 << N, np.int64); pos[codes.astype(np.int64)] = np.arange(D)
def img(c, perm): return sum(((c >> int(perm[s])) & 1) << s for s in range(N))
def canon_tf(c): return min(min(img(c, t), ((1 << N) - 1) ^ img(c, t)) for t in geo.TR)
ctf = np.array([canon_tf(int(c)) for c in codes], np.uint64)
R = np.unique(ctf); n = S.orbit_sizes(geo, R); indptr, idx, d0 = S.build_H(geo, R, log=lambda *a: None); sec = S.Sector(geo, R, n, indptr, idx, d0, 0.0)
rng = np.random.default_rng(3); psi = rng.normal(size=len(R)); ids = np.arange(len(R)); vfull = psi[np.searchsorted(R, ctf)]
beta = np.array([-0.19, -0.17]); coef = E.coef_table(geo, beta); cls, info = E.bond_info(geo); ncls = len(info)
print('classes', ncls, 'sizes sum', sum(i['size'] for i in info), 'expected', geo.NB * (geo.NB - 1) // 2)
out = np.zeros((len(R), ncls)); outB = np.zeros((len(R), ncls))
E.class_vectors(R, psi, ids, 0, len(R), geo.BI, geo.BJ, cls, coef, ncls, geo.tabT, geo.FULL, out, outB)
# (1) brute force per class in full space: sum over ordered pairs a != b in class of coef[a,b] * (P_a P_b psi)(s) = psi(P_b P_a s)
def swap(c, b):
    bi = (c >> geo.BI[b]) & 1; bj = (c >> geo.BJ[b]) & 1
    return c ^ ((1 << geo.BI[b]) | (1 << geo.BJ[b])) if bi != bj else c
bf = np.zeros((len(R), ncls)); bfB = np.zeros((len(R), ncls))
for k, r in enumerate(R):
    r = int(r)
    for a in range(geo.NB):
        for b in range(geo.NB):
            if a == b: continue
            s1 = swap(r, a); s2 = swap(s1, b); sw = int(s1 != r) + int(s2 != s1); v = vfull[pos[s2]]
            bf[k, cls[a, b]] += coef[a, b] * v; bfB[k, cls[a, b]] += coef[a, b] * (-1.0) ** sw * v
print('per class vs brute force: max abs', np.abs(out - bf).max(), ' scale', np.abs(bf).max(), '  broken-B', np.abs(outB - bfB).max())
assert np.abs(out - bf).max() < 1e-12 * np.abs(bf).max()
# (2) sector operator products: Hhat_i = H_i + c_i ; sum over doubles + diag0 psi = Hhat A psi
J1h, J2h = sec.J1h, sec.J2h
def Hi(i, v):
    sec.J1h = J1h if i == 0 else 0.0; sec.J2h = J2h if i == 1 else 0.0; r = sec.Hv(v) - (0 if False else 0); sec.J1h, sec.J2h = J1h, J2h
    # Hv includes the full diagonal d0: subtract the other class diagonal
    return r
# class-wise diagonal
@nb.njit if False else (lambda f: f)
def _d(): pass
import numba as nb
@nb.njit
def diag_cls(R, BI, BJ, JB, nb1, o1, o2):
    for u in range(R.shape[0]):
        c = R[u]; a1 = 0.0; a2 = 0.0
        for b in range(BI.shape[0]):
            same = ((c >> np.uint64(BI[b])) & np.uint64(1)) == ((c >> np.uint64(BJ[b])) & np.uint64(1)); v = 0.25 * JB[b] * (1.0 if same else -1.0)
            if b < nb1: a1 += v
            else: a2 += v
        o1[u] = a1; o2[u] = a2
d01 = np.empty(len(R)); d02 = np.empty(len(R)); diag_cls(R, geo.BI, geo.BJ, geo.JB, geo.NB // 2, d01, d02)
def H_i(i, v):
    sec.J1h = J1h if i == 1 else 0.0; sec.J2h = J2h if i == 2 else 0.0; off = sec.Hv(v) - sec.d0 * v; sec.J1h, sec.J2h = J1h, J2h
    return (d01 if i == 1 else d02) * v + off
nbond = geo.NB // 2; c_i = {1: 1.0 * nbond / 4, 2: 0.5 * nbond / 4}
def Hh(i, v): return H_i(i, v) + c_i[i] * v
Apsi = beta[0] * Hh(1, psi) + beta[1] * Hh(2, psi); HAp = Hh(1, Apsi) + Hh(2, Apsi)
diag0 = 0.25 * (beta[0] * 1.0 ** 2 * nbond + beta[1] * 0.25 * nbond)
dbl = HAp - diag0 * psi
print('sum of classes vs H Hb psi - diag:', np.abs(out.sum(1) - dbl).max(), ' scale', np.abs(dbl).max()); assert np.abs(out.sum(1) - dbl).max() < 1e-11 * np.abs(dbl).max()
print('BROKEN (wrong-sign exchange) sum vs H Hb psi - diag:', np.abs(outB.sum(1) - dbl).max(), ' flip-all-doubles:', np.abs(-out.sum(1) - dbl).max()); assert np.abs(outB.sum(1) - dbl).max() > 1e-3 * np.abs(dbl).max()
print('UNIT OK')
