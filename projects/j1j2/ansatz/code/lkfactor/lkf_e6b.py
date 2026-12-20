"""lkf_e6b.py DAT OUT: 6x6 first-round numbers of the TWO-STRENGTH kept factor chi = [1 + b1 (H1 - E1) + b2 (H2 - E2)] psi on the stored exact psi (fnslope_pp base.npz).
H1 = J1 part, H2 = J2 part (diagonal split recomputed from the codes; checked: H1 + H2 = H, H1 psi + H2 psi = stored H psi).  Energy optimum over (b1, b2) and the one-strength line b1 = b2.
Broken control: sign of the exchange terms flipped in H1 and H2 both."""
import sys, os, json, time, numpy as np
from numba import njit, prange
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'symK6'))
import symk6lib as S
DAT, OUT = sys.argv[1:3]; T0 = time.time(); meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5); N = geo.N; E0 = meta['E0']
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); idx = np.load(f'{DAT}/idx.npy', mmap_mode='r')
sec = S.Sector(geo, R, n, np.load(f'{DAT}/indptr.npy'), idx, np.load(f'{DAT}/d0.npy'), E0); nn = sec.n
@njit(parallel=True)
def diag_split(R, BI, BJ, JB, nb1, out1, out2):
    for u in prange(R.shape[0]):
        c = R[u]; a1 = 0.0; a2 = 0.0
        for b in range(BI.shape[0]):
            same = ((c >> np.uint64(BI[b])) & np.uint64(1)) == ((c >> np.uint64(BJ[b])) & np.uint64(1))
            v = 0.25 * JB[b] * (1.0 if same else -1.0)
            if b < nb1: a1 += v
            else: a2 += v
        out1[u] = a1; out2[u] = a2
d01 = np.empty(sec.D); d02 = np.empty(sec.D); diag_split(np.asarray(R), geo.BI, geo.BJ, geo.JB, geo.NB // 2, d01, d02)
res = dict(known=dict(diag_split_maxabs=float(np.abs(d01 + d02 - sec.d0).max())))
dot = lambda a, b: float(np.sum(nn * a * b))
psi = np.load('/scratch/a/A.Otaifi/fnslope_pp_data/base.npz')['psi']; psi = psi / np.sqrt(dot(psi, psi)); hv = np.load('/scratch/a/A.Otaifi/fnslope_pp_data/hv.npz')['gm0']
def mk(sign):
    def H(which, v):
        s1, s2 = sec.J1h, sec.J2h
        sec.J1h = s1 if which == 1 else 0.0; sec.J2h = s2 if which == 2 else 0.0
        off = sec.Hv(v) - sec.d0 * v; sec.J1h, sec.J2h = s1, s2
        return (d01 if which == 1 else d02) * v + sign * off
    return H
def study(sign, tag):
    H = mk(sign); H1p = H(1, psi); H2p = H(2, psi)
    if sign > 0: res['known']['H1psi+H2psi_vs_stored'] = float(np.abs(H1p + H2p - hv).max() / np.abs(hv).max())
    E1 = dot(psi, H1p); E2 = dot(psi, H2p); Ea = E1 + E2; k = [H1p - E1 * psi, H2p - E2 * psi]
    Hk = [[H(a, k[b - 1]) for b in (1, 2)] for a in (1, 2)]   # Hk[a-1][b-1] = H_a K_b psi
    G = np.array([[dot(k[a], k[b]) for b in range(2)] for a in range(2)])
    # <K_a psi| H |K_b psi> = <K_a|H1 K_b> + <K_a|H2 K_b>
    M = np.array([[dot(k[a], Hk[0][b]) + dot(k[a], Hk[1][b]) for b in range(2)] for a in range(2)])
    def E(b):
        b = np.asarray(b); num = Ea + 2 * (b @ G.sum(axis=0) * 0)  # placeholder replaced below
        # <chi|H|chi> = Ea<chi|chi> + <chi|(H - Ea)|chi>;  <psi|(H-Ea)|K_b> = <K|K_b> summed over a=1,2 => G.sum(rows); (H - Ea) on K_b via M - Ea G
        cc = 1 + b @ G @ b; hh = Ea * cc + 2 * (b @ G.sum(axis=0)) + b @ (M - Ea * G) @ b
        return hh / cc
    out = dict(E1=E1, E2=E2, Ea=Ea, dE_site_plain=(Ea - E0) / N)
    for tau in (0.04, 0.08, 0.16): out[f'one_strength_tau{tau}'] = (Ea - E([-tau, -tau])) / (Ea - E0)
    from scipy.optimize import minimize
    r = minimize(lambda b: E(b), [-0.15, -0.15], method='Nelder-Mead', options=dict(xatol=1e-9, fatol=1e-16, maxiter=4000))
    out['two_strength_opt'] = dict(beta=r.x.tolist(), dE_site=(r.fun - E0) / N, removed=(Ea - r.fun) / (Ea - E0))
    r1 = minimize(lambda b: E([b[0], b[0]]), [-0.15], method='Nelder-Mead', options=dict(xatol=1e-9, fatol=1e-16))
    out['one_strength_opt'] = dict(beta=float(r1.x[0]), dE_site=(r1.fun - E0) / N, removed=(Ea - r1.fun) / (Ea - E0))
    res[tag] = out; json.dump(res, open(OUT, 'w'), indent=1, default=float); print(tag, json.dumps(out), time.time() - T0, flush=True)
study(+1, 'correct_H'); study(-1, 'broken_H_wrong_exchange_sign')
res['core_s'] = time.time() - T0; json.dump(res, open(OUT, 'w'), indent=1, default=float)
