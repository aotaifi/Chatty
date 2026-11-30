"""ej_check_eb.py: known cases of the Eb arms (STORAGE_PROBLEM.md 'BOTH FACTORS ON THE BASE AS THE GUIDE (Eb)' (ii)).  usage: ej_check_eb.py POOL_S2B_NPZ NCONF OUTJSON
(a) EB0 (c = 0) == E1 (values: sign, log|psi|; rows: rate, d_FN)   (b) EB4 with alpha = 0 (broken 'alpha_zero') == EJ4   (c) broken: EB4 at M1's alpha differs from E1 and from EJ4 (both factors act); EB13/EB4 c-scaling of add vs EJ."""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gfmc_b2 as G2, gfmc_aug8 as G8, pp2_lemma as PL
pool, nconf, outj = sys.argv[1], int(sys.argv[2]), sys.argv[3]
unpack = lambda w: (((np.asarray(w, np.uint64)[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.int8) * 2 - 1)
z = np.load(pool); rng = np.random.default_rng(6); n = len(z['x']); tail = np.nonzero(z['dec'] <= -5)[0]
idx = np.concatenate([rng.choice(n, nconf // 2, replace=False), rng.choice(tail, nconf - nconf // 2, replace=False)]); X = unpack(z['x'][idx]); Xf = X.astype(np.float64)
al, E, w = G8.m1_consts(); p0 = PL.PP2.from_rbmpp_npz(G8.PROD8); WCH = int(os.environ.get('S1_WCHUNK', 32))
mk = lambda **kw: G2.P1Guide(p0, al, E, w, chunk=WCH, **kw)
def cmp(g1, g2):
    v1, v2 = g1.values(Xf), g2.values(Xf); r1, d1 = g1.rows(X); r2, d2 = g2.rows(X)
    return dict(max_dlogabs=float(np.max(np.abs(v1['logabs'] - v2['logabs']))), n_sign_diff=int(np.sum(v1['sign'] != v2['sign'])), max_rate=float(np.max(np.abs(r1 - r2))), max_rate_rel_to_max=float(np.max(np.abs(r1 - r2)) / np.max(np.abs(r2))),
                max_dFN=float(np.max(np.abs(d1 - d2))), max_dFN_rel=float(np.max(np.abs(d1 - d2) / np.abs(d2))), n_rows=int(len(X)))
res = {}
res['a_EB0_vs_E1'] = cmp(mk(mode='EB0'), mk(mode='E1')); print('(a)', res['a_EB0_vs_E1'], flush=True)
res['b_EB4_alpha0_vs_EJ4'] = cmp(mk(mode='EB4', broken='alpha_zero'), mk(mode='EJ4')); print('(b)', res['b_EB4_alpha0_vs_EJ4'], flush=True)
res['broken_EB4_vs_E1'] = cmp(mk(mode='EB4'), mk(mode='E1')); res['broken_EB4_vs_EJ4'] = cmp(mk(mode='EB4'), mk(mode='EJ4')); print('broken', res['broken_EB4_vs_E1'], res['broken_EB4_vs_EJ4'], flush=True)
json.dump(res, open(outj, 'w'), indent=1); print('wrote', outj)
