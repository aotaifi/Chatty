"""ts_known_cases.py (2026-12-01): known cases of the re-staged arms on the TWO-SWAP walker path (ratios twoswap, dedup, audit 2, audit_tol 1e-11, f64).  usage: ts_known_cases.py POOL_S2B_NPZ NCONF OUTJSON
(a) EJ0 two-swap rows == P0 one-swap rows   (b) EB0 two-swap == E1 one-swap   (c) EJ4/EJ13/EB4/EB13 two-swap == the same mode one-swap   (d) broken bc_swap EJ4 must differ   (e) B1: grade_pp rows with --pad_rows 32 padding == unpadded == grade_bare rows.
metric: max |a-b| over rate and d_FN, and relative to max |b|; sign differences counted on rows' rate sign pattern via values()."""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gfmc_b2 as G2, gfmc_aug8 as G8, pp2_lemma as PL, grade_pp as GP, grade_bare as GB
pool, nconf, outj = sys.argv[1], int(sys.argv[2]), sys.argv[3]
unpack = lambda w: (((np.asarray(w, np.uint64)[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.int8) * 2 - 1)
z = np.load(pool); rng = np.random.default_rng(8); n = len(z['x']); tail = np.nonzero(z['dec'] <= -5)[0]
idx = np.concatenate([rng.choice(n, nconf // 2, replace=False), rng.choice(tail, nconf - nconf // 2, replace=False)]); X = unpack(z['x'][idx])
al, E, w = G8.m1_consts(); p0 = PL.PP2.from_rbmpp_npz(G8.PROD8); WCH = int(os.environ.get('TS_WCHUNK', 256)); TSWC = int(os.environ.get('TS_TSWC', 32)); RB = 100
one = lambda mode, **kw: G2.P1Guide(p0, al, E, w, chunk=WCH, mode=mode, **kw)
two = lambda mode, **kw: G2.P1Guide(p0, al, E, w, chunk=WCH, mode=mode, ratios='twoswap', eval_path='dedup', tswc=TSWC, audit=2, audit_tol=1e-11, **kw)
def rows(g):
    R, D = [], []
    for i in range(0, len(X), RB): r, d = g.rows(X[i:i + RB]); R.append(r); D.append(d)
    return np.concatenate(R), np.concatenate(D)
def cmp(a, b):
    (r1, d1), (r2, d2) = a, b
    return dict(n=len(X), max_rate=float(np.max(np.abs(r1 - r2))), max_rate_rel=float(np.max(np.abs(r1 - r2)) / np.max(np.abs(r2))), max_dFN=float(np.max(np.abs(d1 - d2))), max_dFN_rel=float(np.max(np.abs(d1 - d2)) / np.max(np.abs(d2))),
                n_rate_sign_diff=int(np.sum(np.sign(r1) != np.sign(r2))))
res = {}; refP0 = rows(one('P0')); refE1 = rows(one('E1'))
g = two('EJ0'); res['a_EJ0_twoswap_vs_P0'] = cmp(rows(g), refP0); res['a_guard'] = g.stats() if hasattr(g, 'stats') else None; print('(a)', res['a_EJ0_twoswap_vs_P0'], flush=True)
g = two('EB0'); res['b_EB0_twoswap_vs_E1'] = cmp(rows(g), refE1); print('(b)', res['b_EB0_twoswap_vs_E1'], flush=True)
g = two('E1'); res['f_E1_twoswap_vs_oneswap'] = cmp(rows(g), refE1); print('(f)', res['f_E1_twoswap_vs_oneswap'], flush=True)
for m in ('EJ4', 'EJ13', 'EB4', 'EB13'):
    g = two(m); res['c_' + m] = cmp(rows(g), rows(one(m))); res['c_' + m]['guard'] = {k: g.stats().get(k) for k in ('n_audit_evals', 'n_fallback_walkers', 'max_audit_err')}; print('(c)', m, res['c_' + m], flush=True)
res['d_broken_bc_swap_EJ4'] = cmp(rows(two('EJ4', broken='bc_swap')), rows(one('EJ4'))); print('(d)', res['d_broken_bc_swap_EJ4'], flush=True)
TH = GB.THETA_TAIL; Xc = X
gP, _ = GP.build_guide(TH, 'cbeecc75', WCH); gB, _ = GB.build_guide('B1', WCH)
def rws(g):
    R, D = [], []
    for i in range(0, len(Xc), RB): r, d = g.rows(Xc[i:i + RB]); R.append(r); D.append(d)
    return np.concatenate(R), np.concatenate(D)
ra = rws(gP); rb = rws(gB)
_osr = PL.one_swap_ratios
def padded(params, x, dtype='f64', img_chunk=1, walker_chunk=256, _broken=False, return_logB=False):
    x = np.asarray(x); k = len(x); m = -(-k // 32) * 32
    if m != k: x = np.concatenate([x, np.repeat(x[-1:], m - k, 0)])
    o = _osr(params, x, dtype, img_chunk, walker_chunk, _broken, return_logB); return tuple(q[:k] for q in o) if return_logB else o[:k]
PL.one_swap_ratios = padded; gPp, _ = GP.build_guide(TH, 'cbeecc75', WCH); rp = rws(gPp); PL.one_swap_ratios = _osr
res['e_B1_grade_pp_vs_grade_bare'] = cmp(ra, rb); res['e_B1_pad32_vs_unpadded'] = cmp(rp, ra); print('(e)', res['e_B1_grade_pp_vs_grade_bare'], res['e_B1_pad32_vs_unpadded'], flush=True)
json.dump(res, open(outj, 'w'), indent=1, default=float); print('wrote', outj)
