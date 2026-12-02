"""ts_known_F.py (2026-12-02): known cases + broken versions of guide mode F = sgn(M1)|B_0| max(|u|, delta) (gfmc_b2.P1Guide mode 'F').
usage: ts_known_F.py POOL_S2B_NPZ N_POOL X0_DIR N_PER_X0 OUTJSON [NSCAN NSTRESS]      (configurations: N_POOL from the pool, half random half tail dec <= -5, as ts_known_cases.py; plus N_PER_X0 from each of X0_E1_0..3.npy = importance draws for E1)
Same-path comparisons only (one-swap vs one-swap, two-swap vs two-swap): the two-swap lemma differs from the one-swap one at ~1e-10 (ts_known_cases.py), so a cross-path pair cannot meet 1e-11.
 (a) F delta=0 == E1: values (log|psi| = lnB.real + log f, sign, E_L) and rows (rate, d_FN), one-swap and two-swap(dedup, audit 2, audit_tol 1e-11)
 (b) F delta=1e6 == P0 (one-swap): rows; values: logabs - ln(delta) vs P0's logabs, signs
 (c) BROKEN F broken='sgn_u' (sgn(u) applied) at delta=0 == K (one-swap and two-swap): rows, signs of the guide;   and MUST DIFFER from F at delta=0 (and at delta=0.1): rows, sign counts
 (d) F delta=0.1 vs E1: how much the floor changes (rows), and the share of configurations with |u| < delta for delta 0.1 (per subset).
metrics as ts_known_cases.py: max |a-b| over rate and d_FN, relative to max |b|; n sign differences."""
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gfmc_b2 as G2, gfmc_aug8 as G8, pp2_lemma as PL
pool, npool, x0dir, nper, outj = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]
unpack = lambda w: (((np.asarray(w, np.uint64)[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.int8) * 2 - 1)
z = np.load(pool); rng = np.random.default_rng(12); n = len(z['x']); tail = np.nonzero(z['dec'] <= -5)[0]
idx = np.concatenate([rng.choice(n, npool // 2, replace=False), rng.choice(tail, npool - npool // 2, replace=False)]); Xp = unpack(z['x'][idx])
Xe = np.concatenate([np.load(f'{x0dir}/X0_E1_{k}.npy')[rng.choice(256, nper, replace=False)] for k in range(4)]).astype(np.int8)
NSCAN = int(sys.argv[6]) if len(sys.argv) > 6 else 4000; NSTRESS = int(sys.argv[7]) if len(sys.argv) > 7 else 40
import functools
_cache = {}
def _memo(key_fn):
    def deco(f):
        @functools.wraps(f)
        def g(self, *a, **k):
            key = key_fn(self, *a)
            if key not in _cache: _cache[key] = f(self, *a, **k)
            return _cache[key]
        return g
    return deco
# memoize the lemma passes (identical inputs -> identical outputs) so the dozen guides share them; the arithmetic that mode F changes (tails, u, floor, sgn) is recomputed per guide
G2.P1Guide._chunks = _memo(lambda self, Z, fn, nout: ('c', getattr(fn, '__name__', ''), np.ascontiguousarray(Z).tobytes()))(G2.P1Guide._chunks)
G2.P1Guide._two_pre = _memo(lambda self, s, anti, wi, bi, Y: ('t', self.precision, self.audit, np.ascontiguousarray(s).tobytes()))(G2.P1Guide._two_pre)
al, E, w = G8.m1_consts(); p0 = PL.PP2.from_rbmpp_npz(G8.PROD8); WCH = int(os.environ.get('TS_WCHUNK', 32)); TSWC = int(os.environ.get('TS_TSWC', 8)); RB = 100
# scan: |u| and sign of u over NSCAN random pool configurations and NSCAN tail ones (unbiased shares) -> stress set = configurations with u < 0 / |u| < 0.1 (the broken sgn(u) version acts only where u < 0)
def uof(Xs):
    g = G2.P1Guide(p0, al, E, w, chunk=WCH, mode='E1'); out = []
    for i in range(0, len(Xs), 64): l, EL = g.amp(Xs[i:i + 64].astype(np.float64)); out.append(1.0 + al * (EL - E))
    return np.concatenate(out)
rs = np.random.default_rng(99); i_r = rs.choice(n, NSCAN, replace=False); i_t = rs.choice(tail, NSCAN, replace=False)
Xr = unpack(z['x'][np.sort(i_r)]); Xt = unpack(z['x'][np.sort(i_t)]); ur = uof(Xr); ut = uof(Xt)
scan = dict(n_scan_each=NSCAN, random_share_absu_lt_0p1=float(np.mean(np.abs(ur) < 0.1)), random_share_u_neg=float(np.mean(ur < 0)), random_min_absu=float(np.abs(ur).min()),
            tail_share_absu_lt_0p1=float(np.mean(np.abs(ut) < 0.1)), tail_share_u_neg=float(np.mean(ut < 0)), tail_min_absu=float(np.abs(ut).min())); print('scan', scan, flush=True)
Xx = np.concatenate([np.load(f'{x0dir}/X0_E1_{k}.npy') for k in range(4)]).astype(np.int8); ux = uof(Xx); scan.update(x0E1_all_n=len(Xx), x0E1_all_share_absu_lt_0p1=float(np.mean(np.abs(ux) < 0.1)), x0E1_all_share_u_neg=float(np.mean(ux < 0)), x0E1_all_min_absu=float(np.abs(ux).min())); print('scan x0', scan, flush=True)
Xall = np.concatenate([Xr, Xt]); uall = np.concatenate([ur, ut]); neg = np.nonzero(uall < 0)[0]; small = np.nonzero(np.abs(uall) < 0.1)[0]
h = NSTRESS // 2; sel = np.unique(np.concatenate([rs.choice(neg, min(h, len(neg)), replace=False), rs.choice(small, min(h, len(small)), replace=False)])).astype(int)
if len(sel) < NSTRESS: rest = np.setdiff1d(neg, sel); sel = np.concatenate([sel, rest[:NSTRESS - len(sel)]]).astype(int)
Xs_ = Xall[sel][:NSTRESS]
X = np.concatenate([Xp, Xe, Xs_]); Xf = X.astype(np.float64); NP = len(Xp); NS = len(Xs_); assert len(X) >= int(os.environ.get('MINCONF', 300)), len(X)
TSWC = int(os.environ.get('TS_TSWC', 8)); RB = 100
one = lambda mode, **kw: G2.P1Guide(p0, al, E, w, chunk=WCH, mode=mode, **kw)
two = lambda mode, **kw: G2.P1Guide(p0, al, E, w, chunk=WCH, mode=mode, ratios='twoswap', eval_path='dedup', tswc=TSWC, audit=2, audit_tol=1e-11, **kw)
def rows(g):
    R, D = [], []
    for i in range(0, len(X), RB): r, d = g.rows(X[i:i + RB]); R.append(r); D.append(d)
    return np.concatenate(R), np.concatenate(D)
def cmp(a, b):
    (r1, d1), (r2, d2) = a, b
    return dict(n=len(X), max_rate=float(np.max(np.abs(r1 - r2))), max_rate_rel=float(np.max(np.abs(r1 - r2)) / np.max(np.abs(r2))), max_dFN=float(np.max(np.abs(d1 - d2))), max_dFN_rel=float(np.max(np.abs(d1 - d2)) / np.max(np.abs(d2))), n_rate_sign_diff=int(np.sum(np.sign(r1) != np.sign(r2))))
def vcmp(v1, v2, shift=0.0):
    return dict(max_dlogabs=float(np.max(np.abs(v1['logabs'] - shift - v2['logabs']))), max_dEL=float(np.max(np.abs(v1['EL'] - v2['EL']))), n_sign_diff=int(np.sum(v1['sign'] != v2['sign'])))
res = dict(n_conf=len(X), n_pool=NP, n_x0=len(Xe), n_stress=NS, alpha=al, E=E, scan=scan); T0 = time.time()
def log(k, v): res[k] = v; print(k, v, f'[{time.time() - T0:.0f}s]', flush=True)
# ---- values (one lemma per configuration; cheap) ----
vE1 = one('E1').values(Xf); vP0 = one('P0').values(Xf); vK = one('K').values(Xf)
u = 1.0 + al * (vE1['EL'] - E)
nu = NP + len(Xe); res['share_absu_lt_0.1_unbiased_sets'] = float(np.mean(np.abs(u[:nu]) < 0.1)); res['share_absu_lt_0.1_pool'] = float(np.mean(np.abs(u[:NP]) < 0.1)); res['share_absu_lt_0.1_x0E1'] = float(np.mean(np.abs(u[NP:nu]) < 0.1)); res['share_absu_lt_0.1_all_incl_stress'] = float(np.mean(np.abs(u) < 0.1))
res['n_absu_lt_0.1'] = int(np.sum(np.abs(u) < 0.1)); res['n_u_negative'] = int(np.sum(u < 0)); res['n_u_negative_stress'] = int(np.sum(u[nu:] < 0)); res['min_absu'] = float(np.abs(u).min()); res['share_absu_lt_0.3_all'] = float(np.mean(np.abs(u) < 0.3))
res['u_quantiles_x0E1'] = dict(zip(['q01', 'q05', 'q50', 'q95', 'q99'], [float(q) for q in np.quantile(u[NP:nu], [0.01, 0.05, 0.5, 0.95, 0.99])]))
print({k: v for k, v in res.items() if k.startswith(('share', 'n_', 'min', 'u_q'))}, flush=True)
vF0 = one('F', delta=0.0).values(Xf); log('a_values_F0_vs_E1', vcmp(vF0, vE1))
vFb = one('F', delta=1e6).values(Xf); log('b_values_F1e6_vs_P0', vcmp(vFb, vP0, shift=float(np.log(1e6))))
vFs0 = one('F', delta=0.0, broken='sgn_u').values(Xf); log('c_values_Fsgn0_vs_K', vcmp(vFs0, vK)); log('c_values_Fsgn0_vs_F0_MUST_DIFFER', vcmp(vFs0, vF0))
vF1 = one('F', delta=0.1).values(Xf); vFs1 = one('F', delta=0.1, broken='sgn_u').values(Xf); log('c_values_Fsgn0.1_vs_F0.1_MUST_DIFFER', vcmp(vFs1, vF1)); log('d_values_F0.1_vs_E1', vcmp(vF1, vE1))
# ---- rows ----
rE1 = rows(one('E1')); rP0 = rows(one('P0')); rK = rows(one('K'))
log('a_rows_oneswap_F0_vs_E1', cmp(rows(one('F', delta=0.0)), rE1))
gb = one('F', delta=1e6); log('b_rows_oneswap_F1e6_vs_P0', cmp(rows(gb), rP0))
log('c_rows_oneswap_Fsgn0_vs_K', cmp(rows(one('F', delta=0.0, broken='sgn_u')), rK)); rF0 = rows(one('F', delta=0.0)); rF1 = rows(one('F', delta=0.1))
log('c_rows_oneswap_Fsgn0_vs_F0_MUST_DIFFER', cmp(rows(one('F', delta=0.0, broken='sgn_u')), rF0)); log('c_rows_oneswap_Fsgn0.1_vs_F0.1_MUST_DIFFER', cmp(rows(one('F', delta=0.1, broken='sgn_u')), rF1)); log('d_rows_oneswap_F0.1_vs_E1', cmp(rF1, rE1))
g = one('F', delta=0.1); rows(g); st = g.stats(); log('d_share_x_absu_lt_0.1_from_rows', dict(n_x_rows=st['n_x_rows'], n_x_u_lt_delta=st['n_x_u_lt_delta'], min_abs_u=st['min_abs_u']))
# ---- production path: two-swap, dedup, guard 2 @ 1e-11 (same-path pairs) ----
gE = two('E1'); rE1t = rows(gE); gF = two('F', delta=0.0); rF0t = rows(gF); log('a_rows_twoswap_F0_vs_E1', cmp(rF0t, rE1t)); log('a_twoswap_guard_F0', {k: gF.stats()[k] for k in ('n_audit_evals', 'n_fallback_walkers', 'max_audit_err')})
gK = two('K'); rKt = rows(gK); gS = two('F', delta=0.0, broken='sgn_u'); rSt = rows(gS); log('c_rows_twoswap_Fsgn0_vs_K', cmp(rSt, rKt)); log('c_rows_twoswap_Fsgn0_vs_F0_MUST_DIFFER', cmp(rSt, rF0t))
log('b_rows_twoswap_F1e6_vs_P0_oneswap_(cross-path, lemma 1e-10 expected)', cmp(rows(two('F', delta=1e6)), rP0)); log('d_rows_twoswap_F0.1_vs_E1_twoswap', cmp(rows(two('F', delta=0.1)), rE1t))
json.dump(res, open(outj, 'w'), indent=1, default=float); print('wrote', outj, f'[{time.time() - T0:.0f}s]')
