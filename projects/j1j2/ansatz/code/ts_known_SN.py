"""ts_known_SN.py (2026-12-02): known cases + broken version of guide mode SN = sgn(M1) sgn(u) |B_0| (gfmc_b2.P1Guide mode 'SN'), u = 1 + alpha (E_L[g] - E).
usage: ts_known_SN.py POOL_S2B_NPZ N_POOL X0_DIR N_PER_X0 OUTJSON [NSCAN NSTRESS]   (configurations as ts_known_F.py: N_POOL from the pool (half random, half tail dec <= -5), N_PER_X0 from each X0_E1_0..3.npy, NSTRESS configurations with u < 0 from a scan)
Every configuration X is classified by u at x and at EVERY one-swap endpoint y_b (E_L[g] from the one-swap lemma): POS = u(x) > 0 and u(y_b) > 0 for all anti-aligned bonds b (rare in the pool: ~1.6% of random/tail pool configurations, so X0 importance draws are included); NEG = u(x) < 0 or some u(y_b) < 0.
RATIOS: every comparison is also made on the raw guide ratios rr = psi(y_b)/psi(x) (captured from finish()), per element (config, bond), with the element mask u(x) > 0 and u(y_b) > 0: the 'SN ratios equal the P0 ratios' statement, which uses far more elements than the strict POS configurations.
Same-path comparisons only (one-swap vs one-swap; the two-swap lemma differs from the one-swap one at ~1e-10, so two-swap vs one-swap pairs are reported, not held to 1e-12).
 (a) strict POS configurations: SN rows (rate, d_FN) == P0 rows, one-swap, bar 1e-12 relative to the max entry; AND on every ratio element with u(x) > 0 and u(y) > 0 (any configuration): rr_SN == rr_P0 elementwise, rel <= 1e-12; two-swap SN vs one-swap P0 reported (cross-path)
 (b) BROKEN SN broken='no_sgn_u' (the sgn(u) factor dropped) == P0 EXACTLY on ALL configurations (rows, values: logabs, sign), one-swap; two-swap broken vs two-swap P0-equivalent reported
 (c) real SN rr == rr_P0 sgn(u_y) sgn(u_x) elementwise (rel <= 1e-12) and DIFFERS from P0 on every NEG configuration (row-wise: each config's rate row differs by > 1e-6 relative to its own max entry) and its guide sign differs from P0's exactly where u(x) < 0;  the same difference test applied to the BROKEN version must FAIL (it is equal to P0)
metrics as ts_known_F.py: max |a-b| over rate and d_FN relative to max |b|; n sign differences."""
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gfmc_b2 as G2, gfmc_aug8 as G8, pp2_lemma as PL
pool, npool, x0dir, nper, outj = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]
unpack = lambda w: (((np.asarray(w, np.uint64)[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.int8) * 2 - 1)
z = np.load(pool); rng = np.random.default_rng(12); n = len(z['x']); tail = np.nonzero(z['dec'] <= -5)[0]
idx = np.concatenate([rng.choice(n, npool // 2, replace=False), rng.choice(tail, npool - npool // 2, replace=False)]); Xp = unpack(z['x'][idx])
Xe = np.concatenate([np.load(f'{x0dir}/X0_E1_{k}.npy')[rng.choice(256, nper, replace=False)] for k in range(4)]).astype(np.int8)
NSCAN = int(sys.argv[6]) if len(sys.argv) > 6 else 150; NSTRESS = int(sys.argv[7]) if len(sys.argv) > 7 else 40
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
# memoize the lemma passes (identical inputs -> identical outputs) so the guides share them; what mode SN changes (u, sgn(u), the ratios) is recomputed per guide
G2.P1Guide._chunks = _memo(lambda self, Z, fn, nout: ('c', getattr(fn, '__name__', ''), np.ascontiguousarray(Z).tobytes()))(G2.P1Guide._chunks)
G2.P1Guide._two_pre = _memo(lambda self, s, anti, wi, bi, Y: ('t', self.precision, self.audit, np.ascontiguousarray(s).tobytes()))(G2.P1Guide._two_pre)
al, E, w = G8.m1_consts(); p0 = PL.PP2.from_rbmpp_npz(G8.PROD8); WCH = int(os.environ.get('TS_WCHUNK', 32)); TSWC = int(os.environ.get('TS_TSWC', 8)); RB = 64      # RB = the classification batch (64) so that classify() and rows() share the memoized lemma passes


class Rec(G2.P1Guide):
    """captures the raw ratios rr = psi(y_b)/psi(x) and their (config, bond) index from the finish() call of rows()"""
    def finish(self, X, anti, wi, bi, rr):
        self.last = (wi.copy(), bi.copy(), np.array(rr)); return super().finish(X, anti, wi, bi, rr)


one = lambda mode, **kw: Rec(p0, al, E, w, chunk=WCH, mode=mode, **kw)
two = lambda mode, **kw: Rec(p0, al, E, w, chunk=WCH, mode=mode, ratios='twoswap', eval_path='dedup', tswc=TSWC, audit=2, audit_tol=1e-11, **kw)
gE = one('E1')                                                          # E_L[g] (real, of g = sgn(M1)|B_0|): the u of every mode with a step factor
def u_xy(Xs):
    """u at x (B,) and at each one-swap endpoint (flat, in np.nonzero(anti) order = rows() order) for a batch, from E1's amp (same E_L[g] as SN)."""
    s = Xs.astype(np.float64); anti = Xs[:, gE.BI] != Xs[:, gE.BJ]; wi, bi = np.nonzero(anti); Y = s[wi].copy(); q = np.arange(len(wi))
    Y[q, gE.BI[bi]] = s[wi, gE.BJ[bi]]; Y[q, gE.BJ[bi]] = s[wi, gE.BI[bi]]
    l, EL = gE.amp(np.concatenate([s, Y])); B = len(s); return 1.0 + al * (EL[:B] - E), 1.0 + al * (EL[B:] - E), wi
def classify(Xs):
    """-> strict POS (B,), u(x) < 0 (B,), ux (B,), and flat per-element arrays W (global config index), UY"""
    UX, UYs, Ws, pos = [], [], [], []
    for i in range(0, len(Xs), RB):
        a, b, wi = u_xy(Xs[i:i + RB]); B = len(a); minuy = np.full(B, np.inf); np.minimum.at(minuy, wi, b)
        pos.append((a > 0) & (minuy > 0)); UX.append(a); UYs.append(b); Ws.append(wi + i)
    ux = np.concatenate(UX); return np.concatenate(pos), ux < 0, ux, np.concatenate(Ws), np.concatenate(UYs)
# scan for u < 0 stress configurations (random + tail pool configurations)
rs = np.random.default_rng(99); i_r = rs.choice(n, NSCAN, replace=False); i_t = rs.choice(tail, NSCAN, replace=False)
Xr = unpack(z['x'][np.sort(i_r)]); Xt = unpack(z['x'][np.sort(i_t)]); Xall = np.concatenate([Xr, Xt])
posA, negxA, uxA, _, _ = classify(Xall); negA = ~posA
scan = dict(n_scan_each=NSCAN, share_u_neg_at_x=float(np.mean(negxA)), share_NEG_class=float(np.mean(negA)), share_POS_class=float(np.mean(posA))); print('scan', scan, flush=True)
negidx = np.nonzero(negxA)[0]; sel = rs.choice(negidx, min(NSTRESS, len(negidx)), replace=False); Xs_ = Xall[sel]        # stress = configurations with u(x) < 0
X = np.concatenate([Xp, Xe, Xs_]); Xf = X.astype(np.float64); NP = len(Xp); NS = len(Xs_)
pos, negx, ux, W, UY = classify(X); neg = ~pos; UXW = ux[W]; MASK = (UXW > 0) & (UY > 0); SGN = np.where(UY >= 0, 1.0, -1.0) * np.where(UXW >= 0, 1.0, -1.0)
res = dict(n_conf=len(X), n_pool=NP, n_x0=len(Xe), n_stress=NS, alpha=al, E=E, scan=scan, n_POS=int(pos.sum()), n_NEG=int(neg.sum()), n_u_neg_at_x=int(negx.sum()), n_NEG_with_u_pos_at_x=int((neg & ~negx).sum()), n_exact_zero_u=int(np.sum(ux == 0.0) + np.sum(UY == 0.0)),
           n_ratio_elements=int(len(W)), n_ratio_mask_both_pos=int(MASK.sum()), n_ratio_sign_flipped_by_u=int(np.sum(SGN < 0)), min_abs_u=float(min(np.abs(ux).min(), np.abs(UY).min())))
assert MASK.sum() >= int(os.environ.get('MINMASK', 1000)) and (SGN < 0).sum() >= int(os.environ.get('MINFLIP', 100)), (MASK.sum(), (SGN < 0).sum())
T0 = time.time()
def log(k, v): res[k] = v; print(k, v, f'[{time.time() - T0:.0f}s]', flush=True)
print({k: v for k, v in res.items() if k.startswith('n_')}, flush=True)
def rows(g):
    R, D, RR = [], [], []
    for i in range(0, len(X), RB): r, d = g.rows(X[i:i + RB]); R.append(r); D.append(d); RR.append(g.last[2] if g.mode != 'P0' or True else None)
    return np.concatenate(R), np.concatenate(D), np.concatenate(RR)
def cmp(a, b):
    (r1, d1), (r2, d2) = a[:2], b[:2]
    return dict(n=len(r1), max_rate=float(np.max(np.abs(r1 - r2))), max_rate_rel=float(np.max(np.abs(r1 - r2)) / np.max(np.abs(r2))), max_dFN=float(np.max(np.abs(d1 - d2))), max_dFN_rel=float(np.max(np.abs(d1 - d2)) / np.max(np.abs(d2))), n_rate_sign_diff=int(np.sum(np.sign(r1) != np.sign(r2))))
def rcmp(a, b, m=None):
    """elementwise ratios (a[2], b[2]) on mask m: max relative difference per element (max_ratio_rel: dominated by tiny-|ratio| elements where the lemma's cancellation shows) and relative to the largest |ratio| of the same configuration
    (max_ratio_relcfg: the scale on which a ratio enters the rate and d_FN), and sign differences"""
    x, y = a[2], b[2]; m = np.ones(len(x), bool) if m is None else m
    cmax = np.zeros(len(X)); np.maximum.at(cmax, W, np.abs(y))
    return dict(n=int(m.sum()), max_ratio_rel=float(np.max(np.abs(x[m] - y[m]) / np.abs(y[m]))), max_ratio_relcfg=float(np.max(np.abs(x[m] - y[m]) / cmax[W][m])), n_ratio_sign_diff=int(np.sum(np.sign(x[m]) != np.sign(y[m]))))
def rowdiff(a, b):
    (r1, d1), (r2, d2) = a[:2], b[:2]; m = np.maximum(np.max(np.abs(r2), 1), 1e-300)
    return np.maximum(np.max(np.abs(r1 - r2), 1) / m, np.abs(d1 - d2) / np.maximum(np.abs(d2), 1e-300))
def vcmp(v1, v2):
    return dict(max_dlogabs=float(np.max(np.abs(v1['logabs'] - v2['logabs']))), n_sign_diff=int(np.sum(v1['sign'] != v2['sign'])))
# ---- values ----
vP0 = one('P0').values(Xf); vSN = one('SN').values(Xf); vSb = one('SN', broken='no_sgn_u').values(Xf)
log('b_values_SNbroken_vs_P0_ALL', vcmp(vSb, vP0)); log('c_values_SN_vs_P0_ALL', dict(vcmp(vSN, vP0), n_u_neg_at_x=int(negx.sum()), sign_diff_exactly_on_u_neg=bool(np.array_equal(vSN['sign'] != vP0['sign'], negx))))
log('a_values_SN_vs_P0_POS', vcmp({k: v[pos] for k, v in vSN.items() if k in ('logabs', 'sign')}, {k: v[pos] for k, v in vP0.items() if k in ('logabs', 'sign')}))
# ---- rows and ratios, one-swap ----
rP0 = rows(one('P0')); rSN = rows(one('SN')); rSb = rows(one('SN', broken='no_sgn_u'))
sub = lambda r, m: (r[0][m], r[1][m])
log('a_rows_oneswap_SN_vs_P0_POS', cmp(sub(rSN, pos), sub(rP0, pos)))
log('a_ratios_oneswap_SN_vs_P0_bothpos', rcmp(rSN, rP0, MASK))
log('b_rows_oneswap_SNbroken_vs_P0_ALL', cmp(rSb, rP0)); log('b_ratios_oneswap_SNbroken_vs_P0_ALL', rcmp(rSb, rP0))
x = rSN[2] / rP0[2]; cm = np.zeros(len(X)); np.maximum.at(cm, W, np.abs(rP0[2])); log('c_ratio_formula_oneswap', dict(n=len(x), max_dev_from_sgn_factor=float(np.max(np.abs(x - SGN))), max_dev_relcfg=float(np.max(np.abs(rSN[2] - rP0[2] * SGN) / cm[W])), n_flipped=int(np.sum(SGN < 0))))
dd = rowdiff(rSN, rP0); ddb = rowdiff(rSb, rP0)
log('c_rows_oneswap_SN_vs_P0_NEG', dict(n=int(neg.sum()), min_config_rowdiff=float(dd[neg].min()), n_configs_equal_to_P0=int(np.sum(dd[neg] <= 1e-6)), max_rowdiff_POS=float(dd[pos].max()) if pos.any() else None))
log('c_rows_oneswap_SNbroken_vs_P0_NEG_MUST_BE_EQUAL', dict(n=int(neg.sum()), min_config_rowdiff=float(ddb[neg].min()), max_config_rowdiff=float(ddb[neg].max()), n_configs_equal_to_P0=int(np.sum(ddb[neg] <= 1e-6))))
# ---- production path: two-swap, dedup, guard 2 @ 1e-11 (cross-path to one-swap P0: lemma agreement ~1e-10) ----
gS = two('SN'); rSNt = rows(gS); gb = two('SN', broken='no_sgn_u'); rSbt = rows(gb)
log('a_ratios_twoswap_SN_vs_P0_oneswap_bothpos_(cross-path, lemma 1e-10 expected)', rcmp(rSNt, rP0, MASK))
log('b_ratios_twoswap_SNbroken_vs_P0_oneswap_ALL_(cross-path)', rcmp(rSbt, rP0))
log('c_rows_twoswap_SN_vs_oneswap_SN_ALL_(same mode, path)', dict(cmp(rSNt, rSN), **rcmp(rSNt, rSN)))
ddt = rowdiff(rSNt, rP0); log('c_rows_twoswap_SN_vs_P0_NEG', dict(n=int(neg.sum()), min_config_rowdiff=float(ddt[neg].min()), n_configs_equal_to_P0=int(np.sum(ddt[neg] <= 1e-6))))
log('twoswap_guard_SN', {k: gS.stats()[k] for k in ('n_audit_evals', 'n_fallback_walkers', 'max_audit_err', 'n_x_rows', 'n_x_u_neg', 'min_abs_u')})
json.dump(res, open(outj, 'w'), indent=1, default=float); print('wrote', outj, f'[{time.time() - T0:.0f}s]')
