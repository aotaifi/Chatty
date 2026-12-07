#!/usr/bin/env python3
"""s3p_build.py RUNDIR [--rows R.npz] [--consts C.json] [--n 450000] [--seed 20261204]: from the B_0 pool rows with E_L (s3p_targets.py) and B_0's constants (vmc_moments consts.json) build, in RUNDIR:
  pool/rows.npz  (copy of the row table + c1 = ln|u_1|, u_1 = 1 + alpha_1 (E_L - E_1), W weights)       pool/weights.npz (ho, Wtr, Who: M1's fit_lin_s1/weights.npz layout)
  inputs/sub450k.npz (idx into pool/rows.npz, p, ho, seed, n_target; s2_subsample.py's Poisson W-importance subsample, same algorithm and seed)      inputs/consts.json   inputs/X0_pair_{0..7}.npy + x0_info.json (s2_make_x0.py's rule)
  pool/pool_stats.json: VMC E/site and variance/site of B_0 from the Born draws, thermalisation (first fifth vs rest, E_L and 2 lnB), shares of rows with u_1 < 0 and |u_1| < 0.1, W-weight shares per decade, all-finite check.
Weights: s1_weights.fn_weights, the density |B_0|^2 |u_1| (bulk decades >= -1 from the Born draws, tail decades <= -2 from the ladder beta = 1, 0.5 with its own band-uniform mixture weights), decade masses from ALL beta = 1 draws."""
import os, sys, json, argparse, hashlib, shutil
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_weights as SW, s1_8x8_lib as S1L
import importlib.util
sp = importlib.util.spec_from_file_location('g', os.path.join(HERE, 's3p_pool_gate.py')); sys.argv_save = sys.argv; sys.argv = [sys.argv[0], '/nonexistent']; g = importlib.util.module_from_spec(sp); sp.loader.exec_module(g); sys.argv = sys.argv_save
ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('--rows', default=None); ap.add_argument('--consts', default=None); ap.add_argument('--n', type=int, default=450000); ap.add_argument('--seed', type=int, default=20261204); a = ap.parse_args()
R = a.run; rows_p = a.rows or f'{R}/targets/out/rows.npz'; cons_p = a.consts or f'{R}/consts/B0/out/consts.json'; N = 64
Z = dict(np.load(rows_p)); C = json.load(open(cons_p)); alpha, E1, w = float(C['alpha']), float(C['E']), complex(*C['w']); n = len(Z['words']); print('rows', n, 'alpha', alpha, 'E', E1, 'w', w)
assert np.isfinite(Z['EL']).all() and np.isfinite(Z['ELre']).all() and np.isfinite(Z['ELim']).all() and np.isfinite(Z['lnB']).all(), 'non-finite rows'
assert abs(w.imag) < 0.02 and abs(abs(w) - 1) < 1e-9, f'w not +-1 within 0.02 rad ({w}): the E_L (computed with w = +1) must be recomputed'
dmar = Z['margin']; print('min sign margin (w = +1)', float(dmar.min()))
u = 1.0 + alpha * (Z['EL'] - E1); c1 = np.log(np.abs(u)); ho = Z['ho'].astype(bool); rung = Z['rung'].astype(int); src = Z['src']; dec = Z['dec']; lnB = Z['lnB']
b1 = Z['beta'] == 1.0; m_d = {int(d): int(c) for d, c in zip(*np.unique(dec[b1], return_counts=True))}
Wtr, itr = SW.fn_weights(lnB, rung, [1.0, 0.5], dec, c1, ~ho, src, m_d); Who, iho = SW.fn_weights(lnB, rung, [1.0, 0.5], dec, c1, ho, src, m_d)
print('W sums', Wtr.sum(), Who.sum())
os.makedirs(f'{R}/pool', exist_ok=True); os.makedirs(f'{R}/inputs', exist_ok=True)
np.savez(f'{R}/pool/rows.npz', c1=c1, u1=u, W=np.where(ho, Who, Wtr), alpha=alpha, E1=E1, **{k: v for k, v in Z.items()}); np.savez(f'{R}/pool/weights.npz', ho=ho, Wtr=Wtr, Who=Who)
# ---- subsample (s2_subsample.py algorithm and seed)
W = np.where(ho, Who, Wtr); p = np.zeros(n); rng = np.random.default_rng(a.seed); ss = {}
for nm, m, k in (('train', ~ho, int(round(a.n * (~ho).sum() / n))), ('ho', ho, int(round(a.n * ho.sum() / n)))):
    ww = W[m]; lo, hi = 0.0, 1e12
    for _ in range(200):
        lam = 0.5 * (lo + hi); e = np.minimum(1.0, lam * ww).sum(); lo, hi = (lam, hi) if e < k else (lo, lam)
    p[m] = np.minimum(1.0, lam * ww)
keep = rng.random(n) < p; idx = np.nonzero(keep)[0]
for nm, m in (('train', ~ho), ('ho', ho)):
    q = keep & m; wh = W[q] / p[q]; ss[nm] = dict(kept=int(q.sum()), of=int(m.sum()), ht_weight=float(wh.sum()), kish_ess=float(wh.sum() ** 2 / (wh ** 2).sum()), n_p1=int((p[q] >= 1).sum())); print(nm, ss[nm])
np.savez(f'{R}/inputs/sub450k.npz', idx=idx, p=p[idx], ho=ho[idx], seed=a.seed, n_target=a.n); print('subsample rows', len(idx), 'seed', a.seed)
json.dump(dict(alpha=alpha, E=E1, w=C['w'], source=cons_p, params=C.get('params'), note='alpha_1, E_1, w of B_0 = rb8_prod params_00100 (vmc_moments.py, pooled over seeds)'), open(f'{R}/inputs/consts.json', 'w'), indent=1)
# ---- X0 pairs: 8 x 256 Born bulk rows (src 1), without replacement, disjoint, excluding the start words of M1's chains (r8x8_stage1 / exp1_r2)
import glob
used = set()
for f in glob.glob('/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/ts/inputs/X0_*.npy') + glob.glob('/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_exp1_r2/inputs/X0_pair_*.npy') + glob.glob('/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/x0/*.npy'):
    X = np.load(f).astype(np.int64)
    if X.ndim == 2 and X.shape[1] == 64: used.update(((X > 0).astype(np.uint64) << np.arange(64, dtype=np.uint64)[None]).sum(1).astype(np.uint64).tolist())
ids = np.nonzero(src == 1)[0]; wa = Z['words'][ids]; ok = np.array([int(x) not in used for x in wa]); ids = ids[ok]; rg = np.random.default_rng(a.seed); sel = rg.choice(ids, 8 * 256, replace=False); info = {}
for k in range(8):
    X = S1L.unpack_words(Z['words'][np.sort(sel[k * 256:(k + 1) * 256])]).astype(np.int8); assert X.shape == (256, 64) and (X.sum(1) == 0).all()
    np.save(f'{R}/inputs/X0_pair_{k}.npy', X); info[f'pair_{k}'] = hashlib.sha256(X.tobytes()).hexdigest()[:16]
info['distinct_total'] = int(len(np.unique(Z['words'][np.sort(sel)]))); info['n_previous_words_excluded'] = len(used); json.dump(info, open(f'{R}/inputs/x0_info.json', 'w'), indent=1); print(info)
# ---- statistics of the Born draws (rung 0 = all beta = 1 rows)
st = {}; B = np.nonzero(b1)[0]; tk = Z['task'][B]; E_re = Z['ELre'][B]; E_im = Z['ELim'][B]; tasks = np.unique(tk); G = len(tasks)
def jk(f):
    full = f(np.ones(len(B), bool)); parts = np.array([f(tk != t) for t in tasks]); return float(full), float(np.sqrt((G - 1) / G * np.sum((parts - parts.mean()) ** 2)))
E, Ee = jk(lambda m: E_re[m].mean()); V, Ve = jk(lambda m: E_re[m].var()); Vc, Vce = jk(lambda m: ((E_re[m] - E_re[m].mean()) ** 2 + E_im[m] ** 2).mean())
EG, EGe = jk(lambda m: Z['EL'][B][m].mean()); VG, VGe = jk(lambda m: Z['EL'][B][m].var())
st['born'] = dict(n=int(len(B)), E_site=E / N, E_site_err=Ee / N, var_site_ReEL=V / N, var_site_err=Ve / N, var_site_abs2=Vc / N, var_site_abs2_err=Vce / N, E_site_realguide=EG / N, E_site_realguide_err=EGe / N, var_site_realguide=VG / N, var_site_realguide_err=VGe / N,
                  mean_ImEL_site=float(E_im.mean() / N), train_json_step100=dict(E=-0.498182, var=0.00264), consts_E_site=E1 / N)
if 'E' in C and isinstance(C.get('err'), dict): pass
# thermalisation: series in time order (tblock) per chain, beta = 1 rows
ch = Z['chain'][B]; tb = Z['tblock'][B]; cu = np.unique(ch); T = int(tb.max()) + 1; ci = np.searchsorted(cu, ch); st['thermalisation'] = {}
for nm, v in (('2lnB', 2.0 * lnB[B]), ('E_L_re', E_re), ('E_L_realguide', Z['EL'][B])):
    ser = np.full((T, len(cu)), np.nan); ser[tb, ci] = v
    if np.isnan(ser).any(): st['thermalisation'][nm] = 'incomplete'; continue
    st['thermalisation'][nm] = g.flat_test(ser); r = st['thermalisation'][nm]; print(f'thermalisation {nm}: first fifth minus rest {r["first_minus_rest"]:.4g} +- {r["err"]:.2g} (z {r["z"]:.2f}); slope z {r["slope_z"]:.2f}; fifths {np.round(r["fifths"], 4)}')
# shares of rows with u_1 < 0 and |u_1| < 0.1
def sh(m, wgt=None):
    wgt = np.ones(m.shape[0]) if wgt is None else wgt; return dict(u_neg=float(np.sum(wgt * (u[m] < 0)) / wgt.sum()) if False else None)
def shares(mask, wgt=None):
    uu = u[mask]; ww = np.ones(len(uu)) if wgt is None else wgt[mask]; ww = ww / ww.sum(); return dict(n=int(mask.sum()), u_neg=float((ww * (uu < 0)).sum()), abs_u_lt_0p1=float((ww * (np.abs(uu) < 0.1)).sum()), u_neg_or_small=float((ww * ((uu < 0) | (np.abs(uu) < 0.1))).sum()))
ht = np.zeros(n); ht[idx] = W[idx] / p[idx]; km = np.zeros(n, bool); km[idx] = True
st['u1_shares'] = dict(born_unweighted=shares(b1), all_pool_rows_unweighted=shares(np.ones(n, bool)), bulk_decades_ge_m1=shares(src == 1), W_weighted_subsample_HT=shares(km, ht), W_weighted_all_rows=shares(np.ones(n, bool), W))
D0 = np.concatenate([S1L.D0_of(S1L.unpack_words(Z['words'][i:i + 50000]).astype(np.float64)) for i in range(0, n, 50000)]); neg = u < 0; gt = Z['EL'] > D0
def bw(mask, wgt=None):
    ww = np.ones(mask.sum()) if wgt is None else wgt[mask]; ww = ww / ww.sum(); a_, b_ = neg[mask], gt[mask]
    return dict(n=int(mask.sum()), u1_neg=float((ww * a_).sum()), EL_gt_Hxx=float((ww * b_).sum()), both=float((ww * (a_ & b_)).sum()), u1_neg_only=float((ww * (a_ & ~b_)).sum()), EL_gt_Hxx_only=float((ww * (b_ & ~a_)).sum()))
st['born_weight_EL_vs_Hxx'] = dict(born_beta1_rows=bw(b1), all_pool_rows=bw(np.ones(n, bool)), W_weighted_all_rows=bw(np.ones(n, bool), W), note='beta=1 draws are |B_0|^2-distributed, so their plain fraction is the Born weight; H_xx = diag(x) = s1_8x8_lib.D0_of; E_L = real-guide EL')
st['u1_summary'] = dict(alpha_1=alpha, E_1=E1, w=C['w'], u_min_born=float(u[b1].min()), u_max_born=float(u[b1].max()), median_u_born=float(np.median(u[b1])))
st['W_decade_share'] = {str(d): dict(train=itr[d]['share'], ho=iho.get(d, {}).get('share')) for d in sorted(itr)}; st['subsample'] = ss; st['all_rows_finite'] = True; st['n_rows'] = n
json.dump(st, open(f'{R}/pool/pool_stats.json', 'w'), indent=1, default=float); print(json.dumps({k: st[k] for k in ('born', 'u1_shares', 'u1_summary', 'born_weight_EL_vs_Hxx')}, indent=1, default=float)); print('S3P_BUILD DONE')
