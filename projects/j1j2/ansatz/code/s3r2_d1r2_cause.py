"""s3r2_d1r2_cause.py RUN_BASE OUT.json : analysis of the round-2 copy residual on stored rows (no network, no fit).
RUN_BASE = .../r8x8_poor (round2 = RUN_BASE/round2).  Reads only stored arrays.
 rows: the 450,185-row W-importance subsample (inputs/sub450k.npz idx), weights W_2 per split exactly as s3_fit.py builds them.
 a = d2* = alpha_2 (E_L[psi_1] - E_2)   (round2/targets/EL.npy, consts_r2.json);  p1 = alpha_2 (E_L[b] - E_2)  (fit_r1/targets/EL.npy, b = B_0);  v2 = a - p1.
 e = d_2 - a  (d_2 = round2/fit/out/d_all.npy).  f = 1 + d_1 (fit_r1/out/d_all.npy)."""
import sys, json, numpy as np
base = sys.argv[1].rstrip('/'); out = sys.argv[2]; R2 = base + '/round2'
SUB = np.load(f'{base}/inputs/sub450k.npz'); IDX = SUB['idx']; n = len(IDX)
ZW = np.load(f'{base}/pool/weights.npz'); Z = np.load(f'{base}/pool/rows.npz')
ho = ZW['ho'][IDX].astype(bool); assert np.array_equal(ho, SUB['ho'])
Wtr = ZW['Wtr'][IDX].astype(np.float64); Who = ZW['Who'][IDX].astype(np.float64)
c1 = np.load(f'{base}/fit_r1/targets/c1.npy', mmap_mode='r')[IDX].astype(np.float64); u1 = np.exp(c1)
Wtr = Wtr / u1 / SUB['p']; Who = Who / u1 / SUB['p']
lnrel = np.load(f'{R2}/targets/lnpsi_rel.npy'); EL2 = np.load(f'{R2}/targets/EL.npy'); ELb = np.load(f'{base}/fit_r1/targets/EL.npy')
K = json.load(open(f'{R2}/moments/consts_r2.json')); al, E2 = K['alpha'], K['E']
rw = np.exp(2.0 * (lnrel - lnrel.max())); W0tr, W0ho = Wtr / Wtr.sum(), Who / Who.sum()
Wtr = W0tr * rw; Wtr /= Wtr.sum(); Who = W0ho * rw; Who /= Who.sum()
W = np.where(ho, Who, 0.0) + np.where(~ho, Wtr, 0.0)       # each row carries its own split's weight (sums to 1 inside each split)
d1 = np.load(f'{base}/fit_r1/out/d_all.npy').astype(np.float64); d2 = np.load(f'{R2}/fit/out/d_all.npy').astype(np.float64)
f = 1 + d1; lnB = Z['lnB'][IDX]
a = al * (EL2 - E2); p1 = al * (ELb - E2); v2 = a - p1; e = d2 - a
res = dict(n=int(n), n_train=int((~ho).sum()), n_ho=int(ho.sum()), alpha2=al, E2=E2)
# ---- input consistency
res['chk'] = dict(ELb_vs_rows_npz_maxabs=float(np.abs(ELb - Z['EL'][IDX]).max()), lnrel_vs_ln_abs_f_maxabs=float(np.abs(lnrel - np.log(np.abs(f))).max()),
                  f_min_abs=float(np.abs(f).min()), n_f_neg=int((f < 0).sum()))
sp = {'train': ~ho, 'heldout': ho}
dot = lambda m, x, y: float(np.sum(W[m] * x[m] * y[m]))
nrm = lambda m, x: dot(m, x, x)
# ---- (a)
A = {}
for s, m in sp.items():
    na, n1, n2, x12 = nrm(m, a), nrm(m, p1), nrm(m, v2), dot(m, p1, v2); ne = nrm(m, e)
    o = dict(rms_a=na ** .5, rms_p1=n1 ** .5, rms_v2=n2 ** .5, rms_e=ne ** .5, rel_e=(ne / na) ** .5,
             share_p1=n1 / na, share_v2=n2 / na, share_cross=2 * x12 / na, share_sum_check=(n1 + n2 + 2 * x12) / na, corr_p1_v2=x12 / (n1 * n2) ** .5)
    ph1, ph2 = p1 / n1 ** .5, v2 / n2 ** .5
    o['e_along_p1_hat'] = dot(m, e, ph1) ** 2 / ne; o['e_along_v2_hat'] = dot(m, e, ph2) ** 2 / ne
    G = np.array([[n1, x12], [x12, n2]]); bvec = np.array([dot(m, e, p1), dot(m, e, v2)]); c = np.linalg.solve(G, bvec)
    o['e_in_span'] = float(bvec @ c) / ne; o['e_coef_on_p1_v2'] = c.tolist()
    # fit capture of each part: d2 = c_p1 p1 + c_v2 v2 + rest
    bd = np.array([dot(m, d2, p1), dot(m, d2, v2)]); cd = np.linalg.solve(G, bd); o['d2_coef_on_p1_v2'] = cd.tolist()
    o['d2_span_share_of_norm_d2'] = float(bd @ cd) / nrm(m, d2)
    # residual as share of each part (e restricted by part): rel error of fitting a within the span is e_in_span*ne; 'unexplained_by_p1_alone' etc
    o['rel_resid_if_d2_replaced_by_p1'] = (nrm(m, p1 - a) / na) ** .5      # = rms_w(v2)/rms_w(a)
    o['rel_resid_if_d2_equals_zero'] = 1.0
    A[s] = o
res['a'] = A
# ---- (b)
def share(m, sel):
    return float(np.sum(W[m & sel] * e[m & sel] ** 2) / np.sum(W[m] * e[m] ** 2))
B = {}
afa, ap = np.abs(f), lnB + lnrel
for s, m in sp.items():
    idm = np.nonzero(m)[0]; o = {}; cnt = len(idm)
    for lab, key in (('smallest_absf', afa), ('smallest_abspsi1', ap)):
        order = idm[np.argsort(key[idm])]
        for frac in (0.01, 0.001):
            k = max(1, int(round(frac * cnt))); sel = np.zeros(n, bool); sel[order[:k]] = True
            o[f'{lab}_{frac*100:g}pct'] = dict(rows=k, share_w_e2=share(m, sel), share_w=float(W[m & sel].sum() / W[m].sum()), share_rows=k / cnt,
                                                 key_max_in_set=float(key[order[k - 1]]), key_median_all=float(np.median(key[idm])))
    we2 = W * e ** 2; order = idm[np.argsort(-we2[idm])]; tot = we2[idm].sum()
    for k in (5, 20, 100): o[f'top{k}_w_e2'] = dict(share_w_e2=float(we2[order[:k]].sum() / tot), share_w=float(W[order[:k]].sum() / W[m].sum()),
                                                      min_absf=float(afa[order[:k]].min()), max_absf=float(afa[order[:k]].max()), median_rank_absf_pct=float(np.median([(afa[idm] < afa[r]).mean() * 100 for r in order[:k]])))
    o['ess_of_w_e2'] = float(tot ** 2 / np.sum(we2[idm] ** 2)); o['ess_of_w'] = float(1 / np.sum(W[idm] ** 2 / W[idm].sum() ** 2)) if False else float(W[idm].sum() ** 2 / np.sum(W[idm] ** 2))
    # share by |f| quantile bands of rows, and by band of |a|
    qs = np.quantile(afa[idm], [0.01, 0.1, 0.5, 0.9, 0.99]); o['absf_quantiles_1_10_50_90_99'] = qs.tolist()
    o['share_w_e2_absf_below_0.5'] = share(m, afa < 0.5); o['share_w_absf_below_0.5'] = float(W[m & (afa < 0.5)].sum() / W[m].sum())
    B[s] = o
res['b'] = B
# ---- (a2) orthogonalised view (p1 and v2 are ~97.7% anti-correlated: the target is a small difference of two large terms)
for s_, m in sp.items():
    ne = nrm(m, e); na = nrm(m, a); ah = a / na ** .5
    # direction orthogonal to a inside span(p1, v2): q = p1 - <p1,a>/<a,a> a
    q = p1 - dot(m, p1, a) / na * a; nq = nrm(m, q)
    ex = dict(e_along_a_hat=dot(m, e, ah) ** 2 / ne, e_coef_on_a=dot(m, e, a) / na, e_along_q_hat=dot(m, e, q) ** 2 / (ne * nq), rms_q_over_rms_a=(nq / na) ** .5,
              e_outside_span=1 - res['a'][s_]['e_in_span'])
    res['a'][s_].update(ex)
# ---- (b2) extra tails: largest |f|, smallest ln|b|, tempering rung
beta = Z['beta'][IDX]
for s_, m in sp.items():
    idm = np.nonzero(m)[0]; cnt = len(idm); o = res['b'][s_]
    for lab, key in (('largest_absf', -afa), ('smallest_lnb', lnB)):
        order = idm[np.argsort(key[idm])]
        for frac in (0.01, 0.001):
            k = max(1, int(round(frac * cnt))); sel = np.zeros(n, bool); sel[order[:k]] = True
            o[f'{lab}_{frac*100:g}pct'] = dict(rows=k, share_w_e2=share(m, sel), share_w=float(W[m & sel].sum() / W[m].sum()), key_edge=float(key[order[k - 1]]))
    o['by_beta'] = {f'{b:g}': dict(rows=int((m & (beta == b)).sum()), share_w=float(W[m & (beta == b)].sum() / W[m].sum()), share_w_e2=share(m, beta == b)) for b in np.unique(beta)}
    o['share_w_e2_outside_absf_0.85_1.2'] = share(m, (afa < 0.85) | (afa > 1.2))
# ---- known case: reconstruction, and broken versions
va = lambda m, x: float(np.sqrt(nrm(m, x)))
rec = al * (ELb - E2) + al * (EL2 - ELb)
res['known'] = dict(max_abs_rec_minus_target=float(np.abs(rec - a).max()), max_rel_rec=float(np.abs(rec - a).max() / np.abs(a).max()),
                    broken_drop_alpha_on_v2_max_abs=float(np.abs(al * (ELb - E2) + (EL2 - ELb) - a).max()),
                    broken_drop_alpha_on_v2_rel_rms=va(np.ones(n, bool) & True, (al * (ELb - E2) + (EL2 - ELb) - a)) / va(np.ones(n, bool), a),
                    broken_drop_E2_shift_max_abs=float(np.abs(al * (ELb - E2) + al * (EL2 - ELb) - (al * (EL2 - E2 + 1.0))).max()),
                    v2_over_alpha_equals_ELpsi1_minus_ELb_max_abs=float(np.abs(v2 / al - (EL2 - ELb)).max()))
# fit_result reproduction
FR = json.load(open(f'{R2}/fit/out/fit_result.json'))
res['repro'] = dict(rms_w_train=va(~ho, e), fit_rms_w_train=FR['rms_w_train'], rms_w_ho=va(ho, e), fit_rms_w_ho=FR['rms_w_ho'], rms_a_ho=va(ho, a), fit_target_ho=FR['rms_w_ho_target'],
                    eps2_ho=va(ho, e) / va(ho, a), fit_eps_k=FR['eps_k'], eps2_train=va(~ho, e) / va(~ho, a))
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps(res, indent=1))
# ---- (b3) robustness of eps_2 to the few worst rows, and the round-1 copy error ON the rows (neighbour values are not stored: see (c))
d1s = np.load(f'{base}/fit_r1/targets/target_lanczos.npy'); delta = d1 - d1s
res['b3'] = {}
for s_, m in sp.items():
    idm = np.nonzero(m)[0]; order = idm[np.argsort(-(W * e ** 2)[idm])]; o = {}
    for k in (0, 5, 20, 100):
        keep = m.copy(); keep[order[:k]] = False
        o[f'eps2_without_top{k}'] = float(np.sqrt(np.sum(W[keep] * e[keep] ** 2) / np.sum(W[keep] * a[keep] ** 2)))
    o['top5'] = [dict(row=int(r), absf=float(afa[r]), d1=float(d1[r]), d1_star=float(d1s[r]), delta=float(delta[r]), a=float(a[r]), d2=float(d2[r]), lnB=float(lnB[r]), beta=float(beta[r])) for r in order[:5]]
    o['rms_w_delta_over_rms_w_d1star'] = float(np.sqrt(nrm(m, delta) / nrm(m, d1s)))
    o['corr_w_delta_e'] = dot(m, delta, e) / (nrm(m, delta) * nrm(m, e)) ** .5
    o['corr_w_delta_v2'] = dot(m, delta, v2) / (nrm(m, delta) * nrm(m, v2)) ** .5
    res['b3'][s_] = o
json.dump(res, open(out, 'w'), indent=1)
