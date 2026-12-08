#!/usr/bin/env python3
"""s3p_stats_clip_ess.py RUNDIR: (b) share of the round-1 first-order gain (|d|=|alpha(E_L-E)|) carried by large-|d| rows and u_1<0 rows, beta=1 Born rows, bootstrap over chains;
(c) Kish ESS of the tempered pool under the fit weights W (Wtr/Who, FN-mixed |B_0|^2|u_1|), W/|u_1| (Born-like), and under the pool's own Born weights (s1_weights.fn_weights with c1=0).
Writes RUNDIR/pool/stats_clip_ess.json.  No target clip and no W cap exist in the pipeline (see RESULT_clip_ess.md)."""
import sys, json, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s1_weights as SW
R = sys.argv[1]; P = np.load(f'{R}/pool/rows.npz'); T = np.load(f'{R}/targets/out/rows.npz'); Wz = np.load(f'{R}/pool/weights.npz'); C = json.load(open(f'{R}/inputs/consts.json'))
alpha, E = C['alpha'], C['E']; out = {}
out['alignment'] = dict(words_equal=bool(np.array_equal(P['words'], T['words'])), EL_equal=bool(np.array_equal(P['EL'], T['EL'])), beta_equal=bool(np.array_equal(P['beta'], T['beta'])), chain_equal=bool(np.array_equal(P['chain'], T['chain'])),
                        ho_equal_weights=bool(np.array_equal(P['ho'], Wz['ho'])), n=int(len(P['words'])), alpha_consts_vs_rows=float(abs(P['alpha'] - alpha)), E_consts_vs_rows=float(abs(P['E1'] - E)))
assert all(v for k, v in out['alignment'].items() if k.endswith('equal') or k.endswith('weights'))
b1 = P['beta'] == 1.0; ch = P['chain'][b1]; el = T['EL'][b1]; elre = T['ELre'][b1]; cu, ci = np.unique(ch, return_inverse=True); G = len(cu)
out['born'] = dict(n=int(b1.sum()), n_chains=int(G), nclip_rows=int((T['nclip'] > 0).sum()))
rng = np.random.default_rng(20261208); NB = 2000
def shares(e, masks):
    """e: E_L per Born row. returns {name: (share, err, frac_rows, frac_err)} ; bootstrap over chains of ratio sum_S/sum_all"""
    q = (e - E) ** 2; qc = np.bincount(ci, q, G); res = {}
    cnt = np.bincount(ci, minlength=G).astype(float)
    mc = {k: np.bincount(ci, q * m(e), G) for k, m in masks.items()}; fc = {k: np.bincount(ci, m(e).astype(float), G) for k, m in masks.items()}
    idx = rng.integers(0, G, (NB, G)); den = qc[idx].sum(1); nn = cnt[idx].sum(1)
    for k in masks:
        s = mc[k].sum() / qc.sum(); sb = mc[k][idx].sum(1) / den; f = fc[k].sum() / cnt.sum(); fb = fc[k][idx].sum(1) / nn
        res[k] = dict(share=float(s), err=float(sb.std(ddof=1)), frac_rows=float(f), frac_rows_err=float(fb.std(ddof=1)), n_rows=int(fc[k].sum()))
    return res
d_of = lambda e: alpha * (e - E)
masks = {f'abs_d>{t}': (lambda e, t=t: np.abs(d_of(e)) > t) for t in (0.1, 0.3, 0.5, 1.0, 2.0)}
masks['u1<0 (d<-1)'] = lambda e: 1.0 + d_of(e) < 0
masks['abs_d>1.0 (grad-norm clip value, NOT a target clip)'] = masks['abs_d>1.0']; del masks['abs_d>1.0']
out['share_EL_realguide'] = shares(el, masks)
out['share_ELre_check'] = shares(elre, {k: v for k, v in masks.items() if k in ('abs_d>0.3', 'abs_d>1.0 (grad-norm clip value, NOT a target clip)', 'u1<0 (d<-1)')})
q = (el - E) ** 2; d = d_of(el)
out['born']['var_EL'] = float(np.var(el)); out['born']['mean_EL'] = float(el.mean()); out['born']['E_const'] = E; out['born']['gain_first_order_|alpha|Var(EL)'] = float(abs(alpha) * np.mean(q))
out['born']['abs_d_quantiles'] = {str(p): float(np.quantile(np.abs(d), p)) for p in (0.5, 0.9, 0.99, 0.999, 0.9999)}; out['born']['abs_d_max'] = float(np.abs(d).max()); out['born']['min_u1'] = float((1 + d).min())
# (c) ESS
ess = lambda w: float(w.sum() ** 2 / (w ** 2).sum()) if (w > 0).any() else 0.0
ho = P['ho']; beta = P['beta']; u = np.exp(P['c1']); Wtr, Who = Wz['Wtr'], Wz['Who']
def table(Wt, Wh):
    r = {}
    for nm, m in (('all_beta', np.ones(len(ho), bool)), ('beta=1', beta == 1.0), ('beta=0.5', beta == 0.5)):
        r[nm] = dict(train=dict(n=int((m & ~ho).sum()), ess=ess(Wt[m & ~ho]), mass=float(Wt[m & ~ho].sum())), heldout=dict(n=int((m & ho).sum()), ess=ess(Wh[m & ho]), mass=float(Wh[m & ho].sum())))
    return r
out['ess_fit_W_FNmixed_|B0|^2|u1|'] = table(Wtr, Wh=Who)
out['ess_W_over_|u1|_Born_like'] = table(Wtr / u, Who / u)   # s3_fit born_from_c1 divides by |u_1|; renormalised per split inside s3_fit (ESS scale-invariant)
out['ess_uniform_born_rows'] = dict(beta1_all=int((beta == 1.0).sum()), note='beta=1 draws are Born |B_0|^2-distributed (thinned MCMC), unit weights: ESS = n (autocorrelation not counted)')
# Born reweighting with the pool's own s1_weights.fn_weights and c1 = 0 (target |B_0|^2), decade masses from all beta=1 draws
dec = P['dec']; b1m = beta == 1.0; m_d = {int(k): int(v) for k, v in zip(*np.unique(dec[b1m], return_counts=True))}
args = (P['lnB'], P['rung'].astype(int), [1.0, 0.5], dec, np.zeros(len(ho)), None, P['src'], m_d)
Bt, _ = SW.fn_weights(args[0], args[1], args[2], args[3], args[4], ~ho, args[6], m_d); Bh, _ = SW.fn_weights(args[0], args[1], args[2], args[3], args[4], ho, args[6], m_d)
out['ess_fn_weights_target_Born_c1=0'] = table(Bt, Bh); out['ess_fn_weights_target_Born_c1=0']['note'] = 's1_weights.fn_weights with c1=0: bulk decades (d>=-1) beta=1 draws unit weight; tail decades (<=-2) beta=1 and 0.5 rows band-uniform mixture weights x exp(2(lnB-ref)); decade masses from beta=1 counts'
out['ess_fn_weights_target_Born_c1=0']['beta=1_rows_alone_unit_weights'] = int(b1m.sum())
json.dump(out, open(f'{R}/pool/stats_clip_ess.json', 'w'), indent=1); print(json.dumps(out, indent=1))
