#!/usr/bin/env python3
"""u_flip_8x8.py: 8x8 distribution of |u| on rows with u<0 (STORAGE_PROBLEM.md '8x8 |u| ON FLIPPED ROWS: REGISTERED').
u = 1 + alpha (E_L[B_0] - E), B_0 = rb8_prod, sign sgn(M1). CPU numpy reads of the S1 pool (stage1/S1/targets, fit_lin_s1/weights.npz); no walker run.
Weightings (all on the same 1.32M rows):
  BORN   : |B_0|^2.  Exact Born draws = bulk rows (src 1, beta=1 thinned MCMC of pool_x) + tail rows on rung 0 (beta=1 = pool_x draws in decades -2..-9): equal weights.
  BORN_W : pool weights W / |u|  (W is the FN-mixed density |B_0|^2|u| of s1_weights.py; /|u| gives |B_0|^2), train and held-out separately.
  K      : |B_0|^2 u^2  (Born weight times u^2).
  POOLW  : W as stored (density |B_0|^2 |u|); its u<0 sum is the 6.6e-5 of flipreach.py.
usage: python3 u_flip_8x8.py [OUTDIR]"""
import sys, os, json
import numpy as np
S1 = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1'; T = f'{S1}/targets'
OUT = sys.argv[1] if len(sys.argv) > 1 else '/scratch/a/A.Otaifi/j1j2_runs/u_flip_8x8'
CUTS = [0.1, 0.3, 1.0]


def shares(u, w, mask=None):
    """weight share of the u<0 rows with |u| < cuts / >= 1, plus P(u<0), P(|u|<0.1 overall)"""
    w = w / w.sum(); neg = u < 0; wn = w[neg].sum(); a = np.abs(u[neg]); wn_ = w[neg]
    r = dict(frac_neg_weight=float(wn), n_neg=int(neg.sum()))
    for c in CUTS: r[f'lt_{c}'] = float(wn_[a < c].sum() / wn)
    r['ge_1'] = float(wn_[a >= 1].sum() / wn)
    r['ess_neg'] = float(wn_.sum() ** 2 / (wn_ ** 2).sum())
    return r


def main():
    os.makedirs(OUT, exist_ok=True)
    c = json.load(open(f'{T}/meta.json')); alpha, E = c['alpha'], c['E']
    EL = np.load(f'{T}/EL.npy'); u = 1 + alpha * (EL - E); src = np.load(f'{T}/src.npy'); ch = np.load(f'{T}/chain.npy'); ho = np.load(f'{T}/ho.npy')
    z = np.load(f'{S1}/fit_lin_s1/weights.npz'); Wtr, Who = z['Wtr'], z['Who']; dec = z['dec']
    c1 = np.load(f'{T}/c1.npy'); assert np.abs(np.abs(u) - np.exp(c1)).max() < 1e-8, 'u does not reproduce c1'
    R = dict(n=int(len(u)), alpha=alpha, E=E)
    R['frac_neg_rows'] = {'all': float((u < 0).mean()), 'bulk src1': float((u[src == 1] < 0).mean()), 'tail src0': float((u[src == 0] < 0).mean()),
                          'tail rung0': float((u[(src == 0) & (ch == 0)] < 0).mean())}
    rng = np.random.default_rng(1)
    for nm, m in (('pool', np.ones(len(u), bool)), ('tail', src == 0)):
        ix = np.nonzero(m)[0]; fr = [float((u[rng.choice(ix, 4000, replace=False)] < 0).mean()) for _ in range(5)]
        R[f'frac_neg_4000_{nm}_5draws'] = fr
        R[f'frac_absu_lt_0.1_4000_{nm}'] = float((np.abs(u[rng.choice(ix, 4000, replace=False)]) < 0.1).mean())
    R['frac_absu_lt_0.1_rows'] = {'all': float((np.abs(u) < 0.1).mean()), 'tail': float((np.abs(u[src == 0]) < 0.1).mean())}
    # POOLW check: the recorded 6.6e-5
    R['POOLW_train_W_neg'] = float(Wtr[u < 0].sum()); R['POOLW_heldout_W_neg'] = float(Who[u < 0].sum())
    # BORN: exact draws
    born = (src == 1) | ((src == 0) & (ch == 0)); R['n_born_draws'] = int(born.sum())
    ub = u[born]; R['BORN'] = shares(ub, np.ones(len(ub))); R['BORN_K'] = shares(ub, ub ** 2)
    R['BORN']['frac_neg_rows'] = float((ub < 0).mean())
    # BORN_W: reweighted full pool
    for nm, W, m in (('train', Wtr, ~ho), ('heldout', Who, ho)):
        wb = np.where(m, W / np.abs(u), 0.0); wk = np.where(m, W * np.abs(u), 0.0)
        R[f'BORN_W_{nm}'] = shares(u[m], wb[m]); R[f'K_W_{nm}'] = shares(u[m], wk[m])
    # bulk only (decades >= -1, Born restricted)
    bk = src == 1; R['BULK_BORN'] = shares(u[bk], np.ones(bk.sum())); R['BULK_K'] = shares(u[bk], u[bk] ** 2)
    # u quantiles
    R['u_quantiles_born_draws'] = {str(q): float(np.quantile(ub, q)) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)}
    R['EL_born_draws_mean_sd'] = [float(EL[born].mean()), float(EL[born].std())]
    json.dump(R, open(f'{OUT}/u_flip_8x8.json', 'w'), indent=1); print(json.dumps(R, indent=1))
    # ---- figure
    sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools'); import paperstyle as ps; ps.apply()
    fig, (ax, bx) = ps.panels(2, width=3.4, height=2.2, wspace=0.45)
    edges = np.linspace(-2, 3, 101); mid = 0.5 * (edges[1:] + edges[:-1])
    h1, _ = np.histogram(ub, edges); h2, _ = np.histogram(ub, edges, weights=ub ** 2); h1 = h1 / len(ub) / np.diff(edges); h2 = h2 / (ub ** 2).sum() / np.diff(edges)
    for i, (h, lab) in enumerate(((h1, r'$|B_0|^2$'), (h2, r'$|B_0|^2u^2$'))):
        ax.step(mid, np.maximum(h, 1e-6), where='mid', color=ps.COLORS[i], lw=0.8, label=lab)
    ax.axvline(0, color=ps.GRAY, lw=0.7, ls='--'); ax.set_yscale('log'); ax.set_ylim(1e-4, 3); ax.set_xlabel('$u$'); ax.set_ylabel('density')
    # panel b: cumulative share of the u<0 weight vs |u|
    neg = ub < 0; a = np.abs(ub[neg]); xs = np.logspace(-3, 1.5, 200)
    for i, (w, lab) in enumerate(((np.ones(neg.sum()), r'$|B_0|^2$'), (ub[neg] ** 2, r'$|B_0|^2u^2$'))):
        o = np.argsort(a); cw = np.cumsum(w[o]) / w.sum(); bx.plot(xs, np.interp(xs, a[o], cw), color=ps.COLORS[i], lw=0.8)
    for cc in CUTS: bx.axvline(cc, color=ps.GRAY, lw=0.5, ls=':')
    bx.set_xscale('log'); bx.set_xlabel(r'$|u|$'); bx.set_ylabel(r'share of $u<0$ weight'); bx.set_ylim(0, 1.02)
    ps.legend_top(fig, ax); ps.tag(ax, 'a'); ps.tag(bx, 'b', x=0.04); ps.save(fig, f'{OUT}/u_flip_8x8.pdf')


if __name__ == '__main__': main()
