"""s1_weights.py (numpy only; used by s1_8x8_lib, s1_fit and the targets gate): FN-mixed training/held-out weights for the 8x8 S1 fit.
Target density pi(x) ~ |B_0(x)|^2 |u(x)| (= |g S1|, g S1 = sgn(M1) |B_0|^2 |u|, u = e^{c1}) on config space.  Two row sources joined on ONE density:
  src 1 BULK: the beta = 1 draws of pool_x/prod/out_{1..40}.npz in decades >= -1 (|B_0|^2-distributed, thinned MCMC): within a decade weight ~ |u_i| (they already carry |B_0|^2).
  src 0 TAIL: pool_s2b rows (tempered mixture beta = 1, 1/2, 1/4 of |B_0|^{2 beta}) in decades -2..-9: within a decade the pool's own band-uniform self-normalised mixture weights v_i
      (pool_fit.pool_weights: per rung exp(-2 beta lnB) normalised, rungs mixed by their ESS), times the target density e^{2 (lnB_i - lnB_ref)} |u_i|, normalised to 1 over the decade.
  Decade masses: M_d = m_d ubar_d / sum_d' m_d' ubar_d', m_d = empirical fraction of ALL pool_x beta = 1 draws (450080, 40 files) in decade d (decade = floor((2 lnB - med2lnB)/ln10), med2lnB = -67.03209),
  ubar_d = mean |u| over the beta = 1 rows of decade d (bulk rows for d >= -1, pool_s2b beta = 1 rows for d <= -2).  (pool_s2b's beta = 1 rows are exactly pool_x's beta = 1 draws of decades -2..-9: same counts.)
W is computed separately for the training rows and for the held-out rows (each normalised to 1, each from its own rows; same decade masses)."""
import numpy as np


def fn_weights(lnB, chain, betas, dec, c1, mask, src, m_d):
    """lnB, chain (rung index, 0 = beta 1), dec, c1, src (0 tail, 1 bulk): (n,) arrays of ALL rows; mask: rows used here (train or held-out); m_d: {decade: count} of pool_x beta=1 draws.
    Returns W (n,) (0 outside mask, sums to 1), info {decade: dict(share, n_rows, kish_ess, ubar, m_d)}."""
    q1 = int(np.argmin(np.abs(np.asarray(betas) - 1.0))); u = np.exp(c1); W = np.zeros(lnB.size); Md = {}; raws = {}; info = {}
    for d in sorted(set(int(x) for x in np.unique(dec))):
        md = dec == d; b1 = md & ((src == 1) | (chain == q1))
        if b1.sum() == 0 or d not in m_d: continue
        ubar = u[b1].mean(); Md[d] = m_d[d] * ubar; tm = md & mask
        if tm.sum() == 0: continue
        raw = np.zeros(lnB.size)
        if (src[md] == 1).all():                                  # bulk decade
            raw[tm] = u[tm]
        else:
            assert (src[md] == 0).all(), f'decade {d} mixes sources'
            e_ = []; parts = []
            for q, b in enumerate(betas):
                m = tm & (chain == q)
                if not m.any(): e_.append(0.0); parts.append(None); continue
                lw = -2.0 * b * lnB[m]; w = np.exp(lw - lw.max()); w /= w.sum(); parts.append((m, w)); e_.append(1.0 / np.sum(w * w))
            E = np.asarray(e_); v = np.zeros(lnB.size)
            for q, p in enumerate(parts):
                if p is not None: v[p[0]] += (E[q] / E.sum()) * p[1]
            ref = lnB[tm].max(); raw[tm] = v[tm] * np.exp(2.0 * (lnB[tm] - ref)) * u[tm]
        raw /= raw.sum(); raws[d] = raw
        info[d] = dict(n_rows=int(tm.sum()), kish_ess=float(1.0 / np.sum(raw[tm] ** 2)), ubar=float(ubar), m_d=int(m_d[d]))
    tot = sum(Md[d] for d in raws)
    for d, raw in raws.items(): W += (Md[d] / tot) * raw; info[d]['share'] = float(Md[d] / tot)
    return W / W.sum(), info
