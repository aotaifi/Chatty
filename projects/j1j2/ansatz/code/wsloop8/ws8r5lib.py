"""ws8r5lib.py: pure-numpy analysis of ROUND 5 PRE-SCORE 8x8 (no numba, no pool; imported by ws8r5.py and by the known-case tests).
 blocking / bootstrap over walkers, the plain-step energy from operator moments, ridge tangent share, the greedy new-piece score.
Plain step: t = [1 + alpha (E_L - E0)] psi, e = E_L - E0, m_k = <psi|(H - E0)^k|psi>/<psi|psi>:  E[t] = E0 + (m1 + 2 alpha m2 + alpha^2 m3)/(1 + 2 alpha m1 + alpha^2 m2).
m1 = <e>, m2 = <e^2> (Born rows), m3 = <e q> with q(x) = [(H - E0)^2 psi](x)/psi(x) = (H_xx - E0) e_x + sum_b (J_b/2) [psi(y_b)/psi(x)] e(y_b)  (two-hop; y_b = x with antiparallel bond b flipped)."""
import numpy as np

K_FN = -0.4989409 * 64


def groups(gid, frac=17):
    hold = (gid % 20) >= frac; return np.where(~hold)[0], np.where(hold)[0]


# ------------------------------------------------------------------ statistics
def block_table(X, sizes=(1, 2, 4, 8, 16, 32)):
    """X (T, W): rows of W independent walkers in time order.  Error of the global mean from non-overlapping time blocks of length b (blocks x walkers are the units); b = T is the between-walker error."""
    T, Wn = X.shape; out = {}
    for b in sizes:
        if b > T: continue
        B = T // b; Xb = X[:B * b].reshape(B, b, Wn).mean(1); out[b] = float(Xb.std(ddof=1) / np.sqrt(Xb.size))
    return out


def boot_walkers(Wn, nb, seed):
    rng = np.random.default_rng(seed); return rng.integers(0, Wn, (nb, Wn))


def mean_err_var(el, nb=400, seed=1):
    """el (T, W): mean, between-walker error, blocking table, variance with walker bootstrap error, share of the single largest row in the variance sum."""
    T, Wn = el.shape; mu = float(el.mean()); wm = el.mean(0); err = float(wm.std(ddof=1) / np.sqrt(Wn)); idx = boot_walkers(Wn, nb, seed)
    v = float(el.var()); vb = np.array([el[:, i].var() for i in idx]); d2 = (el - mu) ** 2
    return dict(mean=mu, err=err, blocks=block_table(el), var=v, var_err=float(vb.std()), var_median_boot=float(np.median(vb)), top_row_share=float(d2.max() / d2.sum()), top10_row_share=float(np.sort(d2.ravel())[-10:].sum() / d2.sum()),
                sigma=float(np.sqrt(v)), mean_first_half=float(el[:T // 2].mean()), mean_second_half=float(el[T // 2:].mean()), n=int(el.size))


# ------------------------------------------------------------------ plain step from moments
def step_E(alpha, m1, m2, m3):
    """E[t] - E0 for t = (1 + alpha e) psi."""
    return (m1 + 2 * alpha * m2 + alpha ** 2 * m3) / (1 + 2 * alpha * m1 + alpha ** 2 * m2)


def step_gain(alpha, m1, m2, m3):
    """E[psi] - E[t] (positive = lower energy)."""
    return m1 - step_E(alpha, m1, m2, m3)


def best_alpha(m1, m2, m3, lo=-2.0, hi=0.0, n=4001):
    a = np.linspace(lo, hi, n); g = step_gain(a, m1, m2, m3); i = int(np.argmax(g))
    if 0 < i < n - 1:
        c = np.polyfit(a[i - 2:i + 3], g[i - 2:i + 3], 2)
        if c[0] < 0: return float(-c[1] / (2 * c[0])), float(np.polyval(c, -c[1] / (2 * c[0])))
    return float(a[i]), float(g[i])


def moments_from(el, E0, sub_w, sub_e, sub_q, cnt=None):
    """el (T, W) all rows; sub_* the rows with two-hop data (walker index, e, q).  cnt (W,) bootstrap multiplicities (None = 1)."""
    T, Wn = el.shape; c = np.ones(Wn) if cnt is None else cnt.astype(float); e = el - E0
    m1 = float((e.mean(0) * c).sum() / c.sum()); m2 = float(((e ** 2).mean(0) * c).sum() / c.sum()); cs = c[sub_w]
    m3 = float((cs * sub_e * sub_q).sum() / cs.sum()); q_mean = float((cs * sub_q).sum() / cs.sum()); m2s = float((cs * sub_e ** 2).sum() / cs.sum())
    return m1, m2, m3, q_mean, m2s


def step_report(el, E0, sub_w, sub_e, sub_q, alpha_ref=None, nb=300, seed=2):
    m1, m2, m3, qm, m2s = moments_from(el, E0, sub_w, sub_e, sub_q); a, g = best_alpha(m1, m2, m3); Wn = el.shape[1]; idx = boot_walkers(Wn, nb, seed); A = []; G = []; Gr = []; M3 = []
    for i in idx:
        cnt = np.bincount(i, minlength=Wn); b1, b2, b3, _, _ = moments_from(el, E0, sub_w, sub_e, sub_q, cnt)
        if not np.isfinite(b3): continue
        ab, gb = best_alpha(b1, b2, b3); A.append(ab); G.append(gb); M3.append(b3)
        if alpha_ref is not None: Gr.append(step_gain(alpha_ref, b1, b2, b3))
    out = dict(E0=float(E0), m1=m1, m2=m2, m3=m3, q_mean_sub=qm, m2_sub=m2s, n_sub=int(len(sub_e)), alpha_opt=a, alpha_opt_err=float(np.std(A)), gain_abs=g, gain_abs_err=float(np.std(G)),
               gain_rel_K=g / abs(K_FN), gain_rel_K_err=float(np.std(G)) / abs(K_FN), m3_err=float(np.std(M3)), per_row_std_eq=float(np.std(sub_e * sub_q)))
    if alpha_ref is not None:
        gr = step_gain(alpha_ref, m1, m2, m3); out['alpha_ref'] = alpha_ref; out['gain_at_alpha_ref_rel_K'] = gr / abs(K_FN); out['gain_at_alpha_ref_rel_K_err'] = float(np.std(Gr)) / abs(K_FN)
    return out


# ------------------------------------------------------------------ ridge / tangent share
def centred_ridge(Z, y, tr, lams):
    """ridge fits on train rows, train-mean centred (as ws8ep.ridge_fit).  returns dict lam -> beta and the centring."""
    mo = Z[tr].mean(0); Zc = Z - mo[None]; ym = y[tr].mean(); yc = y - ym; G = Zc[tr].T @ Zc[tr]; b = Zc[tr].T @ yc[tr]; sc = np.trace(G) / G.shape[0]
    return dict(Zc=Zc, yc=yc, beta={lam: np.linalg.solve(G + lam * sc * np.eye(G.shape[0]), b) for lam in lams}, G=G, b=b, sc=sc)


def r2(yc, pred, idx): return float(1 - np.sum((yc[idx] - pred[idx]) ** 2) / np.sum(yc[idx] ** 2))


def ridge_scan(Z, y, tr, he, lams):
    """scan: per lam train and held R2; best = lam of the largest HELD R2 (the convention of ws8ep/ws8ep_bond; optimistic); also returns the residual of the best fit on all rows and per-lam residuals."""
    f = centred_ridge(Z, y, tr, lams); scan = {}; res = {}
    for lam in lams:
        p = f['Zc'] @ f['beta'][lam]; scan[lam] = dict(R2_train=r2(f['yc'], p, tr), R2_held=r2(f['yc'], p, he)); res[lam] = f['yc'] - p
    best = max(scan, key=lambda l: scan[l]['R2_held']); return scan, best, res


def cv_lambda(Z, y, tr, gid, lams, nfold=5):
    """lam chosen by walker-group k-fold CV on the TRAIN rows only (no held rows used)."""
    mo = Z[tr].mean(0); Zc = Z[tr] - mo[None]; yc = y[tr] - y[tr].mean(); g = gid[tr] % nfold; G = Zc.T @ Zc; b = Zc.T @ yc; sc = np.trace(G) / G.shape[0]; sse = {lam: 0.0 for lam in lams}
    for k in range(nfold):
        te = g == k; Zt = Zc[te]; Gk = G - Zt.T @ Zt; bk = b - Zt.T @ yc[te]
        for lam in lams: sse[lam] += float(np.sum((yc[te] - Zt @ np.linalg.solve(Gk + lam * sc * np.eye(G.shape[0]), bk)) ** 2))
    return min(sse, key=sse.get), sse


def orth(Z, A, tr, ridge=1e-8, tol=1e-6):
    """residual of the columns Z after regression on [1, A] fitted on train rows; train-centred and standardised by the train std.  Columns whose residual std is < tol x their own std are in the span: returned as zero and flagged."""
    A1 = np.concatenate([np.ones((len(Z), 1)), A], 1); G = A1[tr].T @ A1[tr]; sc = np.trace(G) / G.shape[0]; B = np.linalg.solve(G + ridge * sc * np.eye(G.shape[0]), A1[tr].T @ Z[tr])
    s0 = Z[tr].std(0); R = Z - A1 @ B; R = R - R[tr].mean(0); sd = R[tr].std(0); inspan = sd < tol * np.maximum(s0, 1e-300); sd[inspan] = 1.0; R = R / sd; R[:, inspan] = 0.0; return R, inspan


def greedy(R, y, tr, kmax, rel_tol=1e-6):
    """sequential selection by b_k^2 / K_kk on train rows (as ws8ep_bond.greedy); R standardised columns (K = n_train at the start); a column whose remaining K < rel_tol n_train is dead (duplicate / in the span of the picks)."""
    X = R[tr].copy(); yr = y[tr] - y[tr].mean(); ntr = len(tr); order = []; used = np.zeros(R.shape[1], bool); scores = []
    for step in range(kmax):
        K = (X ** 2).sum(0); b = X.T @ yr; ok = (~used) & (K > rel_tol * ntr); sc = np.where(ok, b ** 2 / np.maximum(K, 1e-300), -1.0); k = int(np.argmax(sc))
        if sc[k] < 0: break
        order.append(k); used[k] = True; scores.append(float(sc[k])); q = X[:, k] / np.sqrt(K[k]); X -= np.outer(q, q @ X); X[:, k] = 0
    return order, scores


def shares(R, y, tr, he, order, ks, lams=(1e-8, 1e-6, 1e-4, 1e-2)):
    """for k in ks: R2 train / held of y on the first k picks.  'fixed' = lam 1e-4 (no selection); 'best' = the lam with the largest held R2 (precedent)."""
    res = {}
    for k in ks:
        if k > len(order): continue
        Z = R[:, order[:k]]; scan, best, _ = ridge_scan(Z, y, tr, he, list(lams)); res[k] = dict(fixed=scan[1e-4], best=scan[best], best_lam=best)
    return res
