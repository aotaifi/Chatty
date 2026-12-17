"""anat_analyze.py SIZE DIR: measurements A-D of LOST PART ANATOMY (item 89e) from the bond pieces of anat_pieces.py (no new samples).
SIZE = 8 (psi_3 rows; also psi_4 for A if pieces_psi4.npz exists) or 6 (exact-table Born rows).  Errors: delete-one jackknife over 40 gid batches (A, B, C) and 5-fold cross-fit over gid%20 blocks (B2, D).
Conventions (item 89): kappa_b = a_b d_b - b_b c_b per antiparallel bond (zero for parallel bonds); r/psi = q = sum_b J_b kappa_b; exchange ratio psi(x_b)/psi(x) = -(1 + A + D + K)."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import anat_lib as A
SIZE = int(sys.argv[1]); DIR = sys.argv[2]; L = SIZE; lat = A.Lat(L); NB = lat.nb; J = lat.JB; res = {}
NJK = 40
def jk(vals):
    """vals (NJK, ...) leave-one-out estimates -> mean, error"""
    v = np.asarray(vals); m = v.mean(0); return m, np.sqrt((len(v) - 1) / len(v) * ((v - m) ** 2).sum(0))


def load(fn):
    z = np.load(fn); return {k: z[k] for k in z.files}


# ------------------------------------------------------------------------------------------------ A: nodes
def decile_share(key, q2, batch, w=None, ndec=10):
    """share of sum w q2 by decile of key (weighted quantile edges under weights w); jackknife over batches (edges fixed from all rows)."""
    w = np.ones(len(key)) if w is None else w
    o = np.argsort(key); cw = np.cumsum(w[o]) / w.sum(); dec = np.empty(len(key), int); dec[o] = np.minimum((cw * ndec - 1e-12).astype(int), ndec - 1)
    S = np.zeros((NJK, ndec)); T = np.zeros(NJK)
    for b in range(NJK):
        m = batch == b; S[b] = np.bincount(dec[m], weights=(w * q2)[m], minlength=ndec); T[b] = (w * q2)[m].sum()
    full = S.sum(0) / T.sum(); loo = [(S.sum(0) - S[b]) / (T.sum() - T[b]) for b in range(NJK)]
    return full, jk(loo)[1]


def part_A(P, tag, w=None, key=None):
    am = A.anti_mask(P['codes'], lat); batch = P['gid'] % NJK
    q = (J[None] * P['K'] * am).sum(1); key = P['val'] ** 2 if key is None else key
    sh, er = decile_share(key, q ** 2, batch, w)
    out = dict(q_share_by_decile=sh.tolist(), err=er.tolist(), mean_q=float(np.average(q, weights=w)), rms_q=float(np.sqrt(np.average(q ** 2, weights=w))))
    # tail concentration of q^2
    o = np.argsort(-q ** 2); cs = np.cumsum((q ** 2)[o]) / (q ** 2).sum(); out['q2_top1pct_rows'] = float(cs[len(q) // 100]); out['q2_top10_rows'] = float(cs[9])
    return out, q


# ------------------------------------------------------------------------------------------------ B: locality
def pair_corr_sums(X, m, batch):
    """per batch sums for pairwise-complete Pearson over rows where both bonds are antiparallel (X masked to 0 elsewhere)."""
    nb_ = X.shape[1]; S = {k: np.zeros((NJK, nb_, nb_)) for k in ('n', 'sx', 'sxx', 'sxy')}
    mf = m.astype(np.float64)
    for b in range(NJK):
        i = batch == b; Xb = X[i]; mb = mf[i]
        S['n'][b] = mb.T @ mb; S['sx'][b] = Xb.T @ mb; S['sxx'][b] = (Xb ** 2).T @ mb; S['sxy'][b] = Xb.T @ Xb
    return S


def corr_from(S, drop=None):
    n = S['n'].sum(0) - (S['n'][drop] if drop is not None else 0); sx = S['sx'].sum(0) - (S['sx'][drop] if drop is not None else 0)
    sxx = S['sxx'].sum(0) - (S['sxx'][drop] if drop is not None else 0); sxy = S['sxy'].sum(0) - (S['sxy'][drop] if drop is not None else 0)
    sy = sx.T; syy = sxx.T   # sx[b,b'] = sum over joint rows of x_b ; sy = sum of x_b'
    cov = sxy / n - sx / n * sy / n; vx = sxx / n - (sx / n) ** 2; vy = syy / n - (sy / n) ** 2
    return cov / np.sqrt(np.maximum(vx * vy, 1e-300))


def dist_matrix():
    dx = np.abs(lat.cx[:, None] - lat.cx[None]); dx = np.minimum(dx, L - dx); dy = np.abs(lat.cy[:, None] - lat.cy[None]); dy = np.minimum(dy, L - dy)
    return np.round(dx ** 2 + dy ** 2, 6)


def part_B1(P):
    am = A.anti_mask(P['codes'], lat); batch = P['gid'] % NJK; K = P['K'] * am; D2 = dist_matrix(); out = {}
    # rank-transformed kappa per bond over its antiparallel rows (Spearman)
    from scipy.stats import rankdata
    Kr = np.zeros_like(K)
    for b in range(NB):
        r = np.flatnonzero(am[:, b]); Kr[r, b] = rankdata(K[r, b]) / len(r) - 0.5
    j1 = (np.arange(NB) < lat.nn); sel_all = ~np.eye(NB, dtype=bool); sel_j1 = sel_all & j1[:, None] & j1[None]
    for nm, X in (('pearson', K), ('spearman', Kr)):
        S = pair_corr_sums(X, am, batch); full = corr_from(S); loo = [corr_from(S, b) for b in range(NJK)]
        ds = sorted(set(np.unique(D2[sel_all])))
        rows = []
        for d2 in ds:
            row = dict(dist=float(np.sqrt(d2)), n_pairs=int(((D2 == d2) & sel_all).sum()))
            for sn, sel in (('all', sel_all), ('J1J1', sel_j1)):
                mk = (D2 == d2) & sel
                if mk.sum() == 0: continue
                m_full = float(full[mk].mean()); m_err = float(jk([l[mk].mean() for l in loo])[1]); row[sn] = [m_full, m_err]
            rows.append(row)
        out[nm] = rows
    # beyond-distance summary
    for nm in out:
        for sn in ('all',):
            far = [r for r in out[nm] if r['dist'] > 2.0]; near = [r for r in out[nm] if 0 < r['dist'] <= 1.0]
    out['frac_antiparallel_bond'] = float(am.mean())
    return out


def neighbourhood(q):
    """offsets (dx, dy) relative to site i of bond q for sites within Euclidean distance 2 of either endpoint (min-image), excluding i, j."""
    i, j = lat.BI[q], lat.BJ[q]; xi, yi = i % L, i // L; xj, yj = j % L, j // L; bx = (xj - xi + L // 2) % L - L // 2; by = (yj - yi + L // 2) % L - L // 2; off = []
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            if (dx, dy) in ((0, 0), (bx, by)): continue
            if min(dx * dx + dy * dy, (dx - bx) ** 2 + (dy - by) ** 2) <= 4: off.append((dx, dy))
    return off


def part_B2(P, fold_of_row):
    am = A.anti_mask(P['codes'], lat); s = A.unpack(P['codes'], lat.N); K = P['K']; AD = P['A'] + P['D']
    from scipy.stats import rankdata
    out = {}
    # targets: kappa raw / clipped (|.| <= 99th percentile of all antiparallel values) / rank, and the tangent-type piece a+d (raw)
    sel = am; cl = np.percentile(np.abs(K[sel]), 99); cla = np.percentile(np.abs(AD[sel]), 99)
    Kr = np.zeros_like(K)
    for b in range(NB):
        r = np.flatnonzero(am[:, b]); Kr[r, b] = rankdata(K[r, b]) / len(r) - 0.5
    targets = dict(kappa=K, kappa_clipped=np.clip(K, -cl, cl), kappa_rank=Kr, a_plus_d=AD, a_plus_d_clipped=np.clip(AD, -cla, cla))
    nf = 5
    for c in range(4):
        qs = [q for q in range(NB) if lat.cls[q] == c]; off = neighbourhood(qs[0]); no = len(off); pairs = [(a, b) for a in range(no) for b in range(a + 1, no)]
        nfeat = 1 + no + len(pairs)
        G = np.zeros((nf, nfeat, nfeat)); Xy = {t: np.zeros((nf, nfeat)) for t in targets}; yy = {t: np.zeros(nf) for t in targets}; ny = np.zeros(nf); sy = {t: np.zeros(nf) for t in targets}
        for q in qs:
            i = lat.BI[q]; xi, yi = i % L, i // L; r = np.flatnonzero(am[:, q])
            sites = np.array([((xi + dx) % L) + L * ((yi + dy) % L) for dx, dy in off]); si = s[r, i]
            t_ = s[np.ix_(r, sites)] * si[:, None]; pa = np.array([p[0] for p in pairs]); pb = np.array([p[1] for p in pairs])
            X = np.concatenate([np.ones((len(r), 1)), t_, t_[:, pa] * t_[:, pb]], 1); fo = fold_of_row[r]
            for f in range(nf):
                m = fo == f; Xf = X[m]; G[f] += Xf.T @ Xf; ny[f] += m.sum()
                for t, Y in targets.items():
                    y = Y[r[m], q]; Xy[t][f] += Xf.T @ y; yy[t][f] += y @ y; sy[t][f] += y.sum()
        res_c = {}
        for t in targets:
            r2 = [];
            for f in range(nf):
                Gt = G.sum(0) - G[f]; sc = np.trace(Gt) / nfeat; beta = np.linalg.solve(Gt + 1e-6 * sc * np.eye(nfeat), Xy[t].sum(0) - Xy[t][f])
                ntr = ny.sum() - ny[f]; mu = (sy[t].sum() - sy[t][f]) / ntr
                sse = yy[t][f] - 2 * beta @ Xy[t][f] + beta @ G[f] @ beta; sst = yy[t][f] - 2 * mu * sy[t][f] + mu ** 2 * ny[f]
                r2.append(1 - sse / sst)
            res_c[t] = dict(R2_held_mean=float(np.mean(r2)), R2_held_err=float(np.std(r2, ddof=1) / np.sqrt(nf)), folds=[float(x) for x in r2])
        res_c['n_features'] = int(nfeat); res_c['n_neighbour_sites'] = int(no); out[['J1x', 'J1y', 'J2d+', 'J2d-'][c]] = res_c
    for t in targets:
        out['mean_' + t] = [float(np.mean([out[k][t]['R2_held_mean'] for k in ('J1x', 'J1y', 'J2d+', 'J2d-')])), float(np.sqrt(np.sum([out[k][t]['R2_held_err'] ** 2 for k in ('J1x', 'J1y', 'J2d+', 'J2d-')])) / 4)]
    return out


# ------------------------------------------------------------------------------------------------ C: sum or product
def part_C(P):
    am = A.anti_mask(P['codes'], lat); batch = P['gid'] % NJK; K = P['K'] * am; AD = (P['A'] + P['D']) * am; out = {}
    def var_ratio(Y, tag):
        q = (J[None] * Y).sum(1); sv = (J[None] * Y).var(0).sum()
        def stat(idx):
            return (q[idx].var()) / ((J[None] * Y[idx]).var(0).sum())
        full = stat(np.arange(len(q))); loo = [stat(batch != b) for b in range(NJK)]
        return dict(var_sum=float(q.var()), sum_var=float(sv), ratio=float(full), ratio_err=float(jk(loo)[1]), mean=float(q.mean()))
    out['kappa'] = var_ratio(K, 'kappa'); out['a_plus_d'] = var_ratio(AD, 'ad')
    # halves / distant strips, averaged over translations and the two orientations
    xs = lat.BI % L; ys = lat.BI // L; xj = lat.BJ % L; yj = lat.BJ // L
    def strip(coord_i, coord_j, lo, width):
        a = (coord_i - lo) % L; b = (coord_j - lo) % L; return (a < width) & (b < width)
    def corr_pair(Y, width, sep):
        cs = []; css = []
        qd = {}
        for orient in (0, 1):
            ci, cj = (xs, xj) if orient == 0 else (ys, yj)
            for s0 in range(L):
                Ra = strip(ci, cj, s0, width); Rb = strip(ci, cj, (s0 + width + sep) % L, width)
                qa = (J[None] * Y)[:, Ra].sum(1); qb = (J[None] * Y)[:, Rb].sum(1); qd[(orient, s0)] = (qa, qb)
        def stat(idx):
            return float(np.mean([np.corrcoef(qa[idx], qb[idx])[0, 1] for qa, qb in qd.values()]))
        full = stat(np.arange(len(batch))); loo = [stat(batch != b) for b in range(NJK)]
        return [full, float(jk(loo)[1]), int(len(qd))]
    out['halves_adjacent_width4'] = {k: corr_pair(Y, 4, 0) for k, Y in (('kappa', K), ('a_plus_d', AD))}
    out['strips_width2_separation2'] = {k: corr_pair(Y, 2, 2) for k, Y in (('kappa', K), ('a_plus_d', AD))}
    out['strips_width2_separation4'] = {k: corr_pair(Y, 2, 4) for k, Y in (('kappa', K), ('a_plus_d', AD))}
    return out


# ------------------------------------------------------------------------------------------------ D: size
LAMS = [1e-6, 1e-4, 1e-2, 1e-1]


def D_part(P, fold_of_row):
    am = A.anti_mask(P['codes'], lat); dg = A.diag_energy(P['codes'], lat); Zs = P['Zs']; O = P['O'].astype(np.float64); n = len(dg)
    EL = dg - 0.5 * ((1 + P['A'] + P['D'] + P['K']) * am * J).sum(1)
    q = (J[None] * P['K'] * am).sum(1); pad = (J[None] * (P['A'] + P['D']) * am).sum(1)
    nf = 5; out = dict(n_rows=int(n), nbonds=int(NB), nparams=int(O.shape[1]), var_EL=float(EL.var()))
    out['tangent_share_of_step'] = {f'{l:g}': [] for l in LAMS}; curves = {'held': [], 'train': []}; kk = np.arange(1, NB + 1)
    held_all = []; train_all = []; ceil_ = []; tsh = {f'{l:g}': ([], []) for l in LAMS}; tp = {'pad': [], 'q': []}
    for f in range(nf):
        te = np.flatnonzero(fold_of_row == f); tr = np.flatnonzero(fold_of_row != f)
        mo = O[tr].mean(0); Oc = O - mo; Gm = Oc[tr].T @ Oc[tr]; sc = np.trace(Gm) / Gm.shape[0]
        def fitres(y, lam):
            yc = y - y[tr].mean(); beta = np.linalg.solve(Gm + lam * sc * np.eye(Gm.shape[0]), Oc[tr].T @ yc[tr]); pr = Oc @ beta
            return yc, pr
        for lam in LAMS:
            yc, pr = fitres(EL, lam); r2 = lambda idx: 1 - np.sum((yc[idx] - pr[idx]) ** 2) / np.sum(yc[idx] ** 2); tsh[f'{lam:g}'][0].append(r2(te)); tsh[f'{lam:g}'][1].append(r2(tr))
        yc, pr = fitres(EL, 1e-2); eperp = yc - pr
        for nm, y in (('pad', pad), ('q', q)):
            yc2, pr2 = fitres(y, 1e-2); tp[nm].append(1 - np.sum((yc2[te] - pr2[te]) ** 2) / np.sum(yc2[te] ** 2))
        # orthogonalise the seed pieces against [1, O] (train), standardise (ws8ep_iv.orth)
        Aa = np.concatenate([np.ones((n, 1)), O], 1); G2 = Aa[tr].T @ Aa[tr]; sc2 = np.trace(G2) / G2.shape[0]
        B = np.linalg.solve(G2 + 1e-8 * sc2 * np.eye(G2.shape[0]), Aa[tr].T @ Zs[tr]); Z = Zs - Aa @ B; Z = Z - Z[tr].mean(0); sd = Z[tr].std(0); sd[sd < 1e-12] = 1.0; Z = Z / sd
        # greedy b^2/K with sequential orthogonalisation on train rows
        R = Z[tr].copy(); yr = eperp[tr] - eperp[tr].mean(); used = np.zeros(NB, bool); order = []
        for step in range(NB):
            Kk = (R ** 2).sum(0); b = R.T @ yr; scn = np.where((~used) & (Kk > 1e-12), b ** 2 / np.maximum(Kk, 1e-300), -1.0); k = int(np.argmax(scn))
            if scn[k] < 0: break
            order.append(k); used[k] = True; qv = R[:, k] / np.sqrt(Kk[k]); R -= np.outer(qv, qv @ R); R[:, k] = 0
        Zc = Z - Z[tr].mean(0); Zo = Zc[:, order]
        mtr = eperp[tr].mean(); yt = eperp[tr] - mtr; yh = eperp[te] - mtr; Gt = Zo[tr].T @ Zo[tr]; Gh = Zo[te].T @ Zo[te]; bt = Zo[tr].T @ yt; bh = Zo[te].T @ yh; sct = np.trace(Gt) / Gt.shape[0]
        ht = []; tt = []
        for k in range(1, len(order) + 1):
            be = np.linalg.solve(Gt[:k, :k] + 1e-4 * sct * np.eye(k), bt[:k])
            ht.append(1 - (yh @ yh - 2 * be @ bh[:k] + be @ Gh[:k, :k] @ be) / (yh @ yh)); tt.append(1 - (yt @ yt - 2 * be @ bt[:k] + be @ Gt[:k, :k] @ be) / (yt @ yt))
        ht += [ht[-1]] * (NB - len(ht)); tt += [tt[-1]] * (NB - len(tt)); held_all.append(ht); train_all.append(tt)
        res_f = dict(order=[int(x) for x in order[:16]])
    held_all = np.array(held_all); train_all = np.array(train_all)
    out['tangent_share_of_step'] = {l: dict(held_mean=float(np.mean(v[0])), held_err=float(np.std(v[0], ddof=1) / np.sqrt(nf)), train_mean=float(np.mean(v[1]))) for l, v in tsh.items()}
    out['tangent_R2_of_pad_and_q_ridge1e-2'] = {k: [float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(nf))] for k, v in tp.items()}
    hm = held_all.mean(0); he = held_all.std(0, ddof=1) / np.sqrt(nf); tm = train_all.mean(0)
    out['curve'] = dict(k=kk.tolist(), held_mean=hm.tolist(), held_err=he.tolist(), train_mean=tm.tolist(), folds_held=held_all.tolist())
    ceil = held_all[:, -1]; out['ceiling_all_pieces_held'] = [float(ceil.mean()), float(ceil.std(ddof=1) / np.sqrt(nf))]
    def first(arr, thr):
        v = [int(np.argmax(a >= thr)) + 1 if (a >= thr).any() else np.nan for a in arr]; return v
    kh = first(held_all, 0.5); kc = [int(np.argmax(a >= 0.5 * a[-1])) + 1 for a in held_all]
    out['k_for_held_share_0.5'] = dict(per_fold=kh, mean=float(np.nanmean(kh)) if not np.all(np.isnan(kh)) else None, n_reached=int(np.sum(~np.isnan(kh))), frac_of_bonds=[float(np.nanmean(kh) / NB), float(np.nanstd(kh, ddof=1) / np.sqrt(max(1, np.sum(~np.isnan(kh)))) / NB)] if not np.all(np.isnan(kh)) else None)
    out['k_for_half_of_ceiling'] = dict(per_fold=kc, mean=float(np.mean(kc)), err=float(np.std(kc, ddof=1) / np.sqrt(nf)), frac_of_bonds=[float(np.mean(kc) / NB), float(np.std(kc, ddof=1) / np.sqrt(nf) / NB)])
    out['eperp_pieces_first16_fold0_order'] = res_f['order']
    return out, EL


def A_eperp(P, EL, fold_of_row):
    """decile share of e_perp^2 (ridge 1e-2 tangent residual, 5-fold cross-fit residual on held rows) by decile of |psi|^2."""
    O = P['O'].astype(np.float64); n = len(EL); e = np.zeros(n)
    for f in range(5):
        te = np.flatnonzero(fold_of_row == f); tr = np.flatnonzero(fold_of_row != f); mo = O[tr].mean(0); Oc = O - mo; Gm = Oc[tr].T @ Oc[tr]; sc = np.trace(Gm) / Gm.shape[0]
        yc = EL - EL[tr].mean(); beta = np.linalg.solve(Gm + 1e-2 * sc * np.eye(Gm.shape[0]), Oc[tr].T @ yc[tr]); e[te] = (yc - Oc @ beta)[te]
    batch = P['gid'] % NJK; sh, er = decile_share(P['val'] ** 2, e ** 2, batch)
    return dict(eperp_heldout_share_by_decile=sh.tolist(), err=er.tolist())


if __name__ == '__main__':
    fn = {8: 'pieces_psi3.npz', 6: 'pieces_six.npz'}[SIZE]; P = load(f'{DIR}/{fn}'); P['gid'] = P['gid'].astype(np.int64)
    fold = (P['gid'] % 20) // 4
    res['size'] = SIZE; res['n_rows'] = int(len(P['codes'])); res['nsing_images'] = int(P['nsing']); res['nsing_images_seed_frame'] = int(P['nsing_seed'])
    res['A'], q = part_A(P, 'psi'); print('A done', flush=True)
    res['B1'] = part_B1(P); print('B1 done', flush=True)
    res['B2'] = part_B2(P, fold); print('B2 done', flush=True)
    res['C'] = part_C(P); print('C done', flush=True)
    res['D'], EL = D_part(P, fold); print('D done', flush=True)
    res['A_eperp'] = A_eperp(P, EL, fold)
    json.dump(res, open(f'{DIR}/anatomy_{SIZE}x{SIZE}.json', 'w'), indent=1, default=float)
    if SIZE == 8 and os.path.exists(f'{DIR}/pieces_psi4.npz'):
        P4 = load(f'{DIR}/pieces_psi4.npz'); P4['gid'] = P4['gid'].astype(np.int64); w = (P4['val'] / P4['v3']) ** 2; w /= w.mean()
        ess = float(w.sum() ** 2 / (w ** 2).sum() / len(w)); r4, _ = part_A(P4, 'psi4', w=w)
        # the same rows with psi_3 weights 1: pieces of psi_3 are not stored for this subsample, so the psi_3 reference uses the full psi_3 run above (res['A'])
        r4['ess_fraction'] = ess; r4['nsing_images'] = int(P4['nsing']); r4['n_rows'] = int(len(P4['codes']))
        res['A_psi4'] = r4
        # psi_3 reference on the SAME rows (matching codes) from the psi_3 run
        sub = {k: (v[::3] if hasattr(v, 'shape') and v.ndim >= 1 and len(v) == len(P['codes']) else v) for k, v in P.items()}
        assert (sub['codes'] == P4['codes']).all()
        res['A_psi3_same_rows'], _ = part_A(sub, 'psi3sub')
        json.dump(res, open(f'{DIR}/anatomy_{SIZE}x{SIZE}.json', 'w'), indent=1, default=float)
    print('ALL DONE')
